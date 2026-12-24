//! 跟踪状态机（规格 3/4/5/7、半透明补充 11/12）。
//! 每帧同一套逻辑：局部候选 → 整串联合打分 → 不达标同帧全画面重搜 →
//! 仍不达标标记不确定（不瞎模糊）。跳变时框直接跳，无插值滑动。

use super::frame::{GrayImage, Rect};
use super::layout::WatermarkLayout;
use super::matcher::{match_top_k, CharTemplate, PreparedFrame, TemplateSample};

#[derive(Clone, Copy, Debug)]
pub struct TrackerConfig {
    /// 单字强认阈值（只认到一个字时靠它锚定）。
    pub strong_char: f32,
    /// 整串联合分接受阈值（配合 strong_char）。
    pub accept_joint: f32,
    /// 各字平均分接受阈值（每字都弱但排版一致时靠联合证据，半透明补充 12）。
    pub accept_mean: f32,
    pub accept_mean_max: f32,
    /// 模板库更新阈值：只有高置信帧才更新，防污染漂移。
    pub update_joint: f32,
    pub update_char: f32,
    /// 候选并列判定：联合分差小于此值且位置相距远 → 不确定（重复字消歧）。
    pub ambiguity_gap: f32,
    /// 显示为「识别到」的单字分数阈值（实线/虚线区分）。
    pub recognized_char: f32,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        Self {
            strong_char: 0.60,
            accept_joint: 0.58,
            accept_mean: 0.45,
            accept_mean_max: 0.50,
            update_joint: 0.68,
            update_char: 0.60,
            ambiguity_gap: 0.03,
            recognized_char: 0.50,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackMode {
    /// 局部搜索跟上（平滑移动）。
    Local,
    /// 本帧全画面重搜跟上（跳变/跟丢恢复）。
    Relocalized,
    /// 回补：用后续帧新位置回头补上。
    Backfilled,
    /// 定不下来：不输出框，列入不确定时间段。
    Uncertain,
}

impl TrackMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Relocalized => "relocalized",
            Self::Backfilled => "backfilled",
            Self::Uncertain => "uncertain",
        }
    }
}

#[derive(Clone, Debug)]
pub struct FrameTrack {
    pub index: u64,
    pub full_box: Option<Rect>,
    pub char_scores: Vec<f32>,
    pub recognized: Vec<bool>,
    pub joint: f32,
    pub mode: TrackMode,
    pub scale: f32,
}

#[derive(Clone, Debug)]
struct Candidate {
    full_box: Rect,
    scale: f32,
    char_scores: Vec<f32>,
    joint: f32,
    mean: f32,
    max: f32,
}

impl Candidate {
    fn acceptable(&self, cfg: &TrackerConfig) -> bool {
        (self.max >= cfg.strong_char && self.joint >= cfg.accept_joint)
            || (self.mean >= cfg.accept_mean && self.max >= cfg.accept_mean_max)
    }
}

/// 整串联合打分：各字在推算排版位置上的分数合成。
/// 单字强、其余不可见时靠强字锚定；每字都弱但排版一致时靠平均证据。
fn joint_score(char_scores: &[f32]) -> (f32, f32, f32) {
    if char_scores.is_empty() {
        return (-1.0, -1.0, -1.0);
    }
    let mean = char_scores.iter().sum::<f32>() / char_scores.len() as f32;
    let max = char_scores.iter().cloned().fold(f32::MIN, f32::max);
    let joint = mean.max(0.75 * max + 0.25 * mean);
    (joint, mean, max)
}

pub struct Tracker {
    layout: WatermarkLayout,
    /// 基准尺度模板库（锚点+多背景样本）。
    base_templates: Vec<CharTemplate>,
    /// 当前尺度的模板（由 base 缩放得到，尺度/样本变化时重建）。
    templates: Vec<CharTemplate>,
    scale: f32,
    last_box: Option<Rect>,
    velocity: (f32, f32),
    uncertain_streak: u32,
    frame_index: u64,
    highpass_radius: u32,
    config: TrackerConfig,
}

impl Tracker {
    /// 用初始帧（用户框选的那帧）建每字模板。
    pub fn new(layout: WatermarkLayout, initial_gray: &GrayImage) -> Result<Self, String> {
        Self::with_config(layout, initial_gray, TrackerConfig::default())
    }

    pub fn with_config(
        layout: WatermarkLayout,
        initial_gray: &GrayImage,
        config: TrackerConfig,
    ) -> Result<Self, String> {
        let highpass_radius = ((layout.cell_h / 6.0) as u32).clamp(4, 12);
        let prep = PreparedFrame::prepare(initial_gray, highpass_radius);
        let cell_w = layout.cell_w.round() as u32;
        let cell_h = layout.cell_h.round() as u32;
        let mut base_templates = Vec::new();
        for i in 0..layout.char_count() {
            let cell = layout.char_cell_rect(layout.initial_box, i);
            let sample = TemplateSample::from_prepared(
                &prep,
                cell.x.round() as i32,
                cell.y.round() as i32,
                cell_w,
                cell_h,
            )
            .ok_or_else(|| {
                format!(
                    "初始框里第 {} 个字「{}」看不清（或框超出了画面），请换一帧水印清楚的画面重新框选",
                    i + 1,
                    layout.chars[i]
                )
            })?;
            base_templates.push(CharTemplate::new(layout.chars[i], sample));
        }
        let templates = base_templates.clone();
        Ok(Self {
            last_box: Some(layout.initial_box),
            layout,
            base_templates,
            templates,
            scale: 1.0,
            velocity: (0.0, 0.0),
            uncertain_streak: 0,
            frame_index: 0,
            highpass_radius,
            config,
        })
    }

    pub fn layout(&self) -> &WatermarkLayout {
        &self.layout
    }
    pub fn template_sample_counts(&self) -> Vec<usize> {
        self.base_templates.iter().map(|t| t.samples.len()).collect()
    }

    fn cell_px(&self, scale: f32) -> (f32, f32) {
        (self.layout.cell_w * scale, self.layout.cell_h * scale)
    }

    fn rebuild_templates(&mut self) {
        let (cw, ch) = self.cell_px(self.scale);
        self.templates = self
            .base_templates
            .iter()
            .filter_map(|t| t.scaled(cw.round() as u32, ch.round() as u32))
            .collect();
    }

    /// 对候选整串框做整串联合打分（排版核对天然包含在内：
    /// 分数只在推算字格位置上取，间距/基线对不上联合分就低，规格 5）。
    fn score_candidate(
        &self,
        prep: &PreparedFrame,
        full_box: Rect,
        scale: f32,
        templates: &[CharTemplate],
    ) -> Candidate {
        let mut char_scores = Vec::with_capacity(self.layout.char_count());
        for i in 0..self.layout.char_count() {
            let cell = self.layout.char_cell_rect(full_box, i);
            let s = templates[i].score_at(prep, cell.x.round() as i32, cell.y.round() as i32);
            char_scores.push(s);
        }
        let (joint, mean, max) = joint_score(&char_scores);
        Candidate {
            full_box,
            scale,
            char_scores,
            joint,
            mean,
            max,
        }
    }

    /// 由逐字搜索结果生成候选整串框并打分、去重、排序。
    fn candidates_from_char_matches(
        &self,
        prep: &PreparedFrame,
        per_char: Vec<Vec<(i32, i32)>>,
        scale: f32,
        templates: &[CharTemplate],
        extra: &[Rect],
    ) -> Vec<Candidate> {
        let (cw, ch) = self.cell_px(scale);
        let mut boxes: Vec<Rect> = extra.to_vec();
        for (i, matches) in per_char.iter().enumerate() {
            for &(x, y) in matches {
                let cell = Rect::new(x as f32, y as f32, cw, ch);
                boxes.push(self.layout.infer_full_box_from_cell(i, cell));
            }
            // 重复字：同一字形匹配也可能是其他序号的位置，一并生成候选，
            // 靠联合分+预测距离消歧；分不清则不确定（规格 7）。
            for j in self.layout.same_char_indices(i) {
                for &(x, y) in matches {
                    let cell = Rect::new(x as f32, y as f32, cw, ch);
                    boxes.push(self.layout.infer_full_box_from_cell(j, cell));
                }
            }
        }
        // 去重（位置差 <2px 视为同一候选）
        let mut uniq: Vec<Rect> = Vec::new();
        for b in boxes {
            if !uniq
                .iter()
                .any(|u: &Rect| (u.x - b.x).abs() < 2.0 && (u.y - b.y).abs() < 2.0)
            {
                uniq.push(b);
            }
        }
        let mut cands: Vec<Candidate> = uniq
            .into_iter()
            .map(|b| self.score_candidate(prep, b, scale, templates))
            .collect();
        cands.sort_by(|a, b| b.joint.partial_cmp(&a.joint).unwrap_or(std::cmp::Ordering::Equal));
        cands
    }

    /// 最佳候选是否可接受且不歧义。predicted 用于重复字消歧的距离次级排序；
    /// continuity_weight>0 时（局部搜索）离预测越远排名分扣得越多，
    /// 防误锁到远处相似背景；全画面重搜传 0（跳变本来就远）。
    fn pick(
        &self,
        cands: &[Candidate],
        predicted: Option<Rect>,
        continuity_weight: f32,
    ) -> Option<Candidate> {
        self.pick_relaxed(cands, predicted, continuity_weight, false)
    }

    fn pick_relaxed(
        &self,
        cands: &[Candidate],
        predicted: Option<Rect>,
        continuity_weight: f32,
        relaxed: bool,
    ) -> Option<Candidate> {
        let acceptable = |c: &Candidate| {
            if relaxed {
                // 回补：位置由后续确定帧给出，只在邻域复检，误认风险低，阈值放宽
                c.joint >= 0.40 && c.max >= 0.45
            } else {
                c.acceptable(&self.config)
            }
        };
        if cands.is_empty() {
            return None;
        }
        let rank = |c: &Candidate| -> f32 {
            match predicted {
                Some(p) if continuity_weight > 0.0 => {
                    let dist = ((c.full_box.x - p.x).powi(2)
                        + (c.full_box.y - p.y).powi(2))
                    .sqrt();
                    c.joint - continuity_weight * dist.min(100.0) / 50.0
                }
                _ => c.joint,
            }
        };
        let mut sorted: Vec<Candidate> = cands.to_vec();
        sorted.sort_by(|a, b| {
            rank(b)
                .partial_cmp(&rank(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let best = sorted.first()?.clone();
        if !acceptable(&best) {
            return None;
        }
        // 与最佳排名分接近、位置相距远、且同样可接受的第二候选 → 歧义
        let (cw, _) = self.cell_px(best.scale);
        for other in &sorted[1..] {
            if !acceptable(other) {
                continue;
            }
            if rank(&best) - rank(other) >= self.config.ambiguity_gap {
                continue;
            }
            let dist = ((best.full_box.x - other.full_box.x).powi(2)
                + (best.full_box.y - other.full_box.y).powi(2))
            .sqrt();
            if dist <= cw {
                continue;
            }
            if let Some(p) = predicted {
                let d_best =
                    ((best.full_box.x - p.x).powi(2) + (best.full_box.y - p.y).powi(2)).sqrt();
                let d_other =
                    ((other.full_box.x - p.x).powi(2) + (other.full_box.y - p.y).powi(2)).sqrt();
                if d_best + cw < d_other {
                    continue;
                }
                if d_other + cw < d_best {
                    return Some(other.clone());
                }
            }
            return None; // 分不清，不瞎猜
        }
        Some(best)
    }

    /// 对已选候选做 ±3px 联合分爬山精修，吸附到分数峰值，避免预测框滞后误差。
    fn refine(&self, prep: &PreparedFrame, cand: Candidate) -> Candidate {
        let templates: Vec<CharTemplate> = if (cand.scale - self.scale).abs() < 0.001 {
            self.templates.clone()
        } else {
            let (cw, ch) = self.cell_px(cand.scale);
            self.base_templates
                .iter()
                .filter_map(|t| t.scaled(cw.round() as u32, ch.round() as u32))
                .collect()
        };
        if templates.len() != self.layout.char_count() {
            return cand;
        }
        let mut best = cand;
        for dy in -3..=3 {
            for dx in -3..=3 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let b = best.full_box.translate(dx as f32, dy as f32);
                let c = self.score_candidate(prep, b, best.scale, &templates);
                if c.joint > best.joint + 0.001 {
                    best = c;
                }
            }
        }
        best
    }

    fn local_candidates(&self, prep: &PreparedFrame, predicted: Rect, radius: f32) -> Vec<Candidate> {
        let mut per_char = Vec::new();
        for i in 0..self.layout.char_count() {
            let cell = self.layout.char_cell_rect(predicted, i);
            let region = Rect::new(cell.x - radius, cell.y - radius, radius * 2.0, radius * 2.0);
            let nms = (self.layout.cell_w * self.scale / 2.0).max(4.0);
            let matches = match_top_k(prep, &self.templates[i], region, 6, nms);
            per_char.push(matches.iter().map(|m| (m.x, m.y)).collect());
        }
        self.candidates_from_char_matches(prep, per_char, self.scale, &self.templates, &[predicted])
    }

    /// 全画面逐字重搜（规格 4/5）：降采样粗搜 → 原图精修 → 联合打分核对。
    fn global_candidates(&self, prep: &PreparedFrame, scale: f32) -> Vec<Candidate> {
        let (cw, ch) = self.cell_px(scale);
        let templates: Vec<CharTemplate> = if (scale - self.scale).abs() < 0.001 {
            self.templates.clone()
        } else {
            self.base_templates
                .iter()
                .filter_map(|t| t.scaled(cw.round() as u32, ch.round() as u32))
                .collect()
        };
        if templates.len() != self.layout.char_count() {
            return Vec::new();
        }
        let factor: u32 = if ch >= 36.0 {
            3
        } else if ch >= 24.0 {
            2
        } else {
            1
        };
        let (fw, fh) = (prep.width() as f32, prep.height() as f32);
        // 字格左上角允许范围：允许水印部分伸出画面边缘（角落位置）
        let region = Rect::new(
            -cw * 0.4,
            -ch * 0.4,
            fw - cw * 0.2,
            fh - ch * 0.2,
        );
        let mut per_char: Vec<Vec<(i32, i32)>> = Vec::new();
        if factor == 1 {
            for i in 0..self.layout.char_count() {
                let matches = match_top_k(prep, &templates[i], region, 6, (cw / 2.0).max(4.0));
                per_char.push(matches.iter().map(|m| (m.x, m.y)).collect());
            }
        } else {
            let coarse = prep.downsampled(factor);
            let f = factor as f32;
            let coarse_region = Rect::new(region.x / f, region.y / f, region.w / f, region.h / f);
            for i in 0..self.layout.char_count() {
                let Some(coarse_tpl) = templates[i].downsampled(factor) else {
                    per_char.push(Vec::new());
                    continue;
                };
                let coarse_matches =
                    match_top_k(&coarse, &coarse_tpl, coarse_region, 6, (cw / f / 2.0).max(3.0));
                // 原图精修：粗候选邻域内全分辨率再找
                let mut refined = Vec::new();
                for m in coarse_matches {
                    let cx = m.x as f32 * f;
                    let cy = m.y as f32 * f;
                    let r = f + 2.0;
                    let refine_region = Rect::new(cx - r, cy - r, r * 2.0, r * 2.0);
                    let best = match_top_k(prep, &templates[i], refine_region, 1, 1.0);
                    if let Some(b) = best.first() {
                        refined.push((b.x, b.y));
                    } else {
                        refined.push((cx.round() as i32, cy.round() as i32));
                    }
                }
                per_char.push(refined);
            }
        }
        self.candidates_from_char_matches(prep, per_char, scale, &templates, &[])
    }

    fn accept(&mut self, prep: &PreparedFrame, cand: Candidate, mode: TrackMode) -> FrameTrack {
        let prev = self.last_box;
        if mode == TrackMode::Local {
            if let Some(p) = prev {
                let dx = (cand.full_box.x - p.x).clamp(-80.0, 80.0);
                let dy = (cand.full_box.y - p.y).clamp(-80.0, 80.0);
                self.velocity = (
                    0.5 * self.velocity.0 + 0.5 * dx,
                    0.5 * self.velocity.1 + 0.5 * dy,
                );
            }
        } else {
            // 跳变恢复：速度清零，不带旧方向预测
            self.velocity = (0.0, 0.0);
        }
        if (cand.scale - self.scale).abs() > 0.001 {
            self.scale = cand.scale;
            self.rebuild_templates();
        }
        self.last_box = Some(cand.full_box);
        self.uncertain_streak = 0;
        // 模板库更新：仅高置信帧、仅认得清的字、且位置与上一帧连续
        // （跳变/误锁位置的样本绝不入模板库，防污染漂移，半透明补充 11）
        let continuous = prev
            .map(|p| {
                (cand.full_box.x - p.x).abs() <= 40.0 && (cand.full_box.y - p.y).abs() <= 40.0
            })
            .unwrap_or(false);
        if cand.joint >= self.config.update_joint && continuous {
            let mut changed = false;
            for i in 0..self.layout.char_count() {
                if cand.char_scores[i] < self.config.update_char {
                    continue;
                }
                let cell = self.layout.char_cell_rect(cand.full_box, i);
                let (cw, ch) = self.cell_px(cand.scale);
                if let Some(sample) = TemplateSample::from_prepared(
                    prep,
                    cell.x.round() as i32,
                    cell.y.round() as i32,
                    cw.round() as u32,
                    ch.round() as u32,
                ) {
                    // 统一存回基准尺度
                    let base_w = self.layout.cell_w.round() as u32;
                    let base_h = self.layout.cell_h.round() as u32;
                    if let Some(base_sample) = sample.resized(base_w, base_h) {
                        let before = self.base_templates[i].samples.len();
                        self.base_templates[i].add_sample(base_sample);
                        if self.base_templates[i].samples.len() != before {
                            changed = true;
                        }
                    }
                }
            }
            if changed {
                self.rebuild_templates();
            }
        }
        FrameTrack {
            index: self.frame_index,
            full_box: Some(cand.full_box),
            recognized: cand
                .char_scores
                .iter()
                .map(|s| *s >= self.config.recognized_char)
                .collect(),
            char_scores: cand.char_scores,
            joint: cand.joint,
            mode,
            scale: cand.scale,
        }
    }

    /// 处理一帧，返回跟踪结果。
    pub fn process_frame(&mut self, raw_gray: &GrayImage) -> FrameTrack {
        let prep = PreparedFrame::prepare(raw_gray, self.highpass_radius);
        let predicted = self
            .last_box
            .map(|b| b.translate(self.velocity.0, self.velocity.1))
            .unwrap_or(self.layout.initial_box);
        // 局部搜索半径：基础半径 + 不确定期间适度放大（封顶，防误认）
        // 局部半径取适中值：跟不上时同帧全画面重搜兜底，半径过大反而容易误锁到远处相似背景
        let base_radius = (self.layout.cell_h * self.scale * 0.9).clamp(24.0, 48.0);
        let radius = (base_radius + self.uncertain_streak as f32 * 12.0).min(120.0);
        let local = self.local_candidates(&prep, predicted, radius);
        if let Some(cand) = self.pick(&local, Some(predicted), 0.20) {
            // 本地证据弱时不能证明水印还在原地（可能已跳走、本地只是背景巧合）：
            // 全画面核对一遍，远处有明显更强候选则按跳变处理。
            if cand.joint < 0.60 {
                let global = self.global_candidates(&prep, self.scale);
                if let Some(g) = self.pick(&global, Some(predicted), 0.0) {
                    let dist = ((g.full_box.x - cand.full_box.x).powi(2)
                        + (g.full_box.y - cand.full_box.y).powi(2))
                    .sqrt();
                    if dist > self.layout.cell_w && g.joint > cand.joint + 0.06 {
                        let g = self.refine(&prep, g);
                        let track = self.accept(&prep, g, TrackMode::Relocalized);
                        self.frame_index += 1;
                        return track;
                    }
                }
            }
            let cand = self.refine(&prep, cand);
            let track = self.accept(&prep, cand, TrackMode::Local);
            self.frame_index += 1;
            return track;
        }
        // 局部跟丢：同一帧立刻全画面重搜（跳变处理，规格 4）
        let global = self.global_candidates(&prep, self.scale);
        if let Some(cand) = self.pick(&global, Some(predicted), 0.0) {
            let cand = self.refine(&prep, cand);
            let track = self.accept(&prep, cand, TrackMode::Relocalized);
            self.frame_index += 1;
            return track;
        }
        // 字大小可能变了：当前尺度有苗头但不达标时，换尺度再全画面搜一轮
        // （完全找不到时换尺度也找不到，省得每帧不确定都做 4 次全搜）
        let promising = global.first().map(|c| c.joint > 0.22).unwrap_or(false);
        for alt_scale in if promising { vec![0.8f32, 0.9, 1.1, 1.25] } else { vec![] } {
            if (alt_scale - self.scale).abs() < 0.05 {
                continue;
            }
            let global = self.global_candidates(&prep, alt_scale);
            if let Some(cand) = self.pick(&global, Some(predicted), 0.0) {
                let cand = self.refine(&prep, cand);
                let track = self.accept(&prep, cand, TrackMode::Relocalized);
                self.frame_index += 1;
                return track;
            }
        }
        // 定不下来：标记不确定，不输出框、不瞎模糊（规格 7）
        self.uncertain_streak += 1;
        self.velocity = (self.velocity.0 * 0.8, self.velocity.1 * 0.8);
        let best_joint = global.first().map(|c| c.joint).unwrap_or(-1.0);
        let track = FrameTrack {
            index: self.frame_index,
            full_box: None,
            char_scores: vec![0.0; self.layout.char_count()],
            recognized: vec![false; self.layout.char_count()],
            joint: best_joint,
            mode: TrackMode::Uncertain,
            scale: self.scale,
        };
        self.frame_index += 1;
        track
    }

    /// 回补复检（规格 7）：已知后续帧新位置后，回头在该位置邻域复检不确定帧。
    /// 不改变跟踪状态、不更新模板库。达标返回补上的框。
    pub fn recheck_at(&self, raw_gray: &GrayImage, hint_box: Rect, index: u64) -> Option<FrameTrack> {
        let prep = PreparedFrame::prepare(raw_gray, self.highpass_radius);
        let cands = self.local_candidates(&prep, hint_box, 24.0);
        let cand = self.refine(&prep, self.pick_relaxed(&cands, Some(hint_box), 0.10, true)?);
        Some(FrameTrack {
            index,
            full_box: Some(cand.full_box),
            recognized: cand
                .char_scores
                .iter()
                .map(|s| *s >= self.config.recognized_char)
                .collect(),
            char_scores: cand.char_scores,
            joint: cand.joint,
            mode: TrackMode::Backfilled,
            scale: cand.scale,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: u32 = 640;
    const H: u32 = 360;
    const CELL: u32 = 40;

    /// 背景：渐变 + 平滑纹理，整体明暗随帧变化模拟区域颜色变化。
    /// （不用硬色块：模板图案本身是块状的，硬色块边界会冒充字形，
    /// 与真实字形水印叠在真实画面上的情况不符；真实字形+色块背景
    /// 由合成视频验证覆盖。）
    fn background(frame: u32) -> GrayImage {
        let mut g = GrayImage::new(W, H);
        let phase = frame as f32 * 0.35;
        for y in 0..H {
            for x in 0..W {
                let tex = ((x as f32 * 0.021 + phase).sin() * (y as f32 * 0.017).cos()) * 26.0
                    + ((x as f32 + y as f32) * 0.008 + phase).sin() * 14.0;
                g.data[(y * W + x) as usize] =
                    95.0 + (x as f32 / W as f32) * 55.0 + (y as f32 / H as f32) * 30.0 + tex;
            }
        }
        g
    }

    fn stroke(seed: u32, x: u32, y: u32) -> bool {
        let bx = x / 4;
        let by = y / 4;
        (bx.wrapping_mul(2654435761) ^ by.wrapping_mul(40503) ^ seed.wrapping_mul(97)) % 5 < 2
    }

    /// 在 (ox,oy) 画水印：chars 为每字 (seed, 是否可见)，alpha 混合。
    fn draw(g: &mut GrayImage, ox: i32, oy: i32, chars: &[(u32, bool)], alpha: f32) {
        for (i, &(seed, visible)) in chars.iter().enumerate() {
            if !visible {
                continue;
            }
            for y in 0..CELL {
                for x in 0..CELL {
                    if stroke(seed, x, y) {
                        let px = ox + i as i32 * CELL as i32 + x as i32;
                        let py = oy + y as i32;
                        if px >= 0 && py >= 0 && px < W as i32 && py < H as i32 {
                            let idx = (py as u32 * W + px as u32) as usize;
                            g.data[idx] = alpha * 245.0 + (1.0 - alpha) * g.data[idx];
                        }
                    }
                }
            }
        }
    }

    fn make_tracker() -> Tracker {
        let mut g = background(0);
        draw(&mut g, 100, 50, &[(1, true), (2, true)], 0.95);
        let layout =
            WatermarkLayout::from_full_box("狂炫", Rect::new(100.0, 50.0, 80.0, 40.0)).unwrap();
        Tracker::new(layout, &g).unwrap()
    }

    fn frame_at(frame: u32, ox: i32, oy: i32, chars: &[(u32, bool)], alpha: f32) -> GrayImage {
        let mut g = background(frame);
        draw(&mut g, ox, oy, chars, alpha);
        g
    }

    #[test]
    fn smooth_move_tracks() {
        let mut t = make_tracker();
        for i in 0..20u32 {
            let x = 100 + i as i32 * 6;
            let y = 50 + i as i32 * 3;
            let track = t.process_frame(&frame_at(i, x, y, &[(1, true), (2, true)], 0.95));
            let b = track.full_box.expect("should track");
            assert!((b.x - x as f32).abs() <= 2.0 && (b.y - y as f32).abs() <= 2.0,
                "frame {i} box {b:?} truth ({x},{y})");
        }
    }

    #[test]
    fn corner_to_corner_jump_same_frame() {
        let mut t = make_tracker();
        // 右上角停留
        for i in 0..5u32 {
            let track = t.process_frame(&frame_at(i, 540, 10, &[(1, true), (2, true)], 0.95));
            assert!(track.full_box.is_some(), "frame {i}");
        }
        // 下一帧跳到最下角：同帧必须跟上且框直接到位
        let track = t.process_frame(&frame_at(5, 10, 310, &[(1, true), (2, true)], 0.95));
        let b = track.full_box.expect("jump frame must relocalize same frame");
        assert!((b.x - 10.0).abs() <= 2.0 && (b.y - 310.0).abs() <= 2.0, "box {b:?}");
        assert_eq!(track.mode, TrackMode::Relocalized);
    }

    #[test]
    fn single_char_visible_infers_full_box() {
        let mut t = make_tracker();
        // 只有第二个字可见（第一个与背景融掉）
        for i in 0..5u32 {
            let x = 200 + i as i32 * 5;
            let track = t.process_frame(&frame_at(i, x, 150, &[(1, false), (2, true)], 0.95));
            let b = track.full_box.expect("single char should anchor");
            assert!((b.x - x as f32).abs() <= 2.0, "frame {i} box {b:?} truth x={x}");
            assert_eq!(b.w, 80.0, "full width inferred, not single char");
            assert!(track.recognized[1] && !track.recognized[0]);
        }
        // 跳变 + 只剩第一个字
        let track = t.process_frame(&frame_at(9, 480, 280, &[(1, true), (2, false)], 0.95));
        let b = track.full_box.expect("jump + single char");
        assert!((b.x - 480.0).abs() <= 2.0 && (b.y - 280.0).abs() <= 2.0, "box {b:?}");
    }

    #[test]
    fn semi_transparent_tracks() {
        for alpha in [0.35f32, 0.2] {
            let mut t = make_tracker();
            let mut tracked = 0;
            for i in 0..15u32 {
                let x = 80 + i as i32 * 8;
                let y = 60 + i as i32 * 4;
                let track = t.process_frame(&frame_at(i, x, y, &[(1, true), (2, true)], alpha));
                match track.full_box {
                    Some(b) if (b.x - x as f32).abs() <= 3.0 && (b.y - y as f32).abs() <= 3.0 => {
                        tracked += 1;
                    }
                    _ => eprintln!("alpha={alpha} frame {i} truth=({x},{y}) track={track:?}"),
                }
            }
            assert!(tracked >= 14, "alpha={alpha} tracked {tracked}/15");
            // 半透明 + 跳变
            let track = t.process_frame(&frame_at(20, 500, 300, &[(1, true), (2, true)], alpha));
            let b = track.full_box.expect("semi-transparent jump");
            assert!((b.x - 500.0).abs() <= 3.0 && (b.y - 300.0).abs() <= 3.0,
                "alpha={alpha} track={track:?}");
        }
    }

    #[test]
    fn invisible_frame_uncertain_then_backfill() {
        let mut t = make_tracker();
        for i in 0..3u32 {
            t.process_frame(&frame_at(i, 540, 10, &[(1, true), (2, true)], 0.95));
        }
        // 跳变帧全不可见
        let invisible = frame_at(3, 10, 310, &[(1, false), (2, false)], 0.95);
        let track = t.process_frame(&invisible);
        assert_eq!(track.mode, TrackMode::Uncertain, "track={track:?}");
        assert!(track.full_box.is_none());
        // 后续帧在新位置可见
        let track = t.process_frame(&frame_at(4, 10, 310, &[(1, true), (2, true)], 0.95));
        let new_box = track.full_box.expect("relocalize after invisible");
        // 回补：不可见帧在新位置确实没有字，复检应不通过（不瞎补）
        assert!(t.recheck_at(&invisible, new_box, 3).is_none());
        // 若跳变帧其实有字只是局部没跟上（模拟：字在新位置），回补应通过
        let visible_at_new = frame_at(3, 10, 310, &[(1, true), (2, true)], 0.95);
        let back = t.recheck_at(&visible_at_new, new_box, 3).expect("backfill should pass");
        assert_eq!(back.mode, TrackMode::Backfilled);
    }

    #[test]
    fn no_drift_over_many_frames() {
        let mut t = make_tracker();
        // 静止 60 帧，框不许漂移/变大
        for i in 0..60u32 {
            let track = t.process_frame(&frame_at(i, 300, 160, &[(1, true), (2, true)], 0.9));
            let b = track.full_box.expect("static track");
            assert!((b.x - 300.0).abs() <= 1.0 && (b.y - 160.0).abs() <= 1.0, "frame {i} {b:?}");
            assert_eq!(b.w, 80.0);
            assert_eq!(b.h, 40.0);
        }
    }
}
