//! 逐字模板匹配（规格 3/5、半透明补充 10/11）。
//! ZNCC（零均值归一化互相关）+ 高通预处理：对亮度偏移与对比缩放鲁棒，
//! 半透明字叠在不同背景上像素值完全不同，归一化后比的是字形结构。
//! 模板库：每字多样本（不同背景），samples[0] 为初始锚点永不删除；
//! 更新只由 tracker 在高置信帧调用，低置信帧绝不污染模板。

use super::frame::{GrayImage, IntegralImage, Rect};
use rayon::prelude::*;

/// 一帧的匹配准备：高通灰度 + 积分图（窗口均值/方差 O(1)）。
pub struct PreparedFrame {
    pub gray: GrayImage,
    integral: IntegralImage,
    integral_sq: IntegralImage,
}

impl PreparedFrame {
    pub fn prepare(raw_gray: &GrayImage, highpass_radius: u32) -> Self {
        let gray = raw_gray.highpass(highpass_radius);
        Self::from_highpassed(gray)
    }
    pub fn from_highpassed(gray: GrayImage) -> Self {
        let integral = IntegralImage::from_gray(&gray);
        let integral_sq = IntegralImage::from_gray_sq(&gray);
        Self {
            gray,
            integral,
            integral_sq,
        }
    }
    pub fn width(&self) -> u32 {
        self.gray.width
    }
    pub fn height(&self) -> u32 {
        self.gray.height
    }
    /// 降采样版（全画面粗搜用），坐标需乘回 factor。
    pub fn downsampled(&self, factor: u32) -> PreparedFrame {
        Self::from_highpassed(self.gray.downsample(factor))
    }
}

/// 单个模板样本：原始高通 patch + 零均值单位范数版。
#[derive(Clone)]
pub struct TemplateSample {
    pub w: u32,
    pub h: u32,
    patch: GrayImage,
    norm: Vec<f32>, // 零均值、单位范数
}

impl TemplateSample {
    /// 从预处理帧的整数矩形提取样本。patch 几乎无变化（字看不见）返回 None。
    pub fn from_prepared(prep: &PreparedFrame, x: i32, y: i32, w: u32, h: u32) -> Option<Self> {
        let (patch, ox, oy) = prep.gray.crop(x, y, w, h)?;
        if ox != x || oy != y || patch.width != w || patch.height != h {
            return None; // 初始框必须完整在画面内
        }
        Self::from_patch(patch)
    }
    pub fn from_patch(patch: GrayImage) -> Option<Self> {
        let n = patch.data.len() as f32;
        if n < 16.0 {
            return None;
        }
        let mean = patch.data.iter().sum::<f32>() / n;
        let var = patch.data.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        if var.sqrt() < 1.0 {
            return None; // 几乎纯色：这个字在该帧看不见，不能当模板
        }
        let norm_len = (var * n).sqrt();
        let norm: Vec<f32> = patch.data.iter().map(|v| (v - mean) / norm_len).collect();
        Some(Self {
            w: patch.width,
            h: patch.height,
            patch,
            norm,
        })
    }
    pub fn resized(&self, w: u32, h: u32) -> Option<Self> {
        if w == self.w && h == self.h {
            return Some(self.clone());
        }
        Self::from_patch(self.patch.resized(w.max(4), h.max(4)))
    }
    pub fn downsampled(&self, factor: u32) -> Option<Self> {
        if factor <= 1 {
            return Some(self.clone());
        }
        Self::from_patch(self.patch.downsample(factor))
    }
    /// 与另一同尺寸样本的相似度（零均值单位范数点积）。
    fn similarity(&self, other: &TemplateSample) -> f32 {
        if self.w != other.w || self.h != other.h {
            return 0.0;
        }
        self.norm.iter().zip(&other.norm).map(|(a, b)| a * b).sum()
    }
}

/// 每字模板库。
#[derive(Clone)]
pub struct CharTemplate {
    pub ch: char,
    pub samples: Vec<TemplateSample>,
    pub max_samples: usize,
}

impl CharTemplate {
    pub fn new(ch: char, anchor: TemplateSample) -> Self {
        Self {
            ch,
            samples: vec![anchor],
            max_samples: 6,
        }
    }
    pub fn cell_w(&self) -> u32 {
        self.samples[0].w
    }
    pub fn cell_h(&self) -> u32 {
        self.samples[0].h
    }
    /// 加入新样本（仅高置信帧调用）。锚点永不删除；
    /// 满员时淘汰与锚点最相似的非锚点样本，保持背景多样性；
    /// 与已有样本都太像则不加（没新信息）。
    pub fn add_sample(&mut self, sample: TemplateSample) {
        if sample.w != self.cell_w() || sample.h != self.cell_h() {
            return;
        }
        if self.samples.iter().any(|s| s.similarity(&sample) > 0.99) {
            return;
        }
        if self.samples.len() < self.max_samples {
            self.samples.push(sample);
            return;
        }
        // 淘汰与锚点最相似的非锚点
        let anchor = self.samples[0].clone();
        let mut worst = 1usize;
        let mut worst_sim = f32::MIN;
        for i in 1..self.samples.len() {
            let sim = self.samples[i].similarity(&anchor);
            if sim > worst_sim {
                worst_sim = sim;
                worst = i;
            }
        }
        self.samples[worst] = sample;
    }
    /// 缩放到指定字格大小的模板库（多尺度搜索/字大小变化时）。
    pub fn scaled(&self, w: u32, h: u32) -> Option<CharTemplate> {
        let mut samples = Vec::new();
        for s in &self.samples {
            samples.push(s.resized(w, h)?);
        }
        Some(CharTemplate {
            ch: self.ch,
            samples,
            max_samples: self.max_samples,
        })
    }
    pub fn downsampled(&self, factor: u32) -> Option<CharTemplate> {
        let mut samples = Vec::new();
        for s in &self.samples {
            samples.push(s.downsampled(factor)?);
        }
        Some(CharTemplate {
            ch: self.ch,
            samples,
            max_samples: self.max_samples,
        })
    }
    /// 在指定字格左上角位置的分数：全样本取最佳（整串联合打分用）。
    pub fn score_at(&self, prep: &PreparedFrame, x: i32, y: i32) -> f32 {
        self.samples
            .iter()
            .map(|s| zncc_at(prep, s, x, y))
            .fold(f32::MIN, f32::max)
    }
    /// 搜索阶段用的样本子集：锚点 + 最新一个（控制全画面搜索成本；
    /// 候选产生后再用 score_at 全样本复核）。
    fn search_samples(&self) -> Vec<&TemplateSample> {
        if self.samples.len() <= 2 {
            self.samples.iter().collect()
        } else {
            vec![&self.samples[0], &self.samples[self.samples.len() - 1]]
        }
    }
}

/// ZNCC 分数，-1..1。窗口可部分超出画面（水印在角落被裁）：
/// 只按可见部分算并重新归一化；可见面积不足 65% 返回 -1（防边缘误认）。
pub fn zncc_at(prep: &PreparedFrame, sample: &TemplateSample, x: i32, y: i32) -> f32 {
    let (fw, fh) = (prep.width() as i32, prep.height() as i32);
    let (sw, sh) = (sample.w as i32, sample.h as i32);
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + sw).min(fw);
    let y1 = (y + sh).min(fh);
    if x1 <= x0 || y1 <= y0 {
        return -1.0;
    }
    let vis_w = x1 - x0;
    let vis_h = y1 - y0;
    if (vis_w * vis_h) as f32 / ((sw * sh) as f32) < 0.65 {
        return -1.0;
    }
    let n = (vis_w * vis_h) as f64;
    let sum = prep.integral.rect_sum(x0, y0, x1, y1);
    let sum_sq = prep.integral_sq.rect_sum(x0, y0, x1, y1);
    let mean = sum / n;
    let var_sum = sum_sq - n * mean * mean;
    if var_sum <= 1e-6 {
        return -1.0; // 窗口纯色，无字形
    }
    if x0 == x && y0 == y && vis_w == sw && vis_h == sh {
        // 快路径：模板已零均值单位范数，分子 = Σ I·T
        let mut cross = 0.0f32;
        for row in 0..sh {
            let img_off = ((y + row) as u32 * prep.width() + x as u32) as usize;
            let tpl_off = (row * sw) as usize;
            let img_row = &prep.gray.data[img_off..img_off + sw as usize];
            let tpl_row = &sample.norm[tpl_off..tpl_off + sw as usize];
            cross += img_row.iter().zip(tpl_row).map(|(a, b)| a * b).sum::<f32>();
        }
        return (cross as f64 / var_sum.sqrt()).clamp(-1.0, 1.0) as f32;
    }
    // 部分可见：模板子区域重新零均值归一化
    let tx0 = x0 - x;
    let ty0 = y0 - y;
    let mut t_sum = 0.0f64;
    for row in 0..vis_h {
        for col in 0..vis_w {
            t_sum += sample.patch.at((tx0 + col) as u32, (ty0 + row) as u32) as f64;
        }
    }
    let t_mean = t_sum / n;
    let mut cross = 0.0f64;
    let mut t_var = 0.0f64;
    for row in 0..vis_h {
        for col in 0..vis_w {
            let iv = prep.gray.at((x0 + col) as u32, (y0 + row) as u32) as f64 - mean;
            let tv = sample.patch.at((tx0 + col) as u32, (ty0 + row) as u32) as f64 - t_mean;
            cross += iv * tv;
            t_var += tv * tv;
        }
    }
    if t_var <= 1e-6 {
        return -1.0;
    }
    (cross / (var_sum.sqrt() * t_var.sqrt())).clamp(-1.0, 1.0) as f32
}

#[derive(Clone, Copy, Debug)]
pub struct CharMatch {
    pub x: i32, // 字格左上角
    pub y: i32,
    pub score: f32,
}

/// 在 top-left 搜索区域内找 top-k 匹配（NMS 距离 nms_dist 像素）。
/// region 表示字格左上角允许的范围。
pub fn match_top_k(
    prep: &PreparedFrame,
    template: &CharTemplate,
    region: Rect,
    k: usize,
    nms_dist: f32,
) -> Vec<CharMatch> {
    let x_min = region.x.ceil() as i32;
    let y_min = region.y.ceil() as i32;
    let x_max = (region.x + region.w).floor() as i32;
    let y_max = (region.y + region.h).floor() as i32;
    if x_max < x_min || y_max < y_min || k == 0 {
        return Vec::new();
    }
    let samples = template.search_samples();
    let rows: Vec<Vec<f32>> = (y_min..=y_max)
        .into_par_iter()
        .map(|y| {
            (x_min..=x_max)
                .map(|x| {
                    samples
                        .iter()
                        .map(|s| zncc_at(prep, s, x, y))
                        .fold(f32::MIN, f32::max)
                })
                .collect()
        })
        .collect();
    let w = (x_max - x_min + 1) as usize;
    let mut scored: Vec<(f32, i32, i32)> = Vec::with_capacity(w * rows.len());
    for (ri, row) in rows.iter().enumerate() {
        for (ci, &s) in row.iter().enumerate() {
            if s > 0.05 {
                scored.push((s, x_min + ci as i32, y_min + ri as i32));
            }
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: Vec<CharMatch> = Vec::new();
    for (score, x, y) in scored {
        if out.iter().all(|m: &CharMatch| {
            let dx = (m.x - x) as f32;
            let dy = (m.y - y) as f32;
            (dx * dx + dy * dy).sqrt() >= nms_dist
        }) {
            out.push(CharMatch { x, y, score });
            if out.len() >= k {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 生成一个带字形图案的灰度图：背景 base，图案像素为 fg。
    fn pattern_image(w: u32, h: u32, base: f32, fg: f32, seed: u32) -> GrayImage {
        let mut g = GrayImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                // 确定性伪随机块图案，模拟字形笔画
                let bx = x / 4;
                let by = y / 4;
                let hash = (bx.wrapping_mul(2654435761) ^ by.wrapping_mul(40503) ^ seed.wrapping_mul(97)) % 5;
                g.data[(y * w + x) as usize] = if hash < 2 { fg } else { base };
            }
        }
        g
    }

    #[test]
    fn zncc_invariant_to_brightness_and_contrast() {
        // 模板：背景 100、笔画 200
        let tpl_img = pattern_image(40, 40, 100.0, 200.0, 1);
        let prep_tpl = PreparedFrame::prepare(&tpl_img, 10);
        let sample = TemplateSample::from_prepared(&prep_tpl, 0, 0, 40, 40).unwrap();
        // 同字形但整体变暗+对比减半（半透明叠暗背景）：背景 30、笔画 80
        let img2 = pattern_image(40, 40, 30.0, 80.0, 1);
        let prep2 = PreparedFrame::prepare(&img2, 10);
        let s = zncc_at(&prep2, &sample, 0, 0);
        assert!(s > 0.95, "score={s}");
        // 反相（亮背景暗字 vs 暗背景亮字）：ZNCC 应为负，明确区分
        let img3 = pattern_image(40, 40, 200.0, 100.0, 1);
        let prep3 = PreparedFrame::prepare(&img3, 10);
        let s3 = zncc_at(&prep3, &sample, 0, 0);
        assert!(s3 < -0.9, "score={s3}");
        // 不同字形
        let img4 = pattern_image(40, 40, 100.0, 200.0, 7);
        let prep4 = PreparedFrame::prepare(&img4, 10);
        let s4 = zncc_at(&prep4, &sample, 0, 0);
        assert!(s4.abs() < 0.5, "score={s4}");
    }

    #[test]
    fn semi_transparent_over_different_backgrounds() {
        // 字形 alpha 混合：out = alpha*字色 + (1-alpha)*背景
        let make = |bg: f32, alpha: f32| -> GrayImage {
            let mut g = GrayImage::new(40, 40);
            for y in 0..40u32 {
                for x in 0..40u32 {
                    let bx = x / 4;
                    let by = y / 4;
                    let hash = (bx.wrapping_mul(2654435761) ^ by.wrapping_mul(40503) ^ 97) % 5;
                    let is_stroke = hash < 2;
                    // 背景带渐变，模拟区域颜色变化
                    let bg_here = bg + x as f32 * 0.8;
                    g.data[(y * 40 + x) as usize] = if is_stroke {
                        alpha * 255.0 + (1.0 - alpha) * bg_here
                    } else {
                        bg_here
                    };
                }
            }
            g
        };
        let tpl = PreparedFrame::prepare(&make(60.0, 0.9), 10);
        let sample = TemplateSample::from_prepared(&tpl, 0, 0, 40, 40).unwrap();
        for (bg, alpha) in [(60.0, 0.35), (150.0, 0.35), (60.0, 0.2), (180.0, 0.2)] {
            let prep = PreparedFrame::prepare(&make(bg, alpha), 10);
            let s = zncc_at(&prep, &sample, 0, 0);
            assert!(s > 0.8, "bg={bg} alpha={alpha} score={s}");
        }
    }

    #[test]
    fn match_top_k_finds_position() {
        // 大图背景渐变，在 (120,80) 放字形
        let mut img = GrayImage::new(320, 240);
        for y in 0..240u32 {
            for x in 0..320u32 {
                img.data[(y * 320 + x) as usize] = 80.0 + (x + y) as f32 * 0.2;
            }
        }
        let pat = pattern_image(40, 40, 0.0, 1.0, 3);
        for y in 0..40u32 {
            for x in 0..40u32 {
                if pat.at(x, y) > 0.5 {
                    img.data[((80 + y) * 320 + 120 + x) as usize] = 230.0;
                }
            }
        }
        let prep = PreparedFrame::prepare(&img, 10);
        // 模板从同图案单独提取
        let tpl_img = pattern_image(40, 40, 100.0, 230.0, 3);
        let prep_tpl = PreparedFrame::prepare(&tpl_img, 10);
        let tpl = CharTemplate::new('狂', TemplateSample::from_prepared(&prep_tpl, 0, 0, 40, 40).unwrap());
        let matches = match_top_k(&prep, &tpl, Rect::new(0.0, 0.0, 280.0, 200.0), 3, 20.0);
        assert!(!matches.is_empty());
        assert!((matches[0].x - 120).abs() <= 1 && (matches[0].y - 80).abs() <= 1,
            "got {:?}", matches[0]);
        assert!(matches[0].score > 0.7, "score={}", matches[0].score);
    }

    #[test]
    fn template_bank_keeps_anchor_and_caps() {
        let base = pattern_image(40, 40, 100.0, 200.0, 1);
        let prep = PreparedFrame::prepare(&base, 10);
        let mut tpl = CharTemplate::new('狂', TemplateSample::from_prepared(&prep, 0, 0, 40, 40).unwrap());
        tpl.max_samples = 3;
        for i in 0..10 {
            // 不同背景的同字样本（加噪声区分）
            let mut img = pattern_image(40, 40, 50.0 + i as f32 * 10.0, 200.0, 1);
            for y in 0..40u32 {
                for x in 0..40u32 {
                    let tex = (((x / 8) + (y / 8) + i) % 3) as f32 * 28.0;
                    img.data[(y * 40 + x) as usize] += tex;
                }
            }
            let p = PreparedFrame::prepare(&img, 10);
            if let Some(s) = TemplateSample::from_prepared(&p, 0, 0, 40, 40) {
                tpl.add_sample(s);
            }
        }
        assert!(tpl.samples.len() <= 3);
        assert_eq!(tpl.samples.len(), 3);
    }

    #[test]
    fn blank_patch_rejected() {
        let img = GrayImage::new(40, 40);
        let prep = PreparedFrame::prepare(&img, 10);
        assert!(TemplateSample::from_prepared(&prep, 0, 0, 40, 40).is_none());
    }
}
