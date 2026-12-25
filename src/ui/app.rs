//! GUI v2：按 UI 草稿 v26（1720x940）实现（左下挤控件移右上异常面板区，
//! 底部加预览倍速下拉）。三栏：左控制 / 中预览+底部进度 / 右异常列表。
//! 预览走 ui::preview 后台解码+帧缓存+预取，UI 线程不等解码。
//! 识别与导出状态机、框编辑（选中/拖动/四种删除/撤销/还原）、
//! 预览滚轮以鼠标为中心缩放（Ctrl+滚轮兼容） + 平移 + 双击恢复适应窗口。
//! 识别接 io::recognize 子进程（PP-OCRv6 medium+v5_server+模板），
//! 导出走 io::pipeline::export_with_boxes（逐帧多框/羽化/圆角/VBR 码率对齐）；
//! 演示数据时只走状态进度（不生成文件）。

use crate::core::blur::blur_rects_styled;
use crate::core::frame::{Rect as ImgRect, RgbFrame};
use crate::io::ffmpeg::{find_ffmpeg, probe, VideoInfo};
use crate::ui::preview::{PreviewEngine, PreviewFrame};
use crate::io::pipeline::{export_with_boxes, ExportOptions, ExportReport, ProcessError};
use crate::io::ffmpeg::{BitrateMode, VideoCodec};
use crate::io::recognize::{first_frame_ocr, recognize_range_with_options, recognize_video_with_options, warmup_ocr, write_crop_bmp, RecognitionResult};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// 预览倍速下拉选项（默认 1.0 倍，下标 4）。
/// 「逐帧预览」为最低档：每秒推进 2 帧，逐帧看清每一帧的框。
pub const SPEED_LABELS: [&str; 9] = [
    "逐帧预览", "0.25 倍", "0.5 倍", "0.75 倍", "1.0 倍", "1.25 倍", "1.5 倍", "2.0 倍", "3.0 倍",
];
pub const SPEED_DEFAULT_IDX: usize = 4;
/// 长按右/D 触发 2 倍速的阈值（秒）；短于它松开是「下一秒」。
pub const LONG_PRESS_SECS: f64 = 0.3;
/// 空格+左键拖动超过此距离（设计像素）算拖画面，松开空格不再触发播放/暂停。
pub const SPACE_DRAG_THRESHOLD: f32 = 4.0;

pub fn speed_factor(idx: usize, fps: f64) -> f64 {
    match idx {
        0 => 2.0 / fps.max(1.0), // 逐帧预览：每秒 2 帧
        1 => 0.25,
        2 => 0.5,
        3 => 0.75,
        5 => 1.25,
        6 => 1.5,
        7 => 2.0,
        8 => 3.0,
        _ => 1.0,
    }
}

/// 空格松开时是否触发播放/暂停：期间拖过画面就不触发（区分单击与拖动）。
pub fn space_release_toggles(dragged: bool) -> bool {
    !dragged
}

/// 右/D 按住时长是否已达到长按 2 倍速阈值。
pub fn long_press_triggered(held_secs: f64) -> bool {
    held_secs >= LONG_PRESS_SECS
}

const DESIGN_W: f32 = 1720.0;
const DESIGN_H: f32 = 916.0; // 顶部标题栏压窄24
const PROJECT_URL: &str = "https://github.com/Tzhanq/watermark-tracker-blur";

// ---------- 数据模型 ----------
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BoxKind {
    Watermark,
    FalsePositive,
    Manual,
}

#[derive(Clone, Copy, Debug)]
struct EditBox {
    id: u64,
    /// 归一化坐标（相对视频画面 0..1），缩放/平移只改显示变换，不改框坐标
    rect: egui::Rect,
    kind: BoxKind,
}

#[derive(Clone)]
struct Snapshot {
    frames: Vec<Vec<EditBox>>,
    delete_all_fp: bool,
    fp_delete_applied: bool,
    removed_fp: Vec<(usize, EditBox)>,
    fp_deleted_frames: std::collections::HashSet<usize>,
}

/// 识别参数快照：识别完再点开始默认无效；模式/OCR遍数/每帧框数/
/// 框参数（边距/强度/羽化/圆角）/水印文字任一变更后，再点开始才有效重识别。
#[derive(Clone, PartialEq, Debug)]
struct RecParams {
    technique_idx: usize,
    ocr_passes: u32, // 有效遍数（纯模板为 0）
    max_boxes_idx: usize,
    padding: f32,
    strength: f32,
    feather: f32,
    corner: f32,
    text: String,
}

fn params_changed(snapshot: Option<&RecParams>, current: &RecParams) -> bool {
    match snapshot {
        Some(snap) => snap != current,
        None => true,
    }
}

/// 开始识别的文字校验：纯模板（0）靠框选像素模板跟踪，不填水印
/// 文字也能开始（填了则多一层字形模板）；混合/纯OCR 必须有文字，
/// 为空时拦截并提示先点「首帧识别」填充或手动填写。
/// 返回 Some(提示) 表示拦截，None 表示可开始。
fn recognition_text_gate(technique_idx: usize, text: &str) -> Option<&'static str> {
    if technique_idx != 0 && text.trim().is_empty() {
        Some("请先填写水印文字（或点「首帧识别」自动填充）。纯模板模式可不填文字直接开始。")
    } else {
        None
    }
}

/// 模糊参数从源视频像素映射到预览帧像素后的值。
/// 边距/强度/羽化/圆角在界面与导出里都是源像素；预览帧是降采样过的
/// （≤960×720），直接把源像素数套到预览帧上会把效果放大数倍，
/// 所以四者统一乘预览/源缩放比，与导出保持同一比例。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScaledBlurParams {
    /// 预览帧 / 源视频的线性缩放比（宽高比的平均，吸收取偶数误差）
    pub scale: f32,
    pub padding: f32,
    /// 模糊半径（强度）：源半径 × scale，四舍五入且至少 1
    pub radius: u32,
    pub feather: f32,
    pub corner: f32,
}

pub fn scaled_blur_params(
    video_w: u32,
    video_h: u32,
    preview_w: u32,
    preview_h: u32,
    padding: f32,
    strength: f32,
    feather: f32,
    corner: f32,
) -> ScaledBlurParams {
    let scale = if video_w == 0 || video_h == 0 || preview_w == 0 || preview_h == 0 {
        1.0
    } else {
        (preview_w as f32 / video_w as f32 + preview_h as f32 / video_h as f32) / 2.0
    };
    ScaledBlurParams {
        scale,
        padding: padding * scale,
        radius: (strength * scale).round().max(1.0) as u32,
        feather: feather * scale,
        corner: corner * scale,
    }
}

/// 在预览帧上渲染与导出完全同算法的模糊效果：导出走
/// `io::pipeline::export_with_boxes` → `core::blur::blur_rects_styled`
/// （源分辨率、源像素参数）；这里调用同一个函数，只是帧与参数先按
/// `scaled_blur_params` 缩到预览分辨率。预览帧与源同尺寸时，
/// 结果与导出逐字节一致（有单测锁定）。
///
/// `boxes_norm` 为归一化框 (x, y, w, h)，与导出时
/// 「归一化 → 源像素」同一组框（当前帧全部框，含疑似误报——
/// 导出也会模糊它们，调参显现时如实呈现，删掉才不模糊）。
/// 其他情况预览传空框，返回原帧清晰画面，只看框、水印看得见。
pub fn render_blur_preview(
    preview_w: u32,
    preview_h: u32,
    preview_rgb: &[u8],
    video_w: u32,
    video_h: u32,
    boxes_norm: &[(f32, f32, f32, f32)],
    padding: f32,
    strength: f32,
    feather: f32,
    corner: f32,
) -> RgbFrame {
    let mut frame = RgbFrame::new(preview_w, preview_h);
    let n = frame.data.len().min(preview_rgb.len());
    frame.data[..n].copy_from_slice(&preview_rgb[..n]);
    if boxes_norm.is_empty() {
        return frame;
    }
    let p = scaled_blur_params(
        video_w, video_h, preview_w, preview_h, padding, strength, feather, corner,
    );
    let rects: Vec<ImgRect> = boxes_norm
        .iter()
        .map(|&(x, y, w, h)| {
            ImgRect::new(
                x * preview_w as f32,
                y * preview_h as f32,
                w * preview_w as f32,
                h * preview_h as f32,
            )
        })
        .collect();
    blur_rects_styled(&mut frame, &rects, p.padding, p.radius, p.feather, p.corner);
    frame
}

/// 预览是否临时显现模糊：任意帧框选后调滑杆就显示该帧模糊效果，
/// 不只第一帧。条件：正在拖动模糊滑杆、显示帧=当前帧、该帧有框。
/// 松手恢复清晰只看框。导出不走这里，导出后每帧都有模糊。
fn preview_blur_visible(
    blur_slider_active: Option<usize>,
    current_frame: usize,
    displayed_frame: Option<usize>,
    has_box: bool,
) -> bool {
    blur_slider_active.is_some() && has_box && displayed_frame == Some(current_frame)
}

/// 预览纹理缓存键：模糊显隐、显示帧、框位置、四个模糊参数任一变化
/// 都必须重渲染；全等则复用纹理，静止画面不重复算模糊、不重复上传。
/// 显隐必须进键：按下滑杆还没改值时参数不变，靠它切到模糊纹理；
/// 松手时参数也不变，靠它切回清晰纹理，否则会停在模糊画面。
/// 参数用 to_bits 精确比较——羽化滑杆拖动中每个新值都立即触发重渲染，
/// 不做量化节流（量化会让小步拖动看起来没反应）。
#[derive(Clone, PartialEq, Debug)]
struct BlurPreviewKey {
    blur_visible: bool,
    displayed_frame: Option<usize>,
    /// 预览帧 Arc 地址：换视频后帧号相同但画面不同，靠它区分
    frame_addr: usize,
    video_w: u32,
    video_h: u32,
    preview_w: u32,
    preview_h: u32,
    boxes: Vec<(u64, [u32; 4])>,
    padding_bits: u32,
    strength_bits: u32,
    feather_bits: u32,
    corner_bits: u32,
}

#[allow(clippy::too_many_arguments)]
fn blur_preview_key(
    blur_visible: bool,
    displayed_frame: Option<usize>,
    frame_addr: usize,
    video_w: u32,
    video_h: u32,
    preview_w: u32,
    preview_h: u32,
    boxes: &[EditBox],
    padding: f32,
    strength: f32,
    feather: f32,
    corner: f32,
) -> BlurPreviewKey {
    // 清晰预览时纹理就是原帧：框位置与模糊参数都不影响它，键里
    // 全部归零，平时拖框/播放不白白重上传整帧；切到模糊时靠
    // blur_visible 换键重渲染。无框时同理。
    let effective = blur_visible && !boxes.is_empty();
    BlurPreviewKey {
        blur_visible,
        displayed_frame,
        frame_addr,
        video_w,
        video_h,
        preview_w,
        preview_h,
        boxes: if effective {
            boxes
                .iter()
                .map(|b| {
                    (
                        b.id,
                        [
                            b.rect.left().to_bits(),
                            b.rect.top().to_bits(),
                            b.rect.width().to_bits(),
                            b.rect.height().to_bits(),
                        ],
                    )
                })
                .collect()
        } else {
            Vec::new()
        },
        padding_bits: if effective { padding.to_bits() } else { 0 },
        strength_bits: if effective { strength.to_bits() } else { 0 },
        feather_bits: if effective { feather.to_bits() } else { 0 },
        corner_bits: if effective { corner.to_bits() } else { 0 },
    }
}

/// 把增量已识别结果合并进预览帧表（识别中/暂停预览用）。
/// 只追加 `applied..res.frames.len()` 的新帧：已合并帧的框 id 与
/// 用户在暂停预览时的选中/手动调整不被后续增量冲掉；暂停本身
/// 不调用这里、更不清空，拖进度条即可逐帧看已识别部分的框。
/// 框大小与最终结果一致：以用户框选大小全局锁定，只取候选位置。
/// 返回新的已合并帧数。
fn merge_partial_frames(
    frames: &mut Vec<Vec<EditBox>>,
    applied: usize,
    res: &RecognitionResult,
    vw: f32,
    vh: f32,
    locked: Option<(f32, f32)>,
    next_id: &mut u64,
) -> usize {
    if res.frames.len() <= applied {
        return applied;
    }
    if frames.len() < res.frames.len() {
        frames.resize_with(res.frames.len(), Vec::new);
    }
    for fi in applied..res.frames.len() {
        let mut boxes = Vec::new();
        for c in &res.frames[fi] {
            let id = *next_id;
            *next_id += 1;
            boxes.push(EditBox {
                id,
                rect: {
                    let (lw, lh) = locked.unwrap_or((c.rect.w / vw, c.rect.h / vh));
                    egui::Rect::from_min_size(
                        egui::pos2(c.rect.x / vw, c.rect.y / vh),
                        egui::vec2(lw, lh),
                    )
                },
                kind: if c.suspected {
                    BoxKind::FalsePositive
                } else {
                    BoxKind::Watermark
                },
            });
        }
        frames[fi] = boxes;
    }
    res.frames.len()
}

/// 当前帧在预览里应显示的框。识别进行中（含暂停）只显示本轮已
/// 识别到的帧的框与手动框：重识别时未识别到的帧若还留着上一轮
/// 结果，不能冒充本轮结果给用户看；识别结束/失败后全部恢复显示。
fn visible_boxes(
    boxes: &[EditBox],
    recognizing: bool,
    current_frame: usize,
    partial_applied: usize,
) -> Vec<EditBox> {
    if !recognizing || current_frame < partial_applied {
        return boxes.to_vec();
    }
    boxes.iter().filter(|b| b.kind == BoxKind::Manual).copied().collect()
}

/// 单帧异常分类（颜色映射的唯一依据，列表/进度条/徽标/图例共用）：
/// - Normal：有可信水印框/手动框（绿色）
/// - Suspected：只有低分/疑似/预测位候选（FalsePositive），或可信框
///   旁另有疑似框——一律橙色，绝不标红
/// - Unrecognized：一个框都没有，完全未识别——一律红色
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FrameClass {
    Normal,
    Suspected,
    Unrecognized,
    /// 疑似框已被用户删除且删后无框：已处理，无异常条，
    /// 绝不因删误报变成红色未识别
    Resolved,
}

#[cfg(test)]
fn classify_frame(boxes: &[EditBox]) -> FrameClass {
    classify_frame_resolved(boxes, false)
}

fn classify_frame_resolved(boxes: &[EditBox], fp_deleted: bool) -> FrameClass {
    let has_wm = boxes.iter().any(|b| b.kind != BoxKind::FalsePositive);
    let has_fp = boxes.iter().any(|b| b.kind == BoxKind::FalsePositive);
    if has_fp {
        FrameClass::Suspected
    } else if has_wm {
        FrameClass::Normal
    } else if fp_deleted {
        FrameClass::Resolved
    } else {
        FrameClass::Unrecognized
    }
}

/// 「删除所有误报」：只删橙色疑似框（FalsePositive），可信/手动框
/// 与红色未识别帧（无框）一律不动。删后无框的帧记入 resolved，
/// 其橙色异常条消失且不转红；返回被删框供取消勾选恢复。
fn remove_false_positives(
    frames: &mut [Vec<EditBox>],
    resolved: &mut std::collections::HashSet<usize>,
) -> Vec<(usize, EditBox)> {
    let mut removed = Vec::new();
    for (i, boxes) in frames.iter_mut().enumerate() {
        let before = boxes.len();
        let mut kept = Vec::new();
        for b in boxes.drain(..) {
            if b.kind == BoxKind::FalsePositive {
                removed.push((i, b));
            } else {
                kept.push(b);
            }
        }
        *boxes = kept;
        if before > 0 && boxes.is_empty() {
            resolved.insert(i);
        }
    }
    removed
}

/// 取消「删除所有误报」：恢复橙色疑似框，resolved 标记随之解除，
/// 对应帧回到橙色疑似；红色未识别帧全程不受影响。
fn restore_false_positives(
    frames: &mut [Vec<EditBox>],
    resolved: &mut std::collections::HashSet<usize>,
    removed: Vec<(usize, EditBox)>,
) {
    for (i, b) in removed {
        if i < frames.len() {
            frames[i].push(b);
            resolved.remove(&i);
        }
    }
}

/// 「删除所有误报」两步状态机：勾选只武装、橙色误报不消失；
/// 勾选后点「删除误报」按钮才真删；取消勾选恢复已删的橙色框
/// （只勾选没点删除时取消则什么都不动）。红色未识别全程不动。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FpCheckboxAction {
    /// 勾上：只武装，不删任何框
    Arm,
    /// 没删过就取消勾选：只解除武装
    Disarm,
    /// 删过后取消勾选：恢复橙色误报
    Restore,
    Noop,
}

fn fp_checkbox_action(checked: bool, applied: bool, on: bool) -> FpCheckboxAction {
    match (checked, on) {
        (false, true) => FpCheckboxAction::Arm,
        (true, false) if applied => FpCheckboxAction::Restore,
        (true, false) => FpCheckboxAction::Disarm,
        _ => FpCheckboxAction::Noop,
    }
}

/// 点「删除误报」按钮的结果：只有已勾选、还没删过、且确有橙色
/// 误报时才真删；其余情况只给提示，不动任何框。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FpDeleteAction {
    Delete,
    NotChecked,
    AlreadyDeleted,
    NoFalsePositive,
}

fn fp_delete_action(checked: bool, applied: bool, fp_count: usize) -> FpDeleteAction {
    if !checked {
        FpDeleteAction::NotChecked
    } else if applied {
        FpDeleteAction::AlreadyDeleted
    } else if fp_count == 0 {
        FpDeleteAction::NoFalsePositive
    } else {
        FpDeleteAction::Delete
    }
}

/// 「开始修正」按钮：有框即可点，不因还没手动改框而灰掉；
/// 没改框时点击给提示先拖动框，改过才按范围+方向传播。
fn propagate_button_enabled(has_box: bool) -> bool {
    has_box
}

/// 点「开始修正」的结果：None 表示按范围+方向传播；
/// Some(提示) 表示只提示、不动任何框。
fn propagate_click_prompt(propagate_manual: bool, has_pending: bool) -> Option<&'static str> {
    if !propagate_manual {
        Some("请先勾选「手动改一帧重新框」，再拖动框修正本帧，然后点「开始修正」。")
    } else if !has_pending {
        Some("请先拖动框修正本帧位置，再点「开始修正」按范围和方向传播。")
    } else {
        None
    }
}


/// 手动修正范围下拉（顺序与 UI 一致）。
pub const PROPAGATE_RANGE_LABELS: [&str; 6] = [
    "前后10帧", "前后20帧", "前后1秒", "前后1.5秒", "前后2秒", "前后3秒",
];
pub const PROPAGATE_DIR_LABELS: [&str; 3] = ["只向前", "只向后", "前后都改"];

/// 范围下标 -> 单侧帧数。帧档与 fps 无关，秒档按实际 fps 换算。
fn propagate_span_frames(idx: usize, fps: f64) -> usize {
    match idx {
        0 => 10,
        1 => 20,
        2 => (fps.max(1.0) * 1.0).round() as usize,
        3 => (fps.max(1.0) * 1.5).round() as usize,
        5 => (fps.max(1.0) * 3.0).round() as usize,
        _ => (fps.max(1.0) * 2.0).round() as usize,
    }
}

/// 方向 -> 实际帧区间（含当前帧）：0只向前（未来帧）1只向后（过去帧）2前后都算。
fn propagate_frame_range(frame: usize, span: usize, dir_idx: usize, total: usize) -> (usize, usize) {
    if total == 0 { return (0, 0); }
    let last = total - 1;
    let frame = frame.min(last);
    match dir_idx {
        0 => (frame, (frame + span).min(last)),
        1 => (frame.saturating_sub(span), frame),
        _ => (frame.saturating_sub(span), (frame + span).min(last)),
    }
}

fn primary_box_index(boxes: &[EditBox]) -> Option<usize> {
    boxes.iter().position(|b| b.kind != BoxKind::FalsePositive).or(if boxes.is_empty() { None } else { Some(0) })
}

/// 修正重识别结果合并：只替换 lo..=hi 范围内帧，范围外不动；
/// 锚帧保留用户修正框原样（Manual）；其余帧用重识别候选位置、
/// 手动框大小；候选为空保留旧框不冒充。返回实际改动帧数。
fn apply_correction_result(
    frames: &mut [Vec<EditBox>],
    res: &RecognitionResult,
    lo: usize,
    hi: usize,
    anchor_frame: usize,
    corrected: egui::Rect,
    vw: f32,
    vh: f32,
    next_id: &mut u64,
) -> usize {
    let mut changed = 0usize;
    for fi in lo..=hi.min(frames.len().saturating_sub(1)) {
        let new_boxes: Vec<EditBox> = if fi == anchor_frame {
            let id = *next_id; *next_id += 1;
            vec![EditBox { id, rect: corrected, kind: BoxKind::Manual }]
        } else {
            match res.frames.get(fi) {
                Some(cands) if !cands.is_empty() => cands.iter().map(|c| {
                    let id = *next_id; *next_id += 1;
                    EditBox {
                        id,
                        rect: egui::Rect::from_min_size(
                            egui::pos2(c.rect.x / vw, c.rect.y / vh), corrected.size()),
                        kind: if c.suspected { BoxKind::FalsePositive } else { BoxKind::Watermark },
                    }
                }).collect(),
                _ => continue,
            }
        };
        let before: Vec<(egui::Rect, BoxKind)> =
            frames[fi].iter().map(|b| (b.rect, b.kind)).collect();
        let after: Vec<(egui::Rect, BoxKind)> =
            new_boxes.iter().map(|b| (b.rect, b.kind)).collect();
        if before.len() != after.len()
            || before.iter().zip(&after).any(|(a, b)| a.1 != b.1
                || (a.0.min - b.0.min).length() > 0.0005
                || (a.0.size() - b.0.size()).length() > 0.0005)
        {
            changed += 1;
        }
        frames[fi] = new_boxes;
    }
    changed
}

/// 删单个框的状态联动：删疑似框后无框 -> Resolved（橙条消失不转红）；
/// 删可信/手动框后无框 -> 解除 Resolved，回到红色未识别（必须处理）。
fn delete_box_from(
    frames: &mut [Vec<EditBox>],
    resolved: &mut std::collections::HashSet<usize>,
    id: u64,
) {
    for (i, boxes) in frames.iter_mut().enumerate() {
        if let Some(pos) = boxes.iter().position(|b| b.id == id) {
            let kind = boxes[pos].kind;
            boxes.remove(pos);
            if boxes.is_empty() {
                if kind == BoxKind::FalsePositive {
                    resolved.insert(i);
                } else {
                    resolved.remove(&i);
                }
            }
            return;
        }
    }
}

/// 异常行：(起始帧, 结束帧, 是否未识别)。同类连续帧合并成段；
/// 红色未识别段排在橙色疑似段之前（规格：红在上、橙在下），
/// 各组内按帧号顺序。suspected 段 is_unrec=false（橙），
/// unrecognized 段 is_unrec=true（红）。
fn anomaly_rows_from(
    frames: &[Vec<EditBox>],
    resolved: &std::collections::HashSet<usize>,
) -> Vec<(usize, usize, bool)> {
    let mut unrec_rows = Vec::new();
    let mut suspected_rows = Vec::new();
    let mut i = 0;
    while i < frames.len() {
        let class = classify_frame_resolved(&frames[i], resolved.contains(&i));
        if class == FrameClass::Normal || class == FrameClass::Resolved {
            i += 1;
            continue;
        }
        let start = i;
        while i < frames.len()
            && classify_frame_resolved(&frames[i], resolved.contains(&i)) == class
        {
            i += 1;
        }
        if class == FrameClass::Unrecognized {
            unrec_rows.push((start, i - 1, true));
        } else {
            suspected_rows.push((start, i - 1, false));
        }
    }
    unrec_rows.extend(suspected_rows);
    unrec_rows
}

/// (已框到帧, 疑似帧, 未识别帧)：疑似帧只计橙色类，不再同时计入
/// 未识别（旧逻辑把只有疑似框的帧算未识别，导致异常条全红）。
fn summary_from(
    frames: &[Vec<EditBox>],
    resolved: &std::collections::HashSet<usize>,
) -> (usize, usize, usize) {
    let mut boxed = 0;
    let mut fp = 0;
    let mut unrec = 0;
    for (i, boxes) in frames.iter().enumerate() {
        match classify_frame_resolved(boxes, resolved.contains(&i)) {
            FrameClass::Normal | FrameClass::Resolved => boxed += 1,
            FrameClass::Suspected => {
                fp += 1;
                if boxes.iter().any(|b| b.kind != BoxKind::FalsePositive) {
                    boxed += 1;
                }
            }
            FrameClass::Unrecognized => unrec += 1,
        }
    }
    (boxed, fp, unrec)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Idle,
    Recognizing,
    Recognized,
    Exporting,
    Done,
}

#[derive(Default)]
struct SharedState {
    progress: (u64, u64),
    result: Option<Result<ExportReport, String>>,
    running: bool,
}

/// 进行中的修正重识别（范围+锚帧+修正框），完成时只合并范围内帧。
struct CorrectionRun {
    lo: usize,
    hi: usize,
    anchor_frame: usize,
    corrected: egui::Rect,
    label: &'static str,
    dir: &'static str,
}

#[derive(Default)]
struct RecShared {
    progress: (usize, usize),
    result: Option<Result<RecognitionResult, String>>,
    running: bool,
    /// 增量已识别结果（脚本每 10 帧落盘）：识别中/暂停时预览已识别框
    partial: Option<RecognitionResult>,
}

#[derive(Default)]
struct OcrShared {
    result: Option<Result<(String, f32), String>>,
    running: bool,
}

fn settings_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() { return dir.join("settings.cfg"); }
    }
    std::env::temp_dir().join("watermark-settings.cfg")
}
#[derive(Clone, Debug, PartialEq)]
struct Settings {
    dark: bool, technique_idx: usize, passes_idx: usize, max_boxes_idx: usize,
    padding: f32, strength: f32, feather: f32, corner: f32,
    format_idx: usize, codec_idx: usize, bitrate_idx: usize,
    propagate_manual: bool, propagate_idx: usize, propagate_dir_idx: usize,
    direct_export: bool, export_ab_only: bool, speed_idx: usize,
}
impl Default for Settings {
    fn default() -> Self { Self { dark:true, technique_idx:1, passes_idx:0, max_boxes_idx:0,
        padding:8.0, strength:18.0, feather:6.0, corner:10.0, format_idx:0, codec_idx:0,
        bitrate_idx:0, propagate_manual:true, propagate_idx:4, propagate_dir_idx:2,
        direct_export:false, export_ab_only:false, speed_idx:SPEED_DEFAULT_IDX } }
}
fn parse_settings(text: &str) -> Settings {
    let mut st = Settings::default();
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let (k, v) = (k.trim(), v.trim());
        let u = |max: usize| v.parse::<usize>().ok().filter(|x| *x <= max);
        let f = |lo: f32, hi: f32| v.parse::<f32>().ok().filter(|x| *x >= lo && *x <= hi);
        let b = || match v { "1"|"true" => Some(true), "0"|"false" => Some(false), _ => None };
        match k {
            "dark" => if let Some(x)=b(){st.dark=x}
            "technique" => if let Some(x)=u(2){st.technique_idx=x}
            "passes" => if let Some(x)=u(4){st.passes_idx=x}
            "max_boxes" => if let Some(x)=u(4){st.max_boxes_idx=x}
            "padding" => if let Some(x)=f(0.0,30.0){st.padding=x}
            "strength" => if let Some(x)=f(1.0,40.0){st.strength=x}
            "feather" => if let Some(x)=f(0.0,30.0){st.feather=x}
            "corner" => if let Some(x)=f(0.0,40.0){st.corner=x}
            "format" => if let Some(x)=u(2){st.format_idx=x}
            "codec" => if let Some(x)=u(1){st.codec_idx=x}
            "bitrate" => if let Some(x)=u(1){st.bitrate_idx=x}
            "propagate_manual" => if let Some(x)=b(){st.propagate_manual=x}
            "propagate" => if let Some(x)=u(5){st.propagate_idx=x}
            "propagate_dir" => if let Some(x)=u(2){st.propagate_dir_idx=x}
            "direct_export" => if let Some(x)=b(){st.direct_export=x}
            "export_ab_only" => if let Some(x)=b(){st.export_ab_only=x}
            "speed" => if let Some(x)=u(8){st.speed_idx=x}
            _ => {}
        }
    }
    st
}
fn settings_to_string(st: &Settings) -> String {
    format!("dark={}\ntechnique={}\npasses={}\nmax_boxes={}\npadding={}\nstrength={}\nfeather={}\ncorner={}\nformat={}\ncodec={}\nbitrate={}\npropagate_manual={}\npropagate={}\npropagate_dir={}\ndirect_export={}\nexport_ab_only={}\nspeed={}\n",
        st.dark as u8, st.technique_idx, st.passes_idx, st.max_boxes_idx, st.padding, st.strength,
        st.feather, st.corner, st.format_idx, st.codec_idx, st.bitrate_idx, st.propagate_manual as u8,
        st.propagate_idx, st.propagate_dir_idx, st.direct_export as u8, st.export_ab_only as u8, st.speed_idx)
}
fn load_settings() -> Settings {
    std::fs::read_to_string(settings_path())
        .or_else(|_| std::fs::read_to_string(std::env::temp_dir().join("watermark-settings.cfg")))
        .map(|t| parse_settings(&t)).unwrap_or_default()
}
fn save_settings(st: &Settings) {
    let text = settings_to_string(st);
    if std::fs::write(settings_path(), &text).is_err() {
        let _ = std::fs::write(std::env::temp_dir().join("watermark-settings.cfg"), text);
    }
}
/// AB 区间归一化（A/B 顺序反了自动交换）
fn ab_normalized(a: Option<usize>, b: Option<usize>) -> Option<(usize, usize)> {
    match (a, b) { (Some(x), Some(y)) => Some((x.min(y), x.max(y))), _ => None }
}

fn pause_file_path() -> PathBuf {
    std::env::temp_dir().join(format!("watermark-pause-{}.flag", std::process::id()))
}

#[derive(Clone, Copy)]
struct Palette {
    bg: egui::Color32,
    panel: egui::Color32,
    panel_border: egui::Color32,
    input_bg: egui::Color32,
    text: egui::Color32,
    muted: egui::Color32,
    btn: egui::Color32,
    btn_text: egui::Color32,
    green: egui::Color32,
    green_text: egui::Color32,
    red: egui::Color32,
    orange: egui::Color32,
    blue: egui::Color32,
    link: egui::Color32,
    slider_rail: egui::Color32,
}

fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            bg: egui::Color32::from_rgb(24, 26, 29),
            panel: egui::Color32::from_rgb(42, 45, 50),
            panel_border: egui::Color32::from_rgb(70, 74, 80),
            input_bg: egui::Color32::from_rgb(30, 32, 36),
            text: egui::Color32::from_rgb(235, 238, 242),
            muted: egui::Color32::from_rgb(160, 165, 170),
            btn: egui::Color32::from_rgb(58, 62, 68),
            btn_text: egui::Color32::from_rgb(235, 238, 242),
            green: egui::Color32::from_rgb(31, 122, 74),
            green_text: egui::Color32::WHITE,
            red: egui::Color32::from_rgb(245, 80, 80),
            orange: egui::Color32::from_rgb(245, 170, 60),
            blue: egui::Color32::from_rgb(66, 165, 245),
            link: egui::Color32::from_rgb(88, 166, 255),
            slider_rail: egui::Color32::from_rgb(70, 74, 80),
        }
    } else {
        Palette {
            bg: egui::Color32::from_rgb(238, 240, 243),
            panel: egui::Color32::from_rgb(255, 255, 255),
            panel_border: egui::Color32::from_rgb(205, 210, 216),
            input_bg: egui::Color32::from_rgb(247, 248, 250),
            text: egui::Color32::from_rgb(28, 32, 38),
            muted: egui::Color32::from_rgb(105, 112, 120),
            btn: egui::Color32::from_rgb(228, 232, 237),
            btn_text: egui::Color32::from_rgb(28, 32, 38),
            green: egui::Color32::from_rgb(31, 122, 74),
            green_text: egui::Color32::WHITE,
            red: egui::Color32::from_rgb(215, 45, 45),
            orange: egui::Color32::from_rgb(220, 130, 20),
            blue: egui::Color32::from_rgb(30, 130, 230),
            link: egui::Color32::from_rgb(20, 110, 220),
            slider_rail: egui::Color32::from_rgb(200, 205, 212),
        }
    }
}

pub struct App {
    dark: bool,
    // 左栏
    input_name: String,
    input_path: Option<PathBuf>,
    video_meta: String, // 分辨率 · 大小
    info: Option<VideoInfo>,
    text: String,
    first_frame_hint: String,
    padding: f32,
    strength: f32,
    feather: f32,
    corner: f32,
    format_idx: usize,
    technique_idx: usize, // 0纯模板(默认) 1混合 2纯OCR
    passes_idx: usize,    // 0..4 = 1..5遍
    max_boxes_idx: usize, // 0..4 = 每帧最多1..5框，默认0=1框
    propagate_manual: bool, // 手动改一帧前后重新框选
    propagate_idx: usize, // 0..5 = 前后10帧/20帧/1秒/1.5秒/2秒/3秒，默认4=前后2秒
    pending_manual: Option<(usize, egui::Rect)>, // 待修正(帧,用户拖好的修正框)
    correction_run: Option<CorrectionRun>, // 进行中的修正重识别
    propagate_dir_idx: usize, // 0只向前(未来) 1只向后(过去) 2前后都算(默认)
    rec_paused: bool,
    /// 本轮识别已合并进预览的帧数（增量结果）：暂停时这些帧的框可预览，
    /// 暂停不清空；未识别到的帧不显示旧结果冒充新结果
    rec_partial_applied: usize,
    codec_idx: usize,     // 0 H.264 1 H.265
    bitrate_idx: usize,   // 0跟随源 1固定质量
    open_dropdown: Option<usize>,
    output_name: String,
    direct_export: bool,
    ab_start: Option<usize>,
    ab_end: Option<usize>,
    export_ab_only: bool,
    rec_start: Option<usize>, // 框选帧起识别（之前帧不处理）
    last_settings: String,
    status: String,
    // 帧与框
    total_frames: usize,
    fps: f64,
    duration: f64,
    current_frame: usize, // 0-based
    frames: Vec<Vec<EditBox>>,
    next_id: u64,
    selected: Option<u64>,
    /// 「删除所有误报」勾选态：勾上只武装，橙色误报不消失
    delete_all_fp: bool,
    /// 已点「删除误报」按钮真删过橙色误报（取消勾选时恢复）
    fp_delete_applied: bool,
    removed_fp: Vec<(usize, EditBox)>,
    /// 疑似框已被用户删除、且删后无框的帧：已处理，不转红色未识别
    fp_deleted_frames: std::collections::HashSet<usize>,
    undo_stack: Vec<Snapshot>,
    redo_stack: Vec<Snapshot>,
    demo: bool,
    demo_summary: Option<(usize, usize, usize)>, // 已框到, 疑似误报帧, 未识别帧（草稿演示数）
    phase: Phase,
    rec_params_snapshot: Option<RecParams>, // 上次识别实际用的参数
    phase_started: Option<Instant>,
    playing: bool,
    /// 播放时钟锚点：(锚点时刻, 锚点帧位置)；位置 = 锚点帧 + 流逝*fps*倍速，
    /// 解码跟不上时跳帧追赶而不是整体变慢。
    play_anchor: Option<(Instant, f64)>,
    speed_idx: usize, // 预览倍速下拉下标，默认 1.0 倍
    // 键盘状态：空格单击/拖动区分、右/D 短按/长按区分
    space_down: bool,
    space_dragged: bool,
    space_drag_dist: f32,
    fwd_right_down: bool,
    fwd_d_down: bool,
    fwd_down_since: Option<Instant>,
    fwd_long_active: bool, // 长按 2 倍速进行中
    fwd_was_playing: bool, // 长按开始前是否在播放（松开恢复原状态+下拉速度）
    // 预览变换：zoom=1 适应窗口；pan 为显示偏移（设计坐标像素）
    zoom: f32,
    pan: egui::Vec2,
    // 拖动状态
    drag_box: Option<(u64, egui::Vec2, bool, egui::Rect)>, // id, 抓取偏移, 已记撤销, 起始框
    create_start: Option<egui::Pos2>,          // 归一化
    create_current: Option<egui::Pos2>,
    pan_drag: Option<egui::Pos2>,
    right_press_box: Option<u64>,
    scrubbing: bool,
    // 真实画面：后台预览引擎（常驻解码+缓存+预取），UI 只取已解好的帧
    preview: PreviewEngine,
    texture: Option<egui::TextureHandle>,
    preview_rgb: Option<Arc<PreviewFrame>>,
    displayed_frame: Option<usize>, // 当前纹理实际显示的帧号
    /// 当前纹理对应的模糊预览缓存键（帧/框/边距/强度/羽化/圆角）
    blur_tex_key: Option<BlurPreviewKey>,
    /// 正在拖动的模糊滑杆：0边距 1强度 2羽化 3圆角；拖动中画参数参考线
    blur_slider_active: Option<usize>,
    shared: Arc<Mutex<SharedState>>,
    rec_shared: Arc<Mutex<RecShared>>,
    ocr_shared: Arc<Mutex<OcrShared>>,
    cancel: Arc<AtomicBool>,
    frame_counter: u64,
    last_window_rect: Option<egui::Rect>,
    screenshot_path: Option<String>,
    screenshot_sent: bool,
}

impl Default for App {
    fn default() -> Self {
        let st = load_settings();
        let mut app = Self {
            dark: st.dark,
            input_name: String::new(),
            input_path: None,
            video_meta: String::new(),
            info: None,
            text: String::new(),
            first_frame_hint: String::new(),
            padding: st.padding,
            strength: st.strength,
            feather: st.feather,
            corner: st.corner,
            format_idx: st.format_idx,
            technique_idx: st.technique_idx,
            passes_idx: st.passes_idx, // 默认1遍，恢复上次
            max_boxes_idx: st.max_boxes_idx,
            propagate_manual: st.propagate_manual,
            propagate_idx: st.propagate_idx,
            pending_manual: None,
            correction_run: None,
            propagate_dir_idx: st.propagate_dir_idx,
            rec_paused: false,
            rec_partial_applied: 0,
            codec_idx: st.codec_idx,
            bitrate_idx: st.bitrate_idx,
            open_dropdown: std::env::var("WATERMARK_UI_OPEN_DROPDOWN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|v| *v <= 8),
            output_name: String::new(),
            direct_export: st.direct_export,
            ab_start: None,
            ab_end: None,
            export_ab_only: st.export_ab_only,
            rec_start: None,
            last_settings: settings_to_string(&st),
            status: String::new(),
            total_frames: 0,
            fps: 30.0,
            duration: 0.0,
            current_frame: 0,
            frames: Vec::new(),
            next_id: 1,
            selected: None,
            delete_all_fp: false,
            fp_delete_applied: false,
            removed_fp: Vec::new(),
            fp_deleted_frames: std::collections::HashSet::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            demo: false,
            demo_summary: None,
            phase: Phase::Idle,
            rec_params_snapshot: None,
            phase_started: None,
            playing: false,
            play_anchor: None,
            speed_idx: st.speed_idx,
            space_down: false,
            space_dragged: false,
            space_drag_dist: 0.0,
            fwd_right_down: false,
            fwd_d_down: false,
            fwd_down_since: None,
            fwd_long_active: false,
            fwd_was_playing: false,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            drag_box: None,
            create_start: None,
            create_current: None,
            pan_drag: None,
            right_press_box: None,
            scrubbing: false,
            preview: PreviewEngine::new(),
            texture: None,
            preview_rgb: None,
            displayed_frame: None,
            blur_tex_key: None,
            blur_slider_active: None,
            shared: Arc::new(Mutex::new(SharedState::default())),
            rec_shared: Arc::new(Mutex::new(RecShared::default())),
            ocr_shared: Arc::new(Mutex::new(OcrShared::default())),
            cancel: Arc::new(AtomicBool::new(false)),
            frame_counter: 0,
            last_window_rect: None,
            screenshot_path: std::env::var("WATERMARK_UI_SCREENSHOT").ok(),
            screenshot_sent: false,
        };
        // 软件打开立即后台预热OCR，框选松手只走请求（首帧≤0.3秒目标）。
        warmup_ocr();
        if std::env::var("WATERMARK_UI_THEME").as_deref() == Ok("light") {
            app.dark = false;
        }
        app
    }
}

impl App {
    fn current_settings(&self) -> Settings {
        Settings { dark:self.dark, technique_idx:self.technique_idx, passes_idx:self.passes_idx,
            max_boxes_idx:self.max_boxes_idx, padding:self.padding, strength:self.strength,
            feather:self.feather, corner:self.corner, format_idx:self.format_idx, codec_idx:self.codec_idx,
            bitrate_idx:self.bitrate_idx, propagate_manual:self.propagate_manual,
            propagate_idx:self.propagate_idx, propagate_dir_idx:self.propagate_dir_idx,
            direct_export:self.direct_export, export_ab_only:self.export_ab_only, speed_idx:self.speed_idx }
    }
    fn persist_settings_if_changed(&mut self) {
        let text = settings_to_string(&self.current_settings());
        if text != self.last_settings { save_settings(&self.current_settings()); self.last_settings = text; }
    }
    fn ab_range(&self) -> Option<(usize, usize)> { ab_normalized(self.ab_start, self.ab_end) }
    /// 有效处理区间：AB优先；否则框选帧起（之前帧不处理、不计未识别）
    fn effective_range(&self) -> Option<(usize, usize)> {
        self.ab_range().or_else(|| self.rec_start.map(|a| (a, self.total_frames.saturating_sub(1))))
    }
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            frames: self.frames.clone(),
            delete_all_fp: self.delete_all_fp,
            fp_delete_applied: self.fp_delete_applied,
            removed_fp: self.removed_fp.clone(),
            fp_deleted_frames: self.fp_deleted_frames.clone(),
        }
    }

    fn push_undo(&mut self) {
        let snap = self.snapshot();
        self.undo_stack.push(snap);
        if self.undo_stack.len() > 100 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        self.demo_summary = None;
    }

    fn apply_snapshot(&mut self, snap: Snapshot) {
        self.frames = snap.frames;
        self.delete_all_fp = snap.delete_all_fp;
        self.fp_delete_applied = snap.fp_delete_applied;
        self.removed_fp = snap.removed_fp;
        self.fp_deleted_frames = snap.fp_deleted_frames;
        self.selected = None;
        self.demo_summary = None;
    }

    fn undo(&mut self) {
        if let Some(snap) = self.undo_stack.pop() {
            let cur = self.snapshot();
            self.redo_stack.push(cur);
            self.apply_snapshot(snap);
            self.status = "已撤销。".to_string();
        }
    }

    fn redo(&mut self) {
        if let Some(snap) = self.redo_stack.pop() {
            let cur = self.snapshot();
            self.undo_stack.push(cur);
            self.apply_snapshot(snap);
            self.status = "已还原。".to_string();
        }
    }

    fn delete_box(&mut self, id: u64) {
        self.push_undo();
        delete_box_from(&mut self.frames, &mut self.fp_deleted_frames, id);
        if self.selected == Some(id) {
            self.selected = None;
        }
        self.status = "已删除选中框（Ctrl+Z 可撤销）。".to_string();
    }

    /// 勾选/取消「删除所有误报」：勾上只武装、橙色误报不消失，
    /// 等点「删除误报」按钮才真删；取消勾选时若已删过则恢复橙色
    /// 误报，没删过则只解除武装。红色未识别全程不动。
    fn set_delete_all_fp(&mut self, on: bool) {
        match fp_checkbox_action(self.delete_all_fp, self.fp_delete_applied, on) {
            FpCheckboxAction::Noop => {}
            FpCheckboxAction::Arm => {
                self.delete_all_fp = true;
                self.status =
                    "已勾选删除所有误报：橙色误报还在，点「删除误报」按钮后才删除（红色不动）。".to_string();
            }
            FpCheckboxAction::Disarm => {
                self.delete_all_fp = false;
                self.status = "已取消勾选，未删除任何误报。".to_string();
            }
            FpCheckboxAction::Restore => {
                self.push_undo();
                let removed = std::mem::take(&mut self.removed_fp);
                restore_false_positives(&mut self.frames, &mut self.fp_deleted_frames, removed);
                self.fp_delete_applied = false;
                self.delete_all_fp = false;
                self.selected = None;
                self.status = "已恢复疑似误报框。".to_string();
            }
        }
    }

    /// 点「删除误报」按钮：已勾选才真删橙色疑似框（可信/手动框与
    /// 红色未识别帧一律不动，删后无框的疑似帧记为已处理、橙条
    /// 消失且不转红）；未勾选/已删过/没有误报时只给提示。
    fn delete_false_positives_button(&mut self) {
        let fp_count = self
            .frames
            .iter()
            .flatten()
            .filter(|b| b.kind == BoxKind::FalsePositive)
            .count();
        match fp_delete_action(self.delete_all_fp, self.fp_delete_applied, fp_count) {
            FpDeleteAction::Delete => {
                self.push_undo();
                self.removed_fp =
                    remove_false_positives(&mut self.frames, &mut self.fp_deleted_frames);
                self.fp_delete_applied = true;
                self.selected = None;
                self.status =
                    "已删除所有疑似误报框（取消勾选可恢复，红色未识别不受影响）。".to_string();
            }
            FpDeleteAction::NotChecked => {
                self.status = "请先勾选「删除所有误报」，再点「删除误报」按钮。".to_string();
            }
            FpDeleteAction::AlreadyDeleted => {
                self.status = "橙色误报已删除，取消勾选可恢复。".to_string();
            }
            FpDeleteAction::NoFalsePositive => {
                self.status = "没有橙色疑似误报可删（红色未识别不动）。".to_string();
            }
        }
    }

    /// 是否有任意框（任意帧）：「开始修正」有框即可点。
    fn has_any_box(&self) -> bool {
        self.frames.iter().any(|boxes| !boxes.is_empty())
    }

    fn recognized(&self) -> bool {
        matches!(self.phase, Phase::Recognized | Phase::Exporting | Phase::Done)
    }

    /// (已框到帧, 疑似误报帧, 未识别帧)：分类见 classify_frame，
    /// 疑似（橙）与完全未识别（红）严格分开计数。
    fn summary(&self) -> (usize, usize, usize) {
        if !self.recognized() {
            return (0, 0, 0);
        }
        // AB 区间外不识别、不计未识别
        if let Some((lo, hi)) = self.effective_range() {
            let hi = hi.min(self.frames.len().saturating_sub(1));
            if lo <= hi && lo < self.frames.len() {
                return summary_from(&self.frames[lo..=hi], &self.fp_deleted_frames.iter().filter(|f| **f>=lo && **f<=hi).map(|f| f-lo).collect());
            }
        }
        summary_from(&self.frames, &self.fp_deleted_frames)
    }

    /// 异常行：(起始帧0based, 结束帧0based, 是否未识别)；
    /// 未识别（红）段在上、疑似（橙）段在下，同类连续帧合并。
    fn anomaly_rows(&self) -> Vec<(usize, usize, bool)> {
        if !self.recognized() {
            return Vec::new();
        }
        let rows = anomaly_rows_from(&self.frames, &self.fp_deleted_frames);
        if let Some((lo, hi)) = self.effective_range() {
            return rows.into_iter().filter_map(|(a,b,u)| {
                let (a2,b2)=(a.max(lo),b.min(hi)); if a2<=b2 {Some((a2,b2,u))} else {None}
            }).collect();
        }
        rows
    }

    fn current_boxes(&self) -> &[EditBox] {
        self.frames.get(self.current_frame).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// 跳到某帧（按钮/键盘/拖进度条/异常列表共用）：只登记目标帧，
    /// 后台引擎解码+预取，画面由 draw_center 取缓存显示，UI 不阻塞。
    fn goto_frame(&mut self, frame: usize) {
        self.current_frame = frame.min(self.total_frames.saturating_sub(1));
        self.selected = None;
        self.preview.request(self.current_frame);
        if self.playing {
            // 播放中跳转：新帧已显示才重锚时钟，没显示先缓冲等它
            self.play_anchor = if self.displayed_frame == Some(self.current_frame) {
                Some((Instant::now(), self.current_frame as f64))
            } else {
                None
            };
        }
    }

    fn effective_speed(&self) -> f64 {
        if self.fwd_long_active {
            2.0
        } else {
            speed_factor(self.speed_idx, self.fps)
        }
    }

    /// 当前播放位置（帧，含小数）；未播放时为当前帧。
    fn play_position(&self) -> f64 {
        match self.play_anchor {
            Some((t, frame)) if self.playing => {
                frame + t.elapsed().as_secs_f64() * self.fps.max(1.0) * self.effective_speed()
            }
            _ => self.current_frame as f64,
        }
    }

    fn start_playing(&mut self) {
        if self.total_frames == 0 {
            return;
        }
        if self.current_frame + 1 >= self.total_frames {
            self.current_frame = 0;
        }
        self.playing = true;
        // 当前帧还没显示出来就先缓冲（锚点为空），tick 里等它显示后再起时钟
        self.play_anchor = if self.displayed_frame == Some(self.current_frame) {
            Some((Instant::now(), self.current_frame as f64))
        } else {
            None
        };
        self.preview.request(self.current_frame);
    }

    fn pause_playing(&mut self) {
        self.playing = false;
        self.play_anchor = None;
    }

    fn toggle_play(&mut self) {
        if self.playing {
            self.pause_playing();
        } else {
            self.start_playing();
        }
    }

    /// 改倍速下拉：播放中以当前位置重锚，不跳帧。
    fn set_speed_idx(&mut self, idx: usize) {
        let pos = self.play_position();
        self.speed_idx = idx.min(SPEED_LABELS.len() - 1);
        if self.playing && !self.fwd_long_active {
            self.play_anchor = Some((Instant::now(), pos));
        }
        self.status = format!("预览倍速：{}", SPEED_LABELS[self.speed_idx]);
    }

    fn sec_frames(&self) -> usize {
        self.fps.round().max(1.0) as usize
    }

    /// 键盘：空格单击播放/暂停（空格+左键拖画面不误触）、左/A 上一秒、
    /// 右/D 短按下一秒/长按 0.3 秒 2 倍速（松开恢复下拉速度与原播放状态）、
    /// 逗号上一帧、句号下一帧。输入框打字时全部不触发。
    fn handle_keyboard(&mut self, ctx: &egui::Context) {
        let typing = ctx.memory(|m| m.focused().is_some());
        if typing {
            return;
        }
        let events = ctx.input(|i| i.events.clone());
        for ev in events {
            let egui::Event::Key { key, pressed, repeat, modifiers, .. } = ev else {
                continue;
            };
            if modifiers.ctrl || modifiers.command || modifiers.alt {
                continue;
            }
            match key {
                egui::Key::Space => {
                    if pressed && !repeat {
                        if self.open_dropdown.is_some() {
                            // 下拉开着时空格只关下拉，不触发播放
                            self.open_dropdown = None;
                            self.space_dragged = true;
                        } else {
                            self.space_dragged = false;
                        }
                        self.space_down = true;
                        self.space_drag_dist = 0.0;
                    } else if !pressed && self.space_down {
                        self.space_down = false;
                        if space_release_toggles(self.space_dragged) {
                            self.toggle_play();
                        }
                    }
                }
                egui::Key::ArrowLeft | egui::Key::A => {
                    if pressed && self.open_dropdown.is_none() {
                        let cur = self.current_frame;
                        self.goto_frame(cur.saturating_sub(self.sec_frames()));
                    }
                }
                egui::Key::ArrowRight | egui::Key::D => {
                    if pressed && !repeat {
                        let first = !self.fwd_right_down && !self.fwd_d_down;
                        if key == egui::Key::ArrowRight {
                            self.fwd_right_down = true;
                        } else {
                            self.fwd_d_down = true;
                        }
                        if first && self.open_dropdown.is_none() {
                            self.fwd_down_since = Some(Instant::now());
                            self.fwd_long_active = false;
                            self.fwd_was_playing = self.playing;
                        }
                    } else if !pressed {
                        if key == egui::Key::ArrowRight {
                            self.fwd_right_down = false;
                        } else {
                            self.fwd_d_down = false;
                        }
                        if !self.fwd_right_down && !self.fwd_d_down && self.fwd_down_since.is_some() {
                            self.fwd_down_since = None;
                            if self.fwd_long_active {
                                // 松开：恢复下拉速度；长按前没在播就停回暂停
                                let pos = self.play_position();
                                self.fwd_long_active = false;
                                if self.fwd_was_playing {
                                    self.play_anchor = Some((Instant::now(), pos));
                                } else {
                                    self.pause_playing();
                                }
                            } else {
                                // 短按：下一秒
                                let cur = self.current_frame;
                                self.goto_frame(cur + self.sec_frames());
                            }
                        }
                    }
                }
                egui::Key::Comma => {
                    if pressed && self.open_dropdown.is_none() {
                        self.pause_playing();
                        let cur = self.current_frame;
                        self.goto_frame(cur.saturating_sub(1));
                    }
                }
                egui::Key::Period => {
                    if pressed && self.open_dropdown.is_none() {
                        self.pause_playing();
                        let cur = self.current_frame;
                        self.goto_frame(cur + 1);
                    }
                }
                egui::Key::Escape => {
                    if pressed {
                        self.open_dropdown = None;
                    }
                }
                _ => {}
            }
        }
        // 长按判定：右/D 按住满 0.3 秒进入 2 倍速预览
        if let Some(since) = self.fwd_down_since {
            if !self.fwd_long_active && long_press_triggered(since.elapsed().as_secs_f64()) {
                let pos = self.play_position();
                self.fwd_long_active = true;
                self.playing = true;
                self.play_anchor = if self.displayed_frame == Some(self.current_frame) {
                    Some((Instant::now(), pos))
                } else {
                    None
                };
                self.preview.request(self.current_frame);
            }
            ctx.request_repaint();
        }
    }

    fn pick_video(&mut self) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("视频", &["mp4", "mkv", "mov", "avi", "webm", "flv"])
            .pick_file()
        else {
            return;
        };
        self.load_video(path);
    }

    /// 选择/拖入共用加载（任意位置拖入、中文路径都走这里）。
    fn load_video(&mut self, path: std::path::PathBuf) {
        crate::log::log(&format!("加载视频: {}", path.display()));
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_default();
        let size_mb = std::fs::metadata(&path).map(|m| m.len() as f64 / 1_000_000.0).unwrap_or(0.0);
        self.input_name = name.clone();
        self.text = String::new();
        self.first_frame_hint = String::new();
        self.input_path = Some(path.clone());
        if self.technique_idx != 0 {
            warmup_ocr();
        }
        self.demo = false;
        self.demo_summary = None;
        self.phase = Phase::Idle;
        self.rec_params_snapshot = None;
        self.rec_partial_applied = 0;
        self.rec_paused = false;
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.delete_all_fp = false;
        self.fp_delete_applied = false;
        self.removed_fp.clear();
        self.fp_deleted_frames.clear();
        self.selected = None;
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
        // 输出文件名：原名头五字 + -模糊
        let stem = name.rsplit_once('.').map(|(s, _)| s).unwrap_or(&name);
        let head: String = stem.chars().take(5).collect();
        self.output_name = format!("{head}-模糊.{}", self.format_ext());
        match find_ffmpeg().and_then(|f| probe(&f, &path)) {
            Ok(info) => {
                self.video_meta = format!("{}×{} · {:.0}MB", info.width, info.height, size_mb);
                self.fps = info.fps;
                self.duration = info.duration_sec;
                self.total_frames = (info.estimated_frames() as usize).max(1);
                self.preview.load(path.clone(), &info);
                self.info = Some(info);
                self.current_frame = 0;
                self.frames = vec![Vec::new(); self.total_frames];
                self.displayed_frame = None;
                self.texture = None;
                self.preview_rgb = None;
                self.blur_tex_key = None;
                self.pause_playing();
                self.first_frame_hint = "在画面上拖框框住水印，松手自动识别文字".to_string();
                crate::log::log(&format!("视频信息: {} fps={:.2} 时长={:.1}s 帧数={}", self.video_meta.clone(), self.fps, self.duration, self.total_frames));
                self.status = "已导入视频：拖框框住完整水印，松手自动识别文字。".to_string();
            }
            Err(e) => {
                crate::log::log(&format!("加载视频失败: {e}"));
                self.video_meta = format!("{:.0}MB", size_mb);
                self.status = e;
            }
        }
    }

    fn format_ext(&self) -> &'static str {
        ["mp4", "mkv", "mov"][self.format_idx.min(2)]
    }

    /// 首帧锚框（像素坐标）：当前帧手动/水印框优先，否则任意帧第一个非误报框。
    fn anchor_box_px(&self) -> Option<ImgRect> {
        let info = self.info.as_ref()?;
        let rect = self
            .current_boxes()
            .iter()
            .find(|b| b.kind != BoxKind::FalsePositive)
            .map(|b| b.rect)
            .or_else(|| {
                self.frames
                    .iter()
                    .flatten()
                    .find(|b| b.kind != BoxKind::FalsePositive)
                    .map(|b| b.rect)
            })?;
        Some(ImgRect::new(
            rect.left() * info.width as f32,
            rect.top() * info.height as f32,
            rect.width() * info.width as f32,
            rect.height() * info.height as f32,
        ))
    }

    fn anchor_frame_and_rect(&self) -> Option<(usize, egui::Rect)> {
        if let Some(b) = self.current_boxes().iter().find(|b| b.kind != BoxKind::FalsePositive) {
            return Some((self.current_frame, b.rect));
        }
        self.frames.iter().enumerate().find_map(|(i, bs)| bs.iter().find(|b| b.kind != BoxKind::FalsePositive).map(|b| (i, b.rect)))
    }
    fn start_first_frame_ocr(&mut self) {
        // 任何模式（纯模板/混合/纯OCR）都有效：点了就用 OCR 读首帧
        // 框选文字填入。纯模板填了文字多一层字形模板，不填也能靠
        // 框选像素模板跟踪开始识别（见 recognition_text_gate）。
        warmup_ocr();
        let (Some(path), Some(anchor)) = (self.input_path.clone(), self.anchor_box_px()) else {
            self.first_frame_hint = "先在画面上拖框框住完整水印，再点首帧识别".to_string();
            self.status = "请先拖框框住完整水印文字。".to_string();
            return;
        };
        {
            let mut o = self.ocr_shared.lock().unwrap();
            if o.running {
                return;
            }
            o.running = true;
            o.result = None;
        }
        self.first_frame_hint = "首帧识别中…".to_string();
        let shared = self.ocr_shared.clone();
        // 只裁框内小图识别，不读整帧视频（首帧速度根源之一）
        let crop = if self.displayed_frame == Some(self.current_frame) {
            self.preview_rgb.as_ref().and_then(|f| {
                write_crop_bmp(&f.data, f.width, f.height, anchor).ok().map(|p| {
                    let info = self.info.as_ref();
                    let (vw, vh) = info.map(|i| (i.width, i.height)).unwrap_or((f.width, f.height));
                    let sx = f.width as f32 / vw.max(1) as f32;
                    let sy = f.height as f32 / vh.max(1) as f32;
                    (p, ImgRect::new(0.0, 0.0, (anchor.w * sx) + 16.0, (anchor.h * sy) + 16.0))
                })
            })
        } else {
            None
        };
        std::thread::spawn(move || {
            let result = match crop {
                Some((cp, cb)) => first_frame_ocr(&cp, cb),
                None => first_frame_ocr(&path, anchor),
            };
            if let Ok(mut o) = shared.lock() {
                o.running = false;
                o.result = Some(result);
            }
        });
    }

    fn poll_first_frame_ocr(&mut self) {
        let taken = self.ocr_shared.lock().ok().and_then(|mut o| o.result.take());
        if let Some(result) = taken {
            match result {
                Ok((text, score)) if !text.is_empty() => {
                    self.text = text;
                    self.first_frame_hint =
                        format!("首帧已识别（{score:.2}），请核对文字");
                    self.status = "首帧文字已填入，请核对后开始识别。".to_string();
                }
                Ok(_) => {
                    self.first_frame_hint = "首帧没读出文字，请手动填写".to_string();
                }
                Err(e) => {
                    self.first_frame_hint = "首帧识别失败，请手动填写".to_string();
                    self.status = e;
                }
            }
        }
    }

    fn clear_video(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.input_name.clear();
        self.input_path = None;
        self.video_meta.clear();
        self.info = None;
        self.text.clear();
        self.first_frame_hint.clear();
        self.output_name.clear();
        self.total_frames = 0;
        self.duration = 0.0;
        self.current_frame = 0;
        self.frames.clear();
        self.selected = None;
        self.delete_all_fp = false;
        self.fp_delete_applied = false;
        self.removed_fp.clear();
        self.fp_deleted_frames.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.demo = false;
        self.demo_summary = None;
        self.phase = Phase::Idle;
        self.rec_params_snapshot = None;
        self.rec_partial_applied = 0;
        self.correction_run = None;
        self.ab_start = None;
        self.ab_end = None;
        self.rec_start = None;
        self.pending_manual = None;
        self.rec_paused = false;
        self.phase_started = None;
        self.pause_playing();
        self.fwd_long_active = false;
        self.fwd_down_since = None;
        self.preview.clear();
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
        self.texture = None;
        self.preview_rgb = None;
        self.displayed_frame = None;
        self.blur_tex_key = None;
        self.blur_slider_active = None;
        crate::log::log("清除视频");
        self.status = "已清除视频，可重新选择或拖入。".to_string();
    }

    /// 开始修正 = 开始识别，只限所选范围+方向：以修正帧修正框为
    /// 模板/种子，在范围内重新识别框选（不是平移旧框）。
    /// 只向前=未来帧，只向后=过去帧，前后都算=两边。
    fn apply_manual_propagation(&mut self) {
        let Some((frame, corrected)) = self.pending_manual.take() else { return };
        if let Some(hint) = recognition_text_gate(self.technique_idx, &self.text) {
            self.pending_manual = Some((frame, corrected));
            self.status = hint.to_string();
            return;
        }
        let (Some(path), Some(info)) = (self.input_path.clone(), self.info.clone()) else {
            self.pending_manual = Some((frame, corrected));
            self.status = "请先导入视频，再开始修正。".to_string();
            return;
        };
        let span = propagate_span_frames(self.propagate_idx, self.fps);
        let label = PROPAGATE_RANGE_LABELS[self.propagate_idx.min(5)];
        let dir = PROPAGATE_DIR_LABELS[self.propagate_dir_idx.min(2)];
        let (lo, hi) = propagate_frame_range(frame, span, self.propagate_dir_idx, self.frames.len());
        let anchor = ImgRect::new(
            corrected.left() * info.width as f32,
            corrected.top() * info.height as f32,
            corrected.width() * info.width as f32,
            corrected.height() * info.height as f32,
        );
        self.cancel.store(false, Ordering::Relaxed);
        {
            let mut r = self.rec_shared.lock().unwrap();
            r.running = true;
            r.result = None;
            r.partial = None;
            r.progress = (0, hi + 1 - lo);
        }
        // 修正期间旧框全部可见，完成才替换范围内帧
        self.rec_partial_applied = self.total_frames;
        let shared = self.rec_shared.clone();
        let cancel = self.cancel.clone();
        let text = self.text.trim().to_string();
        let technique = ["template", "hybrid", "ocr"][self.technique_idx.min(2)].to_string();
        let ocr_passes = if self.technique_idx == 0 { 0 } else { (self.passes_idx.min(4) + 1) as u32 };
        let max_boxes = (self.max_boxes_idx.min(4) + 1) as u32;
        let pause_file = pause_file_path();
        let _ = std::fs::remove_file(&pause_file);
        self.rec_paused = false;
        std::thread::spawn(move || {
            let sp = shared.clone();
            let progress = move |done: usize, total: usize| {
                if let Ok(mut r) = sp.lock() {
                    r.progress = (done, total);
                }
            };
            let result = recognize_range_with_options(
                &path, &text, anchor, lo, hi, frame, &technique, ocr_passes,
                max_boxes, Some(&pause_file), &progress, &cancel);
            if let Ok(mut r) = shared.lock() {
                r.running = false;
                r.result = Some(result);
            }
        });
        self.correction_run = Some(CorrectionRun {
            lo, hi, anchor_frame: frame, corrected, label, dir,
        });
        crate::log::log(&format!(
            "开始修正重识别: 锚帧{frame} {label} {dir} 区间{lo}-{hi} 锚框={:.0},{:.0},{:.0},{:.0}",
            anchor.x, anchor.y, anchor.w, anchor.h));
        self.phase = Phase::Recognizing;
        self.phase_started = Some(Instant::now());
        self.status = format!(
            "修正识别中…{label}（{dir}）第{}–{}帧重新识别 0/{} 帧",
            lo + 1, hi + 1, hi + 1 - lo);
    }

    fn finish_correction_result(&mut self, res: RecognitionResult, run: CorrectionRun) {
        let info = self.info.clone();
        self.push_undo();
        let (vw, vh) = info.as_ref()
            .map(|i| (i.width as f32, i.height as f32)).unwrap_or((1.0, 1.0));
        let mut next_id = self.next_id;
        if run.label == "AB区间" || run.label == "框选帧起" {
            for (i, bs) in self.frames.iter_mut().enumerate() {
                if i < run.lo || i > run.hi { bs.clear(); }
            }
        }
        let changed = apply_correction_result(
            &mut self.frames, &res, run.lo, run.hi, run.anchor_frame,
            run.corrected, vw, vh, &mut next_id);
        self.next_id = next_id;
        // 范围内旧误报删除记录失效，异常按新框重算
        self.removed_fp.retain(|(fi, _)| *fi < run.lo || *fi > run.hi);
        self.fp_deleted_frames.retain(|fi| *fi < run.lo || *fi > run.hi);
        if self.removed_fp.is_empty() {
            self.delete_all_fp = false;
            self.fp_delete_applied = false;
        }
        self.selected = self.frames.get(run.anchor_frame)
            .and_then(|bs| primary_box_index(bs).map(|i| bs[i].id));
        self.phase = Phase::Recognized;
        self.phase_started = None;
        self.rec_paused = false;
        crate::log::log(&format!(
            "修正重识别完成: 区间{}-{} 实际改{changed}帧", run.lo, run.hi));
        self.status = format!(
            "已修正：{}（{}）第{}–{}帧重新识别，实际改{changed}帧（Ctrl+Z可撤销）。",
            run.label, run.dir, run.lo + 1, run.hi + 1);
        if self.direct_export {
            self.start_export();
        }
    }

    fn current_rec_params(&self) -> RecParams {
        RecParams {
            technique_idx: self.technique_idx,
            ocr_passes: if self.technique_idx == 0 { 0 } else { (self.passes_idx.min(4) + 1) as u32 },
            max_boxes_idx: self.max_boxes_idx,
            padding: self.padding,
            strength: self.strength,
            feather: self.feather,
            corner: self.corner,
            text: self.text.trim().to_string(),
        }
    }

    fn start_recognition(&mut self) {
        if self.recognized() && self.ab_range().is_none()
            && !params_changed(self.rec_params_snapshot.as_ref(), &self.current_rec_params())
        {
            self.status = "已识别完成，参数没变，不重新识别。改模式/OCR遍数/框数/框参数后可重新识别。".to_string();
            return;
        }
        if let Some(hint) = recognition_text_gate(self.technique_idx, &self.text) {
            self.status = hint.to_string();
            return;
        }
        let (Some(path), Some(anchor)) = (self.input_path.clone(), self.anchor_box_px()) else {
            self.status = "请先导入视频并拖框框住完整水印，再开始识别。".to_string();
            return;
        };
        let anchor_info = self.anchor_frame_and_rect();
        // 第一帧没框、在第30帧框：从30帧往后识别，之前帧不处理
        let range_plan = self.ab_range().map(|r| (r, "AB区间", "只识别AB"))
            .or_else(|| anchor_info.filter(|(f, _)| *f > 0).map(|(f, _)| ((f, self.total_frames.saturating_sub(1)), "框选帧起", "从框选帧往后")));
        if let Some(((lo, hi), run_label, run_dir)) = range_plan {
            let hi = hi.min(self.total_frames.saturating_sub(1));
            let (anchor_frame, corrected) = anchor_info.unwrap_or((lo, egui::Rect::NOTHING));
            if run_label == "框选帧起" { self.rec_start = Some(lo); }
            self.cancel.store(false, Ordering::Relaxed);
            { let mut r = self.rec_shared.lock().unwrap(); r.running = true; r.result = None; r.partial = None; r.progress = (0, hi + 1 - lo); }
            self.rec_partial_applied = self.total_frames;
            let shared = self.rec_shared.clone(); let cancel = self.cancel.clone();
            let text = self.text.trim().to_string();
            let technique = ["template", "hybrid", "ocr"][self.technique_idx.min(2)].to_string();
            let ocr_passes = if self.technique_idx == 0 { 0 } else { (self.passes_idx.min(4) + 1) as u32 };
            let max_boxes = (self.max_boxes_idx.min(4) + 1) as u32;
            let pause_file = pause_file_path(); let _ = std::fs::remove_file(&pause_file); self.rec_paused = false;
            std::thread::spawn(move || {
                let sp = shared.clone();
                let progress = move |done: usize, total: usize| { if let Ok(mut r) = sp.lock() { r.progress = (done, total); } };
                let result = recognize_range_with_options(&path, &text, anchor, lo, hi, anchor_frame, &technique, ocr_passes, max_boxes, Some(&pause_file), &progress, &cancel);
                if let Ok(mut r) = shared.lock() { r.running = false; r.result = Some(result); }
            });
            self.correction_run = Some(CorrectionRun { lo, hi, anchor_frame, corrected, label: run_label, dir: run_dir });
            self.rec_params_snapshot = Some(self.current_rec_params());
            crate::log::log(&format!("{run_label}识别: 第{lo}-{hi}帧 锚帧{anchor_frame}"));
            self.phase = Phase::Recognizing; self.phase_started = Some(Instant::now());
            self.status = format!("{run_label}识别中…第{}–{}帧 0/{} 帧", lo + 1, hi + 1, hi + 1 - lo);
            return;
        }
        self.cancel.store(false, Ordering::Relaxed);
        {
            let mut r = self.rec_shared.lock().unwrap();
            r.running = true;
            r.result = None;
            r.partial = None;
            r.progress = (0, self.total_frames.max(1));
        }
        self.rec_partial_applied = 0;
        let shared = self.rec_shared.clone();
        let cancel = self.cancel.clone();
        let text = self.text.trim().to_string();
        let total_hint = self.total_frames;
        let technique = ["template", "hybrid", "ocr"][self.technique_idx.min(2)].to_string();
        let ocr_passes = if self.technique_idx == 0 { 0 } else { (self.passes_idx.min(4) + 1) as u32 };
        let max_boxes = (self.max_boxes_idx.min(4) + 1) as u32;
        let pause_file = pause_file_path();
        let _ = std::fs::remove_file(&pause_file);
        self.rec_paused = false;
        std::thread::spawn(move || {
            let sp = shared.clone();
            let progress = move |done: usize, total: usize| {
                if let Ok(mut r) = sp.lock() {
                    r.progress = (done, total);
                }
            };
            // 增量已识别结果进共享区，GUI 合并进预览：暂停后拖进度条
            // 即可逐帧看已识别部分的框，暂停不清空已识别结果
            let sp2 = shared.clone();
            let on_partial = move |partial: RecognitionResult| {
                if let Ok(mut r) = sp2.lock() {
                    r.partial = Some(partial);
                }
            };
            let result = recognize_video_with_options(&path, &text, anchor, total_hint, &technique, ocr_passes, max_boxes, Some(&pause_file), &progress, &on_partial, &cancel);
            if let Ok(mut r) = shared.lock() {
                r.running = false;
                r.result = Some(result);
            }
        });
        self.rec_params_snapshot = Some(self.current_rec_params());
        crate::log::log(&format!("开始识别: 技术={} OCR遍数={} 文字={:?} 锚框={:.0},{:.0},{:.0},{:.0} 总帧={}", ["template","hybrid","ocr"][self.technique_idx.min(2)], if self.technique_idx==0 {0} else {self.passes_idx.min(4)+1}, self.text.trim(), anchor.x, anchor.y, anchor.w, anchor.h, self.total_frames));
        self.phase = Phase::Recognizing;
        self.phase_started = Some(Instant::now());
        self.status = "识别中…逐帧全画面识别 0 帧".to_string();
    }

    fn poll_recognition(&mut self) {
        let (progress, taken, partial) = {
            let Ok(mut r) = self.rec_shared.lock() else { return };
            (r.progress, r.result.take(), r.partial.take())
        };
        // 增量已识别帧合并进预览（含暂停期间刚落盘的部分）；
        // 只追加新帧，暂停预览的框不被冲掉，暂停不清空已识别结果
        if self.phase == Phase::Recognizing && self.correction_run.is_none() {
            if let Some(partial) = partial {
                if partial.frames.len() > self.rec_partial_applied {
                    let (vw, vh) = self
                        .info
                        .as_ref()
                        .map(|i| (i.width as f32, i.height as f32))
                        .unwrap_or((1.0, 1.0));
                    let locked = self.anchor_box_px().map(|a| (a.w / vw, a.h / vh));
                    let mut next_id = self.next_id;
                    self.rec_partial_applied = merge_partial_frames(
                        &mut self.frames,
                        self.rec_partial_applied,
                        &partial,
                        vw,
                        vh,
                        locked,
                        &mut next_id,
                    );
                    self.next_id = next_id;
                }
            }
        }
        if self.phase == Phase::Recognizing && taken.is_none() {
            self.status = if let Some(run) = &self.correction_run {
                format!(
                    "修正识别中…{}（{}）第{}–{}帧重新识别 {}/{} 帧",
                    run.label, run.dir, run.lo + 1, run.hi + 1,
                    progress.0.min(progress.1), progress.1)
            } else if self.rec_paused {
                format!(
                    "识别已暂停（已识别 {}/{} 帧）：可拖进度条/逐帧预览已识别框，点继续识别恢复。",
                    progress.0, progress.1
                )
            } else {
                format!(
                    "识别中…逐帧全画面识别 {}/{} 帧（已识别帧可拖进度条预览框）",
                    progress.0, progress.1
                )
            };
        }
        if let Some(result) = taken {
            match result {
                Ok(res) => match self.correction_run.take() {
                    Some(run) => self.finish_correction_result(res, run),
                    None => self.finish_recognition_result(res),
                },
                Err(e) => {
                    crate::log::log(&format!("识别失败: {e}"));
                    // 修正失败恢复已识别状态，旧框不动
                    self.phase = if self.correction_run.take().is_some() {
                        Phase::Recognized
                    } else {
                        Phase::Idle
                    };
                    self.phase_started = None;
                    self.rec_paused = false;
                    self.status = e;
                }
            }
        }
    }

    fn finish_recognition_result(&mut self, res: RecognitionResult) {
        let info = self.info.clone();
        self.push_undo();
        let total = res.frames.len().max(1);
        self.total_frames = total;
        self.current_frame = self.current_frame.min(total - 1);
        let (vw, vh) = info
            .as_ref()
            .map(|i| (i.width as f32, i.height as f32))
            .unwrap_or((1.0, 1.0));
        // 框大小以用户框选为准全局锁定：候选只取位置，大小统一锚框
        let locked = self.anchor_box_px().map(|a| (a.w / vw, a.h / vh));
        let mut frames: Vec<Vec<EditBox>> = Vec::with_capacity(total);
        for cands in &res.frames {
            let mut boxes = Vec::new();
            for c in cands {
                let id = self.alloc_id();
                boxes.push(EditBox {
                    id,
                    rect: {
                        let (lw, lh) = locked.unwrap_or((c.rect.w / vw, c.rect.h / vh));
                        egui::Rect::from_min_size(
                            egui::pos2(c.rect.x / vw, c.rect.y / vh),
                            egui::vec2(lw, lh),
                        )
                    },
                    kind: if c.suspected {
                        BoxKind::FalsePositive
                    } else {
                        BoxKind::Watermark
                    },
                });
            }
            frames.push(boxes);
        }
        self.frames = frames;
        self.rec_start = None;
        self.delete_all_fp = false;
        self.fp_delete_applied = false;
        self.removed_fp.clear();
        self.fp_deleted_frames.clear();
        self.selected = None;
        self.demo_summary = None;
        self.phase = Phase::Recognized;
        self.phase_started = None;
        self.rec_paused = false;
        self.rec_partial_applied = total;
        let (boxed, fp, unrec) = self.summary();
        self.status = format!(
            "识别完成：已框到 {boxed}/{} 帧，疑似误报 {fp} 帧，未识别 {unrec} 帧。拖动进度条逐帧检查。",
            self.total_frames
        );
        if self.direct_export {
            self.start_export();
        }
    }

    fn finish_recognition(&mut self) {
        // 演示数据：以当前锚框铺满逐帧框走状态机（真实视频走识别子进程）。
        let anchor = self
            .current_boxes()
            .iter()
            .find(|b| b.kind != BoxKind::FalsePositive)
            .map(|b| b.rect);
        self.push_undo();
        if let Some(rect) = anchor {
            for i in 0..self.frames.len() {
                if !self.frames[i].iter().any(|b| b.kind != BoxKind::FalsePositive) {
                    let id = self.alloc_id();
                    self.frames[i].push(EditBox { id, rect, kind: BoxKind::Watermark });
                }
            }
        }
        self.phase = Phase::Recognized;
        self.phase_started = None;
        self.rec_params_snapshot = Some(self.current_rec_params());
        let (boxed, fp, unrec) = self.summary();
        self.status = format!(
            "识别完成：已框到 {boxed}/{} 帧，疑似误报 {fp} 帧，未识别 {unrec} 帧。拖动进度条逐帧检查。",
            self.total_frames
        );
        if self.direct_export {
            self.start_export();
        }
    }

    fn start_export(&mut self) {
        let (_, _, unrec) = self.summary();
        if unrec > 0 && !self.direct_export {
            self.status = format!("还有 {unrec} 帧未识别（红色），处理完才能导出。");
            return;
        }
        if !self.demo {
            let (Some(path), Some(info)) = (self.input_path.clone(), self.info.clone()) else {
                self.status = "请先导入视频并完成识别，再导出。".to_string();
                return;
            };
            // 用户删改后的最终框（归一化 -> 像素），逐帧多框
            let frame_boxes: Vec<Vec<ImgRect>> = self
                .frames
                .iter()
                .map(|boxes| {
                    boxes
                        .iter()
                        .map(|b| {
                            ImgRect::new(
                                b.rect.left() * info.width as f32,
                                b.rect.top() * info.height as f32,
                                b.rect.width() * info.width as f32,
                                b.rect.height() * info.height as f32,
                            )
                        })
                        .collect()
                })
                .collect();
            if frame_boxes.iter().all(|b| b.is_empty()) {
                self.status = "还没有任何框：请先识别或手动补框，再导出。".to_string();
                return;
            }
            let out_dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
            let opts = ExportOptions {
                input: path,
                output: out_dir.join(&self.output_name),
                frame_boxes,
                padding: self.padding,
                blur_radius: self.strength.round().max(1.0) as u32,
                feather: self.feather,
                corner: self.corner,
                codec: if self.codec_idx == 1 { VideoCodec::H265 } else { VideoCodec::H264 },
                bitrate: if self.bitrate_idx == 1 {
                    BitrateMode::fixed_quality()
                } else {
                    BitrateMode::FollowSource
                },
                ab_range: self.effective_range().map(|(a, b)| (a as u64, b as u64)),
                export_ab_only: self.export_ab_only && self.ab_range().is_some(),
            };
            self.cancel.store(false, Ordering::Relaxed);
            {
                let mut sh = self.shared.lock().unwrap();
                sh.running = true;
                sh.result = None;
                sh.progress = (0, 1);
            }
            let shared = self.shared.clone();
            let cancel = self.cancel.clone();
            std::thread::spawn(move || {
                let sp = shared.clone();
                let progress = move |done: u64, total: u64| {
                    if let Ok(mut sh) = sp.lock() {
                        sh.progress = (done, total);
                    }
                };
                let result = export_with_boxes(&opts, &progress, &cancel).map_err(|e| match e {
                    ProcessError::Cancelled => "已取消，半成品已删除。".to_string(),
                    ProcessError::Message(m) => m,
                });
                if let Ok(mut sh) = shared.lock() {
                    sh.running = false;
                    sh.result = Some(result);
                }
            });
            self.phase = Phase::Exporting;
            self.status = "导出中…".to_string();
            return;
        }
        self.phase = Phase::Exporting;
        self.phase_started = Some(Instant::now());
        self.status = "导出中…（演示数据，不生成文件）".to_string();
    }

    fn poll_export(&mut self) {
        let mut taken = None;
        if let Ok(mut s) = self.shared.lock() {
            if s.result.is_some() {
                taken = s.result.take();
            }
        }
        if let Some(result) = taken {
            self.phase = Phase::Done;
            match result {
                Ok(report) => {
                    let rate = match report.bitrate {
                        BitrateMode::FixedQuality { crf } => {
                            format!("，{} 固定质量 CRF{}", report.codec.label(), crf)
                        }
                        BitrateMode::FollowSource => report
                            .target_bitrate_bps
                            .map(|b| {
                                format!(
                                    "，{} 动态码率对齐源 {:.1} Mb/s",
                                    report.codec.label(),
                                    b as f64 / 1e6
                                )
                            })
                            .unwrap_or_else(|| {
                                format!("，{} 源码率探不到退回 CRF18", report.codec.label())
                            }),
                    };
                    self.status = format!(
                        "导出完成：{}（总帧 {}，模糊 {} 帧{}）",
                        report.output.display(),
                        report.total_frames,
                        report.blurred_frames,
                        rate
                    );
                }
                Err(e) => self.status = e,
            }
        }
    }

    fn tick_phases(&mut self, ctx: &egui::Context) {
        match self.phase {
            Phase::Recognizing => {
                ctx.request_repaint();
                if self.demo
                    && self.phase_started.map(|t| t.elapsed().as_secs_f32() > 1.2).unwrap_or(false)
                {
                    self.finish_recognition();
                }
            }
            Phase::Exporting if self.demo => {
                ctx.request_repaint();
                if self.phase_started.map(|t| t.elapsed().as_secs_f32() > 1.2).unwrap_or(false) {
                    self.phase = Phase::Done;
                    self.phase_started = None;
                    self.status = format!("导出完成（演示）：{}", self.output_name);
                }
            }
            Phase::Exporting => {
                ctx.request_repaint();
                if let Ok(sh) = self.shared.lock() {
                    if sh.running {
                        self.status =
                            format!("导出中… {}/{} 帧", sh.progress.0, sh.progress.1);
                    }
                }
            }
            _ => {}
        }
        if self.playing {
            ctx.request_repaint();
            if self.total_frames == 0 {
                self.pause_playing();
            } else if self.play_anchor.is_none() {
                // 缓冲中：等当前帧精确显示后起时钟
                if self.displayed_frame == Some(self.current_frame) {
                    self.play_anchor = Some((Instant::now(), self.current_frame as f64));
                }
            } else {
                // 按墙钟位置推进：解码/渲染跟不上时跳帧追赶，速度不打折
                let pos = self.play_position();
                if pos >= (self.total_frames - 1) as f64 {
                    self.current_frame = self.total_frames - 1;
                    self.selected = None;
                    self.preview.request(self.current_frame);
                    self.pause_playing();
                } else {
                    let frame = pos.floor().max(0.0) as usize;
                    if frame != self.current_frame {
                        self.current_frame = frame;
                        self.selected = None;
                        self.preview.request(frame);
                    }
                }
            }
        }
    }
}

fn window_config_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("window.cfg");
        }
    }
    std::env::temp_dir().join("watermark-window.cfg")
}

fn save_window_rect(rect: egui::Rect) {
    let _ = std::fs::write(
        window_config_path(),
        format!("{:.0} {:.0} {:.0} {:.0}", rect.left(), rect.top(), rect.width(), rect.height()),
    );
}

fn load_window_rect() -> Option<egui::Rect> {
    let text = std::fs::read_to_string(window_config_path()).ok()?;
    let nums: Vec<f32> = text.split_whitespace().filter_map(|v| v.parse().ok()).collect();
    if nums.len() == 4 && nums[2] >= 800.0 && nums[3] >= 500.0 {
        Some(egui::Rect::from_min_size(
            egui::pos2(nums[0], nums[1]),
            egui::vec2(nums[2], nums[3]),
        ))
    } else {
        None
    }
}

pub fn run() -> Result<(), String> {
    // 首次打开按设计尺寸 80%（逻辑像素，系统 125% 缩放下不占满屏）；之后恢复上次大小位置
    let mut viewport = egui::ViewportBuilder::default()
        .with_icon(std::sync::Arc::new(egui::IconData {
            rgba: include_bytes!("../../assets/app-icon-128.rgba").to_vec(),
            width: 128,
            height: 128,
        }))
        .with_inner_size([DESIGN_W * 0.8, DESIGN_H * 0.8])
        .with_min_inner_size([1100.0, 620.0])
        .with_title(concat!("视频水印跟踪区域模糊 v", env!("CARGO_PKG_VERSION")));
    if let Ok(size) = std::env::var("WATERMARK_WINDOW_SIZE") {
        let nums: Vec<f32> = size.split('x').filter_map(|v| v.parse().ok()).collect();
        if nums.len() == 2 {
            viewport = viewport.with_inner_size([nums[0], nums[1]]);
        }
    } else if let Some(rect) = load_window_rect() {
        viewport = viewport
            .with_inner_size([rect.width(), rect.height()])
            .with_position([rect.left(), rect.top()]);
    }
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        concat!("视频水印跟踪区域模糊 v", env!("CARGO_PKG_VERSION")),
        options,
        Box::new(|cc| {
            install_cjk_font(&cc.egui_ctx);
            let mut app = App::default();
            if let Ok(video) = std::env::var("WATERMARK_UI_VIDEO") {
                app.load_video(std::path::PathBuf::from(video));
                if let Ok(frame) = std::env::var("WATERMARK_UI_FRAME") {
                    if let Ok(frame) = frame.parse::<usize>() {
                        app.goto_frame(frame);
                    }
                }
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|e| e.to_string())
}

fn install_cjk_font(ctx: &egui::Context) {
    let candidates = [
        "C:\\Windows\\Fonts\\msyh.ttc",
        "C:\\Windows\\Fonts\\msyh.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ];
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert("cjk".to_string(), egui::FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "cjk".to_string());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("cjk".to_string());
            ctx.set_fonts(fonts);
            return;
        }
    }
}

// ---------- 布局变换（设计坐标 1720x940 -> 窗口坐标） ----------
#[derive(Clone, Copy)]
struct Layout {
    sx: f32,
    sy: f32,
    offset: egui::Vec2,
}
impl Layout {
    // 横纵分别缩放填满窗口：任意窗口大小无黑边；文字按较小比例防溢出
    fn yy(&self, y: f32) -> f32 { if y >= 60.0 { y - 24.0 } else { y * 0.66 } }
    fn r(&self, x: f32, y: f32, x2: f32, y2: f32) -> egui::Rect {
        egui::Rect::from_min_max(
            egui::pos2(x * self.sx + self.offset.x, self.yy(y) * self.sy + self.offset.y),
            egui::pos2(x2 * self.sx + self.offset.x, self.yy(y2) * self.sy + self.offset.y),
        )
    }
    fn p(&self, x: f32, y: f32) -> egui::Pos2 {
        egui::pos2(x * self.sx + self.offset.x, self.yy(y) * self.sy + self.offset.y)
    }
    fn f(&self, size: f32) -> egui::FontId {
        egui::FontId::proportional(size * self.sx.min(self.sy))
    }
    fn v(&self, v: f32) -> f32 {
        v * self.sx.min(self.sy)
    }
    fn scale(&self) -> f32 {
        self.sx.min(self.sy)
    }
}

fn text(painter: &egui::Painter, l: Layout, x: f32, y: f32, s: &str, size: f32, color: egui::Color32) {
    painter.text(l.p(x, y), egui::Align2::LEFT_TOP, s, l.f(size), color);
}

fn panel(painter: &egui::Painter, l: Layout, rect: egui::Rect, pal: &Palette) {
    painter.rect_filled(rect, l.v(10.0), pal.panel);
    painter.rect_stroke(rect, l.v(10.0), egui::Stroke::new(1.0_f32, pal.panel_border), egui::StrokeKind::Inside);
}

fn dashed_rect(painter: &egui::Painter, rect: egui::Rect, color: egui::Color32, width: f32) {
    let dash = 7.0;
    let gap = 5.0;
    let corners = [
        (rect.left_top(), rect.right_top()),
        (rect.right_top(), rect.right_bottom()),
        (rect.right_bottom(), rect.left_bottom()),
        (rect.left_bottom(), rect.left_top()),
    ];
    for (a, b) in corners {
        let len = (b - a).length();
        if len <= 0.0 {
            continue;
        }
        let dir = (b - a) / len;
        let mut t = 0.0;
        while t < len {
            let end = (t + dash).min(len);
            painter.line_segment([a + dir * t, a + dir * end], egui::Stroke::new(width, color));
            t += dash + gap;
        }
    }
}

impl App {
    fn button(
        &self,
        ui: &mut egui::Ui,
        l: Layout,
        id: &str,
        rect: egui::Rect,
        label: &str,
        fill: egui::Color32,
        fg: egui::Color32,
        size: f32,
        enabled: bool,
    ) -> bool {
        let resp = ui.interact(rect, egui::Id::new(id), egui::Sense::click());
        let painter = ui.painter();
        let fill = if !enabled {
            fill.gamma_multiply(0.45)
        } else if resp.hovered() {
            fill.gamma_multiply(1.15)
        } else {
            fill
        };
        painter.rect_filled(rect, l.v(6.0), fill);
        painter.text(rect.center(), egui::Align2::CENTER_CENTER, label, l.f(size), fg);
        enabled && resp.clicked()
    }

    fn checkbox(
        &self,
        ui: &mut egui::Ui,
        l: Layout,
        id: &str,
        x: f32,
        y: f32,
        label: &str,
        checked: bool,
        color: egui::Color32,
        pal: &Palette,
    ) -> bool {
        let box_rect = l.r(x, y, x + 20.0, y + 20.0);
        let label_w = label.chars().count() as f32 * 15.0;
        let hit = l.r(x, y - 2.0, x + 28.0 + label_w, y + 24.0);
        let resp = ui.interact(hit, egui::Id::new(id), egui::Sense::click());
        let painter = ui.painter();
        painter.rect_filled(box_rect, l.v(4.0), pal.input_bg);
        painter.rect_stroke(box_rect, l.v(4.0), egui::Stroke::new(2.0_f32, color), egui::StrokeKind::Inside);
        if checked {
            // 自绘勾选符号，不依赖字体字形（避免缺字方框）
            let c = box_rect.center();
            let u = l.v(1.0);
            painter.line_segment(
                [egui::pos2(c.x - 5.0 * u, c.y), egui::pos2(c.x - 1.5 * u, c.y + 4.0 * u)],
                egui::Stroke::new(2.0_f32, color),
            );
            painter.line_segment(
                [egui::pos2(c.x - 1.5 * u, c.y + 4.0 * u), egui::pos2(c.x + 5.5 * u, c.y - 4.5 * u)],
                egui::Stroke::new(2.0_f32, color),
            );
        }
        text(painter, l, x + 28.0, y + 1.0, label, 15.0, color);
        resp.clicked()
    }

    /// 返回 (值是否变化, 是否正在拖动/按下)。拖动状态供预览画参数
    /// 参考线：纯色背景上真实模糊看不见，参考线保证拖动全程可见。
    fn slider_row(
        &mut self,
        ui: &mut egui::Ui,
        l: Layout,
        pal: &Palette,
        y: f32,
        label: &str,
        value: &mut f32,
        range: std::ops::RangeInclusive<f32>,
        suffix: &str,
    ) -> (bool, bool) {
        let painter = ui.painter().clone();
        text(&painter, l, 36.0, y, label, 15.0, pal.text);
        let value_text = format!("{:.0}{suffix}", *value);
        let vw = value_text.len() as f32 * 8.0;
        text(&painter, l, 336.0 - vw, y, &value_text, 13.0, pal.muted);
        let rect = l.r(36.0, y + 20.0, 336.0, y + 42.0);
        let mut changed = false;
        let mut active = false;
        ui.scope(|ui| {
            ui.visuals_mut().widgets.inactive.bg_fill = pal.slider_rail;
            ui.visuals_mut().widgets.hovered.bg_fill = pal.slider_rail;
            ui.visuals_mut().widgets.active.bg_fill = pal.blue;
            ui.visuals_mut().selection.bg_fill = pal.blue;
            ui.spacing_mut().slider_width = rect.width();
            let resp = ui.put(
                rect,
                egui::Slider::new(value, range).show_value(false).trailing_fill(true),
            );
            changed = resp.changed();
            active = resp.dragged() || resp.is_pointer_button_down_on();
        });
        (changed, active || changed)
    }

    fn text_input(&self, ui: &mut egui::Ui, l: Layout, pal: &Palette, rect: egui::Rect, value: &mut String, size: f32) {
        ui.scope(|ui| {
            ui.visuals_mut().extreme_bg_color = pal.input_bg;
            ui.visuals_mut().widgets.inactive.bg_stroke = egui::Stroke::new(1.0_f32, pal.panel_border);
            ui.visuals_mut().widgets.hovered.bg_stroke = egui::Stroke::new(1.0_f32, pal.muted);
            ui.visuals_mut().widgets.active.bg_stroke = egui::Stroke::new(1.5_f32, pal.green);
            ui.visuals_mut().override_text_color = Some(pal.text);
            ui.put(
                rect,
                egui::TextEdit::singleline(value)
                    .font(l.f(size))
                    .margin(egui::Margin::symmetric(l.v(10.0) as i8, l.v(6.0) as i8)),
            );
        });
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.frame_counter += 1;
        if self.frame_counter % 30 == 0 {
            if let Some(rect) = ctx.input(|i| i.viewport().outer_rect) {
                if self.last_window_rect != Some(rect) {
                    self.last_window_rect = Some(rect);
                    save_window_rect(rect);
                }
            }
        }
        self.persist_settings_if_changed();
        self.poll_export();
        self.poll_recognition();
        self.poll_first_frame_ocr();
        // 拖放加载：任意位置拖入视频文件（此前完全没处理 dropped_files，拖入无效果）
        let dropped: Vec<std::path::PathBuf> = ctx.input(|i| {
            i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect()
        });
        if let Some(path) = dropped.into_iter().next() {
            crate::log::log(&format!("拖入文件: {}", path.display()));
            let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            if ["mp4", "mkv", "mov", "avi", "webm", "flv"].contains(&ext.as_str()) {
                self.load_video(path);
            } else {
                self.status = format!("拖入的不是支持的视频格式（.{ext}），请拖入 mp4/mkv/mov 等视频。");
                crate::log::log(&self.status.clone());
            }
        }
        self.tick_phases(ctx);
        let pal = palette(self.dark);
        let mut visuals = if self.dark { egui::Visuals::dark() } else { egui::Visuals::light() };
        visuals.panel_fill = pal.bg;
        visuals.window_fill = pal.bg;
        visuals.override_text_color = Some(pal.text);
        ctx.set_visuals(visuals);

        // 截图自检（Xvfb 比对草稿用）
        if let Some(path) = self.screenshot_path.clone() {
            ctx.request_repaint();
            if !self.screenshot_sent
                && self.frame_counter >= 12
                && (self.input_path.is_none() || self.displayed_frame.is_some() || self.frame_counter > 900)
            {
                self.screenshot_sent = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::default()));
            }
            let events = ctx.input(|i| i.events.clone());
            for ev in events {
                if let egui::Event::Screenshot { image, .. } = ev {
                    let [w, h] = image.size;
                    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
                    for px in &image.pixels {
                        ppm.extend_from_slice(&[px.r(), px.g(), px.b()]);
                    }
                    let _ = std::fs::write(&path, ppm);
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }

        // 快捷键
        let (undo_key, redo_key, delete_key) = ctx.input(|i| {
            let ctrl = i.modifiers.ctrl || i.modifiers.command;
            (
                ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z),
                (ctrl && i.modifiers.shift && i.key_pressed(egui::Key::Z))
                    || (ctrl && i.key_pressed(egui::Key::Y)),
                i.key_pressed(egui::Key::Delete) || i.key_pressed(egui::Key::Backspace),
            )
        });
        self.handle_keyboard(ctx);
        let typing = ctx.memory(|m| m.focused().is_some());
        if !typing {
            if redo_key {
                self.redo();
            } else if undo_key {
                self.undo();
            } else if delete_key {
                if let Some(id) = self.selected {
                    self.delete_box(id);
                }
            }
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::new().fill(pal.bg))
            .show(ctx, |ui| {
                let avail = ui.max_rect();
                ui.painter().rect_filled(avail, 0.0, pal.bg);
                let l = Layout {
                    sx: avail.width() / DESIGN_W,
                    sy: avail.height() / DESIGN_H,
                    offset: avail.min.to_vec2(),
                };
                let painter = ui.painter().clone();

                // ---- 标题栏 ----
                text(&painter, l, 16.0, 13.0, concat!("视频水印跟踪区域模糊 v", env!("CARGO_PKG_VERSION")), 19.0, pal.text);
                if !self.status.is_empty() {
                    let max_chars = 58;
                    let s: String = self.status.chars().take(max_chars).collect();
                    text(&painter, l, 430.0, 17.0, &s, 13.0, pal.muted);
                }
                // 主题切换小胶囊（右上角，太阳/月亮）
                let toggle = l.r(1548.0, 14.0, 1612.0, 38.0);
                let resp = ui.interact(toggle, egui::Id::new("theme_toggle"), egui::Sense::click());
                painter.rect_filled(toggle, l.v(12.0), pal.btn);
                painter.rect_stroke(toggle, l.v(12.0), egui::Stroke::new(1.0_f32, pal.muted), egui::StrokeKind::Inside);
                let sun_c = l.p(1562.0, 26.0);
                let moon_c = l.p(1595.0, 26.0);
                if self.dark {
                    painter.circle_filled(sun_c, l.v(8.0), egui::Color32::from_rgb(245, 200, 80));
                    painter.circle_stroke(moon_c, l.v(7.0), egui::Stroke::new(2.0_f32, pal.muted));
                } else {
                    painter.circle_stroke(sun_c, l.v(7.0), egui::Stroke::new(2.0_f32, pal.muted));
                    painter.circle_filled(moon_c, l.v(8.0), egui::Color32::from_rgb(90, 110, 180));
                }
                if resp.clicked() {
                    self.dark = !self.dark;
                }
                resp.on_hover_text(if self.dark { "切换到白天主题" } else { "切换到黑夜主题" });

                self.draw_left(ui, l, &pal);
                self.draw_center(ui, l, &pal, ctx);
                self.draw_right(ui, l, &pal);
                self.draw_dropdown_overlay(ui, l, &pal);
                // 拖文件悬停提示（任意位置）
                if ui.ctx().input(|i| !i.raw.hovered_files.is_empty()) {
                    painter.rect_filled(avail, 0.0, egui::Color32::from_black_alpha(120));
                    painter.text(avail.center(), egui::Align2::CENTER_CENTER,
                        "松手加载视频", l.f(32.0), egui::Color32::WHITE);
                }
            });
    }
}

impl App {
    /// 下拉框（收起态）：返回是否点击。展开选项由 draw_dropdown_overlay 统一绘制。
    fn dropdown(
        &self,
        ui: &mut egui::Ui,
        l: Layout,
        pal: &Palette,
        id: usize,
        rect: egui::Rect,
        value: &str,
    ) -> bool {
        self.dropdown_enabled(ui, l, pal, id, rect, value, true)
    }
    fn dropdown_enabled(
        &self,
        ui: &mut egui::Ui,
        l: Layout,
        pal: &Palette,
        id: usize,
        rect: egui::Rect,
        value: &str,
        enabled: bool,
    ) -> bool {
        let painter = ui.painter();
        painter.rect_filled(rect, l.v(5.0), if enabled { pal.input_bg } else { pal.btn.gamma_multiply(0.5) });
        painter.rect_stroke(rect, l.v(5.0), egui::Stroke::new(1.0_f32, pal.panel_border), egui::StrokeKind::Inside);
        painter.text(
            egui::pos2(rect.left() + l.v(10.0), rect.center().y),
            egui::Align2::LEFT_CENTER,
            value,
            l.f(13.0),
            if enabled { pal.text } else { pal.muted },
        );
        let cx = rect.right() - l.v(16.0);
        let cy = rect.center().y;
        painter.add(egui::Shape::convex_polygon(
            vec![
                egui::pos2(cx - l.v(6.0), cy - l.v(3.0)),
                egui::pos2(cx + l.v(6.0), cy - l.v(3.0)),
                egui::pos2(cx, cy + l.v(4.0)),
            ],
            pal.muted,
            egui::Stroke::NONE,
        ));
        enabled && ui.interact(rect, egui::Id::new(("dropdown", id)), egui::Sense::click()).clicked()
    }

    fn draw_dropdown_overlay(&mut self, ui: &mut egui::Ui, l: Layout, pal: &Palette) {
        let Some(open) = self.open_dropdown else { return };
        // (框x, 框y, 展开宽, 选项, 当前下标)，下标 = 控件 id：
        // 0识别技术 1OCR遍数 2封装 3编码 4码率 5每帧框数 6修正范围 7修正方向 8预览倍速
        let specs: [(f32, f32, f32, &[&str], usize); 9] = [
            (36.0, 318.0, 230.0, &["纯模板跟踪", "混合（模板+OCR纠偏）", "纯OCR文字识别"], self.technique_idx),
            (188.0, 318.0, 72.0, &["1 遍", "2 遍", "3 遍", "4 遍", "5 遍"], self.passes_idx),
            (36.0, 558.0, 92.0, &["MP4", "MKV", "MOV"], self.format_idx),
            (140.0, 558.0, 92.0, &["H.264", "H.265"], self.codec_idx),
            (244.0, 558.0, 92.0, &["跟随源", "固定质量"], self.bitrate_idx),
            (268.0, 318.0, 68.0, &["1 框", "2 框", "3 框", "4 框", "5 框"], self.max_boxes_idx),
            (1372.0, 250.0, 148.0, &PROPAGATE_RANGE_LABELS, self.propagate_idx),
            (1532.0, 250.0, 152.0, &PROPAGATE_DIR_LABELS, self.propagate_dir_idx),
            (1196.0, 852.0, 120.0, &SPEED_LABELS, self.speed_idx),
        ];
        let (x, y, w, options, current) = specs[open.min(8)];
        let painter = ui.painter().clone();
        let h = options.len() as f32 * 34.0;
        // 靠近底部（如预览倍速）向上展开，不出窗口
        let top = if y + 36.0 + h > 896.0 { y - h } else { y + 36.0 };
        let rect = l.r(x, top, x + w, top + h);
        painter.rect_filled(rect, l.v(6.0), pal.panel);
        painter.rect_stroke(rect, l.v(6.0), egui::Stroke::new(1.5_f32, pal.blue), egui::StrokeKind::Inside);
        for (i, opt) in options.iter().enumerate() {
            let oy = top + i as f32 * 34.0;
            let orect = l.r(x, oy, x + w, oy + 34.0);
            if i == current {
                painter.rect_filled(orect, l.v(4.0), pal.green);
            }
            painter.text(
                egui::pos2(orect.left() + l.v(10.0), orect.center().y),
                egui::Align2::LEFT_CENTER,
                *opt,
                l.f(13.0),
                if i == current { pal.green_text } else { pal.text },
            );
            if ui.interact(orect, egui::Id::new(("dropdown_opt", open, i)), egui::Sense::click()).clicked() {
                match open {
                    0 => {
                        self.technique_idx = i;
                        
                        if i != 0 {
                            warmup_ocr();
                        }
                    }
                    1 => self.passes_idx = i,
                    2 => {
                        self.format_idx = i;
                        if let Some((stem, _)) = self.output_name.clone().rsplit_once('.') {
                            self.output_name = format!("{stem}.{}", self.format_ext());
                        }
                    }
                    3 => self.codec_idx = i,
                    4 => self.bitrate_idx = i,
                    5 => self.max_boxes_idx = i,
                    6 => self.propagate_idx = i,
                    7 => self.propagate_dir_idx = i,
                    _ => self.set_speed_idx(i),
                }
                self.open_dropdown = None;
            }
        }
    }

    fn draw_left(&mut self, ui: &mut egui::Ui, l: Layout, pal: &Palette) {
        let painter = ui.painter().clone();
        panel(&painter, l, l.r(16.0, 68.0, 356.0, 924.0), pal);

        text(&painter, l, 36.0, 84.0, "视频文件", 15.0, pal.text);
        let mut name = self.input_name.clone();
        self.text_input(ui, l, pal, l.r(36.0, 108.0, 336.0, 144.0), &mut name, 14.0);
        if name != self.input_name {
            self.input_name = name;
        }
        if self.button(ui, l, "pick", l.r(36.0, 158.0, 150.0, 194.0), "选择视频", pal.btn, pal.btn_text, 15.0, true) {
            self.pick_video();
        }
        if self.button(ui, l, "clear_video", l.r(158.0, 158.0, 242.0, 194.0), "清除视频", pal.btn, pal.btn_text, 15.0, self.input_path.is_some()) {
            self.clear_video();
        }
        // 视频信息放不下时两行：上一行分辨率，下一行大小，不溢出面板
        if let Some((res, size)) = self.video_meta.clone().split_once('·') {
            text(&painter, l, 250.0, 156.0, res.trim(), 12.0, pal.muted);
            text(&painter, l, 250.0, 174.0, size.trim(), 12.0, pal.muted);
        } else {
            text(&painter, l, 250.0, 166.0, &self.video_meta.clone(), 13.0, pal.muted);
        }

        text(&painter, l, 36.0, 208.0, "水印文字（首帧自动识别，可修改）", 15.0, pal.text);
        let mut txt = self.text.clone();
        self.text_input(ui, l, pal, l.r(36.0, 232.0, 224.0, 272.0), &mut txt, 16.0);
        self.text = txt;
        // 水印输入框绿描边（草稿）
        painter.rect_stroke(
            l.r(36.0, 232.0, 224.0, 272.0),
            l.v(5.0),
            egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(80, 220, 140)),
            egui::StrokeKind::Outside,
        );
        if self.button(ui, l, "first_frame", l.r(236.0, 232.0, 336.0, 272.0), "首帧识别", pal.green, pal.green_text, 15.0, true) {
            self.start_first_frame_ocr();
        }
        text(&painter, l, 36.0, 282.0, &self.first_frame_hint.clone(), 13.0, egui::Color32::from_rgb(80, 200, 130));

        text(&painter, l, 36.0, 298.0, "识别技术", 14.0, pal.text);
        text(&painter, l, 188.0, 298.0, "OCR遍数", 14.0, pal.text);
        text(&painter, l, 268.0, 298.0, "每帧框数", 14.0, pal.text);
        let techniques = ["纯模板", "混合", "纯OCR"];
        if self.dropdown(ui, l, pal, 0, l.r(36.0, 318.0, 180.0, 352.0), techniques[self.technique_idx.min(2)]) {
            self.open_dropdown = if self.open_dropdown == Some(0) { None } else { Some(0) };
        }
        let passes = ["1 遍", "2 遍", "3 遍", "4 遍", "5 遍"];
        let pure_template = self.technique_idx == 0;
        let passes_value = if pure_template { "0遍关" } else { passes[self.passes_idx.min(4)] };
        if self.dropdown_enabled(ui, l, pal, 1, l.r(188.0, 318.0, 260.0, 352.0), passes_value, !pure_template) {
            self.open_dropdown = if self.open_dropdown == Some(1) { None } else { Some(1) };
        }
        let maxb = ["1 框", "2 框", "3 框", "4 框", "5 框"];
        if self.dropdown(ui, l, pal, 5, l.r(268.0, 318.0, 336.0, 352.0), maxb[self.max_boxes_idx.min(4)]) {
            self.open_dropdown = if self.open_dropdown == Some(5) { None } else { Some(5) };
        }

        // 四个模糊滑杆：只有首帧拖动/调整中 draw_center 同帧按新值
        // 实时显现真实模糊+参考线（draw_left 在 draw_center 之前执行），
        // 松手恢复清晰；其他帧拖滑杆也不加模糊、只看框。
        self.blur_slider_active = None;
        let mut v = self.padding;
        let (changed, active) = self.slider_row(ui, l, pal, 362.0, "模糊边距", &mut v, 0.0..=30.0, " px");
        if changed {
            self.padding = v;
        }
        if active {
            self.blur_slider_active = Some(0);
        }
        let mut v = self.strength;
        let (changed, active) = self.slider_row(ui, l, pal, 406.0, "模糊强度", &mut v, 1.0..=40.0, "");
        if changed {
            self.strength = v;
        }
        if active {
            self.blur_slider_active = Some(1);
        }
        let mut v = self.feather;
        let (changed, active) = self.slider_row(ui, l, pal, 450.0, "羽化", &mut v, 0.0..=30.0, " px");
        if changed {
            self.feather = v;
        }
        if active {
            self.blur_slider_active = Some(2);
        }
        let mut v = self.corner;
        let (changed, active) = self.slider_row(ui, l, pal, 494.0, "圆角", &mut v, 0.0..=40.0, " px");
        if changed {
            self.corner = v;
        }
        if active {
            self.blur_slider_active = Some(3);
        }
        if self.blur_slider_active.is_some() {
            // 保证松手后还有一帧重绘把临时模糊切回清晰：松手那帧若
            // 恰好改了值（changed），本帧仍显现模糊，靠下一帧恢复，
            // 不停留在模糊画面等下一次鼠标事件。
            ui.ctx().request_repaint();
        }

        text(&painter, l, 36.0, 538.0, "封装", 14.0, pal.text);
        text(&painter, l, 140.0, 538.0, "编码", 14.0, pal.text);
        text(&painter, l, 244.0, 538.0, "码率", 14.0, pal.text);
        let containers = ["MP4", "MKV", "MOV"];
        if self.dropdown(ui, l, pal, 2, l.r(36.0, 558.0, 128.0, 592.0), containers[self.format_idx.min(2)]) {
            self.open_dropdown = if self.open_dropdown == Some(2) { None } else { Some(2) };
        }
        let codecs = ["H.264", "H.265"];
        if self.dropdown(ui, l, pal, 3, l.r(140.0, 558.0, 232.0, 592.0), codecs[self.codec_idx.min(1)]) {
            self.open_dropdown = if self.open_dropdown == Some(3) { None } else { Some(3) };
        }
        let bitrates = ["跟随源", "固定质量"];
        if self.dropdown(ui, l, pal, 4, l.r(244.0, 558.0, 336.0, 592.0), bitrates[self.bitrate_idx.min(1)]) {
            self.open_dropdown = if self.open_dropdown == Some(4) { None } else { Some(4) };
        }

        text(&painter, l, 36.0, 606.0, "输出文件名", 15.0, pal.text);
        let mut out = self.output_name.clone();
        self.text_input(ui, l, pal, l.r(36.0, 630.0, 336.0, 666.0), &mut out, 14.0);
        self.output_name = out;

        if self.checkbox(ui, l, "direct_export", 36.0, 672.0, "识别后直接导出（跳过预览）", self.direct_export, pal.text, pal) {
            self.direct_export = !self.direct_export;
        }

        let busy = matches!(self.phase, Phase::Recognizing | Phase::Exporting);
        let start_label = if self.phase == Phase::Recognizing {
            "识别中…"
        } else if self.recognized()
            && params_changed(self.rec_params_snapshot.as_ref(), &self.current_rec_params())
        {
            "重新识别"
        } else {
            "开始识别"
        };
        if self.button(ui, l, "start", l.r(36.0, 714.0, 140.0, 758.0), start_label, pal.green, pal.green_text, 16.0, !busy) {
            self.start_recognition();
        }
        let pause_label = if self.rec_paused { "继续识别" } else { "暂停识别" };
        if self.button(ui, l, "pause_rec", l.r(148.0, 714.0, 236.0, 758.0), pause_label, pal.btn, pal.btn_text, 15.0, self.phase == Phase::Recognizing) {
            self.rec_paused = !self.rec_paused;
            if self.rec_paused {
                let _ = std::fs::write(pause_file_path(), "pause");
                self.status = "识别已暂停：可拖进度条/逐帧预览已识别框，点继续识别恢复。".to_string();
            } else {
                let _ = std::fs::remove_file(pause_file_path());
                self.status = "继续识别中…".to_string();
            }
            crate::log::log(if self.rec_paused { "识别暂停" } else { "识别继续" });
        }
        if self.button(ui, l, "stop_rec", l.r(244.0, 714.0, 336.0, 758.0), "终止识别", pal.red, pal.green_text, 15.0, self.phase == Phase::Recognizing) {
            self.cancel.store(true, Ordering::Relaxed);
            let _ = std::fs::remove_file(pause_file_path());
            self.rec_paused = false;
            self.status = "正在终止识别，已识别帧将保留…".to_string();
        }
        let (_, _, unrec) = self.summary();
        let export_enabled = !busy && (unrec == 0 || self.direct_export);
        let export_label = if self.phase == Phase::Exporting { "导出中…" } else { "导出视频" };
        if self.button(ui, l, "export", l.r(36.0, 764.0, 336.0, 816.0), export_label, pal.green, pal.green_text, 19.0, export_enabled) {
            self.start_export();
        }

        let (boxed, fp, unrec) = self.summary();
        if self.recognized() {
        text(&painter, l, 36.0, 826.0, &format!("识别结果：已框到 {boxed} / {} 帧", self.effective_range().map(|(a,b)| b+1-a).unwrap_or(self.total_frames)), 14.0, pal.text);
        painter.rect_filled(l.r(36.0, 852.0, 48.0, 864.0), 1.0, pal.orange);
        text(&painter, l, 54.0, 848.0, &format!("疑似误报 {fp} 帧（可删除）"), 14.0, pal.orange);
        painter.rect_filled(l.r(36.0, 874.0, 48.0, 886.0), 1.0, pal.red);
        text(&painter, l, 54.0, 870.0, &format!("未识别 {unrec} 帧（必须处理）"), 14.0, pal.red);
        }

        // 左下角蓝字链接（不显示链接原文）
        let link_rect = l.r(36.0, 892.0, 150.0, 914.0);
        let resp = ui.interact(link_rect, egui::Id::new("project_link"), egui::Sense::click());
        text(&painter, l, 36.0, 894.0, "GitHub 项目主页", 14.0, pal.link);
        painter.line_segment(
            [l.p(36.0, 914.0), l.p(140.0, 914.0)],
            egui::Stroke::new(1.0_f32, pal.link),
        );
        if resp.clicked() {
            ui.ctx().open_url(egui::OpenUrl::new_tab(PROJECT_URL));
        }
        resp.on_hover_text(PROJECT_URL);
    }
}
impl App {
    /// 预览显示变换：适应窗口矩形 + zoom/pan -> 当前画面显示矩形（窗口坐标）
    fn display_rect(&self, l: Layout) -> egui::Rect {
        let area = l.r(388.0, 84.0, 1320.0, 728.0);
        let (vw, vh) = if self.demo {
            (932.0, 644.0)
        } else if let Some(info) = &self.info {
            (info.width as f32, info.height as f32)
        } else {
            (932.0, 644.0)
        };
        let fit = (area.width() / vw).min(area.height() / vh);
        let base_size = egui::vec2(vw * fit, vh * fit);
        let size = base_size * self.zoom;
        let center = area.center() + self.pan * l.scale();
        egui::Rect::from_center_size(center, size)
    }

    fn draw_center(&mut self, ui: &mut egui::Ui, l: Layout, pal: &Palette, ctx: &egui::Context) {
        let painter = ui.painter().clone();
        panel(&painter, l, l.r(372.0, 68.0, 1336.0, 744.0), pal);
        let area = l.r(388.0, 84.0, 1320.0, 728.0);
        let disp = self.display_rect(l);
        if ui.rect_contains_pointer(area) {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        let clip = painter.with_clip_rect(area);

        // ---- 画面 ----
        if self.demo {
            // 演示画面：绿底 + 大圆（与草稿一致的合成画面）
            clip.rect_filled(disp, 0.0, egui::Color32::from_rgb(96, 110, 66));
            let c = disp.center() + egui::vec2(disp.width() * 0.02, 0.0);
            clip.circle_filled(c, disp.height() * 0.44, egui::Color32::from_rgb(222, 198, 128));
            clip.circle_filled(c, disp.height() * 0.36, egui::Color32::from_rgb(238, 222, 164));
        } else {
            clip.rect_filled(area, 0.0, egui::Color32::from_rgb(16, 17, 19));
            if self.info.is_some() {
                if self.displayed_frame != Some(self.current_frame) {
                    // 精确帧优先；没解好先显示缓存里最近的一帧并继续等，不冻结
                    let found = self
                        .preview
                        .frame(self.current_frame)
                        .map(|f| (self.current_frame, f))
                        .or_else(|| self.preview.nearest(self.current_frame));
                    if let Some((idx, frame)) = found {
                        if self.displayed_frame != Some(idx) {
                            self.preview_rgb = Some(frame);
                            self.displayed_frame = Some(idx);
                        }
                    }
                    if self.displayed_frame != Some(self.current_frame)
                        && !self.preview.frame_failed(self.current_frame)
                    {
                        ctx.request_repaint();
                    }
                }
                // 任意帧有框时调节模糊参数实时显现真实模糊（与导出同一算法
                // blur_rects_styled，参数按预览/源缩放比映射），松手恢复清晰只看框。
                // 导出后每帧都有模糊。显隐/帧/框/四参数任一变化（含首帧
                // 滑杆拖动中的每个新值）同帧重渲染；不变复用纹理。
                if let (Some(info), Some(frame)) = (self.info.clone(), self.preview_rgb.clone()) {
                    let boxes_now: Vec<EditBox> = visible_boxes(
                        self.current_boxes(),
                        self.phase == Phase::Recognizing,
                        self.current_frame,
                        self.rec_partial_applied,
                    );
                    let blur_visible = preview_blur_visible(
                        self.blur_slider_active,
                        self.current_frame,
                        self.displayed_frame,
                        !boxes_now.is_empty(),
                    );
                    let key = blur_preview_key(
                        blur_visible,
                        self.displayed_frame,
                        Arc::as_ptr(&frame) as usize,
                        info.width,
                        info.height,
                        frame.width,
                        frame.height,
                        &boxes_now,
                        self.padding,
                        self.strength,
                        self.feather,
                        self.corner,
                    );
                    if self.blur_tex_key.as_ref() != Some(&key) {
                        // 清晰时传空框渲染原帧；显现时传当前帧全部框
                        let boxes_norm: Vec<(f32, f32, f32, f32)> = if blur_visible {
                            boxes_now
                                .iter()
                                .map(|b| (b.rect.left(), b.rect.top(), b.rect.width(), b.rect.height()))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let rendered = render_blur_preview(
                            frame.width,
                            frame.height,
                            &frame.data,
                            info.width,
                            info.height,
                            &boxes_norm,
                            self.padding,
                            self.strength,
                            self.feather,
                            self.corner,
                        );
                        let image = egui::ColorImage::from_rgb(
                            [rendered.width as usize, rendered.height as usize],
                            &rendered.data,
                        );
                        match &mut self.texture {
                            Some(tex)
                                if tex.size()
                                    == [rendered.width as usize, rendered.height as usize] =>
                            {
                                tex.set(image, egui::TextureOptions::LINEAR);
                            }
                            _ => {
                                self.texture = Some(ctx.load_texture(
                                    "preview",
                                    image,
                                    egui::TextureOptions::LINEAR,
                                ));
                            }
                        }
                        self.blur_tex_key = Some(key);
                    }
                }
            }
            if let Some(tex) = &self.texture {
                clip.image(
                    tex.id(),
                    disp,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            } else {
                clip.text(area.center(), egui::Align2::CENTER_CENTER, "拖入视频，或点击「选择视频」", l.f(16.0), pal.muted);
            }
        }

        let to_screen = |n: egui::Rect| -> egui::Rect {
            egui::Rect::from_min_max(
                egui::pos2(disp.left() + n.left() * disp.width(), disp.top() + n.top() * disp.height()),
                egui::pos2(disp.left() + n.right() * disp.width(), disp.top() + n.bottom() * disp.height()),
            )
        };
        let to_norm = |p: egui::Pos2| -> egui::Pos2 {
            egui::pos2((p.x - disp.left()) / disp.width(), (p.y - disp.top()) / disp.height())
        };

        // ---- 框（识别中/暂停只显示本轮已识别帧的框+手动框）----
        let boxes: Vec<EditBox> = visible_boxes(
            self.current_boxes(),
            self.phase == Phase::Recognizing,
            self.current_frame,
            self.rec_partial_applied,
        );
        let chars: Vec<char> = self.text.chars().collect();
        // 任意帧模糊滑杆拖动中：真实模糊临时渲染进画面纹理，并画参数
        // 参考线（纯色背景上模糊本身看不见，参考线按源像素→屏幕像素
        // 真实比例标出模糊范围，羽化拖动时两条淡线随羽化值张开/收拢）。
        // 无框帧不加模糊。松手即消失。
        if let Some(active) = self.blur_slider_active.filter(|_| {
            preview_blur_visible(self.blur_slider_active, self.current_frame, self.displayed_frame, !boxes.is_empty())
        }) {
            let (vw, vh) = if self.demo {
                (932.0, 644.0)
            } else if let Some(info) = &self.info {
                (info.width as f32, info.height as f32)
            } else {
                (932.0, 644.0)
            };
            let ssx = disp.width() / vw.max(1.0);
            let ssy = disp.height() / vh.max(1.0);
            let ss = (ssx + ssy) / 2.0;
            for b in &boxes {
                let r = to_screen(b.rect);
                let base = if b.kind == BoxKind::FalsePositive { pal.orange } else { pal.blue };
                let faint = egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 120);
                let expand = |src_px: f32| r.expand2(egui::vec2(src_px * ssx, src_px * ssy));
                if self.feather > 0.5 {
                    // 羽化外沿：此线之外完全不模糊
                    clip.rect_stroke(
                        expand(self.padding + self.feather / 2.0),
                        (self.corner + self.feather / 2.0) * ss,
                        egui::Stroke::new(1.5_f32, faint),
                        egui::StrokeKind::Outside,
                    );
                    // 羽化内沿：此线之内完全模糊；两线之间 alpha 平滑过渡
                    let inner = expand(self.padding - self.feather / 2.0);
                    if inner.width() > 4.0 && inner.height() > 4.0 {
                        clip.rect_stroke(
                            inner,
                            (self.corner - self.feather / 2.0).max(0.0) * ss,
                            egui::Stroke::new(1.5_f32, faint),
                            egui::StrokeKind::Outside,
                        );
                    }
                }
                // 模糊范围边（边距+圆角）：羽化渐变的中心线（alpha=0.5）
                clip.rect_stroke(
                    expand(self.padding),
                    self.corner * ss,
                    egui::Stroke::new(2.0_f32, base),
                    egui::StrokeKind::Outside,
                );
            }
            if let Some(b) = boxes.first() {
                let label = match active {
                    0 => format!("模糊边距 {:.0} px（实线=模糊范围）", self.padding),
                    1 => format!("模糊强度 {:.0}", self.strength),
                    2 => format!("羽化 {:.0} px（两条淡线之间=渐变带）", self.feather),
                    _ => format!("圆角 {:.0} px", self.corner),
                };
                let outer = to_screen(b.rect)
                    .expand2(egui::vec2(
                        (self.padding + self.feather / 2.0) * ssx,
                        (self.padding + self.feather / 2.0) * ssy,
                    ));
                let w = label.chars().count() as f32 * l.v(13.0) + l.v(16.0);
                let x = outer.left().clamp(area.left() + 4.0, (area.right() - w - 4.0).max(area.left() + 4.0));
                let y = (outer.top() - l.v(30.0)).clamp(area.top() + 4.0, area.bottom() - l.v(30.0));
                let pill = egui::Rect::from_min_size(egui::pos2(x, y), egui::vec2(w, l.v(24.0)));
                clip.rect_filled(pill, l.v(5.0), egui::Color32::from_black_alpha(170));
                clip.text(
                    pill.center(),
                    egui::Align2::CENTER_CENTER,
                    label,
                    l.f(13.0),
                    egui::Color32::WHITE,
                );
            }
        }
        for b in &boxes {
            let r = to_screen(b.rect);
            let selected = self.selected == Some(b.id);
            let wdt = if selected { 3.5 } else { 2.5 };
            match b.kind {
                BoxKind::FalsePositive => {
                    dashed_rect(&clip, r, pal.orange, wdt);
                    clip.text(
                        egui::pos2(r.left(), r.top() - l.v(24.0)),
                        egui::Align2::LEFT_TOP,
                        "疑似误报（橙色，可删）",
                        l.f(14.0),
                        pal.orange,
                    );
                }
                _ => {
                    let green = egui::Color32::from_rgb(80, 230, 140);
                    clip.rect_stroke(r, l.v(8.0), egui::Stroke::new(wdt, green), egui::StrokeKind::Outside);
                    clip.text(
                        egui::pos2(r.left(), r.top() - l.v(24.0)),
                        egui::Align2::LEFT_TOP,
                        "水印框（已框住）",
                        l.f(14.0),
                        green,
                    );
                    // 逐字格
                    let n = chars.len().max(1);
                    for i in 0..n {
                        let cell = egui::Rect::from_min_max(
                            egui::pos2(r.left() + r.width() * i as f32 / n as f32, r.top()),
                            egui::pos2(r.left() + r.width() * (i + 1) as f32 / n as f32, r.bottom()),
                        );
                        clip.rect_stroke(cell, 0.0, egui::Stroke::new(1.5_f32, green), egui::StrokeKind::Inside);
                        if self.demo {
                            if let Some(ch) = chars.get(i) {
                                clip.text(
                                    cell.center(),
                                    egui::Align2::CENTER_CENTER,
                                    ch.to_string(),
                                    l.f(34.0),
                                    egui::Color32::WHITE,
                                );
                            }
                        }
                    }
                    // 模糊只在首帧拖滑杆时临时渲染进画面纹理（见上方），
                    // 其他帧只看框、清晰看得见水印；此处不再叠
                    // 半透明示意层（旧示意层不含羽化/强度且比例不对）。
                }
            }
            if selected {
                for corner in [r.left_top(), r.right_top(), r.right_bottom(), r.left_bottom()] {
                    clip.rect_filled(
                        egui::Rect::from_center_size(corner, egui::vec2(l.v(9.0), l.v(9.0))),
                        1.0,
                        egui::Color32::WHITE,
                    );
                }
            }
        }
        // 拖框创建中的预览
        if let (Some(a), Some(b)) = (self.create_start, self.create_current) {
            let n = egui::Rect::from_min_max(
                egui::pos2(a.x.min(b.x), a.y.min(b.y)),
                egui::pos2(a.x.max(b.x), a.y.max(b.y)),
            );
            dashed_rect(&clip, to_screen(n), egui::Color32::from_rgb(80, 230, 140), 2.0);
        }

        // ---- 预览头（未加载不显示帧数，未识别不显示标记）----
        if self.info.is_some() {
            text(
                &painter,
                l,
                392.0,
                92.0,
                &format!("预览：第 {} 帧 / 共 {} 帧", self.current_frame + 1, self.total_frames),
                15.0,
                pal.text,
            );
        }
        let badge = l.r(1108.0, 84.0, 1320.0, 118.0);
        // 识别完成，或识别中/暂停时本帧已在增量结果里，都如实标状态：
        // 可信框绿、只有低分/疑似/预测位橙、完全无框才红
        let frame_known = self.recognized()
            || (self.phase == Phase::Recognizing
                && self.current_frame < self.rec_partial_applied);
        if frame_known {
            let (fill, label) = match classify_frame_resolved(
                &boxes,
                self.fp_deleted_frames.contains(&self.current_frame),
            ) {
                FrameClass::Normal => (pal.green, "本帧已识别"),
                FrameClass::Resolved => (pal.green, "本帧已处理（误报已删）"),
                FrameClass::Suspected => (pal.orange, "本帧疑似（低分/预测）"),
                FrameClass::Unrecognized => {
                    (egui::Color32::from_rgb(150, 40, 40), "本帧未识别")
                }
            };
            painter.rect_filled(badge, l.v(6.0), fill);
            painter.text(badge.center(), egui::Align2::CENTER_CENTER, label, l.f(15.0), egui::Color32::WHITE);
        }
        if self.zoom > 1.01 {
            text(&painter, l, 392.0, 700.0, &format!("缩放 {:.0}%（双击恢复适应窗口）", self.zoom * 100.0), 13.0, egui::Color32::WHITE);
        }

        // ---- 预览交互：选框/拖框/右键删/平移/滚轮缩放/双击恢复 ----
        let resp = ui.interact(area, egui::Id::new("preview"), egui::Sense::click_and_drag());
        let pointer = ctx.input(|i| i.pointer.hover_pos());
        // 视频区滚轮直接以鼠标为中心缩放，不用按 Ctrl（Ctrl+滚轮/双指捏合兼容）
        // egui 把 Ctrl+滚轮转成 zoom_delta（raw_scroll_delta 为 0），两种都认
        let (scroll, zoom_delta) = ctx.input(|i| (i.raw_scroll_delta.y, i.zoom_delta()));
        let scroll = if zoom_delta != 1.0 { (zoom_delta.ln()) * 500.0 } else { scroll };
        if scroll != 0.0 && self.open_dropdown.is_none() {
            if let Some(pos) = pointer {
                if area.contains(pos) {
                    let before = to_norm(pos);
                    let factor = (scroll * 0.002).exp();
                    self.zoom = (self.zoom * factor).clamp(1.0, 12.0);
                    if self.zoom <= 1.001 {
                        self.zoom = 1.0;
                        self.pan = egui::Vec2::ZERO;
                    } else {
                        // 让缩放前鼠标下的归一化点仍在鼠标下：反解 pan
                        let new_disp = self.display_rect(l);
                        let cur = egui::pos2(
                            new_disp.left() + before.x * new_disp.width(),
                            new_disp.top() + before.y * new_disp.height(),
                        );
                        self.pan += (pos - cur) / l.scale();
                    }
                }
            }
        }
        if resp.double_clicked() {
            self.zoom = 1.0;
            self.pan = egui::Vec2::ZERO;
            self.status = "已恢复适应窗口。".to_string();
        }
        let hit_box = |pos: egui::Pos2| -> Option<u64> {
            boxes
                .iter()
                .rev()
                .find(|b| to_screen(b.rect).expand(l.v(4.0)).contains(pos))
                .map(|b| b.id)
        };
        // 右键：按下记框，松开删除
        let (sec_pressed, sec_released, mid_down, alt) = ctx.input(|i| {
            (
                i.pointer.button_pressed(egui::PointerButton::Secondary),
                i.pointer.button_released(egui::PointerButton::Secondary),
                i.pointer.button_down(egui::PointerButton::Middle),
                i.modifiers.alt,
            )
        });
        if sec_pressed {
            if let Some(pos) = pointer {
                if area.contains(pos) {
                    self.right_press_box = hit_box(pos);
                    if self.right_press_box.is_none() {
                        self.pan_drag = Some(pos);
                    }
                }
            }
        }
        if sec_released {
            if let (Some(id), Some(pos)) = (self.right_press_box, pointer) {
                if hit_box(pos) == Some(id) {
                    self.delete_box(id);
                }
            }
            self.right_press_box = None;
            self.pan_drag = None;
        }
        // 平移：中键拖 / Alt+左键拖 / 空格+左键拖 / 右键空白拖；十字光标保持
        let space_down = ctx.input(|i| i.key_down(egui::Key::Space));
        if space_down {
            ctx.set_cursor_icon(egui::CursorIcon::Crosshair);
            if ctx.input(|i| i.pointer.button_down(egui::PointerButton::Primary)) {
                if let (Some(prev), Some(pos)) = (self.pan_drag, pointer) {
                    let delta = (pos - prev) / l.scale();
                    self.pan += delta;
                    self.space_drag_dist += delta.length();
                    if self.space_drag_dist > SPACE_DRAG_THRESHOLD {
                        self.space_dragged = true;
                    }
                }
                self.pan_drag = pointer;
            } else {
                self.pan_drag = None;
            }
        } else if mid_down || alt {
            if resp.dragged() {
                self.pan += resp.drag_delta() / l.scale();
            }
        } else if let Some(prev) = self.pan_drag {
            if let Some(pos) = pointer {
                if ctx.input(|i| i.pointer.button_down(egui::PointerButton::Secondary)) {
                    self.pan += (pos - prev) / l.scale();
                    self.pan_drag = Some(pos);
                }
            }
        }
        // 左键：选框/拖框移动；空白拖框创建。
        // 精准框选：用按下瞬间的 press_origin 作起点（drag_started 有阈值延迟，
        // 起点会偏移，像 Windows 桌面框选一样按下点就是顶点）。
        let primary_pressed = ctx.input(|i| i.pointer.button_pressed(egui::PointerButton::Primary));
        let press_origin = ctx.input(|i| i.pointer.press_origin());
        if primary_pressed && !alt && !ctx.input(|i| i.key_down(egui::Key::Space)) {
            if let Some(pos) = press_origin.filter(|p| area.contains(*p)) {
                if let Some(id) = hit_box(pos) {
                    self.selected = Some(id);
                    let b = boxes.iter().find(|b| b.id == id).unwrap();
                    let n = to_norm(pos);
                    self.drag_box = Some((id, egui::vec2(n.x - b.rect.left(), n.y - b.rect.top()), false, b.rect));
                } else {
                    self.selected = None;
                    let n = to_norm(pos);
                    self.create_start = Some(n);
                    self.create_current = Some(n);
                }
            }
        }
        let primary_down = ctx.input(|i| i.pointer.button_down(egui::PointerButton::Primary));
        if primary_down && !alt && !ctx.input(|i| i.key_down(egui::Key::Space)) && (self.drag_box.is_some() || self.create_start.is_some()) {
            if let Some(pos) = pointer {
                let n = to_norm(pos);
                if let Some((id, grab, recorded, start_rect)) = self.drag_box {
                    if !recorded {
                        self.push_undo();
                        self.drag_box = Some((id, grab, true, start_rect));
                    }
                    let frame = self.current_frame;
                    if let Some(b) = self.frames[frame].iter_mut().find(|b| b.id == id) {
                        let size = b.rect.size();
                        let min = egui::pos2(
                            (n.x - grab.x).clamp(-0.2, 1.0),
                            (n.y - grab.y).clamp(-0.2, 1.0),
                        );
                        b.rect = egui::Rect::from_min_size(min, size);
                    }
                } else if self.create_start.is_some() {
                    self.create_current = Some(n);
                }
            }
        }
        let primary_released = ctx.input(|i| i.pointer.button_released(egui::PointerButton::Primary));
        if primary_released {
            // 手动修正只记录待传播，点「开始修正」才对前后范围重新框选
            if self.recognized() {
                if let Some((id, _, _, start_rect)) = self.drag_box {
                    let frame = self.current_frame;
                    if let Some(b) = self.frames[frame].iter_mut().find(|b| b.id == id) {
                        if (b.rect.min - start_rect.min).length() > 0.0005 {
                            b.kind = BoxKind::Manual;
                            let corrected = b.rect;
                            self.pending_manual = Some((frame, corrected));
                            self.status = "已修正本帧，选好范围和方向后点「开始修正」。".to_string();
                        }
                    }
                }
            }
            if let (Some(a), Some(b)) = (self.create_start, self.create_current) {
                let n = egui::Rect::from_min_max(
                    egui::pos2(a.x.min(b.x), a.y.min(b.y)),
                    egui::pos2(a.x.max(b.x), a.y.max(b.y)),
                );
                if n.width() > 0.01 && n.height() > 0.01 {
                    self.push_undo();
                    let id = self.alloc_id();
                    let kind = if self.phase == Phase::Recognized || self.phase == Phase::Done {
                        BoxKind::Manual
                    } else {
                        BoxKind::Watermark
                    };
                    let frame = self.current_frame;
                    self.frames[frame].push(EditBox { id, rect: n, kind });
                    self.selected = Some(id);
                    if self.phase == Phase::Idle {
                        // 框选松手自动首帧识别填字
                        self.status = "已框住水印，正在识别文字…".to_string();
                        self.start_first_frame_ocr();
                    } else {
                        self.pending_manual = Some((frame, n));
                        self.status = "已手动补框，选好范围和方向后点「开始修正」传播（Ctrl+Z 可撤销）。".to_string();
                    }
                }
            }
            self.create_start = None;
            self.create_current = None;
            self.drag_box = None;
        }
        if resp.clicked_by(egui::PointerButton::Primary) {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.selected = hit_box(pos);
            }
        }

        self.draw_bottom(ui, l, pal);
    }

    fn draw_bottom(&mut self, ui: &mut egui::Ui, l: Layout, pal: &Palette) {
        let painter = ui.painter().clone();
        panel(&painter, l, l.r(372.0, 760.0, 1336.0, 924.0), pal);
        text(&painter, l, 392.0, 776.0, "拖动预览每一帧的框", 15.0, pal.text);
        // AB 区间：设A/设B后只识别AB；勾选只导出AB段
        if self.button(ui, l, "set_a", l.r(590.0, 770.0, 650.0, 796.0), "设为A", pal.btn, pal.btn_text, 13.0, self.total_frames > 0) {
            self.ab_start = Some(self.current_frame);
            self.status = format!("已设A点：第{}帧", self.current_frame + 1);
        }
        if self.button(ui, l, "set_b", l.r(656.0, 770.0, 716.0, 796.0), "设为B", pal.btn, pal.btn_text, 13.0, self.total_frames > 0) {
            self.ab_end = Some(self.current_frame);
            self.status = format!("已设B点：第{}帧", self.current_frame + 1);
        }
        if self.button(ui, l, "clear_ab", l.r(722.0, 770.0, 782.0, 796.0), "清区间", pal.btn, pal.btn_text, 13.0, self.ab_start.is_some() || self.ab_end.is_some()) {
            self.ab_start = None; self.ab_end = None;
            self.status = "已清除AB区间，识别全片。".to_string();
        }
        let ab_label = match (self.ab_start, self.ab_end) {
            (Some(a), Some(b)) => format!("AB：第{}–{}帧", a.min(b) + 1, a.max(b) + 1),
            (Some(a), None) => format!("A：第{}帧（未设B）", a + 1),
            (None, Some(b)) => format!("B：第{}帧（未设A）", b + 1),
            _ => "未设区间（全片）".to_string(),
        };
        text(&painter, l, 790.0, 776.0, &ab_label, 13.0, pal.muted);
        if self.checkbox(ui, l, "export_ab_only", 980.0, 773.0, "只导出AB段", self.export_ab_only, pal.text, pal) {
            self.export_ab_only = !self.export_ab_only;
        }
        let cur_t = (self.current_frame + 1) as f64 / self.fps.max(1.0);
        let time_s = format!(
            "{:02}:{:04.1} / {:02}:{:04.1}",
            (cur_t / 60.0) as u32,
            cur_t % 60.0,
            (self.duration / 60.0) as u32,
            self.duration % 60.0
        );
        if self.info.is_some() {
            text(&painter, l, 1120.0, 778.0, &time_s, 13.0, pal.muted);
        }

        // 进度条：已播蓝、未播灰，红/橙标记
        let track = l.r(392.0, 812.0, 1316.0, 822.0);
        painter.rect_filled(track, l.v(5.0), pal.slider_rail);
        let frac = if self.total_frames > 1 {
            self.current_frame as f32 / (self.total_frames - 1) as f32
        } else {
            0.0
        };
        let played = egui::Rect::from_min_max(track.min, egui::pos2(track.left() + track.width() * frac, track.bottom()));
        painter.rect_filled(played, l.v(5.0), pal.blue);
        if let Some((a, b)) = self.ab_range() {
            let n = self.total_frames.max(1) as f32;
            let x1 = track.left() + track.width() * (a as f32 / n);
            let x2 = track.left() + track.width() * ((b + 1) as f32 / n);
            painter.rect_filled(egui::Rect::from_min_max(egui::pos2(x1, track.top() - l.v(3.0)), egui::pos2(x2, track.bottom() + l.v(3.0))), 2.0, egui::Color32::from_rgba_unmultiplied(80, 220, 140, 90));
        }
        // 进度条标记与列表同映射：未识别红、疑似橙；整段逐帧打点
        // （长段抽样封顶，避免万帧视频每帧重绘上万个矩形）
        for (start, end, is_unrec) in self.anomaly_rows() {
            let color = if is_unrec { pal.red } else { pal.orange };
            let step = ((end - start + 1) / 2000).max(1);
            let mut f = start;
            while f <= end {
                let x = track.left()
                    + track.width() * (f as f32 / self.total_frames.max(1) as f32);
                painter.rect_filled(
                    egui::Rect::from_min_max(egui::pos2(x - l.v(2.0), track.top() - l.v(5.0)), egui::pos2(x + l.v(2.0), track.bottom() + l.v(5.0))),
                    1.0,
                    color,
                );
                f += step;
            }
        }
        let knob = egui::pos2(track.left() + track.width() * frac, track.center().y);
        painter.circle_filled(knob, l.v(9.0), egui::Color32::WHITE);
        painter.circle_stroke(knob, l.v(9.0), egui::Stroke::new(2.0_f32, pal.blue));
        let scrub_hit = l.r(392.0, 800.0, 1316.0, 834.0);
        let resp = ui.interact(scrub_hit, egui::Id::new("scrub"), egui::Sense::click_and_drag());
        if resp.drag_started() || resp.clicked() {
            self.scrubbing = true;
        }
        if self.scrubbing && (resp.dragged() || resp.clicked()) {
            if let Some(pos) = resp.interact_pointer_pos() {
                let f = ((pos.x - track.left()) / track.width()).clamp(0.0, 1.0);
                let frame = (f * self.total_frames.saturating_sub(1) as f32).round() as usize;
                if frame != self.current_frame {
                    self.goto_frame(frame);
                }
            }
        }
        if resp.drag_stopped() {
            self.scrubbing = false;
        }

        // 左下图例+快捷键（独立区域，不被按钮遮挡）
        text(&painter, l, 392.0, 840.0, "红点=未识别  橙点=疑似误报", 12.0, pal.muted);
        text(&painter, l, 392.0, 860.0, "空格播放/暂停 · ,/. 上下帧", 11.0, pal.muted);
        text(&painter, l, 392.0, 878.0, "左/A上一秒 · 右/D下一秒(长按2倍速)", 11.0, pal.muted);
        text(&painter, l, 392.0, 896.0, "滚轮缩放 · 双击恢复", 11.0, pal.muted);

        // 播放控制
        let sec_frames = self.fps.round().max(1.0) as usize;
        let cur = self.current_frame;
        if self.button(ui, l, "prev_sec", l.r(600.0, 852.0, 700.0, 890.0), "上一秒", pal.btn, pal.btn_text, 15.0, true) {
            self.goto_frame(cur.saturating_sub(sec_frames));
        }
        if self.button(ui, l, "prev_frame", l.r(712.0, 852.0, 812.0, 890.0), "上一帧", pal.btn, pal.btn_text, 15.0, true) {
            self.goto_frame(cur.saturating_sub(1));
        }
        let play_label = if self.playing { "暂停" } else { "播放/暂停" };
        if self.button(ui, l, "play", l.r(824.0, 852.0, 944.0, 890.0), play_label, pal.green, pal.green_text, 15.0, true) {
            self.toggle_play();
        }
        if self.button(ui, l, "next_frame", l.r(956.0, 852.0, 1056.0, 890.0), "下一帧", pal.btn, pal.btn_text, 15.0, true) {
            self.goto_frame(cur + 1);
        }
        if self.button(ui, l, "next_sec", l.r(1068.0, 852.0, 1168.0, 890.0), "下一秒", pal.btn, pal.btn_text, 15.0, true) {
            self.goto_frame(cur + sec_frames);
        }
        // 底部右侧空位：预览倍速下拉（默认 1.0 倍）
        text(&painter, l, 1196.0, 828.0, "预览倍速", 13.0, pal.muted);
        if self.dropdown(ui, l, pal, 8, l.r(1196.0, 852.0, 1316.0, 890.0), SPEED_LABELS[self.speed_idx.min(8)]) {
            self.open_dropdown = if self.open_dropdown == Some(8) { None } else { Some(8) };
        }
    }

    fn draw_right(&mut self, ui: &mut egui::Ui, l: Layout, pal: &Palette) {
        // v26 修正：手动修正/范围/方向/开始修正移右上，正常大小间距；
        // 「识别后直接导出」勾选在左栏原位。异常列表原内容整体下移，
        // 未识别时列表区只显示空状态文字。
        let painter = ui.painter().clone();
        panel(&painter, l, l.r(1352.0, 68.0, 1704.0, 924.0), pal);
        text(&painter, l, 1372.0, 84.0, "异常帧列表", 17.0, pal.text);
        if self.recognized() {
            text(&painter, l, 1372.0, 112.0, "点一下跳转到那一帧", 13.0, pal.muted);
        } else {
            text(&painter, l, 1372.0, 112.0, "识别完成后这里列出异常帧", 13.0, pal.muted);
        }
        painter.rect_filled(l.r(1372.0, 139.0, 1384.0, 151.0), 1.0, pal.red);
        text(&painter, l, 1390.0, 136.0, "未识别（严重）", 14.0, pal.red);
        painter.rect_filled(l.r(1530.0, 139.0, 1542.0, 151.0), 1.0, pal.orange);
        text(&painter, l, 1548.0, 136.0, "疑似误报", 14.0, pal.orange);

        // 勾选只武装、橙色误报不消失；勾选后右侧按钮变「删除误报」，
        // 点它才真删橙色误报，取消勾选恢复。未勾选时按钮是「删除选中框」。
        if self.checkbox(ui, l, "delete_all_fp", 1372.0, 164.0, "删除所有误报", self.delete_all_fp, pal.orange, pal) {
            let on = !self.delete_all_fp;
            self.set_delete_all_fp(on);
        }
        // 删除按钮：左边缘与上面黄色「疑似误报」对齐（x=1530），框贴字
        let fp_mode = self.delete_all_fp;
        let del_enabled = fp_mode || self.selected.is_some();
        let del_rect = l.r(1530.0, 158.0, 1618.0, 190.0);
        let resp = ui.interact(del_rect, egui::Id::new("delete_selected"), egui::Sense::click());
        let fill = egui::Color32::from_rgb(70, 40, 40);
        painter.rect_filled(del_rect, l.v(6.0), fill);
        painter.rect_stroke(
            del_rect,
            l.v(6.0),
            egui::Stroke::new(1.5_f32, if fp_mode { pal.orange } else { pal.red }),
            egui::StrokeKind::Inside,
        );
        painter.text(
            del_rect.center(),
            egui::Align2::CENTER_CENTER,
            if fp_mode { "删除误报" } else { "删除选中框" },
            l.f(14.0),
            if fp_mode {
                egui::Color32::from_rgb(255, 190, 120)
            } else {
                egui::Color32::from_rgb(255, 150, 150)
            },
        );
        if del_enabled && resp.clicked() {
            if fp_mode {
                self.delete_false_positives_button();
            } else if let Some(id) = self.selected {
                self.delete_box(id);
            }
        }
        painter.line_segment([l.p(1372.0, 204.0), l.p(1684.0, 204.0)], egui::Stroke::new(1.0_f32, pal.panel_border));

        // ---- 移过来的修正控件（正常大小、正常间距；直接导出勾选在左栏原位）----
        if self.checkbox(ui, l, "propagate", 1372.0, 218.0, "手动改一帧重新框", self.propagate_manual, pal.text, pal) {
            self.propagate_manual = !self.propagate_manual;
        }
        let prop_ranges = PROPAGATE_RANGE_LABELS;
        if self.dropdown_enabled(ui, l, pal, 6, l.r(1372.0, 250.0, 1520.0, 286.0), prop_ranges[self.propagate_idx.min(5)], self.propagate_manual) {
            self.open_dropdown = if self.open_dropdown == Some(6) { None } else { Some(6) };
        }
        let prop_dirs = PROPAGATE_DIR_LABELS;
        if self.dropdown_enabled(ui, l, pal, 7, l.r(1532.0, 250.0, 1684.0, 286.0), prop_dirs[self.propagate_dir_idx.min(2)], self.propagate_manual) {
            self.open_dropdown = if self.open_dropdown == Some(7) { None } else { Some(7) };
        }
        // 手动修正传播专用开始按钮：有框即可点，不灰掉。手动改过框
        // 后点它按选定范围+方向传播；还没改框时点击提示先拖动框。
        let propagate_enabled = propagate_button_enabled(self.has_any_box());
        if self.button(ui, l, "propagate_start", l.r(1372.0, 298.0, 1684.0, 338.0), "开始修正", pal.green, pal.green_text, 15.0, propagate_enabled) {
            match propagate_click_prompt(self.propagate_manual, self.pending_manual.is_some()) {
                Some(prompt) => self.status = prompt.to_string(),
                None => self.apply_manual_propagation(),
            }
        }

        // ---- 原异常内容下移 ----
        if self.recognized() {
            let (_, _, unrec) = self.summary();
            text(
                &painter,
                l,
                1372.0,
                352.0,
                &format!("未识别 {unrec} 帧，必须处理完才能导出"),
                14.0,
                pal.red,
            );
        }
        painter.line_segment([l.p(1372.0, 382.0), l.p(1684.0, 382.0)], egui::Stroke::new(1.0_f32, pal.panel_border));

        if !self.recognized() {
            text(&painter, l, 1372.0, 398.0, "（识别后列出）", 13.0, pal.muted);
            return;
        }
        // 异常行：整片可滚轮滚动
        let rows = self.anomaly_rows();
        let list_rect = l.r(1372.0, 396.0, 1684.0, 908.0);
        let mut jump: Option<usize> = None;
        ui.allocate_ui_at_rect(list_rect, |ui| {
            egui::ScrollArea::vertical()
                .id_salt("anomaly_list")
                .auto_shrink([false, false])
                .scroll_bar_visibility(egui::scroll_area::ScrollBarVisibility::VisibleWhenNeeded)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = l.v(10.0);
                    for (idx, (start, end, is_unrec)) in rows.iter().enumerate() {
                        let (rect, resp) = ui.allocate_exact_size(
                            egui::vec2(l.v(300.0), l.v(36.0)),
                            egui::Sense::click(),
                        );
                        let color = if *is_unrec { pal.red } else { pal.orange };
                        let p = ui.painter();
                        p.rect_filled(rect, l.v(6.0), pal.input_bg);
                        p.rect_stroke(rect, l.v(6.0), egui::Stroke::new(1.5_f32, color), egui::StrokeKind::Inside);
                        let label = if start == end {
                            format!("第 {} 帧", start + 1)
                        } else {
                            format!("第 {}–{} 帧", start + 1, end + 1)
                        };
                        p.text(
                            egui::pos2(rect.left() + l.v(16.0), rect.center().y),
                            egui::Align2::LEFT_CENTER,
                            label,
                            l.f(14.0),
                            pal.text,
                        );
                        p.text(
                            egui::pos2(rect.right() - l.v(16.0), rect.center().y),
                            egui::Align2::RIGHT_CENTER,
                            if *is_unrec { "未识别" } else { "疑似误报" },
                            l.f(14.0),
                            color,
                        );
                        if resp.clicked() {
                            jump = Some(*start);
                        }
                        let _ = idx;
                    }
                });
        });
        if let Some(frame) = jump {
            self.goto_frame(frame);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_options_default_and_factors() {
        assert_eq!(SPEED_LABELS[SPEED_DEFAULT_IDX], "1.0 倍");
        assert_eq!(speed_factor(SPEED_DEFAULT_IDX, 30.0), 1.0);
        assert_eq!(speed_factor(1, 30.0), 0.25);
        assert_eq!(speed_factor(8, 30.0), 3.0);
        // 逐帧预览：每秒 2 帧（快一倍），仍比 0.25 倍慢
        assert!(speed_factor(0, 30.0) < speed_factor(1, 30.0));
        assert!((speed_factor(0, 30.0) * 30.0 - 2.0).abs() < 1e-9);
        assert!((speed_factor(0, 60.0) * 60.0 - 2.0).abs() < 1e-9);
        assert!((speed_factor(0, 24.0) * 24.0 - 2.0).abs() < 1e-9);
        // 下标越界退回 1.0，不崩
        assert_eq!(speed_factor(99, 30.0), 1.0);
    }

    #[test]
    fn settings_roundtrip_and_ocr_default_one() {
        assert_eq!(Settings::default().passes_idx, 0); // OCR默认1遍
        let mut st = Settings::default();
        st.technique_idx = 2; st.passes_idx = 4; st.padding = 12.0; st.codec_idx = 1; st.export_ab_only = true;
        assert_eq!(parse_settings(&settings_to_string(&st)), st);
        // 旧版只有 technique 的文件也能读，其余默认
        let old = parse_settings("technique=0\n");
        assert_eq!(old.technique_idx, 0); assert_eq!(old.passes_idx, 0);
    }
    #[test]
    fn ab_range_normalized() {
        assert_eq!(ab_normalized(Some(90), Some(10)), Some((10, 90)));
        assert_eq!(ab_normalized(Some(10), None), None);
    }
    #[test]
    fn space_click_toggles_but_space_drag_does_not() {
        assert!(space_release_toggles(false));
        assert!(!space_release_toggles(true));
    }

    #[test]
    fn rec_params_change_detection() {
        let base = RecParams {
            technique_idx: 1,
            ocr_passes: 3,
            max_boxes_idx: 0,
            padding: 8.0,
            strength: 18.0,
            feather: 6.0,
            corner: 10.0,
            text: "水印".to_string(),
        };
        // 没识别过 / 参数没变
        assert!(params_changed(None, &base));
        assert!(!params_changed(Some(&base), &base.clone()));
        // 任一参数变更都算变了
        for changed in [
            RecParams { technique_idx: 2, ..base.clone() },
            RecParams { ocr_passes: 5, ..base.clone() },
            RecParams { max_boxes_idx: 2, ..base.clone() },
            RecParams { padding: 9.0, ..base.clone() },
            RecParams { strength: 20.0, ..base.clone() },
            RecParams { feather: 7.0, ..base.clone() },
            RecParams { corner: 12.0, ..base.clone() },
            RecParams { text: "别的水印".to_string(), ..base.clone() },
        ] {
            assert!(params_changed(Some(&base), &changed), "{changed:?}");
        }
    }

    #[test]
    fn anomaly_colors_suspected_orange_unrecognized_red() {
        let bx = |kind: BoxKind| EditBox {
            id: 1,
            rect: egui::Rect::from_min_size(egui::pos2(0.1, 0.1), egui::vec2(0.2, 0.1)),
            kind,
        };
        // 分类：可信绿 / 只有疑似·预测位橙 / 完全无框红 / 可信+疑似橙
        assert_eq!(classify_frame(&[bx(BoxKind::Watermark)]), FrameClass::Normal);
        assert_eq!(classify_frame(&[bx(BoxKind::Manual)]), FrameClass::Normal);
        assert_eq!(classify_frame(&[bx(BoxKind::FalsePositive)]), FrameClass::Suspected);
        assert_eq!(
            classify_frame(&[bx(BoxKind::Watermark), bx(BoxKind::FalsePositive)]),
            FrameClass::Suspected
        );
        assert_eq!(classify_frame(&[]), FrameClass::Unrecognized);
        // 帧序：正常,疑似,疑似,无框,无框,正常+疑似,无框
        let frames = vec![
            vec![bx(BoxKind::Watermark)],
            vec![bx(BoxKind::FalsePositive)],
            vec![bx(BoxKind::FalsePositive)],
            vec![],
            vec![],
            vec![bx(BoxKind::Watermark), bx(BoxKind::FalsePositive)],
            vec![],
        ];
        // 红段在上、橙段在下；疑似段 is_unrec=false（橙），无框段=true（红）
        assert_eq!(
            anomaly_rows_from(&frames, &Default::default()),
            vec![(3, 4, true), (6, 6, true), (1, 2, false), (5, 5, false)]
        );
        // 计数：疑似不再计入未识别（旧全红 bug 的根源）
        assert_eq!(summary_from(&frames, &Default::default()), (2, 3, 3));
        // 全疑似（低分/预测位）时未识别为 0，异常条全橙不全红
        let all_suspected = vec![vec![bx(BoxKind::FalsePositive)]; 5];
        assert_eq!(summary_from(&all_suspected, &Default::default()), (0, 5, 0));
        assert_eq!(anomaly_rows_from(&all_suspected, &Default::default()), vec![(0, 4, false)]);
    }

    #[test]
    fn delete_all_fp_only_touches_orange_not_red() {
        let bx = |id: u64, kind: BoxKind| EditBox {
            id,
            rect: egui::Rect::from_min_size(egui::pos2(0.1, 0.1), egui::vec2(0.2, 0.1)),
            kind,
        };
        // 帧序：正常, 只有疑似, 无框(红), 可信+疑似, 无框(红)
        let mut frames = vec![
            vec![bx(1, BoxKind::Watermark)],
            vec![bx(2, BoxKind::FalsePositive)],
            vec![],
            vec![bx(3, BoxKind::Watermark), bx(4, BoxKind::FalsePositive)],
            vec![],
        ];
        let mut resolved = std::collections::HashSet::new();
        assert_eq!(
            anomaly_rows_from(&frames, &resolved),
            vec![(2, 2, true), (4, 4, true), (1, 1, false), (3, 3, false)]
        );
        // 删除所有误报：只删橙框；红帧原样保留，橙条消失且不转红
        let removed = remove_false_positives(&mut frames, &mut resolved);
        assert_eq!(removed.len(), 2);
        assert_eq!(frames[0].len(), 1);
        assert!(frames[1].is_empty() && frames[2].is_empty() && frames[4].is_empty());
        assert_eq!(frames[3].len(), 1);
        assert_eq!(frames[3][0].kind, BoxKind::Watermark);
        assert_eq!(
            anomaly_rows_from(&frames, &resolved),
            vec![(2, 2, true), (4, 4, true)],
            "只剩红色未识别条，删误报不得新增红条"
        );
        assert_eq!(summary_from(&frames, &resolved), (3, 0, 2));
        // 取消勾选恢复：橙框与橙条回来，红条不变
        restore_false_positives(&mut frames, &mut resolved, removed);
        assert_eq!(
            anomaly_rows_from(&frames, &resolved),
            vec![(2, 2, true), (4, 4, true), (1, 1, false), (3, 3, false)]
        );
        // 单删疑似框：橙条消失不转红；单删可信框后无框：转红必须处理
        delete_box_from(&mut frames, &mut resolved, 2);
        assert_eq!(
            anomaly_rows_from(&frames, &resolved),
            vec![(2, 2, true), (4, 4, true), (3, 3, false)]
        );
        delete_box_from(&mut frames, &mut resolved, 1);
        assert_eq!(
            anomaly_rows_from(&frames, &resolved),
            vec![(0, 0, true), (2, 2, true), (4, 4, true), (3, 3, false)]
        );
    }

    #[test]
    fn pure_template_needs_no_text_others_do() {
        // 纯模板：空/空白/有字都可开始（靠框选像素模板跟踪）
        assert_eq!(recognition_text_gate(0, ""), None);
        assert_eq!(recognition_text_gate(0, "   "), None);
        assert_eq!(recognition_text_gate(0, "小羊果鲜"), None);
        // 混合/纯OCR：空文字拦截并提示首帧识别填充，有字放行
        for idx in [1, 2] {
            let hint = recognition_text_gate(idx, "").expect("空文字应拦截");
            assert!(hint.contains("首帧识别"), "{hint}");
            assert!(recognition_text_gate(idx, "  ").is_some());
            assert_eq!(recognition_text_gate(idx, "小羊果鲜"), None);
        }
    }

    #[test]
    fn right_key_short_vs_long_press() {
        assert!(!long_press_triggered(0.0));
        assert!(!long_press_triggered(0.29));
        assert!(long_press_triggered(0.3));
        assert!(long_press_triggered(1.0));
    }

    // ---- 羽化实时预览 ----
    /// 竖条纹测试图 240x120（4px 黑白条），水印框 x60..180 y40..80
    fn stripes() -> Vec<u8> {
        let mut data = vec![0u8; 240 * 120 * 3];
        for y in 0..120usize {
            for x in 0..240usize {
                let v = if (x / 4) % 2 == 0 { 0 } else { 255 };
                let i = (y * 240 + x) * 3;
                data[i] = v;
                data[i + 1] = v;
                data[i + 2] = v;
            }
        }
        data
    }
    const BOX_NORM: (f32, f32, f32, f32) = (60.0 / 240.0, 40.0 / 120.0, 120.0 / 240.0, 40.0 / 120.0);

    #[test]
    fn scaled_blur_params_mapping() {
        // 1440x1080 源 -> 960x720 预览，缩放比 2/3：四参数同比例
        let p = scaled_blur_params(1440, 1080, 960, 720, 8.0, 18.0, 30.0, 10.0);
        assert!((p.scale - 2.0 / 3.0).abs() < 1e-6, "{p:?}");
        assert!((p.padding - 8.0 * 2.0 / 3.0).abs() < 1e-5, "{p:?}");
        assert_eq!(p.radius, 12);
        assert!((p.feather - 20.0).abs() < 1e-5, "{p:?}");
        assert!((p.corner - 10.0 * 2.0 / 3.0).abs() < 1e-5, "{p:?}");
        // 4K -> 960x540，缩放比 1/4：羽化 30 源像素 = 7.5 预览像素
        let p = scaled_blur_params(3840, 2160, 960, 540, 8.0, 18.0, 30.0, 10.0);
        assert!((p.scale - 0.25).abs() < 1e-6 && (p.feather - 7.5).abs() < 1e-6, "{p:?}");
        assert_eq!(p.radius, 5); // 18*0.25=4.5 四舍五入
        // 预览与源同尺寸：恒等映射
        let p = scaled_blur_params(960, 720, 960, 720, 8.0, 18.0, 6.0, 10.0);
        assert_eq!(p, ScaledBlurParams { scale: 1.0, padding: 8.0, radius: 18, feather: 6.0, corner: 10.0 });
    }

    #[test]
    fn feather_preview_visibly_widens_transition() {
        let orig = stripes();
        let render = |feather: f32| {
            render_blur_preview(240, 120, &orig, 240, 120, &[BOX_NORM], 0.0, 12.0, feather, 0.0)
        };
        // 框左侧外 30px 带内（y50..70）被改动的像素数：羽化越大越多
        let outside_changed = |f: &RgbFrame| {
            let mut n = 0;
            for y in 50..70usize {
                for x in 30..60usize {
                    if f.data[(y * 240 + x) * 3] != orig[(y * 240 + x) * 3] {
                        n += 1;
                    }
                }
            }
            n
        };
        let (c0, c6, c30) = (
            outside_changed(&render(0.0)),
            outside_changed(&render(6.0)),
            outside_changed(&render(30.0)),
        );
        assert_eq!(c0, 0, "羽化0框外不应改动");
        assert!(c6 > 0 && c30 > c6 * 2, "羽化渐变带应明显变宽: 0->{c0} 6->{c6} 30->{c30}");
        // 框外 10px 处：羽化6 不动，羽化30 已部分混合
        let px = |f: &RgbFrame, x: usize| f.data[(60 * 240 + x) * 3];
        assert_eq!(px(&render(6.0), 50), orig[(60 * 240 + 50) * 3]);
        assert_ne!(px(&render(30.0), 50), orig[(60 * 240 + 50) * 3]);
        // 框内边缘：羽化越大越接近原图（全模糊核心收缩），与导出算法一致
        let (hard, soft) = (px(&render(0.0), 62), px(&render(30.0), 62));
        assert!(soft > hard + 20, "框内边缘羽化应明显变淡: 硬边={hard} 羽化30={soft}");
        // 框中心始终全模糊（条纹抹平到中间灰）
        let center = px(&render(30.0), 120);
        assert!(center > 90 && center < 165, "center={center}");
    }

    #[test]
    fn blur_preview_matches_export_algorithm_at_source_size() {
        // 导出路径：pipeline::export_with_boxes 对每帧调
        // blur_rects_styled(源像素框, padding, strength半径, feather, corner)。
        // 预览帧=源尺寸时 render_blur_preview 必须逐字节一致。
        let orig = stripes();
        let preview = render_blur_preview(240, 120, &orig, 240, 120, &[BOX_NORM], 8.0, 18.0, 30.0, 10.0);
        let mut export = RgbFrame { width: 240, height: 120, data: orig.clone() };
        blur_rects_styled(&mut export, &[ImgRect::new(60.0, 40.0, 120.0, 40.0)], 8.0, 18, 30.0, 10.0);
        assert_eq!(preview.data, export.data);
    }

    #[test]
    fn padding_strength_corner_also_live_in_preview() {
        let orig = stripes();
        let render = |padding: f32, strength: f32, corner: f32| {
            render_blur_preview(240, 120, &orig, 240, 120, &[BOX_NORM], padding, strength, 0.0, corner)
        };
        let px = |f: &RgbFrame, x: usize, y: usize| f.data[(y * 240 + x) * 3];
        // 边距：框外 5px，边距0 不动、边距10 被模糊
        assert_eq!(px(&render(0.0, 12.0, 0.0), 55, 60), orig[(60 * 240 + 55) * 3]);
        assert_ne!(px(&render(10.0, 12.0, 0.0), 55, 60), orig[(60 * 240 + 55) * 3]);
        // 圆角：大圆角时框角像素不动，圆角0 时被模糊
        assert_eq!(px(&render(0.0, 12.0, 20.0), 61, 41), orig[(41 * 240 + 61) * 3]);
        assert_ne!(px(&render(0.0, 12.0, 0.0), 61, 41), orig[(41 * 240 + 61) * 3]);
        // 强度：强度越大框内条纹残差越小（与中间灰的平均偏差）
        let residual = |f: &RgbFrame| -> f32 {
            let mut s = 0f32;
            for x in 90..150usize {
                s += (px(f, x, 60) as f32 - 127.5).abs();
            }
            s / 60.0
        };
        assert!(residual(&render(0.0, 30.0, 0.0)) < residual(&render(0.0, 2.0, 0.0)));
    }

    #[test]
    fn blur_preview_key_tracks_feather_drag() {
        let boxes = vec![EditBox {
            id: 1,
            rect: egui::Rect::from_min_size(egui::pos2(0.25, 0.3), egui::vec2(0.5, 0.1)),
            kind: BoxKind::Watermark,
        }];
        // 拖滑杆显现模糊时：羽化每个新值都换键 -> 同帧重渲染
        let key = |feather: f32| {
            blur_preview_key(true, Some(3), 0x1234, 1440, 1080, 960, 720, &boxes, 8.0, 18.0, feather, 10.0)
        };
        assert_eq!(key(6.0), key(6.0));
        assert_ne!(key(6.0), key(6.5));
        assert_ne!(key(6.0), key(30.0));
        // 无框时拖滑杆不换键（画面不变，不白上传）
        let empty = |feather: f32| {
            blur_preview_key(true, Some(3), 0x1234, 1440, 1080, 960, 720, &[], 8.0, 18.0, feather, 10.0)
        };
        assert_eq!(empty(0.0), empty(30.0));
    }

    #[test]
    fn preview_blur_any_frame_with_box_while_slider_active() {
        // 任意帧框选后调滑杆显示该帧模糊，不只第一帧；没框不显示
        assert!(!preview_blur_visible(None, 0, Some(0), true));
        for slider in 0..4 {
            assert!(preview_blur_visible(Some(slider), 0, Some(0), true), "滑杆{slider}");
            assert!(preview_blur_visible(Some(slider), 30, Some(30), true), "第30帧滑杆{slider}");
            assert!(preview_blur_visible(Some(slider), 100, Some(100), true));
        }
        assert!(!preview_blur_visible(Some(0), 30, Some(30), false)); // 没框不处理
        assert!(!preview_blur_visible(Some(0), 30, Some(29), true));
        assert!(!preview_blur_visible(Some(0), 30, None, true));
    }
    #[test]
    fn fp_delete_two_step_checkbox_then_button() {
        // 勾选只武装不删；没删过取消只解除武装；删过取消才恢复
        assert_eq!(fp_checkbox_action(false, false, true), FpCheckboxAction::Arm);
        assert_eq!(fp_checkbox_action(true, false, false), FpCheckboxAction::Disarm);
        assert_eq!(fp_checkbox_action(true, true, false), FpCheckboxAction::Restore);
        assert_eq!(fp_checkbox_action(false, false, false), FpCheckboxAction::Noop);
        assert_eq!(fp_checkbox_action(true, false, true), FpCheckboxAction::Noop);
        // 点按钮：已勾选+没删过+有橙色误报才真删，其余只提示
        assert_eq!(fp_delete_action(true, false, 3), FpDeleteAction::Delete);
        assert_eq!(fp_delete_action(false, false, 3), FpDeleteAction::NotChecked);
        assert_eq!(fp_delete_action(true, true, 0), FpDeleteAction::AlreadyDeleted);
        assert_eq!(fp_delete_action(true, false, 0), FpDeleteAction::NoFalsePositive);
    }

    #[test]
    fn propagate_button_clickable_with_box_prompts_until_edited() {
        // 有框即可点（不因还没改框灰掉），无框才不可点
        assert!(propagate_button_enabled(true));
        assert!(!propagate_button_enabled(false));
        // 未改框点击：提示先拖动框，不传播
        let prompt = propagate_click_prompt(true, false).expect("未改框应提示");
        assert!(prompt.contains("先拖动框"), "{prompt}");
        // 改过框点击：无提示，按范围+方向传播
        assert_eq!(propagate_click_prompt(true, true), None);
        // 没勾选手动修正：提示先勾选
        let prompt = propagate_click_prompt(false, true).expect("未勾选应提示");
        assert!(prompt.contains("勾选"), "{prompt}");
    }


    #[test]
    fn propagate_ranges_frames_and_seconds() {
        assert_eq!(PROPAGATE_RANGE_LABELS, ["前后10帧", "前后20帧", "前后1秒", "前后1.5秒", "前后2秒", "前后3秒"]);
        assert_eq!(propagate_span_frames(0, 30.0), 10);
        assert_eq!(propagate_span_frames(1, 30.0), 20);
        assert_eq!(propagate_span_frames(2, 30.0), 30);
        assert_eq!(propagate_span_frames(3, 30.0), 45);
        assert_eq!(propagate_span_frames(4, 30.0), 60);
        assert_eq!(propagate_span_frames(5, 24.0), 72);
        // 方向区间都含当前帧，边界截断；只向前=未来，只向后=过去
        assert_eq!(propagate_frame_range(50, 10, 0, 100), (50, 60));
        assert_eq!(propagate_frame_range(50, 10, 1, 100), (40, 50));
        assert_eq!(propagate_frame_range(50, 10, 2, 100), (40, 60));
        assert_eq!(propagate_frame_range(3, 10, 2, 100), (0, 13));
        assert_eq!(propagate_frame_range(97, 10, 2, 100), (87, 99));
    }

    #[test]
    fn correction_merge_only_range_anchor_manual() {
        use crate::io::recognize::Candidate;
        // 60帧旧框全错位；修正锚帧40，用户框(0.50,0.60)手动大小
        let mut frames: Vec<Vec<EditBox>> = (0..60).map(|i| vec![EditBox {
            id: i as u64 + 1,
            rect: egui::Rect::from_min_size(egui::pos2(0.10, 0.10), egui::vec2(0.10, 0.04)),
            kind: BoxKind::Watermark,
        }]).collect();
        let before: Vec<egui::Pos2> = frames.iter().map(|bs| bs[0].rect.min).collect();
        // 重识别结果（绝对帧号索引）：30..=50 新位置，锚帧结果故意不同
        let mut res = RecognitionResult::default();
        res.frames = vec![Vec::new(); 60];
        for fi in 30..=50 {
            res.frames[fi] = vec![Candidate {
                rect: ImgRect::new(480.0 + 2.0 * (fi as f32 - 40.0), 600.0, 75.0, 20.0),
                score: 0.9, suspected: fi == 35, source: "template-blob".into(),
            }];
        }
        let corrected = egui::Rect::from_min_size(
            egui::pos2(0.50, 0.60), egui::vec2(0.12, 0.05));
        let mut next_id = 1000;
        let changed = apply_correction_result(
            &mut frames, &res, 30, 50, 40, corrected, 1000.0, 1000.0, &mut next_id);
        assert_eq!(changed, 21);
        // 锚帧=用户修正框原样 Manual；其余=重识别位置+手动大小
        assert_eq!(frames[40][0].rect, corrected);
        assert_eq!(frames[40][0].kind, BoxKind::Manual);
        assert!((frames[30][0].rect.left() - 0.46).abs() < 1e-6);
        assert!((frames[50][0].rect.left() - 0.50).abs() < 1e-6);
        assert!((frames[30][0].rect.size() - corrected.size()).length() < 1e-6);
        assert_eq!(frames[35][0].kind, BoxKind::FalsePositive);
        // 范围外不动
        assert_eq!(frames[29][0].rect.min, before[29]);
        assert_eq!(frames[51][0].rect.min, before[51]);
    }

    // ---- 暂停预览已识别框 ----
    fn partial_result(n: usize) -> RecognitionResult {
        use crate::io::recognize::Candidate;
        RecognitionResult {
            frames: (0..n)
                .map(|i| {
                    vec![Candidate {
                        rect: ImgRect::new(100.0 + i as f32, 50.0, 160.0, 40.0),
                        score: 0.9,
                        suspected: i % 7 == 3,
                        source: "test".to_string(),
                    }]
                })
                .collect(),
            total: n,
            normal: n,
            suspected: 0,
            unrecognized: 0,
        }
    }

    #[test]
    fn paused_preview_keeps_recognized_boxes() {
        // 30 帧视频，上一轮旧框留在第 25 帧
        let mut frames: Vec<Vec<EditBox>> = vec![Vec::new(); 30];
        frames[25] = vec![EditBox {
            id: 999,
            rect: egui::Rect::from_min_size(egui::pos2(0.1, 0.1), egui::vec2(0.2, 0.1)),
            kind: BoxKind::Watermark,
        }];
        let mut next_id = 1u64;
        // 识别到 10 帧后暂停：已识别帧框进预览，暂停不清空
        let applied = merge_partial_frames(
            &mut frames, 0, &partial_result(10), 1440.0, 1080.0,
            Some((160.0 / 1440.0, 40.0 / 1080.0)), &mut next_id,
        );
        assert_eq!(applied, 10);
        assert_eq!(frames[5].len(), 1);
        assert!((frames[5][0].rect.left() - 105.0 / 1440.0).abs() < 1e-6);
        assert_eq!(frames[3][0].kind, BoxKind::FalsePositive); // 疑似误报如实呈现
        // 暂停期间逐帧/拖进度条：已识别帧可见，未识别帧不拿旧框冒充
        assert_eq!(visible_boxes(&frames[5], true, 5, applied).len(), 1);
        assert_eq!(visible_boxes(&frames[25], true, 25, applied).len(), 0);
        assert_eq!(visible_boxes(&frames[25], false, 25, applied).len(), 1);
        // 手动框在未识别帧仍可见（锚框不消失）
        frames[25][0].kind = BoxKind::Manual;
        assert_eq!(visible_boxes(&frames[25], true, 25, applied).len(), 1);
        frames[25][0].kind = BoxKind::Watermark;
        // 继续识别到 20 帧：只追加，已预览帧的框 id 不变（选中不丢）
        let id5 = frames[5][0].id;
        let applied = merge_partial_frames(
            &mut frames, applied, &partial_result(20), 1440.0, 1080.0,
            Some((160.0 / 1440.0, 40.0 / 1080.0)), &mut next_id,
        );
        assert_eq!(applied, 20);
        assert_eq!(frames[5][0].id, id5);
        assert_eq!(frames[15].len(), 1);
        // 重复合并同一增量不回退、不重复
        let applied2 = merge_partial_frames(
            &mut frames, applied, &partial_result(20), 1440.0, 1080.0, None, &mut next_id,
        );
        assert_eq!(applied2, 20);
        assert_eq!(frames[15].len(), 1);
    }
}
