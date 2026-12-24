//! GUI v2：严格按已确认 UI 草稿 v21（1720x940）实现。
//! 三栏：左控制 / 中预览+底部进度 / 右异常列表。白天/黑夜主题切换。
//! 识别与导出状态机、框编辑（选中/拖动/四种删除/撤销/还原）、
//! 预览 Ctrl+滚轮以鼠标为中心缩放 + 平移 + 双击恢复适应窗口。
//! 识别接 io::recognize 子进程（PP-OCRv6 medium+v5_server+模板），
//! 导出走 io::pipeline::export_with_boxes（逐帧多框/羽化/圆角/VBR 码率对齐）；
//! 演示数据时只走状态进度（不生成文件）。

use crate::core::frame::Rect as ImgRect;
use crate::io::ffmpeg::{extract_frame, find_ffmpeg, probe, VideoInfo};
use crate::io::pipeline::{export_with_boxes, ExportOptions, ExportReport, ProcessError};
use crate::io::ffmpeg::{BitrateMode, VideoCodec};
use crate::io::recognize::{first_frame_ocr, recognize_video_with_options, warmup_ocr, write_crop_bmp, RecognitionResult};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const DESIGN_W: f32 = 1720.0;
const DESIGN_H: f32 = 940.0;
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
    removed_fp: Vec<(usize, EditBox)>,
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

#[derive(Default)]
struct RecShared {
    progress: (usize, usize),
    result: Option<Result<RecognitionResult, String>>,
    running: bool,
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
fn load_technique_idx() -> usize {
    std::fs::read_to_string(settings_path()).ok()
        .and_then(|t| t.lines().find_map(|l| l.strip_prefix("technique=")).map(|v| v.trim().to_string()))
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v <= 2)
        .unwrap_or(1) // 默认混合
}
fn save_technique_idx(idx: usize) {
    let _ = std::fs::write(settings_path(), format!("technique={idx}\n"));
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
    propagate_idx: usize, // 0..5 = 前后0.3/0.5/1/1.5/2/3秒，默认4=2秒
    pending_manual: Option<(usize, egui::Vec2, egui::Vec2)>, // 待传播(帧,位移,手动框大小)
    propagate_dir_idx: usize, // 0只向前 1只向后 2前后都改(默认)
    rec_paused: bool,
    codec_idx: usize,     // 0 H.264 1 H.265
    bitrate_idx: usize,   // 0跟随源 1固定质量
    open_dropdown: Option<usize>,
    output_name: String,
    direct_export: bool,
    status: String,
    // 帧与框
    total_frames: usize,
    fps: f64,
    duration: f64,
    current_frame: usize, // 0-based
    frames: Vec<Vec<EditBox>>,
    next_id: u64,
    selected: Option<u64>,
    delete_all_fp: bool,
    removed_fp: Vec<(usize, EditBox)>,
    undo_stack: Vec<Snapshot>,
    redo_stack: Vec<Snapshot>,
    demo: bool,
    demo_summary: Option<(usize, usize, usize)>, // 已框到, 疑似误报帧, 未识别帧（草稿演示数）
    phase: Phase,
    phase_started: Option<Instant>,
    playing: bool,
    last_play_tick: Option<Instant>,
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
    // 真实画面
    texture: Option<egui::TextureHandle>,
    texture_dirty: bool,
    preview_rgb: Option<(u32, u32, Vec<u8>)>,
    loaded_frame: Option<usize>,
    shared: Arc<Mutex<SharedState>>,
    rec_shared: Arc<Mutex<RecShared>>,
    ocr_shared: Arc<Mutex<OcrShared>>,
    cancel: Arc<AtomicBool>,
    frame_counter: u64,
    last_window_rect: Option<egui::Rect>,
    screenshot_path: Option<String>,
}

impl Default for App {
    fn default() -> Self {
        let mut app = Self {
            dark: true,
            input_name: String::new(),
            input_path: None,
            video_meta: String::new(),
            info: None,
            text: String::new(),
            first_frame_hint: String::new(),
            padding: 8.0,
            strength: 18.0,
            feather: 6.0,
            corner: 10.0,
            format_idx: 0,
            technique_idx: load_technique_idx(), // 默认混合(1)，恢复上次选择
            passes_idx: 2,
            max_boxes_idx: 0,
            propagate_manual: true,
            propagate_idx: 4,
            pending_manual: None,
            propagate_dir_idx: 2,
            rec_paused: false,
            codec_idx: 0,
            bitrate_idx: 0,
            open_dropdown: None,
            output_name: String::new(),
            direct_export: false,
            status: String::new(),
            total_frames: 0,
            fps: 30.0,
            duration: 0.0,
            current_frame: 0,
            frames: Vec::new(),
            next_id: 1,
            selected: None,
            delete_all_fp: false,
            removed_fp: Vec::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            demo: false,
            demo_summary: None,
            phase: Phase::Idle,
            phase_started: None,
            playing: false,
            last_play_tick: None,
            zoom: 1.0,
            pan: egui::Vec2::ZERO,
            drag_box: None,
            create_start: None,
            create_current: None,
            pan_drag: None,
            right_press_box: None,
            scrubbing: false,
            texture: None,
            texture_dirty: false,
            preview_rgb: None,
            loaded_frame: None,
            shared: Arc::new(Mutex::new(SharedState::default())),
            rec_shared: Arc::new(Mutex::new(RecShared::default())),
            ocr_shared: Arc::new(Mutex::new(OcrShared::default())),
            cancel: Arc::new(AtomicBool::new(false)),
            frame_counter: 0,
            last_window_rect: None,
            screenshot_path: std::env::var("WATERMARK_UI_SCREENSHOT").ok(),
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
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            frames: self.frames.clone(),
            delete_all_fp: self.delete_all_fp,
            removed_fp: self.removed_fp.clone(),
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
        self.removed_fp = snap.removed_fp;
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
        for boxes in self.frames.iter_mut() {
            boxes.retain(|b| b.id != id);
        }
        if self.selected == Some(id) {
            self.selected = None;
        }
        self.status = "已删除选中框（Ctrl+Z 可撤销）。".to_string();
    }

    fn set_delete_all_fp(&mut self, on: bool) {
        if on == self.delete_all_fp {
            return;
        }
        self.push_undo();
        if on {
            self.removed_fp.clear();
            for (i, boxes) in self.frames.iter_mut().enumerate() {
                let mut kept = Vec::new();
                for b in boxes.drain(..) {
                    if b.kind == BoxKind::FalsePositive {
                        self.removed_fp.push((i, b));
                    } else {
                        kept.push(b);
                    }
                }
                *boxes = kept;
            }
            self.status = "已删除所有疑似误报框（取消勾选可恢复）。".to_string();
        } else {
            let removed = std::mem::take(&mut self.removed_fp);
            for (i, b) in removed {
                if i < self.frames.len() {
                    self.frames[i].push(b);
                }
            }
            self.status = "已恢复疑似误报框。".to_string();
        }
        self.delete_all_fp = on;
        self.selected = None;
    }

    fn recognized(&self) -> bool {
        matches!(self.phase, Phase::Recognized | Phase::Exporting | Phase::Done)
    }

    /// (已框到帧, 疑似误报帧, 未识别帧)
    fn summary(&self) -> (usize, usize, usize) {
        if !self.recognized() {
            return (0, 0, 0);
        }
        let mut boxed = 0;
        let mut fp = 0;
        let mut unrec = 0;
        for boxes in &self.frames {
            let has_wm = boxes.iter().any(|b| b.kind != BoxKind::FalsePositive);
            let has_fp = boxes.iter().any(|b| b.kind == BoxKind::FalsePositive);
            if has_wm {
                boxed += 1;
            } else {
                unrec += 1;
            }
            if has_fp {
                fp += 1;
            }
        }
        (boxed, fp, unrec)
    }

    /// 异常行：(起始帧0based, 结束帧0based, 是否未识别)；未识别连续段合并。
    fn anomaly_rows(&self) -> Vec<(usize, usize, bool)> {
        if !self.recognized() {
            return Vec::new();
        }
        let mut rows = Vec::new();
        let mut i = 0;
        while i < self.frames.len() {
            let has_wm = self.frames[i].iter().any(|b| b.kind != BoxKind::FalsePositive);
            if !has_wm {
                let start = i;
                while i < self.frames.len()
                    && !self.frames[i].iter().any(|b| b.kind != BoxKind::FalsePositive)
                {
                    i += 1;
                }
                rows.push((start, i - 1, true));
            } else {
                if self.frames[i].iter().any(|b| b.kind == BoxKind::FalsePositive) {
                    rows.push((i, i, false));
                }
                i += 1;
            }
        }
        rows
    }

    fn current_boxes(&self) -> &[EditBox] {
        self.frames.get(self.current_frame).map(|v| v.as_slice()).unwrap_or(&[])
    }

    fn goto_frame(&mut self, frame: usize) {
        self.current_frame = frame.min(self.total_frames.saturating_sub(1));
        self.selected = None;
        self.load_real_frame();
    }

    fn load_real_frame(&mut self) {
        if self.demo {
            return;
        }
        let (Some(path), Some(info)) = (self.input_path.clone(), self.info.clone()) else {
            return;
        };
        if self.loaded_frame == Some(self.current_frame) {
            return;
        }
        if let Ok(ffmpeg) = find_ffmpeg() {
            let t = self.current_frame as f64 / self.fps.max(1.0);
            if let Ok(frame) = extract_frame(&ffmpeg, &path, &info, t) {
                self.preview_rgb = Some((frame.width, frame.height, frame.data));
                self.texture_dirty = true;
                self.loaded_frame = Some(self.current_frame);
            }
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
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.delete_all_fp = false;
        self.removed_fp.clear();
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
                self.info = Some(info);
                self.current_frame = 0;
                self.frames = vec![Vec::new(); self.total_frames];
                self.loaded_frame = None;
                self.load_real_frame();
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

    fn start_first_frame_ocr(&mut self) {
        if self.technique_idx == 0 {
            // 纯模板零OCR：首帧不读字，文字手动填写
            self.first_frame_hint = "纯模板模式：请手动填写水印文字".to_string();
            self.status = "纯模板跟踪不使用OCR，请手动填写水印文字后开始识别。".to_string();
            return;
        }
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
        let crop = self.preview_rgb.as_ref().and_then(|(w, h, rgb)| {
            write_crop_bmp(rgb, *w, *h, anchor).ok().map(|p| {
                let info = self.info.as_ref();
                let (vw, vh) = info.map(|i| (i.width, i.height)).unwrap_or((*w, *h));
                let sx = *w as f32 / vw.max(1) as f32;
                let sy = *h as f32 / vh.max(1) as f32;
                (p, ImgRect::new(0.0, 0.0, (anchor.w * sx) + 16.0, (anchor.h * sy) + 16.0))
            })
        });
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
        self.removed_fp.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.demo = false;
        self.demo_summary = None;
        self.phase = Phase::Idle;
        self.phase_started = None;
        self.playing = false;
        self.zoom = 1.0;
        self.pan = egui::Vec2::ZERO;
        self.texture = None;
        self.preview_rgb = None;
        self.loaded_frame = None;
        crate::log::log("清除视频");
        self.status = "已清除视频，可重新选择或拖入。".to_string();
    }

    fn apply_manual_propagation(&mut self) {
        let Some((frame, delta, manual_size)) = self.pending_manual.take() else { return };
        self.push_undo();
        let secs = [0.3f64, 0.5, 1.0, 1.5, 2.0, 3.0][self.propagate_idx.min(5)];
        let span = (self.fps.max(1.0) * secs).round() as usize;
        // 方向：只向前=当前帧往前，只向后=当前帧往后，前后都改；当前帧无论如何都改
        let (lo, hi) = match self.propagate_dir_idx {
            0 => (frame.saturating_sub(span), frame),
            1 => (frame, (frame + span).min(self.frames.len().saturating_sub(1))),
            _ => (frame.saturating_sub(span), (frame + span).min(self.frames.len().saturating_sub(1))),
        };
        for fi in lo..=hi {
            if fi == frame { continue; }
            for bb in self.frames[fi].iter_mut() {
                if bb.kind != BoxKind::FalsePositive {
                    // 手动框大小优先（大或小都听用户的），覆盖自动识别大小
                    let size = manual_size;
                    let min = egui::pos2(
                        (bb.rect.left() + delta.x).clamp(-0.2, 1.0),
                        (bb.rect.top() + delta.y).clamp(-0.2, 1.0),
                    );
                    bb.rect = egui::Rect::from_min_size(min, size);
                    bb.kind = BoxKind::Manual;
                }
            }
        }
        crate::log::log(&format!("手动修正传播: 帧{frame} 前后{secs}秒 ({lo}-{hi}) 位移={:.3},{:.3}", delta.x, delta.y));
        self.status = format!("已对前后{secs}秒按修正位置重新框选（Ctrl+Z可撤销）。");
    }

    fn start_recognition(&mut self) {
        if self.recognized() {
            self.status = "已识别完成，保留现有结果，不重新识别。清除视频后可重新识别。".to_string();
            return;
        }
        if self.text.trim().is_empty() {
            self.status = "请先填写水印文字（或点「首帧识别」）。".to_string();
            return;
        }
        let (Some(path), Some(anchor)) = (self.input_path.clone(), self.anchor_box_px()) else {
            self.status = "请先导入视频并拖框框住完整水印，再开始识别。".to_string();
            return;
        };
        self.cancel.store(false, Ordering::Relaxed);
        {
            let mut r = self.rec_shared.lock().unwrap();
            r.running = true;
            r.result = None;
            r.progress = (0, self.total_frames.max(1));
        }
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
            let result = recognize_video_with_options(&path, &text, anchor, total_hint, &technique, ocr_passes, max_boxes, Some(&pause_file), &progress, &cancel);
            if let Ok(mut r) = shared.lock() {
                r.running = false;
                r.result = Some(result);
            }
        });
        crate::log::log(&format!("开始识别: 技术={} OCR遍数={} 文字={:?} 锚框={:.0},{:.0},{:.0},{:.0} 总帧={}", ["template","hybrid","ocr"][self.technique_idx.min(2)], if self.technique_idx==0 {0} else {self.passes_idx.min(4)+1}, self.text.trim(), anchor.x, anchor.y, anchor.w, anchor.h, self.total_frames));
        self.phase = Phase::Recognizing;
        self.phase_started = Some(Instant::now());
        self.status = "识别中…逐帧全画面识别 0 帧".to_string();
    }

    fn poll_recognition(&mut self) {
        let (progress, taken) = {
            let Ok(mut r) = self.rec_shared.lock() else { return };
            (r.progress, r.result.take())
        };
        if self.phase == Phase::Recognizing && taken.is_none() {
            self.status = format!(
                "识别中…逐帧全画面识别 {}/{} 帧",
                progress.0, progress.1
            );
        }
        if let Some(result) = taken {
            match result {
                Ok(res) => self.finish_recognition_result(res),
                Err(e) => {
                    crate::log::log(&format!("识别失败: {e}"));
                    self.phase = Phase::Idle;
                    self.phase_started = None;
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
        self.delete_all_fp = false;
        self.removed_fp.clear();
        self.selected = None;
        self.demo_summary = None;
        self.phase = Phase::Recognized;
        self.phase_started = None;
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
            let now = Instant::now();
            let step = 1.0 / self.fps.max(1.0);
            if self.last_play_tick.map(|t| now.duration_since(t).as_secs_f64() >= step).unwrap_or(true) {
                self.last_play_tick = Some(now);
                if self.current_frame + 1 >= self.total_frames {
                    self.playing = false;
                } else {
                    self.current_frame += 1;
                    self.selected = None;
                    if !self.demo {
                        self.load_real_frame();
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
        .with_inner_size([DESIGN_W * 0.8, DESIGN_H * 0.8])
        .with_min_inner_size([1100.0, 620.0])
        .with_title("视频水印跟踪区域模糊 v2");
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
        "视频水印跟踪区域模糊 v2",
        options,
        Box::new(|cc| {
            install_cjk_font(&cc.egui_ctx);
            Ok(Box::new(App::default()))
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
    fn r(&self, x: f32, y: f32, x2: f32, y2: f32) -> egui::Rect {
        egui::Rect::from_min_max(
            egui::pos2(x * self.sx + self.offset.x, y * self.sy + self.offset.y),
            egui::pos2(x2 * self.sx + self.offset.x, y2 * self.sy + self.offset.y),
        )
    }
    fn p(&self, x: f32, y: f32) -> egui::Pos2 {
        egui::pos2(x * self.sx + self.offset.x, y * self.sy + self.offset.y)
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
    ) -> bool {
        let painter = ui.painter().clone();
        text(&painter, l, 36.0, y, label, 15.0, pal.text);
        let value_text = format!("{:.0}{suffix}", *value);
        let vw = value_text.len() as f32 * 8.0;
        text(&painter, l, 336.0 - vw, y, &value_text, 13.0, pal.muted);
        let rect = l.r(36.0, y + 20.0, 336.0, y + 42.0);
        let mut changed = false;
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
        });
        changed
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
            if self.frame_counter == 12 {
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
                text(&painter, l, 16.0, 13.0, "视频水印跟踪区域模糊 v2", 19.0, pal.text);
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
        // (框x, 框y, 框宽, 选项, 当前下标)
        let specs: [(f32, f32, f32, &[&str], usize); 8] = [
            (36.0, 318.0, 144.0, &["纯模板跟踪", "混合（模板+OCR纠偏）", "纯OCR文字识别"], self.technique_idx),
            (188.0, 318.0, 72.0, &["1 遍", "2 遍", "3 遍", "4 遍", "5 遍"], self.passes_idx),
            (268.0, 318.0, 68.0, &["1 框", "2 框", "3 框", "4 框", "5 框"], self.max_boxes_idx),
            (176.0, 688.0, 76.0, &["前后0.3秒", "前后0.5秒", "前后1秒", "前后1.5秒", "前后2秒", "前后3秒"], self.propagate_idx),
            (252.0, 668.0, 84.0, &["只向前", "只向后", "前后都改"], self.propagate_dir_idx),
            (36.0, 558.0, 92.0, &["MP4", "MKV", "MOV"], self.format_idx),
            (140.0, 558.0, 92.0, &["H.264", "H.265"], self.codec_idx),
            (244.0, 558.0, 92.0, &["跟随源", "固定质量"], self.bitrate_idx),
        ];
        let (x, y, w, options, current) = specs[open.min(7)];
        let painter = ui.painter().clone();
        let h = options.len() as f32 * 34.0;
        let rect = l.r(x, y + 36.0, x + w, y + 36.0 + h);
        painter.rect_filled(rect, l.v(6.0), pal.panel);
        painter.rect_stroke(rect, l.v(6.0), egui::Stroke::new(1.5_f32, pal.blue), egui::StrokeKind::Inside);
        for (i, opt) in options.iter().enumerate() {
            let oy = y + 36.0 + i as f32 * 34.0;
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
                        save_technique_idx(i);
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
                    _ => self.propagate_dir_idx = i,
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

        let mut v = self.padding;
        if self.slider_row(ui, l, pal, 362.0, "模糊边距", &mut v, 0.0..=30.0, " px") {
            self.padding = v;
        }
        let mut v = self.strength;
        if self.slider_row(ui, l, pal, 406.0, "模糊强度", &mut v, 1.0..=40.0, "") {
            self.strength = v;
        }
        let mut v = self.feather;
        if self.slider_row(ui, l, pal, 450.0, "羽化", &mut v, 0.0..=30.0, " px") {
            self.feather = v;
        }
        let mut v = self.corner;
        if self.slider_row(ui, l, pal, 494.0, "圆角", &mut v, 0.0..=40.0, " px") {
            self.corner = v;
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
        let prop_dirs = ["只向前", "只向后", "前后都改"];
        if self.dropdown_enabled(ui, l, pal, 7, l.r(252.0, 668.0, 336.0, 688.0), prop_dirs[self.propagate_dir_idx.min(2)], self.propagate_manual) {
            self.open_dropdown = if self.open_dropdown == Some(7) { None } else { Some(7) };
        }
        if self.checkbox(ui, l, "propagate", 36.0, 692.0, "手动改一帧重新框选", self.propagate_manual, pal.text, pal) {
            self.propagate_manual = !self.propagate_manual;
        }
        let prop_ranges = ["前后0.3秒", "前后0.5秒", "前后1秒", "前后1.5秒", "前后2秒", "前后3秒"];
        if self.dropdown_enabled(ui, l, pal, 6, l.r(176.0, 688.0, 252.0, 712.0), prop_ranges[self.propagate_idx.min(5)], self.propagate_manual) {
            self.open_dropdown = if self.open_dropdown == Some(6) { None } else { Some(6) };
        }
        // 手动修正传播专用开始按钮：点它才对前后选定范围重新框选
        if self.button(ui, l, "propagate_start", l.r(256.0, 688.0, 336.0, 712.0), "开始修正", pal.green, pal.green_text, 13.0, self.propagate_manual && self.pending_manual.is_some()) {
            self.apply_manual_propagation();
        }

        let busy = matches!(self.phase, Phase::Recognizing | Phase::Exporting);
        let start_label = if self.phase == Phase::Recognizing { "识别中…" } else { "开始识别" };
        if self.button(ui, l, "start", l.r(36.0, 714.0, 140.0, 758.0), start_label, pal.green, pal.green_text, 16.0, !busy) {
            self.start_recognition();
        }
        let pause_label = if self.rec_paused { "继续识别" } else { "暂停识别" };
        if self.button(ui, l, "pause_rec", l.r(148.0, 714.0, 236.0, 758.0), pause_label, pal.btn, pal.btn_text, 15.0, self.phase == Phase::Recognizing) {
            self.rec_paused = !self.rec_paused;
            if self.rec_paused {
                let _ = std::fs::write(pause_file_path(), "pause");
                self.status = "识别已暂停，点继续识别恢复。".to_string();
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
        if self.button(ui, l, "export", l.r(36.0, 768.0, 336.0, 812.0), export_label, pal.btn, pal.btn_text, 16.0, export_enabled) {
            self.start_export();
        }

        let (boxed, fp, unrec) = self.summary();
        if self.recognized() {
        text(&painter, l, 36.0, 826.0, &format!("识别结果：已框到 {boxed} / {} 帧", self.total_frames), 14.0, pal.text);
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
        self.draw_dropdown_overlay(ui, l, pal);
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
            if self.texture_dirty || self.texture.is_none() {
                if let Some((w, h, data)) = &self.preview_rgb {
                    let image = egui::ColorImage::from_rgb([*w as usize, *h as usize], data);
                    self.texture = Some(ctx.load_texture("preview", image, Default::default()));
                    self.texture_dirty = false;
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

        // ---- 框 ----
        let boxes: Vec<EditBox> = self.current_boxes().to_vec();
        let chars: Vec<char> = self.text.chars().collect();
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
                    // 模糊参数实时预览：边距/羽化/圆角以半透明层示意（调滑杆时可见）
                    if ctx.input(|i| i.pointer.any_down()) && self.zoom <= 1.01 {
                        let pad = self.padding * l.scale();
                        let blur_rect = r.expand(pad);
                        clip.rect_filled(
                            blur_rect,
                            l.v(self.corner),
                            egui::Color32::from_rgba_unmultiplied(120, 130, 120, 90),
                        );
                    }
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
        let has_wm = boxes.iter().any(|b| b.kind != BoxKind::FalsePositive);
        let badge = l.r(1108.0, 84.0, 1320.0, 118.0);
        if self.recognized() && has_wm {
            painter.rect_filled(badge, l.v(6.0), pal.green);
            painter.text(badge.center(), egui::Align2::CENTER_CENTER, "本帧已识别", l.f(15.0), pal.green_text);
        } else if self.recognized() {
            painter.rect_filled(badge, l.v(6.0), egui::Color32::from_rgb(150, 40, 40));
            painter.text(badge.center(), egui::Align2::CENTER_CENTER, "本帧未识别", l.f(15.0), egui::Color32::WHITE);
        }
        if self.zoom > 1.01 {
            text(&painter, l, 392.0, 700.0, &format!("缩放 {:.0}%（双击恢复适应窗口）", self.zoom * 100.0), 13.0, egui::Color32::WHITE);
        }

        // ---- 预览交互：选框/拖框/右键删/平移/Ctrl+滚轮缩放/双击恢复 ----
        let resp = ui.interact(area, egui::Id::new("preview"), egui::Sense::click_and_drag());
        let pointer = ctx.input(|i| i.pointer.hover_pos());
        // Ctrl+滚轮以鼠标为中心缩放
        // egui 把 Ctrl+滚轮转成 zoom_delta（smooth_scroll_delta 为0，旧版因此失效）
        let (ctrl, scroll, zoom_delta) = ctx.input(|i| {
            (i.modifiers.ctrl || i.modifiers.command, i.raw_scroll_delta.y, i.zoom_delta())
        });
        let scroll = if zoom_delta != 1.0 { (zoom_delta.ln()) * 500.0 } else { scroll };
        if (ctrl || zoom_delta != 1.0) && scroll != 0.0 {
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
                    self.pan += (pos - prev) / l.scale();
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
            if self.propagate_manual && self.recognized() {
                if let Some((id, _, _, start_rect)) = self.drag_box {
                    let frame = self.current_frame;
                    if let Some(b) = self.frames[frame].iter().find(|b| b.id == id) {
                        let delta = b.rect.min - start_rect.min;
                        if delta.length() > 0.0005 {
                            self.pending_manual = Some((frame, delta, b.rect.size()));
                            self.status = "已修正本帧，选好前后范围后点「开始修正」。".to_string();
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
                        self.status = "已手动补框（Ctrl+Z 可撤销）。".to_string();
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
        for (start, _end, is_unrec) in self.anomaly_rows() {
            let x = track.left() + track.width() * (start as f32 / self.total_frames.max(1) as f32);
            let color = if is_unrec { pal.red } else { pal.orange };
            painter.rect_filled(
                egui::Rect::from_min_max(egui::pos2(x - l.v(2.0), track.top() - l.v(5.0)), egui::pos2(x + l.v(2.0), track.bottom() + l.v(5.0))),
                1.0,
                color,
            );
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
        text(&painter, l, 392.0, 860.0, "左键选中+Delete / 右键删除", 11.0, pal.muted);
        text(&painter, l, 392.0, 878.0, "Ctrl+Z撤销 · Ctrl+Shift+Z还原", 11.0, pal.muted);
        text(&painter, l, 392.0, 896.0, "Ctrl+滚轮缩放 · 双击恢复", 11.0, pal.muted);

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
            self.playing = !self.playing;
            self.last_play_tick = None;
        }
        if self.button(ui, l, "next_frame", l.r(956.0, 852.0, 1056.0, 890.0), "下一帧", pal.btn, pal.btn_text, 15.0, true) {
            self.goto_frame(cur + 1);
        }
        if self.button(ui, l, "next_sec", l.r(1068.0, 852.0, 1168.0, 890.0), "下一秒", pal.btn, pal.btn_text, 15.0, true) {
            self.goto_frame(cur + sec_frames);
        }
    }

    fn draw_right(&mut self, ui: &mut egui::Ui, l: Layout, pal: &Palette) {
        let painter = ui.painter().clone();
        panel(&painter, l, l.r(1352.0, 68.0, 1704.0, 924.0), pal);
        text(&painter, l, 1372.0, 84.0, "异常帧列表", 17.0, pal.text);
        if !self.recognized() {
            text(&painter, l, 1372.0, 112.0, "识别完成后这里列出异常帧", 13.0, pal.muted);
            return;
        }
        text(&painter, l, 1372.0, 112.0, "点一下跳转到那一帧", 13.0, pal.muted);
        painter.rect_filled(l.r(1372.0, 139.0, 1384.0, 151.0), 1.0, pal.red);
        text(&painter, l, 1390.0, 136.0, "未识别（严重）", 14.0, pal.red);
        painter.rect_filled(l.r(1530.0, 139.0, 1542.0, 151.0), 1.0, pal.orange);
        text(&painter, l, 1548.0, 136.0, "疑似误报", 14.0, pal.orange);

        if self.checkbox(ui, l, "delete_all_fp", 1372.0, 164.0, "删除所有误报", self.delete_all_fp, pal.orange, pal) {
            let on = !self.delete_all_fp;
            self.set_delete_all_fp(on);
        }
        // 删除选中框：左边缘与上面黄色「疑似误报」对齐（x=1530），框贴字
        let del_enabled = self.selected.is_some();
        let del_rect = l.r(1530.0, 158.0, 1618.0, 190.0);
        let resp = ui.interact(del_rect, egui::Id::new("delete_selected"), egui::Sense::click());
        let fill = egui::Color32::from_rgb(70, 40, 40);
        painter.rect_filled(del_rect, l.v(6.0), fill);
        painter.rect_stroke(del_rect, l.v(6.0), egui::Stroke::new(1.5_f32, pal.red), egui::StrokeKind::Inside);
        painter.text(
            del_rect.center(),
            egui::Align2::CENTER_CENTER,
            "删除选中框",
            l.f(14.0),
            egui::Color32::from_rgb(255, 150, 150),
        );
        if del_enabled && resp.clicked() {
            if let Some(id) = self.selected {
                self.delete_box(id);
            }
        }

        let (_, _, unrec) = self.summary();
        text(
            &painter,
            l,
            1372.0,
            210.0,
            &format!("未识别 {unrec} 帧，必须处理完才能导出"),
            14.0,
            pal.red,
        );
        painter.line_segment([l.p(1372.0, 238.0), l.p(1684.0, 238.0)], egui::Stroke::new(1.0_f32, pal.panel_border));

        // 异常行：整片可滚轮滚动
        let rows = self.anomaly_rows();
        let list_rect = l.r(1372.0, 252.0, 1684.0, 908.0);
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
