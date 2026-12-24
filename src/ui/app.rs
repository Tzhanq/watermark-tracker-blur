//! GUI：导入视频 → 预览帧拖框选完整水印 → 输入文字/调边距强度 →
//! 开始处理（进度/取消）→ 不确定时间段列表 → 逐帧回看框（识别字实线、推算虚线）。
//! 处理逻辑全部走 io::pipeline，与 CLI 共用。

use crate::core::frame::{Rect, RgbFrame};
use crate::core::layout::WatermarkLayout;
use crate::io::ffmpeg::{extract_frame, find_ffmpeg, probe, VideoInfo};
use crate::io::pipeline::{
    default_output_path, process_video, ProcessError, ProcessOptions, ProcessReport,
};
use eframe::egui;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct SharedState {
    progress: (u64, u64),
    result: Option<Result<ProcessReport, String>>,
    running: bool,
}

pub struct App {
    input_path: String,
    output_path: String,
    text: String,
    info: Option<VideoInfo>,
    preview_time: f64,
    preview: Option<RgbFrame>,
    texture: Option<egui::TextureHandle>,
    texture_dirty: bool,
    initial_box: Option<Rect>,
    drag_start: Option<egui::Pos2>, // 图像坐标
    drag_current: Option<egui::Pos2>,
    padding: f32,
    blur_radius: u32,
    status: String,
    shared: Arc<Mutex<SharedState>>,
    cancel: Arc<AtomicBool>,
    report: Option<ProcessReport>,
    review_frame: u64,
    review_loaded_for: Option<u64>,
}

impl Default for App {
    fn default() -> Self {
        Self {
            input_path: String::new(),
            output_path: String::new(),
            text: String::new(),
            info: None,
            preview_time: 0.0,
            preview: None,
            texture: None,
            texture_dirty: false,
            initial_box: None,
            drag_start: None,
            drag_current: None,
            padding: 6.0,
            blur_radius: 12,
            status: "先导入一个视频，在画面上拖框框住完整水印文字。".to_string(),
            shared: Arc::new(Mutex::new(SharedState::default())),
            cancel: Arc::new(AtomicBool::new(false)),
            report: None,
            review_frame: 0,
            review_loaded_for: None,
        }
    }
}

pub fn run() -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1180.0, 820.0])
            .with_title("视频水印跟踪区域模糊"),
        ..Default::default()
    };
    eframe::run_native(
        "视频水印跟踪区域模糊",
        options,
        Box::new(|cc| {
            install_cjk_font(&cc.egui_ctx);
            Ok(Box::new(App::default()))
        }),
    )
    .map_err(|e| e.to_string())
}

/// egui 默认字体无中文，加载系统 CJK 字体；找不到则界面中文显示为方框并在状态栏提示。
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
            fonts.font_data.insert(
                "cjk".to_string(),
                egui::FontData::from_owned(bytes).into(),
            );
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

impl App {
    fn load_preview(&mut self) {
        let input = PathBuf::from(self.input_path.trim());
        if self.input_path.trim().is_empty() {
            self.status = "请先选择视频文件。".to_string();
            return;
        }
        let ffmpeg = match find_ffmpeg() {
            Ok(f) => f,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let info = match probe(&ffmpeg, &input) {
            Ok(i) => i,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        self.preview_time = self.preview_time.clamp(0.0, (info.duration_sec - 0.05).max(0.0));
        match extract_frame(&ffmpeg, &input, &info, self.preview_time) {
            Ok(frame) => {
                self.status = format!(
                    "已载入：{}x{}，{:.3} fps，时长 {:.1} 秒{}。在画面上拖框框住完整水印。",
                    info.width,
                    info.height,
                    info.fps,
                    info.duration_sec,
                    if info.has_audio { "，有音频" } else { "，无音频" }
                );
                self.preview = Some(frame);
                self.texture_dirty = true;
                if self.output_path.trim().is_empty() {
                    self.output_path = default_output_path(&input).to_string_lossy().to_string();
                }
                self.info = Some(info);
            }
            Err(e) => self.status = e,
        }
    }

    fn start_processing(&mut self) {
        let Some(info) = self.info.clone() else {
            self.status = "请先导入视频并载入预览。".to_string();
            return;
        };
        let Some(initial_box) = self.initial_box else {
            self.status = "请先在画面上拖框框住完整水印文字。".to_string();
            return;
        };
        if let Err(e) = WatermarkLayout::from_full_box(self.text.trim(), initial_box) {
            self.status = e;
            return;
        }
        let _ = info;
        let opts = ProcessOptions {
            input: PathBuf::from(self.input_path.trim()),
            output: PathBuf::from(self.output_path.trim()),
            text: self.text.trim().to_string(),
            initial_box,
            initial_time_sec: self.preview_time,
            padding: self.padding,
            blur_radius: self.blur_radius,
        };
        self.cancel.store(false, Ordering::Relaxed);
        {
            let mut shared = self.shared.lock().unwrap();
            shared.running = true;
            shared.result = None;
            shared.progress = (0, 1);
        }
        self.report = None;
        self.status = "处理中…".to_string();
        let shared = self.shared.clone();
        let cancel = self.cancel.clone();
        std::thread::spawn(move || {
            let shared_progress = shared.clone();
            let progress = move |done: u64, total: u64| {
                if let Ok(mut s) = shared_progress.lock() {
                    s.progress = (done, total);
                }
            };
            let result = process_video(&opts, &progress, &cancel).map_err(|e| match e {
                ProcessError::Cancelled => "已取消，半成品已删除。".to_string(),
                ProcessError::Message(m) => m,
            });
            if let Ok(mut s) = shared.lock() {
                s.running = false;
                s.result = Some(result);
            }
        });
    }

    fn poll_result(&mut self) {
        let mut taken = None;
        if let Ok(mut shared) = self.shared.lock() {
            if shared.result.is_some() {
                taken = shared.result.take();
            }
        }
        if let Some(result) = taken {
            match result {
                Ok(report) => {
                    self.status = format!(
                        "完成：{}。总帧 {}，跟上 {}，不确定 {} 帧。",
                        report.output.display(),
                        report.total_frames,
                        report.tracked_frames,
                        report.uncertain_frames()
                    );
                    self.review_frame = 0;
                    self.review_loaded_for = None;
                    self.report = Some(report);
                }
                Err(e) => self.status = e,
            }
        }
    }

    /// 回看：载入所选帧的原画面（叠加跟踪框）。
    fn load_review_frame(&mut self) {
        let Some(report) = &self.report else { return };
        if self.review_loaded_for == Some(self.review_frame) {
            return;
        }
        let time = self.review_frame as f64 / report.info.fps;
        if let Ok(ffmpeg) = find_ffmpeg() {
            let input = PathBuf::from(self.input_path.trim());
            if let Ok(frame) = extract_frame(&ffmpeg, &input, &report.info, time) {
                self.preview = Some(frame);
                self.texture_dirty = true;
                self.review_loaded_for = Some(self.review_frame);
            }
        }
    }
}

fn dashed_rect(painter: &egui::Painter, rect: egui::Rect, color: egui::Color32, width: f32) {
    let dash = 6.0;
    let gap = 4.0;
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
            painter.line_segment(
                [a + dir * t, a + dir * end],
                egui::Stroke::new(width, color),
            );
            t += dash + gap;
        }
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_result();
        let running = self.shared.lock().map(|s| s.running).unwrap_or(false);
        if running {
            ctx.request_repaint();
        }

        egui::SidePanel::left("controls")
            .resizable(false)
            .exact_width(320.0)
            .show(ctx, |ui| {
                ui.heading("视频水印跟踪模糊");
                ui.separator();
                ui.label("视频文件");
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [215.0, 22.0],
                        egui::TextEdit::singleline(&mut self.input_path),
                    );
                    if ui.button("选择…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("视频", &["mp4", "mkv", "mov", "avi", "webm", "flv"])
                            .pick_file()
                        {
                            self.input_path = path.to_string_lossy().to_string();
                            self.output_path.clear();
                            self.initial_box = None;
                            self.report = None;
                            self.preview_time = 0.0;
                            self.load_preview();
                        }
                    }
                });
                if let Some(info) = &self.info {
                    let max_t = (info.duration_sec - 0.05).max(0.0);
                    ui.horizontal(|ui| {
                        ui.label("预览时间(秒)");
                        if ui
                            .add(egui::Slider::new(&mut self.preview_time, 0.0..=max_t))
                            .changed()
                        {
                            self.load_preview();
                        }
                    });
                }
                ui.separator();
                ui.label("水印文字（固定文字，如人名）");
                ui.text_edit_singleline(&mut self.text);
                ui.label("在右侧画面上拖框，框住完整水印文字。");
                if let Some(b) = self.initial_box {
                    ui.label(format!(
                        "已框选：x={:.0} y={:.0} 宽={:.0} 高={:.0}",
                        b.x, b.y, b.w, b.h
                    ));
                    if ui.button("清除框选").clicked() {
                        self.initial_box = None;
                    }
                }
                ui.separator();
                ui.add(egui::Slider::new(&mut self.padding, 0.0..=30.0).text("模糊边距(像素)"));
                ui.add(
                    egui::Slider::new(&mut self.blur_radius, 1..=40).text("模糊强度(半径)"),
                );
                ui.separator();
                ui.label("输出文件（不覆盖已有文件）");
                ui.text_edit_singleline(&mut self.output_path);
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!running, egui::Button::new("开始处理"))
                        .clicked()
                    {
                        self.start_processing();
                    }
                    if ui
                        .add_enabled(running, egui::Button::new("取消"))
                        .clicked()
                    {
                        self.cancel.store(true, Ordering::Relaxed);
                    }
                });
                if running {
                    let (done, total) = self
                        .shared
                        .lock()
                        .map(|s| s.progress)
                        .unwrap_or((0, 1));
                    let frac = if total > 0 {
                        done as f32 / total as f32
                    } else {
                        0.0
                    };
                    ui.add(
                        egui::ProgressBar::new(frac.clamp(0.0, 1.0))
                            .text(format!("{done}/{total} 帧")),
                    );
                }
                ui.separator();
                ui.label(&self.status);
                // 先克隆回看所需数据，避免与 &mut self 借用冲突
                let report_view = self.report.as_ref().map(|report| {
                    (
                        report.total_frames,
                        report.tracked_frames,
                        report.relocalized_frames,
                        report.backfilled_frames,
                        report.uncertain_segments.clone(),
                        report
                            .frames
                            .iter()
                            .find(|f| f.index == self.review_frame)
                            .cloned(),
                    )
                });
                if let Some((total, tracked, relocalized, backfilled, segments, frame)) =
                    report_view
                {
                    ui.separator();
                    ui.label(format!(
                        "总帧 {total}，跟上 {tracked}，重搜 {relocalized}，回补 {backfilled}"
                    ));
                    if segments.is_empty() {
                        ui.label("没有不确定时间段。");
                    } else {
                        ui.label("不确定时间段（未模糊，请人工检查）：");
                        for seg in &segments {
                            ui.label(format!(
                                "第 {}–{} 帧（{:.2}–{:.2} 秒）",
                                seg.start_frame, seg.end_frame, seg.start_sec, seg.end_sec
                            ));
                        }
                    }
                    let max_frame = total.saturating_sub(1);
                    let mut review_changed = false;
                    ui.horizontal(|ui| {
                        ui.label("回看帧");
                        if ui
                            .add(egui::Slider::new(&mut self.review_frame, 0..=max_frame))
                            .changed()
                        {
                            review_changed = true;
                        }
                    });
                    if review_changed {
                        self.load_review_frame();
                    }
                    if let Some(f) = frame {
                        ui.label(format!(
                            "模式 {}，联合分 {:.2}，各字分 {}",
                            f.mode.as_str(),
                            f.joint,
                            f.char_scores
                                .iter()
                                .map(|s| format!("{s:.2}"))
                                .collect::<Vec<_>>()
                                .join("/")
                        ));
                    }
                    ui.label("实线=识别到的字，虚线=推算部分");
                }
            });

        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(preview) = &self.preview else {
                ui.centered_and_justified(|ui| {
                    ui.label("导入视频后，这里显示预览画面，拖框框住完整水印。");
                });
                return;
            };
            if self.texture_dirty || self.texture.is_none() {
                let image = egui::ColorImage::from_rgb(
                    [preview.width as usize, preview.height as usize],
                    &preview.data,
                );
                self.texture = Some(ctx.load_texture("preview", image, Default::default()));
                self.texture_dirty = false;
            }
            let texture = self.texture.as_ref().unwrap().clone();
            let avail = ui.available_size();
            let scale = (avail.x / preview.width as f32)
                .min(avail.y / preview.height as f32)
                .min(2.0);
            let size = egui::vec2(preview.width as f32 * scale, preview.height as f32 * scale);
            let (response, painter) =
                ui.allocate_painter(size, egui::Sense::click_and_drag());
            let img_rect = response.rect;
            painter.image(
                texture.id(),
                img_rect,
                egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                egui::Color32::WHITE,
            );
            let to_image = |pos: egui::Pos2| -> egui::Pos2 {
                egui::pos2(
                    (pos.x - img_rect.left()) / scale,
                    (pos.y - img_rect.top()) / scale,
                )
            };
            let to_screen = |r: Rect| -> egui::Rect {
                egui::Rect::from_min_size(
                    egui::pos2(
                        img_rect.left() + r.x * scale,
                        img_rect.top() + r.y * scale,
                    ),
                    egui::vec2(r.w * scale, r.h * scale),
                )
            };
            // 拖框选完整水印
            if response.drag_started() {
                if let Some(pos) = response.interact_pointer_pos() {
                    self.drag_start = Some(to_image(pos));
                    self.drag_current = self.drag_start;
                }
            }
            if response.dragged() {
                if let Some(pos) = response.interact_pointer_pos() {
                    self.drag_current = Some(to_image(pos));
                }
            }
            if response.drag_stopped() {
                if let (Some(a), Some(b)) = (self.drag_start, self.drag_current) {
                    let rect = Rect::new(
                        a.x.min(b.x),
                        a.y.min(b.y),
                        (a.x - b.x).abs(),
                        (a.y - b.y).abs(),
                    );
                    if rect.w >= 8.0 && rect.h >= 8.0 {
                        self.initial_box = Some(rect);
                        self.report = None;
                        self.status =
                            "已框选完整水印。确认水印文字无误后点「开始处理」。".to_string();
                    }
                }
                self.drag_start = None;
                self.drag_current = None;
            }
            if let (Some(a), Some(b)) = (self.drag_start, self.drag_current) {
                let r = Rect::new(a.x.min(b.x), a.y.min(b.y), (a.x - b.x).abs(), (a.y - b.y).abs());
                painter.rect_stroke(
                    to_screen(r),
                    0.0,
                    egui::Stroke::new(2.0_f32, egui::Color32::YELLOW),
                    egui::StrokeKind::Outside,
                );
            }
            // 初始框 + 字格
            if let Some(b) = self.initial_box {
                painter.rect_stroke(
                    to_screen(b),
                    0.0,
                    egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(0, 220, 0)),
                    egui::StrokeKind::Outside,
                );
                if let Ok(layout) = WatermarkLayout::from_full_box(self.text.trim(), b) {
                    for i in 0..layout.char_count() {
                        let cell = layout.char_cell_rect(b, i);
                        painter.rect_stroke(
                            to_screen(cell),
                            0.0,
                            egui::Stroke::new(1.0_f32, egui::Color32::from_rgba_unmultiplied(0, 220, 0, 140)),
                            egui::StrokeKind::Outside,
                        );
                    }
                }
            }
            // 回看框：识别字实线、推算虚线（规格 9）
            if let Some(report) = &self.report {
                if let Some(f) = report.frames.iter().find(|f| f.index == self.review_frame) {
                    if let Some(full) = f.full_box {
                        if let Ok(layout) =
                            WatermarkLayout::from_full_box(self.text.trim(), full)
                        {
                            for i in 0..layout.char_count() {
                                let cell = layout.char_cell_rect(full, i);
                                let screen = to_screen(cell);
                                if f.recognized.get(i).copied().unwrap_or(false) {
                                    painter.rect_stroke(
                                        screen,
                                        0.0,
                                        egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 80, 80)),
                                        egui::StrokeKind::Outside,
                                    );
                                } else {
                                    dashed_rect(
                                        &painter,
                                        screen,
                                        egui::Color32::from_rgb(255, 180, 0),
                                        2.0,
                                    );
                                }
                            }
                        }
                    } else {
                        painter.text(
                            img_rect.center(),
                            egui::Align2::CENTER_CENTER,
                            "这一帧不确定，未模糊",
                            egui::FontId::proportional(20.0),
                            egui::Color32::from_rgb(255, 80, 80),
                        );
                    }
                }
            }
        });
    }
}
