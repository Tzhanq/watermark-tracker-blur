//! 唯一处理流水线：GUI 与 CLI 共用（解码→逐帧跟踪→模糊→编码）。
//! 不确定帧段先缓存，等后续确定帧出现后回补复检再按序写出（规格 7）；
//! 缓存超上限则该段直接报不确定并继续，不爆内存、不悄悄放过。

use super::ffmpeg::{
    extract_frame, find_ffmpeg, probe, BitrateMode, Decoder, EncodeOptions, Encoder, VideoCodec,
    VideoInfo,
};

pub use super::ffmpeg::{BitrateMode as ExportBitrateMode, VideoCodec as ExportVideoCodec};
use crate::core::blur::blur_rect;
use crate::core::frame::{GrayImage, Rect, RgbFrame};
use crate::core::layout::WatermarkLayout;
use crate::core::tracker::{FrameTrack, TrackMode, Tracker};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Debug)]
pub struct ProcessOptions {
    pub input: PathBuf,
    pub output: PathBuf,
    pub text: String,
    pub initial_box: Rect,
    /// 用户框选所在帧的时间（秒），模板从该帧提取。
    pub initial_time_sec: f64,
    pub padding: f32,
    pub blur_radius: u32,
}

#[derive(Clone, Debug)]
pub struct UncertainSegment {
    pub start_frame: u64,
    pub end_frame: u64, // 含
    pub start_sec: f64,
    pub end_sec: f64,
}

#[derive(Clone, Debug)]
pub struct ProcessReport {
    pub info: VideoInfo,
    pub total_frames: u64,
    pub tracked_frames: u64,
    pub relocalized_frames: u64,
    pub backfilled_frames: u64,
    pub uncertain_segments: Vec<UncertainSegment>,
    pub frames: Vec<FrameTrack>,
    pub template_sample_counts: Vec<usize>,
    pub output: PathBuf,
}

impl ProcessReport {
    pub fn uncertain_frames(&self) -> u64 {
        self.total_frames - self.tracked_frames
    }
    /// 手写 JSON（不引 serde 依赖），供 CLI --report-json 与自动验证。
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        s.push_str("{\n");
        s.push_str(&format!(
            "  \"width\": {}, \"height\": {}, \"fps\": {:.3}, \"duration_sec\": {:.3}, \"has_audio\": {},\n",
            self.info.width, self.info.height, self.info.fps, self.info.duration_sec,
            self.info.has_audio
        ));
        s.push_str(&format!(
            "  \"total_frames\": {}, \"tracked_frames\": {}, \"relocalized_frames\": {}, \"backfilled_frames\": {}, \"uncertain_frames\": {},\n",
            self.total_frames,
            self.tracked_frames,
            self.relocalized_frames,
            self.backfilled_frames,
            self.uncertain_frames()
        ));
        s.push_str("  \"uncertain_segments\": [");
        for (i, seg) in self.uncertain_segments.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!(
                "{{\"start_frame\": {}, \"end_frame\": {}, \"start_sec\": {:.3}, \"end_sec\": {:.3}}}",
                seg.start_frame, seg.end_frame, seg.start_sec, seg.end_sec
            ));
        }
        s.push_str("],\n  \"frames\": [\n");
        for (i, f) in self.frames.iter().enumerate() {
            let box_json = match f.full_box {
                Some(b) => format!(
                    "{{\"x\": {:.2}, \"y\": {:.2}, \"w\": {:.2}, \"h\": {:.2}}}",
                    b.x, b.y, b.w, b.h
                ),
                None => "null".to_string(),
            };
            let scores: Vec<String> = f.char_scores.iter().map(|v| format!("{v:.3}")).collect();
            let recognized: Vec<String> =
                f.recognized.iter().map(|v| v.to_string()).collect();
            s.push_str(&format!(
                "    {{\"index\": {}, \"mode\": \"{}\", \"box\": {}, \"joint\": {:.3}, \"char_scores\": [{}], \"recognized\": [{}], \"scale\": {:.3}}}{}\n",
                f.index,
                f.mode.as_str(),
                box_json,
                f.joint,
                scores.join(", "),
                recognized.join(", "),
                f.scale,
                if i + 1 < self.frames.len() { "," } else { "" }
            ));
        }
        s.push_str("  ]\n}\n");
        s
    }
}

pub enum ProcessError {
    Message(String),
    Cancelled,
}

impl std::fmt::Display for ProcessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Message(m) => write!(f, "{m}"),
            Self::Cancelled => write!(f, "已取消"),
        }
    }
}

/// 不确定帧缓存上限（帧数与字节双限）。
const MAX_BUFFERED_FRAMES: usize = 120;
const MAX_BUFFERED_BYTES: usize = 384 * 1024 * 1024;

pub fn process_video(
    opts: &ProcessOptions,
    progress: &dyn Fn(u64, u64),
    cancel: &AtomicBool,
) -> Result<ProcessReport, ProcessError> {
    let err = |m: String| ProcessError::Message(m);
    // 输入/输出校验（错误路径不崩溃，规格 16）
    if !opts.input.exists() {
        return Err(err(format!("输入文件不存在：{}", opts.input.display())));
    }
    let same_file = match (opts.input.canonicalize(), opts.output.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => opts.input == opts.output,
    };
    if same_file {
        return Err(err("输出文件不能和输入文件相同（不覆盖原文件）".to_string()));
    }
    if opts.output.exists() {
        return Err(err(format!(
            "输出文件已存在，不覆盖：{}，请换一个输出路径",
            opts.output.display()
        )));
    }
    let ext_ok = opts
        .output
        .extension()
        .map(|e| {
            matches!(
                e.to_string_lossy().to_lowercase().as_str(),
                "mp4" | "mkv" | "mov"
            )
        })
        .unwrap_or(false);
    if !ext_ok {
        return Err(err("输出文件请用 .mp4 / .mkv / .mov 后缀".to_string()));
    }
    if let Some(parent) = opts.output.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            return Err(err(format!("输出目录不存在：{}", parent.display())));
        }
    }

    let ffmpeg = find_ffmpeg().map_err(err)?;
    let info = probe(&ffmpeg, &opts.input).map_err(err)?;
    let layout = WatermarkLayout::from_full_box(&opts.text, opts.initial_box).map_err(err)?;
    let initial_frame =
        extract_frame(&ffmpeg, &opts.input, &info, opts.initial_time_sec).map_err(err)?;
    let initial_gray = GrayImage::from_rgb(&initial_frame);
    let mut tracker = Tracker::new(layout, &initial_gray).map_err(err)?;

    let mut decoder = Decoder::spawn(&ffmpeg, &opts.input, &info).map_err(err)?;
    let mut encoder = Encoder::spawn(&ffmpeg, &opts.input, &opts.output, &info).map_err(err)?;

    let estimated = info.estimated_frames().max(1);
    let mut report_frames: Vec<FrameTrack> = Vec::new();
    // 不确定帧缓存：(帧号, 原始帧, 跟踪结果占位)
    let mut buffered: Vec<(u64, RgbFrame)> = Vec::new();
    let mut buffered_bytes = 0usize;
    let mut frame_index: u64 = 0;

    // 写出一帧（有框则模糊）
    macro_rules! write_frame {
        ($frame:expr, $track:expr) => {{
            let mut frame = $frame;
            if let Some(b) = $track.full_box {
                blur_rect(&mut frame, b.expand(opts.padding), opts.blur_radius);
            }
            if let Err(e) = encoder.write_frame(&frame) {
                decoder.kill();
                encoder.kill();
                let _ = std::fs::remove_file(&opts.output);
                return Err(err(e));
            }
        }};
    }

    let mut cancelled = false;
    while let Some(frame) = decoder.next_frame() {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let gray = GrayImage::from_rgb(&frame);
        let track = tracker.process_frame(&gray);
        progress(frame_index + 1, estimated);
        if track.full_box.is_some() {
            // 先处理缓存的不确定帧：用本帧新位置回补复检（规格 7）
            if !buffered.is_empty() {
                let hint = track.full_box.unwrap();
                let pending = std::mem::take(&mut buffered);
                buffered_bytes = 0;
                for (idx, buffered_frame) in pending {
                    let bgray = GrayImage::from_rgb(&buffered_frame);
                    let backfilled = tracker.recheck_at(&bgray, hint, idx);
                    let final_track = match backfilled {
                        Some(t) => t,
                        None => FrameTrack {
                            index: idx,
                            full_box: None,
                            char_scores: vec![0.0; tracker.layout().char_count()],
                            recognized: vec![false; tracker.layout().char_count()],
                            joint: -1.0,
                            mode: TrackMode::Uncertain,
                            scale: track.scale,
                        },
                    };
                    write_frame!(buffered_frame, final_track);
                    report_frames.push(final_track);
                }
            }
            write_frame!(frame, track);
            report_frames.push(track);
        } else {
            buffered_bytes += frame.data.len();
            buffered.push((frame_index, frame));
            if buffered.len() >= MAX_BUFFERED_FRAMES || buffered_bytes >= MAX_BUFFERED_BYTES {
                // 缓存超限：该段报不确定并按序写出，继续处理
                let pending = std::mem::take(&mut buffered);
                buffered_bytes = 0;
                for (idx, buffered_frame) in pending {
                    let final_track = FrameTrack {
                        index: idx,
                        full_box: None,
                        char_scores: vec![0.0; tracker.layout().char_count()],
                        recognized: vec![false; tracker.layout().char_count()],
                        joint: -1.0,
                        mode: TrackMode::Uncertain,
                        scale: track.scale,
                    };
                    write_frame!(buffered_frame, final_track);
                    report_frames.push(final_track);
                }
            }
        }
        frame_index += 1;
    }

    if cancelled {
        decoder.kill();
        encoder.kill();
        let _ = std::fs::remove_file(&opts.output);
        return Err(ProcessError::Cancelled);
    }
    decoder.finish();

    // 结尾仍不确定的帧：无后续帧可回补，报不确定写出
    if !buffered.is_empty() {
        let pending = std::mem::take(&mut buffered);
        for (idx, buffered_frame) in pending {
            let final_track = FrameTrack {
                index: idx,
                full_box: None,
                char_scores: vec![0.0; tracker.layout().char_count()],
                recognized: vec![false; tracker.layout().char_count()],
                joint: -1.0,
                mode: TrackMode::Uncertain,
                scale: 1.0,
            };
            write_frame!(buffered_frame, final_track);
            report_frames.push(final_track);
        }
    }

    if let Err(e) = encoder.finish() {
        let _ = std::fs::remove_file(&opts.output);
        return Err(err(e));
    }
    if frame_index == 0 {
        let _ = std::fs::remove_file(&opts.output);
        return Err(err("没有解码到任何画面帧，文件可能已损坏".to_string()));
    }

    report_frames.sort_by_key(|f| f.index);
    let total = report_frames.len() as u64;
    let tracked = report_frames.iter().filter(|f| f.full_box.is_some()).count() as u64;
    let relocalized = report_frames
        .iter()
        .filter(|f| f.mode == TrackMode::Relocalized)
        .count() as u64;
    let backfilled = report_frames
        .iter()
        .filter(|f| f.mode == TrackMode::Backfilled)
        .count() as u64;
    let mut uncertain_segments = Vec::new();
    let mut seg_start: Option<u64> = None;
    for f in &report_frames {
        if f.full_box.is_none() {
            if seg_start.is_none() {
                seg_start = Some(f.index);
            }
        } else if let Some(start) = seg_start.take() {
            uncertain_segments.push(make_segment(start, f.index - 1, info.fps));
        }
    }
    if let Some(start) = seg_start {
        uncertain_segments.push(make_segment(start, total - 1, info.fps));
    }

    Ok(ProcessReport {
        info,
        total_frames: total,
        tracked_frames: tracked,
        relocalized_frames: relocalized,
        backfilled_frames: backfilled,
        uncertain_segments,
        frames: report_frames,
        template_sample_counts: tracker.template_sample_counts(),
        output: opts.output.clone(),
    })
}

fn make_segment(start: u64, end: u64, fps: f64) -> UncertainSegment {
    UncertainSegment {
        start_frame: start,
        end_frame: end,
        start_sec: start as f64 / fps,
        end_sec: (end + 1) as f64 / fps,
    }
}

/// 默认输出路径：原名_模糊.mp4，已存在则加序号，绝不覆盖。
pub fn default_output_path(input: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "video".to_string());
    let dir = input.parent().unwrap_or_else(|| Path::new("."));
    let mut candidate = dir.join(format!("{stem}_模糊.mp4"));
    let mut n = 2;
    while candidate.exists() {
        candidate = dir.join(format!("{stem}_模糊{n}.mp4"));
        n += 1;
    }
    candidate
}

// ---------- v2 导出：逐帧多框（用户删改后的最终框） ----------

#[derive(Clone, Debug)]
pub struct ExportOptions {
    pub input: PathBuf,
    pub output: PathBuf,
    /// 逐帧最终框（像素坐标），下标=帧号；超出长度的帧无框
    pub frame_boxes: Vec<Vec<Rect>>,
    pub padding: f32,
    pub blur_radius: u32,
    pub feather: f32,
    pub corner: f32,
    /// 视频编码下拉：H.264（默认）/ H.265(libx265)
    pub codec: VideoCodec,
    /// 码率模式下拉：跟随源动态 VBR（默认）/ 固定质量 CRF
    pub bitrate: BitrateMode,
    pub ab_range: Option<(u64, u64)>,
    pub export_ab_only: bool,
}

#[derive(Clone, Debug)]
pub struct ExportReport {
    pub info: VideoInfo,
    pub total_frames: u64,
    pub blurred_frames: u64,
    pub output: PathBuf,
    /// 实际使用的目标码率；固定质量模式或探不到源码率时为 None
    pub target_bitrate_bps: Option<u64>,
    /// 实际使用的编码与码率模式
    pub codec: VideoCodec,
    pub bitrate: BitrateMode,
}

/// 尾帧框：解码帧数多于识别帧数时（最后一秒），沿用最后一个非空框，
/// 不许尾巴没模糊。区间内/外由调用方先判。
pub fn boxes_for_frame(frame_boxes: &[Vec<Rect>], idx: u64) -> Option<&Vec<Rect>> {
    match frame_boxes.get(idx as usize) {
        Some(b) => Some(b),
        None => frame_boxes.iter().rev().find(|b| !b.is_empty()),
    }
}
fn validate_io(input: &Path, output: &Path) -> Result<(), String> {
    if !input.exists() {
        return Err(format!("输入文件不存在：{}", input.display()));
    }
    let same_file = match (input.canonicalize(), output.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => input == output,
    };
    if same_file {
        return Err("输出文件不能和输入文件相同（不覆盖原文件）".to_string());
    }
    if output.exists() {
        return Err(format!("输出文件已存在，不覆盖：{}，请换一个输出路径", output.display()));
    }
    let ext_ok = output
        .extension()
        .map(|e| matches!(e.to_string_lossy().to_lowercase().as_str(), "mp4" | "mkv" | "mov"))
        .unwrap_or(false);
    if !ext_ok {
        return Err("输出文件请用 .mp4 / .mkv / .mov 后缀".to_string());
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            return Err(format!("输出目录不存在：{}", parent.display()));
        }
    }
    Ok(())
}

/// v2 导出：原分辨率/原帧率，边距/强度/羽化/圆角真实生效，
/// 编码 H.264/H.265、码率跟随源动态 VBR（探不到退回 CRF18）/固定质量 CRF，
/// 音频兼容复制/不兼容转 AAC。
pub fn export_with_boxes(
    opts: &ExportOptions,
    progress: &dyn Fn(u64, u64),
    cancel: &AtomicBool,
) -> Result<ExportReport, ProcessError> {
    let err = |m: String| ProcessError::Message(m);
    validate_io(&opts.input, &opts.output).map_err(err)?;
    let ffmpeg = find_ffmpeg().map_err(err)?;
    let info = probe(&ffmpeg, &opts.input).map_err(err)?;
    let target = match opts.bitrate {
        BitrateMode::FollowSource => info.video_bitrate_bps.map(crate::io::ffmpeg::quality_target_bps),
        BitrateMode::FixedQuality { .. } => None,
    };
    let ab = opts.ab_range.map(|(a, b)| (a.min(b), a.max(b)));
    let audio_trim = if opts.export_ab_only {
        ab.map(|(a, b)| (a as f64 / info.fps.max(1.0), (b + 1 - a) as f64 / info.fps.max(1.0)))
    } else { None };
    let mut decoder = Decoder::spawn(&ffmpeg, &opts.input, &info).map_err(err)?;
    let mut encoder = Encoder::spawn_with_options(
        &ffmpeg,
        &opts.input,
        &opts.output,
        &info,
        { let mut e = EncodeOptions::new(opts.codec, opts.bitrate); e.audio_trim = audio_trim; e },
    )
    .map_err(err)?;
    let estimated = if opts.export_ab_only { ab.map(|(a,b)| b+1-a).unwrap_or(info.estimated_frames()) } else { info.estimated_frames() }.max(1);
    let mut frame_index: u64 = 0;
    let mut blurred_frames: u64 = 0;
    let mut written_frames: u64 = 0;
    let mut cancelled = false;
    while let Some(mut frame) = decoder.next_frame() {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            break;
        }
        let in_ab = ab.map(|(a, b)| frame_index >= a && frame_index <= b).unwrap_or(true);
        if opts.export_ab_only && ab.is_some() && !in_ab {
            frame_index += 1;
            if ab.map(|(_, b)| frame_index > b).unwrap_or(false) { break; }
            continue;
        }
        if in_ab {
          if let Some(boxes) = boxes_for_frame(&opts.frame_boxes, frame_index) {
            if !boxes.is_empty() {
                crate::core::blur::blur_rects_styled(
                    &mut frame,
                    boxes,
                    opts.padding,
                    opts.blur_radius,
                    opts.feather,
                    opts.corner,
                );
                blurred_frames += 1;
            }
          }
        }
        if let Err(e) = encoder.write_frame(&frame) {
            decoder.kill();
            encoder.kill();
            let _ = std::fs::remove_file(&opts.output);
            return Err(err(e));
        }
        frame_index += 1;
        written_frames += 1;
        progress(if opts.export_ab_only { frame_index.saturating_sub(ab.map(|(a,_)|a).unwrap_or(0)) } else { frame_index }, estimated);
    }
    if cancelled {
        decoder.kill();
        encoder.kill();
        let _ = std::fs::remove_file(&opts.output);
        return Err(ProcessError::Cancelled);
    }
    decoder.finish();
    if let Err(e) = encoder.finish() {
        let _ = std::fs::remove_file(&opts.output);
        return Err(err(e));
    }
    if written_frames == 0 {
        let _ = std::fs::remove_file(&opts.output);
        return Err(err("没有解码到任何画面帧，文件可能已损坏".to_string()));
    }
    Ok(ExportReport {
        info,
        total_frames: written_frames,
        blurred_frames,
        output: opts.output.clone(),
        target_bitrate_bps: target,
        codec: opts.codec,
        bitrate: opts.bitrate,
    })
}

#[cfg(test)]
mod tail_tests {
    use super::*;
    #[test]
    fn boxes_for_frame_tail_reuses_last() {
        let boxes = vec![vec![Rect::new(1.0,2.0,3.0,4.0)], vec![]];
        assert_eq!(boxes_for_frame(&boxes, 0).unwrap().len(), 1);
        assert_eq!(boxes_for_frame(&boxes, 1).unwrap().len(), 0);
        // 解码比识别多出尾帧：沿用最后非空框，最后一秒也模糊
        assert_eq!(boxes_for_frame(&boxes, 99).unwrap()[0].x, 1.0);
    }
}
