//! v2 端到端自检：首帧 OCR -> 逐帧识别 -> 多框导出。
//! 用法: cargo run --example v2_e2e -- 输入.mp4 x,y,w,h 输出.mp4
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use watermark_tracker_blur::core::frame::Rect;
use watermark_tracker_blur::io::ffmpeg::{BitrateMode, VideoCodec};
use watermark_tracker_blur::io::pipeline::{export_with_boxes, ExportOptions};
use watermark_tracker_blur::io::recognize::{first_frame_ocr, recognize_video};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let input = PathBuf::from(&args[1]);
    let b: Vec<f32> = args[2].split(',').map(|v| v.parse().unwrap()).collect();
    let output = PathBuf::from(&args[3]);
    let anchor = Rect::new(b[0], b[1], b[2], b[3]);
    let (text, score) = first_frame_ocr(&input, anchor).expect("首帧 OCR");
    println!("首帧OCR: {text} score={score:.3}");
    let cancel = AtomicBool::new(false);
    let res = recognize_video(&input, &text, anchor, 0, &|d, t| println!("识别进度 {d}/{t}"), &cancel)
        .expect("识别");
    println!(
        "识别汇总 total={} normal={} suspected={} unrecognized={}",
        res.total, res.normal, res.suspected, res.unrecognized
    );
    for (i, cands) in res.frames.iter().enumerate() {
        for c in cands {
            println!(
                "帧{i} {} x={:.0} y={:.0} w={:.0} h={:.0} score={:.2} src={}",
                if c.suspected { "疑似" } else { "正常" },
                c.rect.x, c.rect.y, c.rect.w, c.rect.h, c.score, c.source
            );
        }
    }
    let frame_boxes: Vec<Vec<Rect>> = res
        .frames
        .iter()
        .map(|cands| cands.iter().map(|c| c.rect).collect())
        .collect();
    let report = export_with_boxes(
        &ExportOptions {
            input,
            output,
            frame_boxes,
            padding: 8.0,
            blur_radius: 18,
            feather: 6.0,
            corner: 10.0,
            codec: VideoCodec::H264,
            bitrate: BitrateMode::FollowSource,
        },
        &|d, t| println!("导出进度 {d}/{t}"),
        &cancel,
    )
    .map_err(|e| e.to_string()).expect("导出");
    println!(
        "导出完成 total={} blurred={} target_bps={:?} {}x{} fps={}",
        report.total_frames,
        report.blurred_frames,
        report.target_bitrate_bps,
        report.info.width,
        report.info.height,
        report.info.fps
    );
}
