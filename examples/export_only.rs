//! 导出自检：按真值框导出，验证 VBR/羽化/圆角。
//! 用法: cargo run --example export_only -- 输入 输出 x,y,w,h[;...] [h264|h265] [follow|crf]
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use watermark_tracker_blur::core::frame::Rect;
use watermark_tracker_blur::io::ffmpeg::{BitrateMode, VideoCodec};
use watermark_tracker_blur::io::pipeline::{export_with_boxes, ExportOptions};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let frame_boxes: Vec<Vec<Rect>> = a[3]
        .split(';')
        .map(|b| {
            let v: Vec<f32> = b.split(',').map(|x| x.parse().unwrap()).collect();
            vec![Rect::new(v[0], v[1], v[2], v[3])]
        })
        .collect();
    let codec = if a.get(4).map(|v| v.as_str()) == Some("h265") { VideoCodec::H265 } else { VideoCodec::H264 };
    let bitrate = if a.get(5).map(|v| v.as_str()) == Some("crf") { BitrateMode::fixed_quality() } else { BitrateMode::FollowSource };
    let r = export_with_boxes(
        &ExportOptions {
            input: PathBuf::from(&a[1]),
            output: PathBuf::from(&a[2]),
            frame_boxes,
            padding: 8.0,
            blur_radius: 18,
            feather: 6.0,
            corner: 10.0,
            codec,
            bitrate,
        },
        &|d, t| println!("{d}/{t}"),
        &AtomicBool::new(false),
    )
    .map_err(|e| e.to_string())
    .expect("导出");
    println!("total={} blurred={} target_bps={:?} codec={:?} bitrate={:?}", r.total_frames, r.blurred_frames, r.target_bitrate_bps, r.codec, r.bitrate);
}
