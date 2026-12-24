//! 导出自检：按真值框导出，验证 VBR/羽化/圆角。
//! 用法: cargo run --example export_only -- 输入.mp4 输出.mp4 x,y,w,h[;x,y,w,h...]
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use watermark_tracker_blur::core::frame::Rect;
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
    let r = export_with_boxes(
        &ExportOptions {
            input: PathBuf::from(&a[1]),
            output: PathBuf::from(&a[2]),
            frame_boxes,
            padding: 8.0,
            blur_radius: 18,
            feather: 6.0,
            corner: 10.0,
        },
        &|d, t| println!("{d}/{t}"),
        &AtomicBool::new(false),
    )
    .map_err(|e| e.to_string())
    .expect("导出");
    println!("total={} blurred={} target_bps={:?}", r.total_frames, r.blurred_frames, r.target_bitrate_bps);
}
