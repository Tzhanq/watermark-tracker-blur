//! 入口：无参数启动 GUI，有子命令走 CLI。
#![cfg_attr(windows, windows_subsystem = "windows")]
fn main() {
    watermark_tracker_blur::log::init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        if let Err(e) = watermark_tracker_blur::ui::run() {
            eprintln!("图形界面启动失败：{e}");
            std::process::exit(1);
        }
    } else {
        std::process::exit(watermark_tracker_blur::cli::run(&args));
    }
}
