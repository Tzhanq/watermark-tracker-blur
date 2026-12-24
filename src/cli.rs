//! headless CLI：与 GUI 共用同一流水线，供自动验证与批处理。

use crate::core::frame::Rect;
use crate::io::ffmpeg::{extract_frame, find_ffmpeg, probe};
use crate::io::pipeline::{default_output_path, process_video, ProcessError, ProcessOptions};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

const HELP: &str = "\
视频水印跟踪区域模糊

用法：
  watermark-tracker-blur                启动图形界面
  watermark-tracker-blur process --input <视频> --text <水印文字> --box x,y,w,h [选项]
  watermark-tracker-blur probe --input <视频>
  watermark-tracker-blur frame --input <视频> --time <秒> --output <文件.ppm>

process 选项：
  --output <路径>        输出视频（默认：原名_模糊.mp4，不覆盖已有文件）
  --initial-time <秒>    框选所在帧时间（默认 0）
  --padding <像素>       模糊边距（默认 6）
  --blur-radius <像素>   模糊半径/强度（默认 12）
  --report-json <路径>   写出逐帧跟踪报告 JSON
";

struct Args {
    map: std::collections::HashMap<String, String>,
}

impl Args {
    fn parse(rest: &[String]) -> Result<Self, String> {
        let mut map = std::collections::HashMap::new();
        let mut i = 0;
        while i < rest.len() {
            let a = &rest[i];
            if let Some(key) = a.strip_prefix("--") {
                let value = rest
                    .get(i + 1)
                    .ok_or_else(|| format!("参数 --{key} 缺少值"))?
                    .clone();
                map.insert(key.to_string(), value);
                i += 2;
            } else {
                return Err(format!("无法识别的参数：{a}\n\n{HELP}"));
            }
        }
        Ok(Self { map })
    }
    fn req(&self, key: &str) -> Result<&str, String> {
        self.map
            .get(key)
            .map(|s| s.as_str())
            .ok_or_else(|| format!("缺少必填参数 --{key}\n\n{HELP}"))
    }
    fn opt(&self, key: &str) -> Option<&str> {
        self.map.get(key).map(|s| s.as_str())
    }
    fn num<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.opt(key) {
            Some(v) => v
                .parse::<T>()
                .map_err(|_| format!("参数 --{key} 的值「{v}」不是有效数字")),
            None => Ok(default),
        }
    }
}

fn parse_box(s: &str) -> Result<Rect, String> {
    let parts: Vec<&str> = s.split(',').collect();
    if parts.len() != 4 {
        return Err(format!("--box 格式应为 x,y,w,h，收到「{s}」"));
    }
    let mut v = [0f32; 4];
    for (i, p) in parts.iter().enumerate() {
        v[i] = p
            .trim()
            .parse()
            .map_err(|_| format!("--box 里的「{p}」不是有效数字"))?;
    }
    Ok(Rect::new(v[0], v[1], v[2], v[3]))
}

/// 返回进程退出码。
pub fn run(args: &[String]) -> i32 {
    let Some(cmd) = args.first() else {
        return 0; // 无参数由 main 启动 GUI，不走这里
    };
    let result = match cmd.as_str() {
        "process" => cmd_process(&args[1..]),
        "probe" => cmd_probe(&args[1..]),
        "frame" => cmd_frame(&args[1..]),
        "help" | "--help" | "-h" => {
            println!("{HELP}");
            Ok(())
        }
        other => Err(format!("无法识别的命令：{other}\n\n{HELP}")),
    };
    match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("错误：{e}");
            1
        }
    }
}

fn cmd_process(rest: &[String]) -> Result<(), String> {
    let args = Args::parse(rest)?;
    let input = PathBuf::from(args.req("input")?);
    let output = match args.opt("output") {
        Some(p) => PathBuf::from(p),
        None => default_output_path(&input),
    };
    let opts = ProcessOptions {
        input,
        output,
        text: args.req("text")?.to_string(),
        initial_box: parse_box(args.req("box")?)?,
        initial_time_sec: args.num("initial-time", 0.0)?,
        padding: args.num("padding", 6.0)?,
        blur_radius: args.num("blur-radius", 12u32)?,
    };
    let cancel = AtomicBool::new(false);
    let last_pct = std::cell::Cell::new(0u64);
    let progress = |done: u64, total: u64| {
        let pct = if total > 0 { done * 100 / total } else { 0 };
        if pct != last_pct.get() && pct % 10 == 0 {
            last_pct.set(pct);
            eprintln!("处理中 {pct}%（{done}/{total} 帧）");
        }
    };
    match process_video(&opts, &progress, &cancel) {
        Ok(report) => {
            println!(
                "完成：{}（{}x{}，{:.3} fps，音频{}）",
                report.output.display(),
                report.info.width,
                report.info.height,
                report.info.fps,
                if report.info.has_audio { "已保留" } else { "无" }
            );
            println!(
                "总帧数 {}，跟上 {}，全画面重搜 {}，回补 {}，不确定 {}",
                report.total_frames,
                report.tracked_frames,
                report.relocalized_frames,
                report.backfilled_frames,
                report.uncertain_frames()
            );
            for seg in &report.uncertain_segments {
                println!(
                    "不确定时间段：第 {}–{} 帧（{:.2}–{:.2} 秒），这段没有模糊，请人工检查",
                    seg.start_frame, seg.end_frame, seg.start_sec, seg.end_sec
                );
            }
            if let Some(path) = args.opt("report-json") {
                std::fs::write(path, report.to_json())
                    .map_err(|e| format!("写报告 JSON 失败：{e}"))?;
                println!("逐帧报告已写到 {path}");
            }
            Ok(())
        }
        Err(ProcessError::Cancelled) => Err("已取消".to_string()),
        Err(ProcessError::Message(m)) => Err(m),
    }
}

fn cmd_probe(rest: &[String]) -> Result<(), String> {
    let args = Args::parse(rest)?;
    let input = PathBuf::from(args.req("input")?);
    let ffmpeg = find_ffmpeg()?;
    let info = probe(&ffmpeg, &input)?;
    println!(
        "{}x{} fps={:.3} duration={:.3}s audio={}({}) codec={} frames~{}",
        info.width,
        info.height,
        info.fps,
        info.duration_sec,
        info.has_audio,
        info.audio_codec.as_deref().unwrap_or("-"),
        info.video_codec,
        info.estimated_frames()
    );
    Ok(())
}

fn cmd_frame(rest: &[String]) -> Result<(), String> {
    let args = Args::parse(rest)?;
    let input = PathBuf::from(args.req("input")?);
    let time: f64 = args.num("time", 0.0)?;
    let output = PathBuf::from(args.req("output")?);
    let ffmpeg = find_ffmpeg()?;
    let info = probe(&ffmpeg, &input)?;
    let frame = extract_frame(&ffmpeg, &input, &info, time)?;
    // 写 PPM（无依赖，验证脚本可读）
    let mut data = format!("P6\n{} {}\n255\n", frame.width, frame.height).into_bytes();
    data.extend_from_slice(&frame.data);
    std::fs::write(&output, data).map_err(|e| format!("写帧文件失败：{e}"))?;
    println!("已写出 {}（{}x{}）", output.display(), frame.width, frame.height);
    Ok(())
}
