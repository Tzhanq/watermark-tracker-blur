//! ffmpeg 子进程管理：查找、probe、解码管道、编码管道（规格 8/15）。
//! 查找顺序：环境变量 WATERMARK_FFMPEG → exe 同目录 ffmpeg(.exe) → PATH。
//! 只依赖 ffmpeg 本体（不用 ffprobe），交付时同目录放一个 ffmpeg 即可。

use crate::core::frame::RgbFrame;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

pub fn find_ffmpeg() -> Result<PathBuf, String> {
    if let Ok(p) = std::env::var("WATERMARK_FFMPEG") {
        let pb = PathBuf::from(&p);
        if pb.exists() {
            return Ok(pb);
        }
        return Err(format!(
            "环境变量 WATERMARK_FFMPEG 指向的文件不存在：{p}"
        ));
    }
    let exe_name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join(exe_name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    // PATH 查找
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "找不到 ffmpeg。请把 {exe_name} 放到本软件同目录下，或安装 ffmpeg 并加入 PATH 后再试。"
    ))
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub fps_str: String, // 传给编码器的帧率字符串（保持原帧率）
    pub duration_sec: f64,
    pub has_audio: bool,
    pub audio_codec: Option<String>,
    pub video_codec: String,
}

impl VideoInfo {
    pub fn estimated_frames(&self) -> u64 {
        (self.duration_sec * self.fps).round() as u64
    }
}

/// 用 `ffmpeg -i` 解析 stderr（不依赖 ffprobe）。
pub fn probe(ffmpeg: &Path, input: &Path) -> Result<VideoInfo, String> {
    if !input.exists() {
        return Err(format!("输入文件不存在：{}", input.display()));
    }
    let output = Command::new(ffmpeg)
        .arg("-hide_banner")
        .arg("-i")
        .arg(input)
        .output()
        .map_err(|e| format!("运行 ffmpeg 失败：{e}"))?;
    let text = String::from_utf8_lossy(&output.stderr).to_string();
    parse_probe(&text).ok_or_else(|| {
        format!(
            "无法识别这个视频文件（可能不是视频或已损坏）：{}",
            input.display()
        )
    })
}

fn parse_probe(text: &str) -> Option<VideoInfo> {
    let mut duration_sec = 0.0;
    let mut has_audio = false;
    let mut audio_codec: Option<String> = None;
    let mut video: Option<(u32, u32, f64, String, String)> = None;
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("Duration:") {
            // Duration: 00:01:23.45, start: ...
            let dur = rest.split(',').next()?.trim();
            let parts: Vec<&str> = dur.split(':').collect();
            if parts.len() == 3 {
                let h: f64 = parts[0].parse().ok()?;
                let m: f64 = parts[1].parse().ok()?;
                let s: f64 = parts[2].parse().ok()?;
                duration_sec = h * 3600.0 + m * 60.0 + s;
            }
        }
        if line.contains("Stream") && line.contains("Audio:") {
            has_audio = true;
            if audio_codec.is_none() {
                if let Some(after) = line.split("Audio:").nth(1) {
                    audio_codec = after
                        .trim()
                        .split(|c: char| c == ' ' || c == '(' || c == ',')
                        .next()
                        .map(|s| s.to_lowercase());
                }
            }
        }
        if line.contains("Stream") && line.contains("Video:") && video.is_none() {
            // Stream #0:0: Video: h264 (High), yuv420p, 1280x720, 25 fps, ...
            let after = line.split("Video:").nth(1)?;
            let codec = after
                .trim()
                .split(|c: char| c == ' ' || c == '(' || c == ',')
                .next()
                .unwrap_or("")
                .to_string();
            let mut wh = None;
            let mut fps = None;
            for token in after.split(',') {
                let token = token.trim();
                // 分辨率 token 形如 "1280x720" 或 "1280x720 [SAR ...]"
                if wh.is_none() {
                    if let Some(pos) = token.find('x') {
                        let (a, b) = token.split_at(pos);
                        let b_digits: String =
                            b[1..].chars().take_while(|c| c.is_ascii_digit()).collect();
                        if let (Ok(w), Ok(h)) = (a.trim().parse::<u32>(), b_digits.parse::<u32>())
                        {
                            if w >= 16 && h >= 16 {
                                wh = Some((w, h));
                            }
                        }
                    }
                }
                if token.ends_with("fps") {
                    if let Ok(v) = token.trim_end_matches("fps").trim().parse::<f64>() {
                        fps = Some(v);
                    }
                }
            }
            if fps.is_none() {
                // 退而求其次用 tbr
                for token in after.split(',') {
                    let token = token.trim();
                    if token.ends_with("tbr") {
                        if let Ok(v) = token.trim_end_matches("tbr").trim().parse::<f64>() {
                            fps = Some(v);
                        }
                    }
                }
            }
            let (w, h) = wh?;
            let fps = fps.unwrap_or(25.0);
            let fps_str = if (fps.fract()).abs() < 0.001 {
                format!("{}", fps as u64)
            } else {
                format!("{fps:.3}")
            };
            video = Some((w, h, fps, fps_str, codec));
        }
    }
    let (width, height, fps, fps_str, video_codec) = video?;
    Some(VideoInfo {
        width,
        height,
        fps,
        fps_str,
        duration_sec,
        has_audio,
        audio_codec,
        video_codec,
    })
}

/// 抽取某一时刻的帧（GUI 预览/框选、初始模板）。
pub fn extract_frame(
    ffmpeg: &Path,
    input: &Path,
    info: &VideoInfo,
    time_sec: f64,
) -> Result<RgbFrame, String> {
    let mut child = Command::new(ffmpeg)
        .args(["-hide_banner", "-v", "error"])
        .arg("-ss")
        .arg(format!("{time_sec:.3}"))
        .arg("-i")
        .arg(input)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("运行 ffmpeg 失败：{e}"))?;
    let mut buf = vec![0u8; RgbFrame::byte_len(info.width, info.height)];
    let read_result = child
        .stdout
        .as_mut()
        .expect("stdout piped")
        .read_exact(&mut buf);
    let _ = child.wait();
    read_result.map_err(|_| {
        format!(
            "抽取第 {time_sec:.2} 秒的画面失败，请确认时间在视频时长内"
        )
    })?;
    Ok(RgbFrame {
        width: info.width,
        height: info.height,
        data: buf,
    })
}

/// 解码管道：逐帧读 RGB24。
pub struct Decoder {
    child: Child,
    width: u32,
    height: u32,
}

impl Decoder {
    pub fn spawn(ffmpeg: &Path, input: &Path, info: &VideoInfo) -> Result<Self, String> {
        let child = Command::new(ffmpeg)
            .args(["-hide_banner", "-v", "error"])
            .arg("-i")
            .arg(input)
            .args([
                "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("启动 ffmpeg 解码失败：{e}"))?;
        Ok(Self {
            child,
            width: info.width,
            height: info.height,
        })
    }
    /// 读下一帧；流结束返回 None。
    pub fn next_frame(&mut self) -> Option<RgbFrame> {
        let mut buf = vec![0u8; RgbFrame::byte_len(self.width, self.height)];
        let stdout = self.child.stdout.as_mut()?;
        // read_exact 在 EOF 处失败；区分"一帧都没读到"与"读到一半"
        let mut filled = 0usize;
        while filled < buf.len() {
            match stdout.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(_) => break,
            }
        }
        if filled == buf.len() {
            Some(RgbFrame {
                width: self.width,
                height: self.height,
                data: buf,
            })
        } else {
            None
        }
    }
    pub fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
    pub fn finish(&mut self) {
        let _ = self.child.wait();
    }
}

/// 编码管道：写入 RGB24 帧，音频从原文件 copy（保持原样，规格 8）。
pub struct Encoder {
    child: Child,
}

impl Encoder {
    pub fn spawn(
        ffmpeg: &Path,
        input: &Path,
        output: &Path,
        info: &VideoInfo,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(ffmpeg);
        cmd.args(["-hide_banner", "-v", "error", "-y"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24"])
            .arg("-s")
            .arg(format!("{}x{}", info.width, info.height))
            .arg("-r")
            .arg(&info.fps_str)
            .arg("-i")
            .arg("-")
            .arg("-i")
            .arg(input)
            .args(["-map", "0:v:0"]);
        if info.has_audio {
            cmd.args(["-map", "1:a:0"]);
            // 音频按目标容器兼容性走：MP4/MOV 只 copy 兼容编码，
            // opus/vorbis 等不兼容的转 AAC；MKV 能容纳的原样 copy。
            let ext = output
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            let codec = info.audio_codec.as_deref().unwrap_or("");
            let mp4_compatible = matches!(codec, "aac" | "mp3" | "ac3" | "eac3" | "alac");
            if ext == "mkv" || mp4_compatible {
                cmd.args(["-c:a", "copy"]);
            } else {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            }
        }
        // 奇数宽/高：yuv420p 要求偶数，改用 yuv444p 保原分辨率
        // （代价：High 4:4:4 Predictive，部分硬件/播放器兼容性差，已在报告说明）。
        // 偶数尺寸正常 yuv420p。RGB 管道转 YUV 明确 bt709，避免按 bt601 解偏色。
        let pix_fmt = if info.width % 2 == 1 || info.height % 2 == 1 {
            "yuv444p"
        } else {
            "yuv420p"
        };
        cmd.arg("-vf")
            .arg(format!(
                "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format={pix_fmt}"
            ))
            .args([
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "medium",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
            ])
            .arg("-r")
            .arg(&info.fps_str);
        if output
            .extension()
            .map(|e| e.to_string_lossy().to_lowercase() == "mp4")
            .unwrap_or(false)
        {
            cmd.args(["-movflags", "+faststart"]);
        }
        cmd.arg(output)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        let child = cmd
            .spawn()
            .map_err(|e| format!("启动 ffmpeg 编码失败：{e}"))?;
        Ok(Self { child })
    }
    pub fn write_frame(&mut self, frame: &RgbFrame) -> Result<(), String> {
        self.child
            .stdin
            .as_mut()
            .ok_or("编码管道已关闭")?
            .write_all(&frame.data)
            .map_err(|e| format!("写入编码管道失败（ffmpeg 可能已退出）：{e}"))
    }
    /// 正常收尾：关 stdin，等编码完成，检查退出码。
    pub fn finish(mut self) -> Result<(), String> {
        drop(self.child.stdin.take());
        let mut stderr = String::new();
        if let Some(mut err) = self.child.stderr.take() {
            let _ = err.read_to_string(&mut stderr);
        }
        let status = self
            .child
            .wait()
            .map_err(|e| format!("等待 ffmpeg 编码结束失败：{e}"))?;
        if status.success() {
            Ok(())
        } else {
            Err(format!(
                "ffmpeg 编码失败：{}",
                stderr.lines().last().unwrap_or("未知错误")
            ))
        }
    }
    pub fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
