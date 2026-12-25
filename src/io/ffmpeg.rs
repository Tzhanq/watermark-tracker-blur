//! ffmpeg 子进程管理：查找、probe、解码管道、编码管道（规格 8/15）。
//! 查找顺序：环境变量 WATERMARK_FFMPEG → exe 同目录 ffmpeg(.exe) → PATH。
//! 只依赖 ffmpeg 本体（不用 ffprobe），交付时同目录放一个 ffmpeg 即可。

use crate::core::frame::RgbFrame;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};


/// Windows 子进程隐藏窗口（CREATE_NO_WINDOW），不弹黑窗口。
pub(crate) fn hide_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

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
    /// 源视频流平均码率（bit/s）；探不到为 None，导出退回 CRF18。
    pub video_bitrate_bps: Option<u64>,
}

impl VideoInfo {
    pub fn estimated_frames(&self) -> u64 {
        (self.duration_sec * self.fps).round() as u64
    }
}

/// 导出视频编码（UI 下拉：H.264 默认 / H.265）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VideoCodec {
    #[default]
    H264,
    H265,
}

impl VideoCodec {
    pub fn encoder_name(self) -> &'static str {
        match self {
            VideoCodec::H264 => "libx264",
            VideoCodec::H265 => "libx265",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            VideoCodec::H264 => "H.264",
            VideoCodec::H265 => "H.265",
        }
    }
}

/// 导出码率模式（UI 下拉：跟随源动态 VBR 默认 / 固定质量 CRF）。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BitrateMode {
    /// 目标=源平均码率的动态 VBR（允许浮动、上限 1.5 倍）；
    /// 源码率探不到时退回 CRF18。
    #[default]
    FollowSource,
    /// 固定质量 CRF（不看源码率）。
    FixedQuality { crf: u32 },
}

impl BitrateMode {
    pub fn fixed_quality() -> Self {
        BitrateMode::FixedQuality { crf: 14 }
    }
}

/// 编码选项：编码器 + 码率模式。默认 H.264 + 跟随源动态 VBR。
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct EncodeOptions {
    pub codec: VideoCodec,
    pub bitrate: BitrateMode,
    /// 只导出 AB 段时音频裁剪 (起始秒, 时长秒)；None=全片音频
    pub audio_trim: Option<(f64, f64)>,
}
impl EncodeOptions {
    pub fn new(codec: VideoCodec, bitrate: BitrateMode) -> Self { Self { codec, bitrate, audio_trim: None } }
}
/// 保画质目标码率：源平均码率的 2 倍（重编码同码率必糊，必须给足余量）
pub fn quality_target_bps(source_bps: u64) -> u64 { source_bps.saturating_mul(2) }
/// 奇数像素 +1 变偶数（不裁不缩）
pub fn even_dim(v: u32) -> u32 { v + (v % 2) }

/// 用 `ffmpeg -i` 解析 stderr（不依赖 ffprobe）。
pub fn probe(ffmpeg: &Path, input: &Path) -> Result<VideoInfo, String> {
    if !input.exists() {
        return Err(format!("输入文件不存在：{}", input.display()));
    }
    let mut cmd = Command::new(ffmpeg);
    hide_window(&mut cmd);
    let output = cmd
        .stdin(Stdio::null())
        .arg("-nostdin")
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
    let mut overall_bitrate: Option<u64> = None;
    let mut stream_bitrate: Option<u64> = None;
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
        if line.starts_with("Duration:") {
            if let Some(pos) = line.find("bitrate:") {
                overall_bitrate = parse_kbps(&line[pos + 8..]);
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
            // 视频流码率 token 形如 "2500 kb/s"
            for token in after.split(',') {
                if let Some(v) = parse_kbps(token) {
                    stream_bitrate = Some(v);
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
        // 优先视频流码率；只有总码率时扣掉音频估算不准，直接用总码率的 92% 近似
        video_bitrate_bps: stream_bitrate
            .or_else(|| overall_bitrate.map(|b| (b as f64 * 0.92) as u64))
            .filter(|b| *b >= 10_000),
    })
}

/// 解析 "2500 kb/s" / "2.5 Mb/s" 为 bit/s。
fn parse_kbps(text: &str) -> Option<u64> {
    let text = text.trim();
    for (unit, mul) in [("kb/s", 1_000f64), ("Mb/s", 1_000_000f64), ("b/s", 1f64)] {
        if let Some(pos) = text.find(unit) {
            let num: String = text[..pos].trim_end()
                .chars()
                .rev()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if let Ok(v) = num.parse::<f64>() {
                if v > 0.0 {
                    return Some((v * mul) as u64);
                }
            }
        }
    }
    None
}

/// 抽取某一时刻的帧（GUI 预览/框选、初始模板）。
pub fn extract_frame(
    ffmpeg: &Path,
    input: &Path,
    info: &VideoInfo,
    time_sec: f64,
) -> Result<RgbFrame, String> {
    let mut cmd = Command::new(ffmpeg);
    hide_window(&mut cmd);
    let mut child = cmd
        .args(["-nostdin", "-hide_banner", "-v", "error"])
        .arg("-ss")
        .arg(format!("{time_sec:.3}"))
        .arg("-i")
        .arg(input)
        .args(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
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
        let mut cmd = Command::new(ffmpeg);
        hide_window(&mut cmd);
        let child = cmd
            .args(["-nostdin", "-hide_banner", "-v", "error"])
            .arg("-i")
            .arg(input)
            .args([
                "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ])
            .stdin(Stdio::null())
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
        Self::spawn_with_options(ffmpeg, input, output, info, EncodeOptions::default())
    }

    /// 动态码率 VBR：目标=源平均码率，允许浮动，上限 1.5 倍、缓冲 2 倍；
    /// 不是固定 CBR。target_bps 为 None 时退回 CRF18。
    pub fn spawn_vbr(
        ffmpeg: &Path,
        input: &Path,
        output: &Path,
        info: &VideoInfo,
        target_bps: Option<u64>,
    ) -> Result<Self, String> {
        let bitrate = match target_bps {
            Some(_) => BitrateMode::FollowSource,
            None => BitrateMode::fixed_quality(),
        };
        Self::spawn_with_options(
            ffmpeg,
            input,
            output,
            info,
            EncodeOptions::new(VideoCodec::H264, bitrate),
        )
    }

    /// 按编码选项启动编码：H.264(libx264)/H.265(libx265) ×
    /// 跟随源动态 VBR / 固定质量 CRF。
    /// H.265 写 MP4/MOV 时打 hvc1 标签（苹果设备/QuickTime 兼容）；
    /// MKV 不需要标签。音频兼容规则不变。
    pub fn spawn_with_options(
        ffmpeg: &Path,
        input: &Path,
        output: &Path,
        info: &VideoInfo,
        options: EncodeOptions,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(ffmpeg);
        hide_window(&mut cmd);
        cmd.args(["-hide_banner", "-v", "error", "-y"])
            .args(["-f", "rawvideo", "-pix_fmt", "rgb24"])
            .arg("-s")
            .arg(format!("{}x{}", info.width, info.height))
            .arg("-r")
            .arg(&info.fps_str)
            .arg("-i")
            .arg("-");
        cmd.arg("-i").arg(input)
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
            if let Some((start, dur)) = options.audio_trim {
                // AB段音频精确裁剪：atrim+重编码AAC（copy裁不准且会卡管道）
                cmd.arg("-af").arg(format!("atrim=start={start:.3}:end={:.3},asetpts=PTS-STARTPTS", start + dur));
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            } else if ext == "mkv" || mp4_compatible {
                cmd.args(["-c:a", "copy"]);
            } else {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            }
        }
        // 奇数宽/高 +1 像素补偶数（右/下补边，不裁不缩），统一 yuv420p 兼容
        let (ow, oh) = (even_dim(info.width), even_dim(info.height));
        cmd.arg("-vf")
            .arg(format!(
                "pad={ow}:{oh}:0:0,scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p"
            ))
            .args(["-c:v", options.codec.encoder_name(), "-preset", "slow"]);
        if options.codec == VideoCodec::H265 {
            // libx265 默认往 stderr 打编码日志，压到 error 保持管道干净
            cmd.args(["-x265-params", "log-level=error"]);
            let ext = output
                .extension()
                .map(|e| e.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if ext == "mp4" || ext == "mov" {
                cmd.args(["-tag:v", "hvc1"]);
            }
        }
        match options.bitrate {
            BitrateMode::FollowSource => match info.video_bitrate_bps {
                Some(bps) if bps >= 10_000 => {
                    let target = quality_target_bps(bps);
                    cmd.arg("-b:v")
                        .arg(target.to_string())
                        .arg("-maxrate")
                        .arg(((target as f64 * 1.5) as u64).to_string())
                        .arg("-bufsize")
                        .arg((target * 2).to_string());
                }
                // 源码率探不到：退回固定质量 CRF18
                _ => {
                    cmd.args(["-crf", "14"]);
                }
            },
            BitrateMode::FixedQuality { crf } => {
                cmd.args(["-crf", &crf.to_string()]);
            }
        }
        cmd.args([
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
            .arg(&info.fps_str)
            .arg("-shortest");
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

#[cfg(test)]
mod bitrate_tests {
    use super::*;

    #[test]
    fn parse_stream_bitrate() {
        let text = "Duration: 00:00:01.00, start: 0.000000, bitrate: 612 kb/s\n  Stream #0:0: Video: h264 (High), yuv420p, 640x360, 1247 kb/s, 10 fps, 10 tbr\n  Stream #0:1: Audio: aac, 44100 Hz, mono, 96 kb/s";
        let info = parse_probe(text).unwrap();
        assert_eq!(info.video_bitrate_bps, Some(1_247_000));
        assert_eq!(parse_kbps("2.5 Mb/s"), Some(2_500_000));
        assert_eq!(parse_kbps("N/A"), None);
    }

    #[test]
    fn encode_options_default_h264_follow_source() {
        let o = EncodeOptions::default();
        assert_eq!(o.codec, VideoCodec::H264);
        assert_eq!(o.bitrate, BitrateMode::FollowSource);
        assert_eq!(VideoCodec::H265.encoder_name(), "libx265");
        assert_eq!(BitrateMode::fixed_quality(), BitrateMode::FixedQuality { crf: 14 });
        assert_eq!(quality_target_bps(1_000_000), 2_000_000);
        assert_eq!((even_dim(641), even_dim(361), even_dim(640)), (642, 362, 640));
    }
}
