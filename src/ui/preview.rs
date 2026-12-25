//! 预览帧引擎：后台常驻 ffmpeg 解码 + 帧缓存 + 预取，UI 线程永不阻塞。
//!
//! 旧做法（卡顿根源）：每换一帧就在 UI 线程新起一个 ffmpeg 进程、
//! seek 后解码全分辨率帧、再整帧上传纹理。播放/拖进度条时每帧都要付
//! 进程启动 + seek + 全分辨率解码 + 上传的钱，帧率被单帧延迟锁死。
//!
//! 新做法（通用播放器套路，与具体视频无关）：
//! 1. 常驻解码进程：一个 ffmpeg 从目标帧起连续解码，顺序播放零 seek。
//! 2. 降采样预览：预览只解到显示尺寸量级（≤960×720），框坐标是归一化
//!    的，不受影响；导出/识别仍走原分辨率，不走这里。
//! 3. 帧缓存 + 预取：解码线程提前解好目标帧之后数秒的帧进缓存，
//!    播放和来回拖动优先命中缓存；缓存按字节数封顶、按距目标帧远近淘汰。
//! 4. 请求合并：拖动时只保留最新目标，解码线程在重启进程 seek 前先
//!    短暂收集更新的目标，避免拖动中反复起进程；未命中的帧先显示
//!    缓存里最近的一帧，目标帧解好后自动换上，拖动不冻结。
//! 5. UI 线程只查缓存和上传已解好的帧，不等解码。

use crate::io::ffmpeg::{find_ffmpeg, hide_window, VideoInfo};
use std::collections::HashMap;
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// 预览帧最大尺寸（显示区设计宽约 932px，960 宽与 125% 缩放下实际
/// 显示像素量级一致；只缩小不放大）。
pub const PREVIEW_MAX_W: u32 = 960;
pub const PREVIEW_MAX_H: u32 = 720;
/// 缓存字节上限。窗口共 90 帧、最大帧 960×720 RGB 约 2.07MB，
/// 90 帧约 186MB，上限与窗口匹配才不会互相淘汰预取帧。
const CACHE_MAX_BYTES: usize = 192 * 1024 * 1024;
/// 目标帧之后预取帧数（顺序播放时解码永远跑在播放头前面）。
const PREFETCH_FRAMES: usize = 60;
/// 目标帧之前保留帧数（往回拖/上一秒直接命中缓存）。
const KEEP_BEHIND_FRAMES: usize = 30;
/// 重启解码进程 seek 前收集更新目标的等待（拖动合并，防进程风暴）。
const COALESCE_WAIT: Duration = Duration::from_millis(25);

#[derive(Clone)]
pub struct PreviewFrame {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// 预览解码尺寸：等比缩进 960×720 内，只缩不放，宽高取偶数（编码器/滤镜友好）。
pub fn preview_size(video_w: u32, video_h: u32) -> (u32, u32) {
    if video_w == 0 || video_h == 0 {
        return (2, 2);
    }
    let scale = (PREVIEW_MAX_W as f64 / video_w as f64)
        .min(PREVIEW_MAX_H as f64 / video_h as f64)
        .min(1.0);
    let even = |v: f64| -> u32 {
        let n = (v.round() as u32).max(2);
        if n % 2 == 1 { n - 1 } else { n }.max(2)
    };
    (even(video_w as f64 * scale), even(video_h as f64 * scale))
}

#[derive(Default, Clone, Copy, Debug)]
pub struct PreviewStats {
    /// 解码线程实际解出的帧数
    pub decoded: u64,
    /// 解码进程启动次数（seek 重启计入）
    pub spawns: u64,
}

#[derive(Default)]
struct Shared {
    cache: HashMap<usize, Arc<PreviewFrame>>,
    cache_bytes: usize,
    stats: PreviewStats,
    /// 已确认解不出的起始帧（seek 到片尾之后），避免反复重启进程
    failed_from: Option<usize>,
    generation: u64,
}

enum Msg {
    Load { path: PathBuf, info: VideoInfo, generation: u64 },
    /// 最新目标帧（播放头/拖动位置）；预取范围由它推导
    Target(usize),
    Clear,
}

pub struct PreviewEngine {
    tx: Sender<Msg>,
    shared: Arc<Mutex<Shared>>,
    generation: u64,
    last_target: Option<usize>,
    pub preview_w: u32,
    pub preview_h: u32,
}

impl PreviewEngine {
    pub fn new() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<Msg>();
        let shared = Arc::new(Mutex::new(Shared::default()));
        let worker_shared = shared.clone();
        std::thread::Builder::new()
            .name("preview-decoder".to_string())
            .spawn(move || worker(rx, worker_shared))
            .expect("启动预览解码线程失败");
        Self { tx, shared, generation: 0, last_target: None, preview_w: 0, preview_h: 0 }
    }

    /// 换视频：清空缓存，后台从第 0 帧开始预取。
    pub fn load(&mut self, path: PathBuf, info: &VideoInfo) {
        self.generation += 1;
        let (w, h) = preview_size(info.width, info.height);
        self.preview_w = w;
        self.preview_h = h;
        self.last_target = None;
        if let Ok(mut s) = self.shared.lock() {
            s.cache.clear();
            s.cache_bytes = 0;
            s.failed_from = None;
            s.generation = self.generation;
        }
        let _ = self.tx.send(Msg::Load { path, info: info.clone(), generation: self.generation });
        self.request(0);
    }

    pub fn clear(&mut self) {
        self.generation += 1;
        self.last_target = None;
        self.preview_w = 0;
        self.preview_h = 0;
        if let Ok(mut s) = self.shared.lock() {
            s.cache.clear();
            s.cache_bytes = 0;
            s.failed_from = None;
            s.generation = self.generation;
        }
        let _ = self.tx.send(Msg::Clear);
    }

    /// 告诉解码线程当前目标帧（播放/拖动/跳转都走这里，重复目标不重复发）。
    pub fn request(&mut self, frame: usize) {
        if self.last_target == Some(frame) {
            return;
        }
        self.last_target = Some(frame);
        let _ = self.tx.send(Msg::Target(frame));
    }

    /// 取精确帧（命中才返回）。
    pub fn frame(&self, frame: usize) -> Option<Arc<PreviewFrame>> {
        self.shared.lock().ok()?.cache.get(&frame).cloned()
    }

    /// 取缓存里离目标最近的一帧（拖动未命中时先显示它，不冻结画面）。
    pub fn nearest(&self, frame: usize) -> Option<(usize, Arc<PreviewFrame>)> {
        let s = self.shared.lock().ok()?;
        s.cache
            .iter()
            .min_by_key(|(idx, _)| idx.abs_diff(frame))
            .map(|(idx, f)| (*idx, f.clone()))
    }

    /// 该帧已确认解不出（在片尾之后），UI 不必再等/重绘。
    pub fn frame_failed(&self, frame: usize) -> bool {
        self.shared
            .lock()
            .map(|s| s.failed_from.map(|f| frame >= f).unwrap_or(false))
            .unwrap_or(false)
    }

    pub fn stats(&self) -> PreviewStats {
        self.shared.lock().map(|s| s.stats).unwrap_or_default()
    }

    pub fn cached_frames(&self) -> usize {
        self.shared.lock().map(|s| s.cache.len()).unwrap_or(0)
    }
}

struct Stream {
    child: Child,
    /// 下一帧将解出的帧号
    next: usize,
}

impl Stream {
    fn kill(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct WorkerState {
    path: Option<PathBuf>,
    info: Option<VideoInfo>,
    generation: u64,
    target: usize,
    stream: Option<Stream>,
    /// 流已解到结尾（EOF）时的下一帧号；目标在此之前且未缓存才需重启
    stream_end: Option<usize>,
}

fn worker(rx: Receiver<Msg>, shared: Arc<Mutex<Shared>>) {
    let mut st = WorkerState {
        path: None,
        info: None,
        generation: 0,
        target: 0,
        stream: None,
        stream_end: None,
    };
    loop {
        // 1) 收干所有待处理消息，只认最新目标（拖动合并）
        let mut got_msg = false;
        loop {
            match rx.try_recv() {
                Ok(msg) => {
                    got_msg = true;
                    if !apply_msg(&mut st, msg) {
                        return; // 通道关闭
                    }
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => break,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    if let Some(s) = &mut st.stream {
                        s.kill();
                    }
                    return;
                }
            }
        }
        let _ = got_msg;

        // 2) 没视频就等消息
        let (Some(path), Some(info)) = (st.path.clone(), st.info.clone()) else {
            match rx.recv() {
                Ok(msg) => {
                    if !apply_msg(&mut st, msg) {
                        return;
                    }
                    continue;
                }
                Err(_) => return,
            }
        };

        let fps = info.fps.max(1.0);
        let prefetch_until = st.target + PREFETCH_FRAMES;
        let (pw, ph) = preview_size(info.width, info.height);
        let frame_bytes = (pw * ph * 3) as usize;

        // 3) 决定是否需要（重）启解码进程
        let need_spawn_from: Option<usize> = {
            let s = shared.lock().unwrap();
            if s.generation != st.generation {
                None // 已换视频，旧消息作废，等新 Load
            } else {
                let target_cached = s.cache.contains_key(&st.target);
                let failed = s.failed_from.map(|f| st.target >= f).unwrap_or(false);
                match &st.stream {
                    Some(stream) => {
                        // 流在目标之前太远（往回跳/拖回）或已跑过预取区（往前跳）：
                        // 只有目标帧没缓存时才重启；缓存命中就让流继续预取。
                        if !target_cached
                            && (stream.next > st.target || stream.next + (fps as usize) < st.target)
                        {
                            // 流已越过目标帧（目标被淘汰）或落后目标 1 秒以上：重启 seek。
                            // 落后 1 秒以内顺序解码追赶，不重启。
                            Some(st.target)
                        } else if stream.next > prefetch_until && target_cached {
                            None // 已预取够，等新目标（下面阻塞等消息）
                        } else {
                            None
                        }
                    }
                    None => {
                        if failed {
                            None
                        } else if !target_cached {
                            // 流已结束且目标在结尾之后：解不出来，不反复重启
                            if st.stream_end.map(|end| st.target >= end).unwrap_or(false) {
                                None
                            } else {
                                Some(st.target)
                            }
                        } else {
                            // 目标已缓存，找预取区内第一个缺帧续解
                            let mut f = st.target + 1;
                            while f <= prefetch_until && s.cache.contains_key(&f) {
                                f += 1;
                            }
                            if f <= prefetch_until
                                && !st.stream_end.map(|end| f >= end).unwrap_or(false)
                            {
                                Some(f)
                            } else {
                                None
                            }
                        }
                    }
                }
            }
        };

        if let Some(from) = need_spawn_from {
            // 重启前短暂收集更新的目标：快速拖动时只为最终位置起进程
            match rx.recv_timeout(COALESCE_WAIT) {
                Ok(msg) => {
                    if !apply_msg(&mut st, msg) {
                        return;
                    }
                    continue; // 目标可能已变，重新决策
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            if let Some(s) = &mut st.stream {
                s.kill();
            }
            st.stream = None;
            match spawn_stream(&path, &info, from, pw, ph) {
                Ok(child) => {
                    st.stream = Some(Stream { child, next: from });
                    st.stream_end = None;
                    if let Ok(mut s) = shared.lock() {
                        s.stats.spawns += 1;
                    }
                }
                Err(_) => {
                    if let Ok(mut s) = shared.lock() {
                        s.failed_from = Some(from);
                    }
                }
            }
            continue;
        }

        // 4) 有流且还没预取够：解一帧进缓存
        let should_decode = match &st.stream {
            Some(stream) => stream.next <= prefetch_until,
            None => false,
        };
        if should_decode {
            let stream = st.stream.as_mut().unwrap();
            let idx = stream.next;
            let mut buf = vec![0u8; frame_bytes];
            let read_ok = stream
                .child
                .stdout
                .as_mut()
                .map(|out| out.read_exact(&mut buf).is_ok())
                .unwrap_or(false);
            if read_ok {
                stream.next += 1;
                if let Ok(mut s) = shared.lock() {
                    if s.generation == st.generation {
                        s.stats.decoded += 1;
                        if s.cache.insert(idx, Arc::new(PreviewFrame { width: pw, height: ph, data: buf })).is_none() {
                            s.cache_bytes += frame_bytes;
                        }
                        evict(&mut s, st.target);
                    }
                }
            } else {
                // EOF 或进程退出：记住结尾位置；一帧都没解出说明 seek 过头
                let end = stream.next;
                stream.kill();
                st.stream = None;
                st.stream_end = Some(end);
                if end == idx {
                    // 从 idx 起解不出任何帧（目标在片尾之后）
                    if let Ok(mut s) = shared.lock() {
                        if s.generation == st.generation {
                            s.failed_from = Some(match s.failed_from {
                                Some(f) => f.min(idx),
                                None => idx,
                            });
                        }
                    }
                }
            }
            continue;
        }

        // 5) 预取够了/无事可做：阻塞等新目标（流保持，ffmpeg 写满管道后自停）
        match rx.recv() {
            Ok(msg) => {
                if !apply_msg(&mut st, msg) {
                    return;
                }
            }
            Err(_) => {
                if let Some(s) = &mut st.stream {
                    s.kill();
                }
                return;
            }
        }
    }
}

/// 返回 false 表示通道关闭应退出。
fn apply_msg(st: &mut WorkerState, msg: Msg) -> bool {
    match msg {
        Msg::Load { path, info, generation } => {
            if let Some(s) = &mut st.stream {
                s.kill();
            }
            st.stream = None;
            st.stream_end = None;
            st.path = Some(path);
            st.info = Some(info);
            st.generation = generation;
            st.target = 0;
        }
        Msg::Target(frame) => {
            st.target = frame;
        }
        Msg::Clear => {
            if let Some(s) = &mut st.stream {
                s.kill();
            }
            st.stream = None;
            st.stream_end = None;
            st.path = None;
            st.info = None;
            st.target = 0;
        }
    }
    true
}

fn spawn_stream(
    path: &PathBuf,
    info: &VideoInfo,
    from_frame: usize,
    pw: u32,
    ph: u32,
) -> Result<Child, String> {
    let ffmpeg = find_ffmpeg()?;
    // seek 到目标帧前半帧处：第一帧输出恰为目标帧（帧号与框对齐的关键）
    let t = ((from_frame as f64 - 0.5) / info.fps.max(1.0)).max(0.0);
    let mut cmd = Command::new(&ffmpeg);
    hide_window(&mut cmd);
    cmd.args(["-nostdin", "-hide_banner", "-v", "error"])
        .arg("-ss")
        .arg(format!("{t:.6}"))
        .arg("-i")
        .arg(path)
        .args(["-map", "0:v:0", "-an", "-sn", "-dn"])
        .arg("-vf")
        .arg(format!("scale={pw}:{ph}:flags=bilinear"))
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("启动预览解码失败：{e}"))
}

/// 淘汰离目标最远的帧：保留 [target-保留帧数, target+预取帧数] 窗口且不超字节上限。
fn evict(s: &mut Shared, target: usize) {
    let lo = target.saturating_sub(KEEP_BEHIND_FRAMES);
    let hi = target + PREFETCH_FRAMES + 15;
    let frame_bytes = s.cache.values().next().map(|f| f.data.len()).unwrap_or(0);
    if frame_bytes == 0 {
        return;
    }
    // 窗口外先淘汰
    let outside: Vec<usize> = s.cache.keys().filter(|&&i| i < lo || i > hi).copied().collect();
    for i in outside {
        if s.cache.remove(&i).is_some() {
            s.cache_bytes = s.cache_bytes.saturating_sub(frame_bytes);
        }
    }
    // 仍超上限：淘汰离目标最远的（但永不淘汰目标帧本身）
    while s.cache_bytes > CACHE_MAX_BYTES && s.cache.len() > 1 {
        let farthest = s
            .cache
            .keys()
            .filter(|&&i| i != target)
            .max_by_key(|&&i| i.abs_diff(target))
            .copied();
        match farthest {
            Some(i) => {
                s.cache.remove(&i);
                s.cache_bytes = s.cache_bytes.saturating_sub(frame_bytes);
            }
            None => break,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_size_downscales_to_display_range() {
        assert_eq!(preview_size(1440, 1080), (960, 720));
        assert_eq!(preview_size(1920, 1080), (960, 540));
        assert_eq!(preview_size(1080, 1920), (404, 720));
        assert_eq!(preview_size(3840, 2160), (960, 540));
    }

    #[test]
    fn preview_size_never_upscales_and_stays_even() {
        assert_eq!(preview_size(640, 360), (640, 360));
        assert_eq!(preview_size(641, 361), (640, 360));
        assert_eq!(preview_size(0, 0), (2, 2));
    }

    #[test]
    fn evict_keeps_window_around_target() {
        let mut s = Shared::default();
        let frame = Arc::new(PreviewFrame { width: 2, height: 2, data: vec![0u8; 12] });
        for i in 0..300 {
            s.cache.insert(i, frame.clone());
            s.cache_bytes += 12;
        }
        evict(&mut s, 150);
        assert!(s.cache.contains_key(&150));
        assert!(s.cache.contains_key(&125)); // 往回保留 30 帧内
        assert!(!s.cache.contains_key(&0));
        assert!(!s.cache.contains_key(&299));
    }
}
