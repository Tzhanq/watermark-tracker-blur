//! v2 识别子进程：调用同目录 Python 运行时跑 recognize.py，读 JSON 逐帧候选。
//!
//! 运行时探测顺序（先命中先用）：
//! 1. 环境变量 WATERMARK_PYTHON / WATERMARK_RECOGNIZE_SCRIPT（显式指定）
//! 2. 打包环境（exe 同目录）：python/python.exe（Windows）或 python/python3，
//!    脚本 recognition/recognize.py 或同目录 recognize.py，模型 recognition/models
//! 3. 开发环境：从 exe 目录与当前目录向上找 v2-recognition/.venv/bin/python
//!    + v2-recognition/recognize.py（也含编译期 CARGO_MANIFEST_DIR）
//! 4. PATH 上的 python3/python（脚本仍须在上述位置找到）
//!
//! 进度：recognize.py 每帧打印一行「帧 N: 状态 候选 K」，本模块逐行读
//! stdout 回调 progress(done,total)，GUI 在子线程跑、界面不假死。

use crate::core::frame::Rect;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct Candidate {
    pub rect: Rect,
    pub score: f32,
    pub suspected: bool, // true=疑似误报（橙），false=正常水印框
    pub source: String,
}

#[derive(Clone, Debug, Default)]
pub struct RecognitionResult {
    pub frames: Vec<Vec<Candidate>>, // 按帧号顺序，缺帧为空
    pub total: usize,
    pub normal: usize,
    pub suspected: usize,
    pub unrecognized: usize,
}

pub struct RecognizerPaths {
    pub python: PathBuf,
    pub script: PathBuf,
    pub models_dir: Option<PathBuf>,
}


/// 逐行读子进程管道：按字节读 + UTF-8 有损解码。
/// 不能用 BufRead::lines()：Windows 子进程若写出非 UTF-8 中文行，
/// lines() 报错、读线程退出、管道读端关闭，子进程再 print 就
/// OSError [Errno 22] Invalid argument（Windows 破裂管道）。
fn spawn_line_reader<R: Read + Send + 'static>(reader: R, tx: std::sync::mpsc::Sender<String>) {
    std::thread::spawn(move || {
        let mut br = BufReader::new(reader);
        loop {
            let mut buf = Vec::new();
            match br.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf).trim_end().to_string();
                    if tx.send(line).is_err() { break; }
                }
            }
        }
    });
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()))
}

/// 在 base 及其父目录（最多 6 层）里找相对路径。
fn search_up(base: &Path, rel: &str) -> Option<PathBuf> {
    let mut dir = Some(base.to_path_buf());
    for _ in 0..6 {
        let d = dir?;
        let cand = d.join(rel);
        if cand.exists() {
            return Some(cand);
        }
        dir = d.parent().map(|p| p.to_path_buf());
    }
    None
}


/// Windows 子进程隐藏窗口（CREATE_NO_WINDOW），不弹黑窗口。
fn hide_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

pub fn find_recognizer() -> Result<RecognizerPaths, String> {
    let bases: Vec<PathBuf> = [exe_dir(), std::env::current_dir().ok(), Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")))]
        .into_iter()
        .flatten()
        .collect();

    // 脚本
    let script = std::env::var("WATERMARK_RECOGNIZE_SCRIPT")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .or_else(|| {
            bases.iter().find_map(|b| {
                search_up(b, "recognition/recognize.py")
                    .or_else(|| search_up(b, "recognize.py"))
                    .or_else(|| search_up(b, "v2-recognition/recognize.py"))
            })
        })
        .ok_or_else(|| {
            "找不到识别脚本 recognize.py（应放在软件同目录 recognition/ 下）。".to_string()
        })?;

    // Python 运行时
    let py_names: &[&str] = if cfg!(windows) {
        &["python/python.exe", "python.exe"]
    } else {
        &["python/python3", "python3"]
    };
    let python = std::env::var("WATERMARK_PYTHON")
        .ok()
        .map(PathBuf::from)
        .filter(|p| p.exists())
        .or_else(|| {
            bases.iter().find_map(|b| {
                py_names.iter().find_map(|n| search_up(b, n)).or_else(|| {
                    search_up(b, "v2-recognition/.venv/bin/python")
                        .or_else(|| search_up(b, "v2-recognition/.venv/Scripts/python.exe"))
                })
            })
        })
        .or_else(|| {
            // PATH 兜底
            let names: &[&str] = if cfg!(windows) { &["python.exe"] } else { &["python3", "python"] };
            std::env::var("PATH").ok().and_then(|path_var| {
                std::env::split_paths(&path_var)
                    .find_map(|d| names.iter().map(|n| d.join(n)).find(|c| c.exists()))
            })
        })
        .ok_or_else(|| {
            "找不到 Python 运行时（打包版应带 python/ 目录，开发环境需 v2-recognition/.venv）。".to_string()
        })?;

    // 模型目录：脚本同目录 models 优先，其次 recognition/models
    let models_dir = script
        .parent()
        .map(|d| d.join("models"))
        .filter(|d| d.exists())
        .or_else(|| bases.iter().find_map(|b| search_up(b, "recognition/models")));

    crate::log::log(&format!("识别路径解析: python={} script={} models={:?}", python.display(), script.display(), models_dir));
    Ok(RecognizerPaths { python, script, models_dir })
}


/// 常驻预热 OCR 服务：软件打开即后台加载+热身，框选松手只走请求，≤0.5秒出字。
struct OcrServer {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    rx: Receiver<String>,
}
static OCR_SERVER: OnceLock<Mutex<Option<OcrServer>>> = OnceLock::new();

fn spawn_ocr_server() -> Result<OcrServer, String> {
    let t0 = std::time::Instant::now();
    crate::log::log("OCR预热开始");
    let paths = find_recognizer()?;
    crate::log::log(&format!("OCR运行时: python={} script={} models={:?}", paths.python.display(), paths.script.display(), paths.models_dir));
    let mut cmd = Command::new(&paths.python);
    cmd.env_remove("PYTHONHOME").env_remove("PYTHONPATH");
    hide_window(&mut cmd);
    cmd.arg(&paths.script).arg("--serve")
        .arg("--input").arg("warmup").arg("--box").arg("0,0,1,1")
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    if let Some(m) = &paths.models_dir {
        cmd.arg("--models-dir").arg(m);
    }
    let mut child = cmd.spawn().map_err(|e| { crate::log::log(&format!("OCR服务spawn失败: {e}")); format!("启动OCR预热服务失败：{e}") })?;
    crate::log::log(&format!("OCR服务已spawn pid={} cwd={:?}", child.id(), std::env::current_dir().ok()));
    let stdin = child.stdin.take().ok_or("OCR服务无stdin")?;
    let stdout = child.stdout.take().ok_or("OCR服务无stdout")?;
    let (tx, rx) = channel();
    spawn_line_reader(stdout, tx);
    if let Some(stderr) = child.stderr.take() {
        // 预热服务 stderr 进日志（此前丢弃，卡死无从查）
        let (etx, erx) = channel::<String>();
        spawn_line_reader(stderr, etx);
        std::thread::spawn(move || {
            while let Ok(l) = erx.recv() {
                if !l.trim().is_empty() { crate::log::log(&format!("OCR服务stderr: {l}")); }
            }
        });
    }
    match rx.recv_timeout(Duration::from_secs(60)) {
        Ok(l) if l.trim() == "READY" => {
            crate::log::log(&format!("OCR预热就绪 耗时={:.2}s", t0.elapsed().as_secs_f64()));
            Ok(OcrServer { child, stdin, rx })
        }
        Ok(l) => {
            crate::log::log(&format!("OCR预热异常({:.2}s): {l}", t0.elapsed().as_secs_f64()));
            Err(format!("OCR预热服务异常：{l}"))
        }
        Err(e) => {
            crate::log::log(&format!("OCR预热超时60秒: {e}"));
            let _ = child.kill();
            Err(format!("OCR预热超时（60秒）：{e}"))
        }
    }
}

/// 软件打开时调用：后台预热，不阻塞界面。
pub fn warmup_ocr() {
    std::thread::spawn(|| {
        let cell = OCR_SERVER.get_or_init(|| Mutex::new(None));
        if let Ok(mut guard) = cell.lock() {
            if guard.is_none() {
                *guard = spawn_ocr_server().ok();
            }
        }
    });
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn box_arg(b: Rect) -> String {
    format!("{:.1},{:.1},{:.1},{:.1}", b.x, b.y, b.w, b.h)
}

/// 把当前预览帧的框内小图写成 BMP 临时文件，首帧 OCR 只识别小图不读整帧视频。
pub fn write_crop_bmp(rgb: &[u8], width: u32, height: u32, b: Rect) -> Result<PathBuf, String> {
    let pad = 8i32;
    let x0 = ((b.x as i32) - pad).max(0) as u32;
    let y0 = ((b.y as i32) - pad).max(0) as u32;
    let x1 = ((b.x + b.w) as i32 + pad).clamp(0, width as i32) as u32;
    let y1 = ((b.y + b.h) as i32 + pad).clamp(0, height as i32) as u32;
    if x1 <= x0 || y1 <= y0 { return Err("框选区域为空".into()); }
    let (cw, ch) = (x1 - x0, y1 - y0);
    let row = ((cw * 3 + 3) / 4) * 4;
    let data_len = row * ch;
    let mut out: Vec<u8> = Vec::with_capacity(54 + data_len as usize);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(54 + data_len).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&54u32.to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(cw as i32).to_le_bytes());
    out.extend_from_slice(&(-(ch as i32)).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(&[0; 24]);
    for y in y0..y1 {
        let start = out.len();
        for x in x0..x1 {
            let i = ((y * width + x) * 3) as usize;
            if i + 2 < rgb.len() { out.extend_from_slice(&[rgb[i + 2], rgb[i + 1], rgb[i]]); }
            else { out.extend_from_slice(&[0, 0, 0]); }
        }
        while (out.len() - start) < row as usize { out.push(0); }
    }
    let path = std::env::temp_dir().join(format!("watermark-crop-{}.bmp", std::process::id()));
    std::fs::write(&path, out).map_err(|e| format!("写首帧小图失败：{e}"))?;
    Ok(path)
}

/// 首帧 OCR：走常驻预热服务，框选松手≤0.5秒出字；超时杀服务并报真实原因。
pub fn first_frame_ocr(input: &Path, first_box: Rect) -> Result<(String, f32), String> {
    use std::sync::atomic::AtomicU64;
    static REQ_ID: AtomicU64 = AtomicU64::new(1);
    let id = REQ_ID.fetch_add(1, Ordering::Relaxed);
    let t0 = std::time::Instant::now();
    crate::log::log(&format!("首帧OCR请求#{id}: {} 框={:.0},{:.0},{:.0},{:.0}", input.display(), first_box.x, first_box.y, first_box.w, first_box.h));
    let cell = OCR_SERVER.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().map_err(|_| "OCR服务锁损坏".to_string())?;
    if guard.is_none() {
        crate::log::log("首帧OCR: 预热服务未就绪，同步启动");
        *guard = Some(spawn_ocr_server()?);
    }
    let req = format!(
        "{{\"id\":{id},\"input\":\"{}\",\"box\":[{:.1},{:.1},{:.1},{:.1}]}}",
        json_escape(&input.to_string_lossy()),
        first_box.x, first_box.y, first_box.w, first_box.h
    );
    let server = guard.as_mut().unwrap();
    if writeln!(server.stdin, "{req}").and_then(|_| server.stdin.flush()).is_err() {
        crate::log::log("首帧OCR: 服务写入失败，重启服务重试");
        let mut dead = guard.take().unwrap();
        let _ = dead.child.kill();
        *guard = Some(spawn_ocr_server()?);
        let server = guard.as_mut().unwrap();
        writeln!(server.stdin, "{req}").and_then(|_| server.stdin.flush())
            .map_err(|e| format!("OCR服务写入失败：{e}"))?;
    }
    // 冷启动/解码慢时不5秒杀服务（杀了下次更冷）；等30秒，序号对齐丢弃过期响应
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let server = guard.as_mut().unwrap();
        let remain = deadline.saturating_duration_since(std::time::Instant::now());
        match server.rx.recv_timeout(remain) {
            Ok(line) => {
                if json_number(&line, "id").map(|v| v as u64) != Some(id) {
                    crate::log::log(&format!("首帧OCR: 丢弃过期响应 {line}"));
                    continue;
                }
                crate::log::log(&format!("首帧OCR响应#{id} 耗时={:.2}s: {line}", t0.elapsed().as_secs_f64()));
                if let Some(err) = json_string(&line, "error") {
                    return Err(format!("首帧识别失败：{err}"));
                }
                let text = json_string(&line, "first_frame_text").unwrap_or_default();
                let score = json_number(&line, "score").unwrap_or(0.0) as f32;
                return Ok((text, score));
            }
            Err(_) => {
                crate::log::log(&format!("首帧OCR#{id} 超时30秒（服务保留不杀）"));
                return Err("首帧识别超时（30秒），请手动填写文字；日志已记录。".to_string());
            }
        }
    }
}


/// 增量结果监视：recognize.py 每识别 10 帧把已识别帧原子写到 out
/// 文件（tmp + os.replace），本监视器轮询该文件，帧数变多时把部分
/// 结果交给 GUI 预览——识别中/暂停时都能拖进度条看已识别帧的框，
/// 不必等全部识别完。文件未变（大小+修改时间相同）不重复解析；
/// 解析失败（极少数竞态）等下一次轮询，不报错、不清空已有预览。
pub struct PartialWatcher {
    path: PathBuf,
    last_sig: Option<(u64, Option<std::time::SystemTime>)>,
    last_frames: usize,
}

impl PartialWatcher {
    pub fn new(path: PathBuf) -> Self {
        Self { path, last_sig: None, last_frames: 0 }
    }

    /// 有新的已识别帧时返回部分结果（frames 长度单调递增），否则 None。
    pub fn poll(&mut self) -> Option<RecognitionResult> {
        let meta = std::fs::metadata(&self.path).ok()?;
        let sig = (meta.len(), meta.modified().ok());
        if self.last_sig == Some(sig) {
            return None;
        }
        let json = std::fs::read_to_string(&self.path).ok()?;
        let result = parse_result(&json).ok()?;
        self.last_sig = Some(sig);
        if result.frames.len() <= self.last_frames {
            return None;
        }
        self.last_frames = result.frames.len();
        Some(result)
    }
}

/// 兼容旧调用：默认混合技术、OCR 3 遍。
pub fn recognize_video(
    input: &Path,
    text: &str,
    first_box: Rect,
    total_hint: usize,
    progress: &dyn Fn(usize, usize),
    cancel: &AtomicBool,
) -> Result<RecognitionResult, String> {
    recognize_video_with_options(input, text, first_box, total_hint, "hybrid", 3, 1, None, progress, &|_| {}, cancel)
}

/// 修正重识别：与开始识别同一识别逻辑，只跑 frame_start..=frame_end，
/// first_box 是 anchor_frame 上用户修正框（模板+种子取该帧）。
#[allow(clippy::too_many_arguments)]
pub fn recognize_range_with_options(
    input: &Path,
    text: &str,
    anchor_box: Rect,
    frame_start: usize,
    frame_end: usize,
    anchor_frame: usize,
    technique: &str,
    ocr_passes: u32,
    max_boxes: u32,
    pause_file: Option<&Path>,
    progress: &dyn Fn(usize, usize),
    cancel: &AtomicBool,
) -> Result<RecognitionResult, String> {
    recognize_inner(input, text, anchor_box, frame_end + 1 - frame_start,
        technique, ocr_passes, max_boxes, pause_file, progress, &|_| {}, cancel,
        Some((frame_start, frame_end, anchor_frame)))
}

/// 全视频逐帧识别。progress(done,total) 每帧回调；on_partial 在增量
/// 结果落盘时回调已识别帧（供暂停/识别中预览）；cancel 置位则杀子进程。
#[allow(clippy::too_many_arguments)]
pub fn recognize_video_with_options(
    input: &Path,
    text: &str,
    first_box: Rect,
    total_hint: usize,
    technique: &str,
    ocr_passes: u32,
    max_boxes: u32,
    pause_file: Option<&Path>,
    progress: &dyn Fn(usize, usize),
    on_partial: &dyn Fn(RecognitionResult),
    cancel: &AtomicBool,
) -> Result<RecognitionResult, String> {
    recognize_inner(input, text, first_box, total_hint, technique, ocr_passes,
        max_boxes, pause_file, progress, on_partial, cancel, None)
}

#[allow(clippy::too_many_arguments)]
fn recognize_inner(
    input: &Path,
    text: &str,
    first_box: Rect,
    total_hint: usize,
    technique: &str,
    ocr_passes: u32,
    max_boxes: u32,
    pause_file: Option<&Path>,
    progress: &dyn Fn(usize, usize),
    on_partial: &dyn Fn(RecognitionResult),
    cancel: &AtomicBool,
    range: Option<(usize, usize, usize)>, // (起始帧, 结束帧, 锚帧) 修正重识别
) -> Result<RecognitionResult, String> {
    let paths = find_recognizer()?;
    crate::log::log(&format!("识别子进程: python={} script={} input={} text={text:?} technique={technique} passes={ocr_passes}", paths.python.display(), paths.script.display(), input.display()));
    let out_path = std::env::temp_dir().join(format!(
        "watermark-recognize-{}-{}.json",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    let mut cmd = Command::new(&paths.python);
    cmd.env_remove("PYTHONHOME").env_remove("PYTHONPATH");
    hide_window(&mut cmd);
    cmd.arg(&paths.script)
        .arg("--input").arg(input)
        .arg("--text").arg(text)
        .arg("--box").arg(box_arg(first_box))
        .arg("--out").arg(&out_path)
        .arg("--technique").arg(technique)
        .arg("--ocr-passes").arg(ocr_passes.to_string())
        .arg("--max-boxes").arg(max_boxes.clamp(1,5).to_string())
        // GUI 无控制台，继承的 stdin 是无效句柄，子进程碰它会 Errno22；明确给空 stdin
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(m) = &paths.models_dir {
        cmd.arg("--models-dir").arg(m);
    }
    if let Some(pf) = pause_file {
        cmd.arg("--pause-file").arg(pf);
    }
    if let Some((lo, hi, anchor)) = range {
        cmd.arg("--frame-start").arg(lo.to_string())
            .arg("--frame-end").arg(hi.to_string())
            .arg("--anchor-frame").arg(anchor.to_string());
        crate::log::log(&format!("修正重识别范围: 第{lo}-{hi}帧 锚帧{anchor}"));
    }
    let mut child = cmd.spawn().map_err(|e| { crate::log::log(&format!("识别子进程spawn失败: {e}")); format!("启动识别子进程失败：{e}") })?;
    crate::log::log(&format!("识别子进程已spawn pid={} out={} cwd={:?}", child.id(), out_path.display(), std::env::current_dir().ok()));
    let stdout = child.stdout.take().expect("stdout piped");
    let (tx, rx) = channel::<String>();
    spawn_line_reader(stdout, tx);
    // stderr 必须持续排空：管道写满会让子进程永久阻塞（卡死+发热根源之一）
    let (etx, erx) = channel::<String>();
    if let Some(stderr) = child.stderr.take() {
        spawn_line_reader(stderr, etx);
    }
    // 子进程 stderr 逐行进运行日志（崩溃原因可查），同时保留尾部报错
    let err_tail: std::sync::Arc<Mutex<Vec<String>>> = std::sync::Arc::new(Mutex::new(Vec::new()));
    {
        let tail = err_tail.clone();
        std::thread::spawn(move || {
            while let Ok(l) = erx.recv() {
                if !l.trim().is_empty() {
                    crate::log::log(&format!("识别子进程stderr: {l}"));
                    if let Ok(mut v) = tail.lock() {
                        v.push(l);
                        if v.len() > 50 { v.remove(0); }
                    }
                }
            }
        });
    }
    let mut done = 0usize;
    let mut cancelled = false;
    // 增量结果轮询：识别中与暂停中都跑（暂停时子进程不出进度行，
    // 靠 recv 超时节拍继续轮询，暂停前刚落盘的已识别帧也能进预览）
    let mut partial_watcher = PartialWatcher::new(out_path.clone());
    let mut last_partial_check = std::time::Instant::now() - Duration::from_millis(500);
    loop {
        if cancel.load(Ordering::Relaxed) {
            cancelled = true;
            let _ = child.kill();
            break;
        }
        if last_partial_check.elapsed() >= Duration::from_millis(200) {
            last_partial_check = std::time::Instant::now();
            if let Some(partial) = partial_watcher.poll() {
                on_partial(partial);
            }
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                if line.starts_with("帧 ") {
                    done += 1;
                    progress(done, total_hint.max(done));
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if matches!(child.try_wait(), Ok(Some(_))) {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child.wait().map_err(|e| format!("等待识别子进程失败：{e}"))?;
    crate::log::log(&format!("识别子进程退出 status={status} 已读进度行={done}"));
    if cancelled {
        // 保留已识别帧：脚本每10帧增量写结果，读部分结果补齐未识别帧
        if let Ok(json) = std::fs::read_to_string(&out_path) {
            let _ = std::fs::remove_file(&out_path);
            if let Ok(mut partial) = parse_result(&json) {
                if range.is_none() && partial.frames.len() < total_hint {
                    partial.frames.resize_with(total_hint, Vec::new);
                }
                partial.total = partial.frames.len();
                partial.unrecognized = partial.frames.iter().filter(|f| f.is_empty()).count();
                return Ok(partial);
            }
        }
        let _ = std::fs::remove_file(&out_path);
        return Err("已终止识别（尚无已识别帧）。".to_string());
    }
    if !status.success() {
        std::thread::sleep(Duration::from_millis(200));
        let err_lines: Vec<String> = err_tail.lock().map(|v| v.clone()).unwrap_or_default();
        crate::log::log(&format!("识别子进程崩溃 status={status} stderr尾部: {}", err_lines.join(" | ")));
        let _ = std::fs::remove_file(&out_path);
        let detail = err_lines.iter().rev()
            .find(|l| !l.trim().is_empty())
            .cloned()
            .unwrap_or_else(|| format!("识别进程退出码 {:?}", status.code()));
        return Err(format!("识别失败：{detail}"));
    }
    let json = std::fs::read_to_string(&out_path)
        .map_err(|e| format!("读识别结果失败：{e}"))?;
    let _ = std::fs::remove_file(&out_path);
    parse_result(&json)
}

/// 解析 recognize.py 输出 JSON（手写解析，不引 serde）。
pub fn parse_result(json: &str) -> Result<RecognitionResult, String> {
    let mut result = RecognitionResult::default();
    if let Some(summary_at) = json.find("\"summary\"") {
        let s = &json[summary_at..];
        result.total = json_number(s, "total").unwrap_or(0.0) as usize;
        result.normal = json_number(s, "normal").unwrap_or(0.0) as usize;
        result.suspected = json_number(s, "suspected").unwrap_or(0.0) as usize;
        result.unrecognized = json_number(s, "unrecognized").unwrap_or(0.0) as usize;
    }
    // 逐帧：找每个 "frame": N 段，段内 candidates 数组逐个对象解析
    let frames_at = json.find("\"frames\"").ok_or("识别结果缺少 frames")?;
    let body = &json[frames_at..];
    let mut pos = 0usize;
    while let Some(rel) = body[pos..].find("\"frame\":") {
        let seg_start = pos + rel;
        let seg_end = body[seg_start + 8..]
            .find("\"frame\":")
            .map(|r| seg_start + 8 + r)
            .unwrap_or(body.len());
        let seg = &body[seg_start..seg_end];
        let frame_idx = json_number(seg, "frame").unwrap_or(0.0) as usize;
        let mut cands = Vec::new();
        if let Some(c_at) = seg.find("\"candidates\"") {
            let cbody = &seg[c_at..];
            let mut cpos = 0usize;
            while let Some(open_rel) = cbody[cpos..].find('{') {
                let open = cpos + open_rel;
                // 对象结束：配平括号（字符串内无括号，recognize 输出可保证）
                let mut depth = 0i32;
                let mut end = None;
                for (i, ch) in cbody[open..].char_indices() {
                    match ch {
                        '{' => depth += 1,
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                end = Some(open + i + 1);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let Some(end) = end else { break };
                let obj = &cbody[open..end];
                if let (Some(x), Some(y), Some(w), Some(h)) = (
                    json_number(obj, "x"),
                    json_number(obj, "y"),
                    json_number(obj, "w"),
                    json_number(obj, "h"),
                ) {
                    cands.push(Candidate {
                        rect: Rect::new(x as f32, y as f32, w as f32, h as f32),
                        score: json_number(obj, "score").unwrap_or(0.0) as f32,
                        suspected: json_string(obj, "status").as_deref() != Some("normal"),
                        source: json_string(obj, "source").unwrap_or_default(),
                    });
                }
                cpos = end;
            }
        }
        if frame_idx >= result.frames.len() {
            result.frames.resize_with(frame_idx + 1, Vec::new);
        }
        result.frames[frame_idx] = cands;
        pos = seg_end;
        if seg_end >= body.len() {
            break;
        }
    }
    if result.total == 0 {
        result.total = result.frames.len();
    }
    Ok(result)
}

/// 取 JSON 里第一个 "key": 数值。
pub fn json_number(json: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let at = json.find(&pat)? + pat.len();
    let rest = json[at..].trim_start_matches([' ', ':', '\t']);
    let num: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '.' | 'e' | 'E' | '+'))
        .collect();
    num.parse().ok()
}

/// 取 JSON 里第一个 "key": "字符串"（处理 \" 与 \\ 转义）。
pub fn json_string(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let at = json.find(&pat)? + pat.len();
    let rest = json[at..].trim_start_matches([' ', ':', '\t']);
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some(other) => out.push(other),
                None => break,
            },
            _ => out.push(c),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sample_result() {
        let json = r#"{"target_text":"青青草原","summary":{"total":2,"normal":1,"suspected":0,"unrecognized":1},
        "frames":[
          {"frame":0,"time_sec":0.0,"status":"normal","candidates":[
            {"x":10.0,"y":20.0,"w":160.0,"h":40.0,"score":0.95,"source":"ocr-v6/original","status":"normal","matched_text":"青青草原","detail":"","sources":[]},
            {"x":300.0,"y":50.0,"w":150.0,"h":38.0,"score":0.4,"source":"template-char","status":"suspected","matched_text":"","detail":"","sources":[]}]},
          {"frame":1,"time_sec":0.04,"status":"unrecognized","candidates":[]}
        ]}"#;
        let r = parse_result(json).unwrap();
        assert_eq!(r.total, 2);
        assert_eq!(r.normal, 1);
        assert_eq!(r.unrecognized, 1);
        assert_eq!(r.frames.len(), 2);
        assert_eq!(r.frames[0].len(), 2);
        assert!(!r.frames[0][0].suspected);
        assert!(r.frames[0][1].suspected);
        assert_eq!(r.frames[0][0].rect.x, 10.0);
        assert!(r.frames[1].is_empty());
    }

    #[test]
    fn partial_watcher_streams_growing_results() {
        // 模拟脚本每 10 帧增量落盘：帧数变多才回调，暂停期间文件不变不重复回调
        let dir = std::env::temp_dir().join(format!("watermark-partial-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("result.json");
        let write = |n: usize| {
            let frames: Vec<String> = (0..n)
                .map(|i| format!(
                    "{{\"frame\":{i},\"status\":\"normal\",\"candidates\":[{{\"x\":{}.0,\"y\":50.0,\"w\":160.0,\"h\":40.0,\"score\":0.9,\"source\":\"t\",\"status\":\"normal\"}}]}}",
                    100 + i
                ))
                .collect();
            std::fs::write(
                &path,
                format!(
                    "{{\"summary\":{{\"total\":{n}}},\"frames\":[{}]}}",
                    frames.join(",")
                ),
            )
            .unwrap();
        };
        let mut w = PartialWatcher::new(path.clone());
        assert!(w.poll().is_none(), "文件不存在时无部分结果");
        write(10);
        let p = w.poll().expect("首批 10 帧应回调");
        assert_eq!(p.frames.len(), 10);
        assert_eq!(p.frames[5][0].rect.x, 105.0);
        assert!(w.poll().is_none(), "暂停期间文件不变不重复回调");
        write(10);
        assert!(w.poll().is_none(), "帧数没变多不回调");
        write(23);
        let p = w.poll().expect("继续识别后新帧应回调");
        assert_eq!(p.frames.len(), 23);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
