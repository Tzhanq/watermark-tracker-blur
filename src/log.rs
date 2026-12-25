//! 运行日志：每次启动在软件所在文件夹生成一个 .txt，记录操作/参数/错误/版本。
//! 用户出问题时把这个 txt 发回来即可定位。日志失败绝不影响软件运行。

use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const APP_VERSION: &str = concat!("v", env!("CARGO_PKG_VERSION"));

static LOG_FILE: OnceLock<Mutex<Option<std::fs::File>>> = OnceLock::new();
static START: OnceLock<Instant> = OnceLock::new();
static LOG_PATH: OnceLock<PathBuf> = OnceLock::new();

fn civil(secs: u64) -> (u64, u64, u64, u64, u64, u64) {
    // UTC+8（用户时区）民用日期换算，不引 chrono
    let s = secs + 8 * 3600;
    let (days, rem) = (s / 86400, s % 86400);
    let (h, mi, sec) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    let z = days as i64 + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y as u64, m as u64, d as u64, h, mi, sec)
}

fn now_stamp() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (y, mo, d, h, mi, s) = civil(secs);
    format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02}")
}

/// 软件启动时调用一次。日志放 exe 同目录；写不了退回临时目录。
pub fn init() {
    START.get_or_init(Instant::now);
    // 单个 txt 追加保存：不删之前内容，接着上次往后写，不生成多个文件
    let name = "运行日志.txt".to_string();
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let mut opened = None;
    for dir in [exe_dir, Some(std::env::temp_dir())].into_iter().flatten() {
        let path = dir.join(&name);
        if let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = LOG_PATH.set(path);
            opened = Some(f);
            break;
        }
    }
    let _ = LOG_FILE.set(Mutex::new(opened));
    // panic 也进日志（含堆栈），方便投递
    std::panic::set_hook(Box::new(|info| {
        log(&format!("PANIC: {info}\n{}", std::backtrace::Backtrace::force_capture()));
    }));
    log(&format!(
        "软件启动 版本={APP_VERSION} (crate {}) 系统={} 日志文件={}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        LOG_PATH.get().map(|p| p.display().to_string()).unwrap_or_default()
    ));
}

pub fn log(msg: &str) {
    let elapsed = START.get().map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
    let line = format!("[{} +{elapsed:.2}s] {msg}\n", now_stamp());
    if let Some(cell) = LOG_FILE.get() {
        if let Ok(mut guard) = cell.lock() {
            if let Some(f) = guard.as_mut() {
                let _ = f.write_all(line.as_bytes());
                let _ = f.flush();
            }
        }
    }
}
