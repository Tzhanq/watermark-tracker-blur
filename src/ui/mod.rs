//! GUI（egui）：导入、预览、框选、参数、处理进度、不确定段、回看。
//! 与 CLI 共用 io::pipeline，不重复实现处理逻辑。
pub mod app;
pub mod preview;
pub use app::run;
