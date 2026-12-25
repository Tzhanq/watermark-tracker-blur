//! Windows 构建时把 assets/app.ico 嵌入 exe（资源管理器/任务栏图标）；
//! 其他平台不做任何事。窗口图标在 src/ui/app.rs 里用同一图标的 RGBA 设置。
fn main() {
    println!("cargo:rerun-if-changed=assets/app.ico");
    println!("cargo:rerun-if-changed=assets/app.rc");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // manifest_required：资源编译器缺失时构建直接失败，
        // 不许静默产出没图标的 exe。
        embed_resource::compile("assets/app.rc", embed_resource::NONE)
            .manifest_required()
            .unwrap();
    }
}
