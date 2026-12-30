use std::net::SocketAddr;

use dermamirror_server::api::build_router;
use dermamirror_server::state::AppState;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("info".parse().unwrap()))
        .init();

    let base_dir = AppState::resolve_base_dir();
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        let venv_dll = base_dir
            .join(".venv")
            .join("Lib")
            .join("site-packages")
            .join("onnxruntime")
            .join("capi")
            .join("onnxruntime.dll");
        if venv_dll.exists() {
            std::env::set_var("ORT_DYLIB_PATH", &venv_dll);
            tracing::info!("Auto-detected ORT_DYLIB_PATH={}", venv_dll.display());
        }
    }
    let state = AppState::new(base_dir.clone()).expect("Failed to initialize AppState");

    let app = build_router(state);

    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8000);
    let addr = SocketAddr::from(([0, 0, 0, 0], port));

    tracing::info!(
        "DermaMirror AI Rust server listening on http://{} (base_dir={})",
        addr,
        base_dir.display()
    );

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Failed to bind TCP listener");
    axum::serve(listener, app).await.expect("Server error");
}
