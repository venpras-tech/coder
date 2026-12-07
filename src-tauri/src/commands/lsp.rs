use std::sync::Arc;

use tauri::{AppHandle, State};

use crate::lsp::{LspDiagnostics, SharedLspManager};

#[tauri::command]
pub async fn lsp_diagnostics(
    app: AppHandle,
    state: State<'_, SharedLspManager>,
    path: String,
) -> Result<LspDiagnostics, String> {
    let mgr = Arc::clone(&*state);
    tokio::task::spawn_blocking(move || mgr.diagnostics(&app, &path))
        .await
        .map_err(|e| format!("diagnostics task failed: {e}"))
}

#[tauri::command]
pub async fn lsp_format(
    app: AppHandle,
    state: State<'_, SharedLspManager>,
    path: String,
    content: String,
) -> Result<String, String> {
    let mgr = Arc::clone(&*state);
    Ok(
        tokio::task::spawn_blocking(move || mgr.format_document(&app, &path, &content))
            .await
            .map_err(|e| format!("format task failed: {e}"))??,
    )
}
