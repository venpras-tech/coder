//! Model lifecycle, Hugging Face hub, multi-provider registry and local
//! OpenAI-compatible API server commands (moved out of `main.rs`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::json;
use tauri::{AppHandle, Emitter, State};
use tauri_plugin_dialog::DialogExt;

use crate::agent::interrupt::InterruptState;
use crate::commands::settings::{models_dir, parse_settings};
use crate::engine::{EnginePool, LoadProgressEvent, ModelInfo, ModelInitParams, TextGenerator};
use crate::remote::{
    ProviderConfig, ProviderKind, ProviderRole, RemoteGenerator, RemoteModelConfig,
};
use crate::secrets::{provider_key_id, SecretStore, KEY_HF_TOKEN, KEY_LOOPBACK_TOKEN};
use crate::{
    app_data_dir, install_local_model, spawn_emitter, ApiServerState, ContextState,
    DownloadControl, HubState, InferenceState, ProviderRegistryState,
};

/// Pick a GGUF model file, load it and return its metadata. Blocking model
/// load is moved to `spawn_blocking` so the webview stays responsive.
#[tauri::command]
pub async fn pick_and_load_model(
    app: AppHandle,
    state: State<'_, InferenceState>,
    context_state: State<'_, ContextState>,
    api_state: State<'_, ApiServerState>,
    params: Option<ModelInitParams>,
) -> Result<Option<ModelInfo>, String> {
    let dialog = app.dialog();
    let Some(picked) = dialog
        .file()
        .set_title("Select a GGUF model")
        .add_filter("GGUF model", &["gguf"])
        .blocking_pick_file()
    else {
        return Ok(None);
    };
    let path = picked.into_path().map_err(|e| e.to_string())?;

    let info = install_local_model(
        app,
        &state,
        &context_state,
        Some(&api_state),
        path,
        params.unwrap_or_default(),
    )
    .await?;
    Ok(Some(info))
}

/// Read the chat template from a Hugging Face `tokenizer.json`. Some GGUFs
/// ship without `tokenizer.chat_template` metadata while their companion
/// tokenizer file still has it; that template is the format the model was
/// tuned with, so requests should use it as a fallback.
pub fn tokenizer_chat_template(json: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(json).ok()?;
    value
        .get("chat_template")?
        .as_str()
        .filter(|template| !template.trim().is_empty())
        .map(str::to_string)
}

/// Pick a folder that holds embedding GGUF files. The frontend lists the
/// models inside it so the user can choose one without typing a path.
#[tauri::command]
pub async fn pick_embedding_folder(app: AppHandle) -> Result<Option<String>, String> {
    let picked = app
        .dialog()
        .file()
        .set_title("Select embedding models folder")
        .blocking_pick_folder();
    Ok(picked
        .and_then(|p| p.into_path().ok())
        .map(|p| p.to_string_lossy().into_owned()))
}

/// List runnable GGUF files under a chosen folder (recursively), using the same
/// discovery rules as the hub's downloaded-model list.
#[tauri::command]
pub async fn list_models_in_folder(
    folder: String,
) -> Result<Vec<crate::hub::DownloadedModel>, String> {
    let path = PathBuf::from(&folder);
    if !path.is_dir() {
        return Err(format!("Not a folder: {}", path.display()));
    }
    Ok(crate::hub::list_downloaded(&path))
}

/// Load a GGUF from an explicit path (used for models downloaded via the hub).
#[tauri::command]
pub async fn load_model_from_path(
    app: AppHandle,
    state: State<'_, InferenceState>,
    context_state: State<'_, ContextState>,
    api_state: State<'_, ApiServerState>,
    path: String,
    params: Option<ModelInitParams>,
) -> Result<ModelInfo, String> {
    let p = PathBuf::from(&path);
    if !p.is_file() {
        return Err(format!("Not a file: {}", p.display()));
    }
    install_local_model(
        app,
        &state,
        &context_state,
        Some(&api_state),
        p,
        params.unwrap_or_default(),
    )
    .await
}

/// Result of a successful delete, so the UI can report what was freed.
#[derive(serde::Serialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DeleteModelResult {
    /// Path that was removed.
    pub path: String,
    /// Bytes reclaimed.
    pub freed_bytes: u64,
    /// True when the now-empty repo folder was removed too.
    pub removed_repo_dir: bool,
}

/// Reject anything that is not a bare filename.
///
/// `list_downloaded` only ever yields leaf names, so this never rejects a
/// legitimate target; it exists so a crafted `file_name` can never be turned
/// into a traversal.
fn is_safe_file_name(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains(':')
        && !name.contains('\0')
}

/// Delete a downloaded GGUF.
///
/// Identified by `repo_id` + `file_name` rather than a caller-supplied path:
/// the target is looked up in the same `list_downloaded` scan the UI lists, so a
/// buggy or hostile frontend cannot use this to delete anything outside the
/// models directory. The loaded model is refused because it is memory-mapped
/// and would fail to unlink anyway.
#[tauri::command]
pub async fn delete_downloaded_model(
    app: AppHandle,
    state: State<'_, InferenceState>,
    repo_id: String,
    file_name: String,
) -> Result<DeleteModelResult, String> {
    let loaded = state.loaded_path.lock().await.clone();
    delete_model_file(&models_dir(&app), &repo_id, &file_name, loaded.as_deref()).await
}

/// Core of `delete_downloaded_model`, split out so the destructive logic can be
/// exercised without an `AppHandle`.
///
/// `models_dir` is the only tree that can be touched: the target is resolved
/// from a fresh `list_downloaded` scan of it, so `repo_id`/`file_name` are
/// selectors rather than path fragments. `loaded` is the currently-loaded model
/// path, which is refused because it is memory-mapped and cannot be unlinked on
/// Windows.
pub async fn delete_model_file(
    models_dir: &Path,
    repo_id: &str,
    file_name: &str,
    loaded: Option<&str>,
) -> Result<DeleteModelResult, String> {
    if !is_safe_file_name(file_name) {
        return Err("Invalid model file name.".into());
    }

    let entry = crate::hub::list_downloaded(models_dir)
        .into_iter()
        .find(|m| m.repo_id == repo_id && m.file_name == file_name)
        .ok_or_else(|| {
            format!("{file_name} is not in the models directory — nothing to delete.")
        })?;

    let target = PathBuf::from(&entry.path);
    if !target.is_file() {
        return Err(format!("Already gone: {}", target.display()));
    }

    if let Some(loaded) = loaded {
        if paths_match(Path::new(loaded), &target) {
            return Err(format!(
                "{} is the model that is currently loaded. Unload it first (the title bar has an \
                 unload button), then delete it.",
                target.display()
            ));
        }
    }

    let size = tokio::fs::metadata(&target)
        .await
        .map(|m| m.len())
        .unwrap_or(entry.size_bytes);
    tokio::fs::remove_file(&target)
        .await
        .map_err(|e| format!("Could not delete {}: {e}", target.display()))?;

    // Tidy up the per-repo folder once its last file is gone, so the hub list
    // does not keep showing empty repos. Only a direct child of models_dir.
    let mut removed_repo_dir = false;
    if let Some(parent) = target.parent() {
        // `parent` must sit *inside* `models_dir`; the repo folder is one level
        // down from it. Checking the other direction would allow removing a
        // directory that merely shares a name prefix.
        let is_repo_dir = parent != models_dir
            && parent.starts_with(models_dir)
            && std::fs::read_dir(parent)
                .map(|mut d| d.next().is_none())
                .unwrap_or(false);
        if is_repo_dir {
            removed_repo_dir = std::fs::remove_dir(parent).is_ok();
        }
    }

    Ok(DeleteModelResult {
        path: entry.path,
        freed_bytes: size,
        removed_repo_dir,
    })
}

/// Compare two paths tolerantly: fall back to a plain string compare when
/// canonicalization fails (missing file, permissions).
fn paths_match(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

/// Fetch the available model ids for a remote provider so the connection UI
/// can offer them as a dropdown (see `remote::list_models`).
#[tauri::command]
pub async fn list_remote_models(config: RemoteModelConfig) -> Result<Vec<String>, String> {
    crate::remote::list_models(&config).await
}

/// Configure and activate the remote (OpenAI-compatible) backend. Swaps out
/// any local pool, aligns the context budget, and fires the same
/// `model-loaded` flow as a local load so the UI stays backend-agnostic.
#[tauri::command]
pub async fn configure_remote_model(
    app: AppHandle,
    state: State<'_, InferenceState>,
    interrupt_state: State<'_, InterruptState>,
    context_state: State<'_, ContextState>,
    api_state: State<'_, ApiServerState>,
    providers: State<'_, ProviderRegistryState>,
    config: RemoteModelConfig,
) -> Result<ModelInfo, String> {
    interrupt_state.trigger();
    // Remote backends are cheap to duplicate: give each worker its own client.
    let workers = 4usize;
    let event_tx = state
        .worker_tx
        .lock()
        .await
        .clone()
        .unwrap_or_else(|| spawn_emitter(app.clone()));
    // Let the registry overrule the Editor backend when a provider is routed
    // for it; with an empty registry (default) this resolves to the caller's
    // config, preserving today's single-remote behaviour exactly.
    let effective_config = {
        let reg = providers.0.lock().await;
        match reg.route(ProviderRole::Editor) {
            Some(p) if p.kind != ProviderKind::Local => {
                let id = p.id.clone();
                let resolved = p
                    .to_remote_model_config()
                    .unwrap_or_else(|_| config.clone());
                // Provider keys live only in the encrypted store; the registry
                // carries redacted configs with no `apiKey`.
                resolve_provider_key(&app, &id, resolved)
            }
            _ => config.clone(),
        }
    };
    let factory = || {
        RemoteGenerator::new(effective_config.clone())
            .map(|g| Box::new(g) as Box<dyn TextGenerator>)
    };
    let pool = EnginePool::spawn_with(factory, event_tx, workers)?;
    let info = pool.info();

    let mut pool_guard = state.pool.lock().await;
    let mut info_guard = state.info.lock().await;
    *pool_guard = Some(Arc::new(pool));
    *info_guard = Some(info.clone());
    drop(pool_guard);
    drop(info_guard);
    api_state.engine.set(state.pool.lock().await.clone());
    context_state
        .inner
        .lock()
        .await
        .set_limit(info.context_size as usize);
    context_state.inner.lock().await.clear_tokenizer();
    // Remote backends have no llama.cpp context; clear the local load config so
    // the inspector shows "n/a" instead of a stale local config, and record the
    // worker count the pool was built with.
    *state.load_config.lock().await = None;
    *state.worker_count.lock().await = Some(workers);
    // Remember the backend we just activated so a restart can reconnect without
    // re-prompting for the key (the key stays out of localStorage / settings.json).
    persist_remote_config(&app, &effective_config).await;

    let _ = app.emit_to(
        "main",
        "model-load-progress",
        LoadProgressEvent {
            stage: "done",
            progress: 1.0,
        },
    );
    let _ = app.emit("model-loaded", &info);
    Ok(info)
}

// ---------------------------------------------------------------------------
// Multi-provider registry commands (drive `ProviderRegistry` from the UI).
// These persist providers and the role → provider map in Tauri managed state;
// `configure_remote_model` already consults `route(Editor)` at load time.
// ---------------------------------------------------------------------------

/// Fill in a provider's API key from the encrypted store when the in-memory
/// config is redacted (which it always is after `providers_upsert`).
pub(crate) fn resolve_provider_key(
    app: &AppHandle,
    provider_id: &str,
    mut config: RemoteModelConfig,
) -> RemoteModelConfig {
    if config.api_key.trim().is_empty() {
        if let Ok(Some(key)) =
            SecretStore::new(app_data_dir(app)).get(&provider_key_id(provider_id))
        {
            config.api_key = key;
        }
    }
    config
}

/// Provider snapshot crossing IPC. The raw key is replaced by a boolean so the
/// UI can show "key set" without ever receiving the secret.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProviderConfigView {
    pub id: String,
    pub name: String,
    pub kind: ProviderKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    pub has_api_key: bool,
    pub model: String,
    pub roles: Vec<ProviderRole>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_size: Option<u32>,
    pub supports_thinking: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_flag: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_tools: Option<bool>,
}

fn provider_view(app: &AppHandle, provider: &ProviderConfig) -> ProviderConfigView {
    let stored = SecretStore::new(app_data_dir(app)).has(&provider_key_id(&provider.id));
    let has_api_key = stored
        || provider
            .api_key
            .as_deref()
            .map(|k| !k.trim().is_empty())
            .unwrap_or(false);
    ProviderConfigView {
        id: provider.id.clone(),
        name: provider.name.clone(),
        kind: provider.kind,
        base_url: provider.base_url.clone(),
        has_api_key,
        model: provider.model.clone(),
        roles: provider.roles.clone(),
        context_size: provider.context_size,
        supports_thinking: provider.supports_thinking,
        thinking_flag: provider.thinking_flag.clone(),
        supports_tools: provider.supports_tools,
    }
}

#[tauri::command]
pub async fn providers_upsert(
    app: AppHandle,
    state: State<'_, ProviderRegistryState>,
    provider: ProviderConfig,
) -> Result<String, String> {
    let store = SecretStore::new(app_data_dir(&app));
    let key_id = provider_key_id(&provider.id);
    if let Some(key) = provider
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
    {
        store.set(&key_id, key)?;
    }
    let id = provider.id.clone();
    let mut stored = provider;
    stored.api_key = None; // never keep the raw key in the in-memory registry
    state.0.lock().await.add_provider(stored);
    Ok(id)
}

#[tauri::command]
pub async fn providers_remove(
    app: AppHandle,
    state: State<'_, ProviderRegistryState>,
    id: String,
) -> Result<bool, String> {
    let _ = SecretStore::new(app_data_dir(&app)).delete(&provider_key_id(&id));
    Ok(state.0.lock().await.remove_provider(&id))
}

#[tauri::command]
pub async fn providers_set_role(
    state: State<'_, ProviderRegistryState>,
    role: ProviderRole,
    provider_id: String,
) -> Result<(), String> {
    state.0.lock().await.set_role_provider(role, provider_id);
    Ok(())
}

#[tauri::command]
pub async fn providers_clear_role(
    state: State<'_, ProviderRegistryState>,
    role: ProviderRole,
) -> Result<(), String> {
    state.0.lock().await.clear_role(role);
    Ok(())
}

#[tauri::command]
pub async fn providers_route(
    app: AppHandle,
    state: State<'_, ProviderRegistryState>,
    role: ProviderRole,
) -> Result<Option<ProviderConfigView>, String> {
    let provider = state.0.lock().await.route(role).cloned();
    Ok(provider.as_ref().map(|p| provider_view(&app, p)))
}

#[tauri::command]
pub async fn providers_list(
    app: AppHandle,
    state: State<'_, ProviderRegistryState>,
) -> Result<Vec<ProviderConfigView>, String> {
    let providers = state.0.lock().await.providers().to_vec();
    Ok(providers.iter().map(|p| provider_view(&app, p)).collect())
}

/// File that holds the last activated remote backend's *connection metadata*.
/// The API key is never written here: it is sealed in the SecretStore and this
/// file only carries an `apiKeyRef` pointer. Kept out of `settings.json`
/// deliberately, because `settings_load` round-trips all of `AppSettings` to
/// renderer JS.
fn remote_config_path(app: &AppHandle) -> std::path::PathBuf {
    app_data_dir(app).join("active-remote.json")
}

/// Best-effort persist of the active remote backend. The key goes to the
/// encrypted store; the JSON file keeps a reference id instead. A failure here
/// must never fail the model load itself (matching `persist_model_path`).
async fn persist_remote_config(app: &AppHandle, config: &RemoteModelConfig) {
    let path = remote_config_path(app);
    if let Some(dir) = path.parent() {
        if tokio::fs::create_dir_all(dir).await.is_err() {
            return;
        }
    }
    let key_id = provider_key_id(&config.provider);
    if !config.api_key.trim().is_empty() {
        let _ = SecretStore::new(app_data_dir(app)).set(&key_id, config.api_key.trim());
    }
    let Ok(mut value) = serde_json::to_value(config) else {
        return;
    };
    if let Some(obj) = value.as_object_mut() {
        obj.insert("apiKey".into(), serde_json::json!(""));
        obj.insert("apiKeyRef".into(), serde_json::json!(key_id));
    }
    if let Ok(text) = serde_json::to_string_pretty(&value) {
        let _ = tokio::fs::write(&path, text).await;
    }
}

/// Read the active remote config with its API key resolved from the encrypted
/// store. Also migrates a legacy plaintext `apiKey` in `active-remote.json`.
/// Shared with media generation so no other module has to read the file (and
/// therefore no other module can accidentally use a plaintext key).
pub(crate) fn load_active_remote(app: &AppHandle) -> Option<RemoteModelConfig> {
    load_active_remote_from_dir(&app_data_dir(app))
}

/// Directory-based variant used by agent tools, which receive a tauri-free
/// `ToolContext` rather than an `AppHandle`. The key is still resolved from the
/// encrypted store under the same data directory.
pub(crate) fn load_active_remote_from_dir(data_dir: &std::path::Path) -> Option<RemoteModelConfig> {
    let store = SecretStore::new(data_dir);
    // Best effort: migrate + blank any legacy plaintext key, then re-read.
    let _ = store.migrate_legacy_remote_api_key();
    let text = std::fs::read_to_string(data_dir.join("active-remote.json")).ok()?;
    let mut value: serde_json::Value = serde_json::from_str(&text).ok()?;
    if let Some(reference) = value
        .get("apiKeyRef")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Ok(Some(key)) = store.get(reference) {
            if let Some(obj) = value.as_object_mut() {
                obj.insert("apiKey".into(), serde_json::json!(key));
            }
        }
    }
    serde_json::from_value(value).ok()
}

/// Read the last activated remote backend (provider/baseUrl/apiKey/model) so
/// the UI can restore it on launch without holding the key in localStorage.
#[tauri::command]
pub async fn remote_config_load(app: AppHandle) -> Result<Option<RemoteModelConfig>, String> {
    Ok(load_active_remote(&app))
}

#[tauri::command]
pub async fn unload_model(
    state: State<'_, InferenceState>,
    interrupt_state: State<'_, InterruptState>,
    api_state: State<'_, ApiServerState>,
) -> Result<(), String> {
    interrupt_state.trigger();
    crate::logging::info(None, "model", "unloading model …");
    let mut pool_guard = state.pool.lock().await;
    let mut info_guard = state.info.lock().await;
    *pool_guard = None;
    *info_guard = None;
    drop(info_guard);
    drop(pool_guard);
    api_state.engine.set(None);
    *state.loaded_path.lock().await = None;
    *state.load_config.lock().await = None;
    *state.worker_count.lock().await = None;
    crate::logging::info(None, "model", "model unloaded");
    Ok(())
}

/// Poll the current model metadata (used on webview startup / reconnect).
#[tauri::command]
pub async fn model_status(state: State<'_, InferenceState>) -> Result<Option<ModelInfo>, String> {
    let info_guard = state.info.lock().await;
    Ok(info_guard.clone())
}

/// Snapshot of the engine internals for the Settings → llama.cpp page.
///
/// Reports two layers so the page can show "what is loaded" next to "what is
/// built": the bundled llama.cpp build capabilities (from
/// [`crate::engine::llama_build_info`]) and the exact load parameters of the
/// current pool. `load_config` is the fully-resolved [`ModelInitParams`]
/// recorded at load time, so it reflects the values llama.cpp is actually
/// running with rather than the editable form state. `remote` is set when the
/// active backend is a remote provider (no llama.cpp context exists).
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LlamaRuntimeInfo {
    /// Bundled llama.cpp build capabilities.
    pub build: crate::engine::LlamaBuildInfo,
    /// Model metadata, or `None` when nothing is loaded.
    pub model: Option<ModelInfo>,
    /// Resolved load parameters of the current local pool, or `None` for a
    /// remote backend / no model.
    pub load_config: Option<ModelInitParams>,
    /// Number of worker contexts (parallel slots) in the current pool.
    pub worker_count: Option<usize>,
    /// Absolute path of the loaded local GGUF, if any.
    pub loaded_path: Option<String>,
    /// True when the active backend is a remote provider rather than llama.cpp.
    pub remote: bool,
    /// KV-cache quantization the loaded context was built with (`None` = auto).
    pub cache_type_k: Option<String>,
    pub cache_type_v: Option<String>,
}

/// Inspect the llama.cpp runtime: build capabilities + the loaded pool's exact
/// load parameters. Read-only; see `load_model_from_path` to apply changes.
#[tauri::command]
pub async fn llama_runtime_info(
    state: State<'_, InferenceState>,
) -> Result<LlamaRuntimeInfo, String> {
    let build = crate::engine::llama_build_info();
    let model = state.info.lock().await.clone();
    let load_config = state.load_config.lock().await.clone();
    let worker_count = *state.worker_count.lock().await;
    let loaded_path = state.loaded_path.lock().await.clone();
    let remote = model.is_some() && load_config.is_none();
    Ok(LlamaRuntimeInfo {
        build,
        model,
        cache_type_k: load_config.as_ref().and_then(|c| c.cache_type_k.clone()),
        cache_type_v: load_config.as_ref().and_then(|c| c.cache_type_v.clone()),
        load_config,
        worker_count,
        loaded_path,
        remote,
    })
}

/// Absolute GGUF path currently loaded, for display next to Load/Unload.
#[tauri::command]
pub async fn loaded_model_path(state: State<'_, InferenceState>) -> Result<Option<String>, String> {
    Ok(state.loaded_path.lock().await.clone())
}

// ---------------------------------------------------------------------------
// Hugging Face auth/token
// ---------------------------------------------------------------------------

fn hf_token_path(app: &AppHandle) -> std::path::PathBuf {
    app_data_dir(app).join("hf-token.txt")
}

/// Migrate any legacy plaintext token file on read, so opening Settings is
/// enough to clean up an older install.
fn migrate_legacy_hf_file(app: &AppHandle) -> Option<String> {
    SecretStore::new(app_data_dir(app))
        .migrate_legacy_hf_token()
        .ok()
        .flatten()
}

/// A Hugging Face router / provider key can double as the hub token.
fn load_hf_token_from_active_remote(app: &AppHandle) -> Option<String> {
    let cfg = load_active_remote(app)?;
    let key = cfg.api_key.trim();
    if key.is_empty() {
        return None;
    }
    if key.starts_with("hf_") || cfg.base_url.contains("huggingface.co") {
        return Some(key.to_string());
    }
    None
}

/// Resolve the hub token: encrypted store first (migrating the legacy file on
/// the way), then a Hugging Face provider key from the remote config.
pub(crate) fn load_hf_token(app: &AppHandle) -> Option<String> {
    migrate_legacy_hf_file(app);
    let store = SecretStore::new(app_data_dir(app));
    if let Ok(Some(token)) = store.get(KEY_HF_TOKEN) {
        if !token.trim().is_empty() {
            return Some(token);
        }
    }
    load_hf_token_from_active_remote(app)
}

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct HfTokenStatus {
    pub has_token: bool,
    pub source: Option<String>,
}

fn hf_token_status_inner(app: &AppHandle) -> HfTokenStatus {
    migrate_legacy_hf_file(app);
    let store = SecretStore::new(app_data_dir(app));
    if store.has(KEY_HF_TOKEN) {
        return HfTokenStatus {
            has_token: true,
            source: Some("saved".into()),
        };
    }
    if load_hf_token_from_active_remote(app).is_some() {
        return HfTokenStatus {
            has_token: true,
            source: Some("provider".into()),
        };
    }
    HfTokenStatus {
        has_token: false,
        source: None,
    }
}

#[tauri::command]
pub async fn hf_token_status(app: AppHandle) -> Result<HfTokenStatus, String> {
    Ok(hf_token_status_inner(&app))
}

#[tauri::command]
pub async fn hf_token_save(app: AppHandle, token: String) -> Result<HfTokenStatus, String> {
    let trimmed = token.trim().to_string();
    if trimmed.is_empty() {
        return Err("Token cannot be empty.".into());
    }
    let store = SecretStore::new(app_data_dir(&app));
    store.set(KEY_HF_TOKEN, &trimmed)?;
    // A saved token supersedes any legacy plaintext copy.
    let _ = std::fs::remove_file(hf_token_path(&app));
    Ok(HfTokenStatus {
        has_token: true,
        source: Some("saved".into()),
    })
}

#[tauri::command]
pub async fn hf_token_clear(app: AppHandle) -> Result<HfTokenStatus, String> {
    let store = SecretStore::new(app_data_dir(&app));
    let _ = store.delete(KEY_HF_TOKEN);
    let _ = std::fs::remove_file(hf_token_path(&app));
    Ok(hf_token_status_inner(&app))
}

/// Settings → Security status. Only booleans / counts / file names cross IPC.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SecurityStatus {
    pub secret_backend: String,
    pub hf_token: HfTokenStatus,
    pub provider_keys: usize,
    pub loopback_auth: bool,
    pub privacy_mode: bool,
    pub legacy_plaintext_files: Vec<String>,
}

#[tauri::command]
pub async fn security_status(app: AppHandle) -> Result<SecurityStatus, String> {
    let secrets = SecretStore::new(app_data_dir(&app)).status();
    let settings = crate::commands::settings::read_settings(&app);
    Ok(SecurityStatus {
        secret_backend: secrets.backend,
        hf_token: hf_token_status_inner(&app),
        provider_keys: secrets.provider_key_count,
        loopback_auth: settings.local_api_server().auth_enabled,
        privacy_mode: crate::commands::settings::privacy_mode(&app),
        legacy_plaintext_files: secrets.legacy_plaintext_files,
    })
}

// ---------------------------------------------------------------------------
// Hugging Face hub
// ---------------------------------------------------------------------------

/// Search the hub for GGUF repos.
#[tauri::command]
pub async fn hf_search(
    app: AppHandle,
    query: String,
    limit: Option<usize>,
    offset: Option<usize>,
    sort: Option<String>,
    token: Option<String>,
) -> Result<Vec<crate::hub::HfModel>, String> {
    let token = token
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| t.to_string())
        .or_else(|| load_hf_token(&app));
    crate::hub::search(
        &query,
        limit.unwrap_or(40),
        offset.unwrap_or(0),
        sort.as_deref().unwrap_or("relevance"),
        token.as_deref(),
    )
    .await
}

/// Fetch repo metadata (agent tool `hf_model_info`).
#[tauri::command]
pub async fn hf_model_info(app: AppHandle, repo_id: String) -> Result<serde_json::Value, String> {
    let token = load_hf_token(&app);
    crate::hub::model_info(&repo_id, token.as_deref()).await
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChecksumResult {
    pub verified: bool,
    pub expected: Option<String>,
    pub actual: String,
    pub message: String,
}

/// Verify LFS SHA256 of a downloaded model file against the repo tree.
#[tauri::command]
pub async fn hf_verify_model(
    app: AppHandle,
    repo_id: String,
    file_name: String,
    revision: Option<String>,
) -> Result<ChecksumResult, String> {
    let token = load_hf_token(&app);
    let rev = revision
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "main".to_string());
    let models_dir = models_dir(&app);
    let entries = crate::hub::list_downloaded(&models_dir);
    let entry = entries
        .iter()
        .find(|m| {
            m.repo_id == repo_id
                && (m.file_name == file_name
                    || crate::hub::shard_group(&file_name).contains(&m.file_name))
        })
        .ok_or_else(|| format!("`{file_name}` is not downloaded in the models directory"))?;
    let path = std::path::PathBuf::from(&entry.path);
    if !path.is_file() {
        return Err(format!("File missing: {}", path.display()));
    }
    let actual = crate::hub::file_sha256(&path).await?;
    let expected = crate::hub::expected_sha256(&repo_id, &file_name, &rev, token.as_deref()).await;
    match expected {
        None => Ok(ChecksumResult {
            verified: false,
            expected: None,
            actual,
            message: "No LFS checksum published for this file in the repo tree.".into(),
        }),
        Some(exp) => {
            let ok = exp.eq_ignore_ascii_case(&actual);
            let actual_display = actual.clone();
            Ok(ChecksumResult {
                verified: ok,
                expected: Some(exp.clone()),
                actual,
                message: if ok {
                    "SHA256 matches the repository LFS checksum.".into()
                } else {
                    format!("SHA256 mismatch: expected {exp}, got {actual_display}")
                },
            })
        }
    }
}

/// Start streaming a GGUF from the hub into `{app_data}/models/…`. Progress
/// arrives on the `hf-download-progress` event channel; one download per
/// repo+file at a time. The download is *resumable*: pausing or cancelling
/// keeps the `*.part` file so `hf_resume_download` / a later call continues
/// from the same byte offset.
#[tauri::command]
pub async fn hf_download_model(
    app: AppHandle,
    hub_state: State<'_, HubState>,
    repo_id: String,
    file_name: String,
    revision: Option<String>,
) -> Result<(), String> {
    let key = format!("{repo_id}::{file_name}");
    {
        let mut active = hub_state.active.lock().await;
        if let Some(control) = active.get(&key) {
            if !control.cancel.is_cancelled() {
                // Already running (or paused awaiting resume) – no-op.
                return Ok(());
            }
        }
        active.insert(
            key.clone(),
            DownloadControl::with_revision(revision.clone()),
        );
    }
    let control = hub_state.active.lock().await.get(&key).cloned().unwrap();
    let registry = hub_state.active.clone();

    let models_dir = models_dir(&app);
    let app_sink = app.clone();
    let repo = repo_id.clone();
    let file = file_name.clone();
    let token = load_hf_token(&app);
    tokio::spawn(async move {
        loop {
            if control.cancel.is_cancelled() {
                let _ = app_sink.emit(
                    "hf-download-progress",
                    json!({ "repoId": repo, "file": file, "cancelled": true }),
                );
                registry.lock().await.remove(&key);
                return;
            }
            while control.paused.load(std::sync::atomic::Ordering::Relaxed) {
                tokio::select! {
                    _ = control.resume.notified() => {}
                    _ = control.cancel.clone().cancelled_owned() => {
                        let _ = app_sink.emit(
                            "hf-download-progress",
                            json!({ "repoId": repo, "file": file, "cancelled": true }),
                        );
                        registry.lock().await.remove(&key);
                        return;
                    }
                }
            }
            // A split GGUF is only loadable with *every* shard present, so a
            // request for any one part fetches the whole set in order. Progress
            // is reported against the requested filename so the UI row keeps
            // tracking a single (now aggregate) bar.
            let parts = crate::hub::shard_group(&file);
            let multi = parts.len() > 1;
            let part_total = parts.len();
            let revision = control.revision().unwrap_or_else(|| "main".to_string());
            let mut result: Result<(), String> = Ok(());
            'parts: for (idx, part) in parts.iter().enumerate() {
                let part_no = idx + 1;
                loop {
                    if control.cancel.is_cancelled() {
                        result = Err("__cancelled__".to_string());
                        break 'parts;
                    }
                    if !control.paused.load(std::sync::atomic::Ordering::Relaxed) {
                        break;
                    }
                    // Paused mid-set: wait, then re-check before starting the
                    // next shard (matches the outer loop's semantics).
                    tokio::select! {
                        _ = control.resume.notified() => {}
                        _ = control.cancel.clone().cancelled_owned() => {
                            result = Err("__cancelled__".to_string());
                            break 'parts;
                        }
                    }
                }
                let mut part_received: u64 = 0;
                let mut part_total: Option<u64> = None;
                let r = crate::hub::download_file(
                    &models_dir,
                    &repo,
                    part,
                    &revision,
                    token.as_deref(),
                    &control.cancel,
                    &control.paused,
                    |p| {
                        part_received = p.received;
                        part_total = p.total;
                        let _ = app_sink.emit(
                            "hf-download-progress",
                            json!({
                                "repoId": repo,
                                "file": file,
                                "receivedBytes": p.received,
                                "totalBytes": p.total,
                                "done": p.done && (part_no as usize) == parts.len(),
                                "part": part_no,
                                "parts": parts.len(),
                            }),
                        );
                    },
                )
                .await;
                match r {
                    Ok(_) => {}
                    Err(e) => {
                        result = Err(e);
                        break 'parts;
                    }
                }
            }
            match result {
                Ok(_) => {
                    // Verify checksums when published; surface warnings without
                    // failing an otherwise complete download.
                    if let Ok(entries) =
                        crate::hub::fetch_tree_entries(&repo, &revision, token.as_deref()).await
                    {
                        for part in &parts {
                            let Some(exp) = entries
                                .iter()
                                .find(|e| e.path == *part)
                                .and_then(|e| e.sha256.clone())
                            else {
                                continue;
                            };
                            let path = crate::hub::dest_path(&models_dir, &repo, part);
                            if let Ok(actual) = crate::hub::file_sha256(&path).await {
                                if !exp.eq_ignore_ascii_case(&actual) {
                                    crate::logging::warn(
                                        None,
                                        "hub.sha256",
                                        &format!("checksum mismatch for `{repo}` `{part}` (expected {exp}, got {actual})"),
                                    );
                                    let _ = app_sink.emit(
                                        "hf-download-progress",
                                        json!({ "repoId": repo, "file": file, "checksumWarning": format!("SHA256 mismatch for {part}") }),
                                    );
                                }
                            }
                        }
                    }
                    let _ = app_sink.emit(
                        "hf-download-progress",
                        json!({ "repoId": repo, "file": file, "done": true }),
                    );
                    if multi {
                        crate::logging::info(
                            None,
                            "hub.shards",
                            &format!("fetched all {} shards for `{repo}` `{file}`", parts.len()),
                        );
                    }
                    // Best-effort companion fetch: pull the repo's `tokenizer.json`
                    // alongside the weights so exact token counting engages on load.
                    if crate::hub::download_tokenizer(&models_dir, &repo, token.as_deref()).await {
                        crate::logging::info(
                            None,
                            "hub.tokenizer",
                            &format!("fetched tokenizer for `{repo}`"),
                        );
                    }
                    return;
                }
                Err(e) if e == "__paused__" => {
                    let _ = app_sink.emit(
                        "hf-download-progress",
                        json!({ "repoId": repo, "file": file, "paused": true }),
                    );
                    // Loop back; the top of the loop blocks until resumed.
                }
                Err(e) if e == "__cancelled__" => {
                    let _ = app_sink.emit(
                        "hf-download-progress",
                        json!({ "repoId": repo, "file": file, "cancelled": true }),
                    );
                    registry.lock().await.remove(&key);
                    return;
                }
                Err(e) => {
                    let _ = app_sink.emit(
                        "hf-download-progress",
                        json!({ "repoId": repo, "file": file, "error": e }),
                    );
                    registry.lock().await.remove(&key);
                    return;
                }
            }
        }
    });
    Ok(())
}

/// Pause an in-progress download (keeps the partial file for later resume).
#[tauri::command]
pub async fn hf_pause_download(
    hub_state: State<'_, HubState>,
    repo_id: String,
    file_name: String,
) -> Result<(), String> {
    let key = format!("{repo_id}::{file_name}");
    if let Some(control) = hub_state.active.lock().await.get(&key) {
        control
            .paused
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(())
}

/// Currently running or paused downloads so the UI can restore state on
/// remount (the webview is reloaded while a download is in progress).
#[derive(serde::Serialize)]
pub(crate) struct ActiveDownload {
    repo_id: String,
    file_name: String,
    paused: bool,
}

#[tauri::command]
pub async fn hf_list_active(hub_state: State<'_, HubState>) -> Result<Vec<ActiveDownload>, String> {
    use std::sync::atomic::Ordering;
    let active = hub_state.active.lock().await;
    Ok(active
        .iter()
        .map(|(k, c)| {
            let (repo_id, file_name) = k.split_once("::").unwrap_or((k, ""));
            ActiveDownload {
                repo_id: repo_id.to_string(),
                file_name: file_name.to_string(),
                paused: c.paused.load(Ordering::Relaxed),
            }
        })
        .collect())
}

/// Resume a paused (or previously cancelled / partially downloaded) file.
#[tauri::command]
pub async fn hf_resume_download(
    app: AppHandle,
    hub_state: State<'_, HubState>,
    repo_id: String,
    file_name: String,
) -> Result<(), String> {
    let key = format!("{repo_id}::{file_name}");
    let mut active = hub_state.active.lock().await;
    let control = match active.get(&key) {
        Some(control) if !control.cancel.is_cancelled() => control.clone(),
        Some(control) => {
            let revision = control.revision();
            // Cancelled earlier: start a fresh control.
            active.remove(&key).unwrap();
            drop(active);
            return hf_download_model(app, hub_state, repo_id, file_name, revision).await;
        }
        None => {
            // No control at all: start (this resumes any leftover `.part`).
            drop(active);
            return hf_download_model(app, hub_state, repo_id, file_name, None).await;
        }
    };
    control
        .paused
        .store(false, std::sync::atomic::Ordering::Relaxed);
    control.resume.notify_waiters();
    Ok(())
}

/// Cancel an in-progress hub download.
///
/// The `*.part` file is kept by default so a later resume continues where it
/// left off. Pass `delete_part: true` ("Cancel & delete file") to remove the
/// partial file too – all shard parts are deleted for split models. The files
/// are only deleted *after* the download task has exited.
#[tauri::command]
pub async fn hf_cancel_download(
    app: AppHandle,
    hub_state: State<'_, HubState>,
    repo_id: String,
    file_name: String,
    delete_part: Option<bool>,
) -> Result<(), String> {
    let key = format!("{repo_id}::{file_name}");
    if let Some(control) = hub_state.active.lock().await.get(&key) {
        control.cancel.cancel();
    }
    if delete_part.unwrap_or(false) {
        let registry = hub_state.active.clone();
        let models_dir = models_dir(&app);
        let repo = repo_id.clone();
        let file = file_name.clone();
        let key2 = key.clone();
        tokio::spawn(async move {
            // Wait until the download task removes itself from `active` (it can
            // still be holding the `.part` handle), then delete the files.
            for _ in 0..150 {
                if !registry.lock().await.contains_key(&key2) {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(50)).await;
            }
            for part in crate::hub::shard_group(&file) {
                let part_path =
                    crate::hub::dest_path(&models_dir, &repo, &part).with_extension("part");
                let _ = std::fs::remove_file(&part_path);
                // Also attempt to remove the final file if somehow present
                let final_path = crate::hub::dest_path(&models_dir, &repo, &part);
                let _ = std::fs::remove_file(&final_path);
            }
        });
    }
    Ok(())
}

/// GGUF files already downloaded through the hub.
#[tauri::command]
pub async fn list_downloaded_models(
    app: AppHandle,
) -> Result<Vec<crate::hub::DownloadedModel>, String> {
    Ok(crate::hub::list_downloaded(&models_dir(&app)))
}

/// Startup convenience: load a model without user interaction.
///
/// Resolution order:
///   1. `modelPath` persisted in `settings.json` (last successful load),
///   2. any `*.gguf` previously downloaded through the HF browser,
///   3. any `*.gguf` directly inside a `models/` folder next to the working
///      directory (the dev-checkout layout, e.g. `D:\ai\models`).
///
/// Returns `Ok(None)` when nothing suitable exists — that is not an error,
/// just a first-run state where the user still picks a model manually.
#[tauri::command]
pub async fn auto_load_model(
    app: AppHandle,
    state: State<'_, InferenceState>,
    context_state: State<'_, ContextState>,
    api_state: State<'_, ApiServerState>,
) -> Result<Option<ModelInfo>, String> {
    if state.pool.lock().await.is_some() {
        return Ok(state.info.lock().await.clone());
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    let saved_model_path: Option<String> = {
        let file = app_data_dir(&app).join("settings.json");
        match tokio::fs::read_to_string(&file).await {
            Ok(text) => parse_settings(&text).model_path.clone(),
            Err(_) => None,
        }
    };
    if let Some(p) = saved_model_path {
        candidates.push(PathBuf::from(p));
    }
    for m in crate::hub::list_downloaded(&models_dir(&app)) {
        candidates.push(PathBuf::from(m.path));
    }
    if let Ok(mut entries) = tokio::fs::read_dir(Path::new("models")).await {
        while let Ok(Some(entry)) = entries.next_entry().await {
            let p = entry.path();
            let name = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                let name_lc = name.to_lowercase();
                if name_lc.contains("imatrix")
                    || name_lc.contains("mmproj")
                    || name_lc.contains("clip")
                    || name_lc.contains("siglip")
                    || name_lc.contains("vit")
                    || name_lc.contains("vision")
                    || name_lc.contains("projector")
                    || name_lc.contains("encoder")
                {
                    continue;
                }
                candidates.push(p);
            }
        }
    }

    for path in candidates {
        if !path.is_file() {
            continue;
        }
        crate::logging::info(None, "model", &format!("auto-loading {}", path.display()));
        return install_local_model(
            app,
            &state,
            &context_state,
            Some(&api_state),
            path,
            // Empty explicit params: `install_local_model` resolves the
            // persisted per-path config (falling back to `"default"` and the
            // legacy `params`/`nWorkers` settings), so restores honour the
            // per-model configuration.
            Default::default(),
        )
        .await
        .map(Some);
    }
    crate::logging::warn(None, "model", "no local GGUF found to auto-load");
    Ok(None)
}

// ---------------------------------------------------------------------------
// Local OpenAI-compatible API server
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ApiServerStatus {
    running: bool,
    port: Option<u16>,
    auth_enabled: bool,
}

/// Start the loopback-only OpenAI-compatible server (idempotent). Bearer auth
/// is enabled from `localApiServer.authEnabled`; the token itself is read from
/// the encrypted store, never from settings or the webview.
#[tauri::command]
pub async fn api_server_start(
    app: AppHandle,
    state: State<'_, ApiServerState>,
    port: Option<u16>,
) -> Result<ApiServerStatus, String> {
    let mut guard = state.server.lock().await;
    if let Some(handle) = guard.as_ref() {
        return Ok(ApiServerStatus {
            running: true,
            port: Some(handle.port),
            auth_enabled: handle.auth_enabled,
        });
    }
    let auth_token = crate::api_server::auth_token_from_settings(&app)?;
    let handle = crate::api_server::start_with_auth(
        state.engine.clone(),
        port.unwrap_or(8080),
        app,
        auth_token,
    )?;
    let port = handle.port;
    let auth_enabled = handle.auth_enabled;
    *guard = Some(handle);
    Ok(ApiServerStatus {
        running: true,
        port: Some(port),
        auth_enabled,
    })
}

/// Configure (or clear) the loopback bearer token. Only the reference id is
/// written to settings; the token is sealed in the SecretStore. A running
/// listener keeps its old token until `api_server_stop` + `api_server_start`.
#[tauri::command]
pub async fn api_auth_token_set(app: AppHandle, token: Option<String>) -> Result<bool, String> {
    let store = SecretStore::new(app_data_dir(&app));
    let enabled = match token.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        Some(value) => {
            store.set(KEY_LOOPBACK_TOKEN, value)?;
            true
        }
        None => {
            let _ = store.delete(KEY_LOOPBACK_TOKEN);
            false
        }
    };
    let mut settings = crate::commands::settings::read_settings(&app);
    let mut api = settings.local_api_server();
    api.auth_enabled = enabled;
    settings.local_api_server = Some(api);
    settings.api_auth_token = if enabled {
        Some(KEY_LOOPBACK_TOKEN.to_string())
    } else {
        None
    };
    crate::commands::settings::write_settings_best_effort(&app, &settings).await;
    Ok(enabled)
}

/// Stop the server (no-op when not running).
#[tauri::command]
pub async fn api_server_stop(state: State<'_, ApiServerState>) -> Result<ApiServerStatus, String> {
    let mut guard = state.server.lock().await;
    *guard = None; // dropping the handle closes the listener
    Ok(ApiServerStatus {
        running: false,
        port: None,
        auth_enabled: false,
    })
}

/// Current server status.
#[tauri::command]
pub async fn api_server_status(
    state: State<'_, ApiServerState>,
) -> Result<ApiServerStatus, String> {
    let guard = state.server.lock().await;
    Ok(match guard.as_ref() {
        Some(h) => ApiServerStatus {
            running: true,
            port: Some(h.port),
            auth_enabled: h.auth_enabled,
        },
        None => ApiServerStatus {
            running: false,
            port: None,
            auth_enabled: false,
        },
    })
}

#[cfg(test)]
mod embedding_folder_tests {
    use super::*;

    #[test]
    fn reads_chat_template_from_tokenizer_json() {
        let json = r#"{"version":"1.0","chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}"#;
        assert_eq!(
            tokenizer_chat_template(json).as_deref(),
            Some("{% for m in messages %}{{ m.content }}{% endfor %}")
        );
        assert!(tokenizer_chat_template(r#"{"tokenizer":{}}"#).is_none());
        assert!(tokenizer_chat_template(r#"{"chat_template":"  "}"#).is_none());
        assert!(tokenizer_chat_template("not json").is_none());
    }

    #[tokio::test]
    async fn lists_gguf_models_in_a_chosen_folder() {
        let dir =
            std::env::temp_dir().join(format!("ai_editor_embed_folder_{}", std::process::id()));
        let nested = dir.join("nested");
        std::fs::create_dir_all(&nested).expect("create fixture dir");
        let model = nested.join("bge-small.gguf");
        std::fs::write(&model, b"GGUF").expect("write fixture model");
        std::fs::write(dir.join("notes.txt"), b"notes").expect("write fixture note");

        let listed = list_models_in_folder(dir.to_string_lossy().into_owned())
            .await
            .expect("list folder");
        assert_eq!(listed.len(), 1, "only the GGUF is offered");
        assert_eq!(listed[0].file_name, "bge-small.gguf");
        assert_eq!(listed[0].path, model.to_string_lossy());

        let missing =
            list_models_in_folder(dir.join("missing").to_string_lossy().into_owned()).await;
        assert!(missing.is_err(), "a non-folder path is rejected");

        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod delete_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn safe_file_names_are_bare_leaves() {
        for good in [
            "model.gguf",
            "qwen2.5-coder-7b-instruct-q8_0-00001-of-00003.gguf",
        ] {
            assert!(is_safe_file_name(good), "should accept {good}");
        }
    }

    #[test]
    fn unsafe_file_names_are_rejected() {
        for bad in [
            "",
            ".",
            "..",
            "../../Windows/System32/drivers/etc/hosts",
            "..\\..\\secret.gguf",
            "sub/dir/model.gguf",
            "sub\\dir\\model.gguf",
            "C:model.gguf",
            "model.gguf\0.txt",
        ] {
            assert!(!is_safe_file_name(bad), "should reject {bad:?}");
        }
    }

    #[test]
    fn paths_match_tolerates_case_differences() {
        // Windows filesystems are case-insensitive, so the loaded-path guard
        // must not be bypassed by a differently-cased copy of the same path.
        // Use a probe file that actually exists so canonicalize resolves both
        // spellings to the on-disk casing.
        let dir = std::env::temp_dir().join("ai_editor_paths_match_probe");
        std::fs::create_dir_all(&dir).expect("create probe dir");
        let a = dir.join("CaseProbe.gguf");
        std::fs::write(&a, b"x").expect("write probe file");
        let mut b = a.clone();
        b.set_file_name("CASEPROBE.GGUF");
        assert!(paths_match(&a, &b));
        let _ = std::fs::remove_file(&a);
    }

    #[test]
    fn paths_match_distinguishes_different_files() {
        let a = Path::new(r"D:\ai\models\a.gguf");
        let b = Path::new(r"D:\ai\models\b.gguf");
        assert!(!paths_match(a, b));
    }

    // A scratch models dir shaped like the real one, for exercising deletion
    // against the filesystem rather than just the guard clauses.
    struct Scratch {
        root: PathBuf,
    }

    impl Scratch {
        fn new(tag: &str) -> Self {
            let root = std::env::temp_dir().join(format!("ai-editor-del-test-{tag}"));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).expect("create scratch dir");
            Scratch { root }
        }

        /// Write a fake repo folder containing a runnable-named GGUF.
        fn repo(&self, repo: &str, file: &str, bytes: usize) -> PathBuf {
            let dir = self.root.join(repo);
            std::fs::create_dir_all(&dir).expect("create repo dir");
            let path = dir.join(file);
            std::fs::write(&path, vec![0u8; bytes]).expect("write fake gguf");
            path
        }

        fn loose(&self, file: &str, bytes: usize) -> PathBuf {
            let path = self.root.join(file);
            std::fs::write(&path, vec![0u8; bytes]).expect("write fake gguf");
            path
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[tokio::test]
    async fn deletes_a_repo_file_and_cleans_up_the_folder() {
        let s = Scratch::new("repo");
        let path = s.repo("author--Repo-GGUF", "model.gguf", 2048);

        let res = delete_model_file(&s.root, "author/Repo-GGUF", "model.gguf", None)
            .await
            .expect("delete should succeed");

        assert!(!path.exists(), "file should be gone");
        assert_eq!(res.freed_bytes, 2048);
        assert!(
            res.removed_repo_dir,
            "emptied repo folder should be removed"
        );
        assert!(
            !s.root.join("author--Repo-GGUF").exists(),
            "the emptied repo folder should be gone"
        );
        assert!(
            s.root.exists(),
            "the models dir itself must survive - only the repo subfolder is tidied"
        );
    }

    #[tokio::test]
    async fn keeps_the_folder_when_a_sibling_shard_remains() {
        let s = Scratch::new("sibling");
        s.repo("author--Repo-GGUF", "model-00001-of-00002.gguf", 512);
        s.repo("author--Repo-GGUF", "model-00002-of-00002.gguf", 512);

        let res = delete_model_file(
            &s.root,
            "author/Repo-GGUF",
            "model-00001-of-00002.gguf",
            None,
        )
        .await
        .expect("delete should succeed");

        assert!(!res.removed_repo_dir, "folder still holds a shard");
        assert!(s
            .root
            .join("author--Repo-GGUF")
            .join("model-00002-of-00002.gguf")
            .exists());
    }

    #[tokio::test]
    async fn does_not_remove_a_folder_outside_the_models_dir() {
        // models_dir = <tmp>/...-inner; the repo folder is a *sibling* whose name
        // shares the prefix. Removing it would reach outside the models dir.
        let base = std::env::temp_dir().join("ai-editor-del-prefix");
        let _ = std::fs::remove_dir_all(&base);
        let inner = base.join("inner");
        let sibling = base.join("inner-sibling");
        std::fs::create_dir_all(&inner).expect("create inner");
        std::fs::create_dir_all(&sibling).expect("create sibling");
        let file = sibling.join("model.gguf");
        std::fs::write(&file, vec![0u8; 16]).expect("write gguf");

        // Deleting through `inner` must not find (or touch) the sibling's file.
        let res = delete_model_file(&inner, "local", "model.gguf", None).await;
        assert!(res.is_err(), "sibling file is not listable from inner");
        assert!(file.exists(), "file outside the models dir must survive");

        let _ = std::fs::remove_dir_all(&base);
    }

    #[tokio::test]
    async fn deletes_a_loose_file_in_the_models_dir() {
        let s = Scratch::new("loose");
        let path = s.loose("qwen2.5-0.5b-instruct-q4_k_m.gguf", 1024);

        delete_model_file(&s.root, "local", "qwen2.5-0.5b-instruct-q4_k_m.gguf", None)
            .await
            .expect("delete should succeed");

        assert!(!path.exists());
    }

    #[tokio::test]
    async fn refuses_to_delete_the_loaded_model() {
        let s = Scratch::new("loaded");
        let path = s.repo("author--Repo-GGUF", "model.gguf", 1024);

        let err = delete_model_file(
            &s.root,
            "author/Repo-GGUF",
            "model.gguf",
            Some(path.to_str().unwrap()),
        )
        .await
        .expect_err("the loaded model must be protected");

        assert!(err.contains("currently loaded"), "unhelpful error: {err}");
        assert!(path.exists(), "file must survive the refusal");
    }

    #[tokio::test]
    async fn refuses_traversal_out_of_the_models_dir() {
        let s = Scratch::new("traversal");
        let outside = s
            .root
            .parent()
            .expect("parent of scratch")
            .join("ai-editor-del-outside.gguf");
        std::fs::write(&outside, b"precious").expect("write decoy");

        for bad in [
            "../../ai-editor-del-outside.gguf",
            "..\\..\\ai-editor-del-outside.gguf",
            "/etc/passwd",
        ] {
            let err = delete_model_file(&s.root, "local", bad, None)
                .await
                .expect_err("must reject {bad}");
            assert!(err.contains("Invalid model file name"), "got: {err}");
        }
        assert!(
            outside.exists(),
            "decoy outside the models dir must survive"
        );
        let _ = std::fs::remove_file(&outside);
    }

    #[tokio::test]
    async fn reports_when_the_file_is_not_listed() {
        let s = Scratch::new("missing");
        let err = delete_model_file(&s.root, "local", "not-here.gguf", None)
            .await
            .expect_err("nothing to delete");
        assert!(err.contains("nothing to delete"), "got: {err}");
    }

    #[tokio::test]
    async fn ignores_non_gguf_files() {
        let s = Scratch::new("nongguf");
        // A README dropped next to the models: not a runnable model, so it must
        // not be deletable through the model-delete path.
        let dir = s.root.join("author--Repo-GGUF");
        std::fs::create_dir_all(&dir).expect("create dir");
        let readme = dir.join("README.md");
        std::fs::write(&readme, b"hi").expect("write readme");

        let err = delete_model_file(&s.root, "author/Repo-GGUF", "README.md", None)
            .await
            .expect_err("only GGUFs are deletable");
        assert!(readme.exists());
        let _ = err;
    }
}
