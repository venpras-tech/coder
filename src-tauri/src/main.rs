// Prevents an extra console window on Windows in release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod agent;
mod api_server;
mod automations;
mod commands;
mod embed;
mod engine;
mod hub;
mod logging;
mod lsp;
mod remote;
mod secrets;
mod terminal;
mod watcher;

use std::collections::HashMap;
use std::path::PathBuf;

use agent::context::{ContextManager, DEFAULT_LIMIT};
use agent::interrupt::InterruptState;
use agent::skills::{KnowledgeReport, KnowledgeState};
use agent::ToolState;
use crossbeam_channel::{bounded, Sender};
use engine::{
    EnginePool, InferenceDone, LoadProgressEvent, LocalGenerator, ModelInfo, ModelInitParams,
    TextGenerator, WorkerEvent,
};
use remote::ProviderRegistry;
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Manager};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

/// Shared inference state. The engine lives as an [`EnginePool`] — one worker
/// thread per generator, each owning its context/client for its whole life.
/// Model load (blocking) runs in `spawn_blocking`; generations dispatch to
/// workers over channels, so there is no `'static` transmute of the engine and
/// several generations can run concurrently (parallel sub-tasks).
pub(crate) struct InferenceState {
    pub(crate) pool: Mutex<Option<Arc<EnginePool>>>,
    pub(crate) info: Mutex<Option<ModelInfo>>,
    /// Absolute path of the GGUF currently loaded (shown next to the
    /// Load/Unload button); `None` when nothing is loaded.
    pub(crate) loaded_path: Mutex<Option<String>>,
    /// The fully-resolved [`ModelInitParams`] the current pool was built with
    /// (defaults ← legacy settings ← per-model config ← explicit load call).
    /// Powers the llama.cpp internals inspector, which has to report the exact
    /// values llama.cpp is running with rather than the editable form values.
    pub(crate) load_config: Mutex<Option<ModelInitParams>>,
    /// Number of worker contexts in the current pool (`n_workers`).
    pub(crate) worker_count: Mutex<Option<usize>>,
    pub(crate) worker_tx: Mutex<Option<crossbeam_channel::Sender<WorkerEvent>>>,
}

impl Default for InferenceState {
    fn default() -> Self {
        Self {
            pool: Mutex::new(None),
            info: Mutex::new(None),
            loaded_path: Mutex::new(None),
            load_config: Mutex::new(None),
            worker_count: Mutex::new(None),
            worker_tx: Mutex::new(None),
        }
    }
}

/// Managed handle to the multi-provider [registry](ProviderRegistry). Backed
/// by a `tokio::Mutex` so both the frontend commands and the remote-load path
/// can share one registry across tasks. Starts empty, so every existing
/// single-provider code path is unaffected until a provider is registered.
pub(crate) struct ProviderRegistryState(pub(crate) tokio::sync::Mutex<ProviderRegistry>);

impl Default for ProviderRegistryState {
    fn default() -> Self {
        Self(tokio::sync::Mutex::new(ProviderRegistry::new()))
    }
}

impl InferenceState {
    /// Synchronous unload — can be called from a plain worker thread.
    /// Blocks until the pool is dropped.
    #[allow(dead_code)]
    pub fn unload_sync(&self) {
        *self.pool.blocking_lock() = None;
        *self.info.blocking_lock() = None;
        *self.loaded_path.blocking_lock() = None;
        *self.load_config.blocking_lock() = None;
        *self.worker_count.blocking_lock() = None;
    }

    /// Synchronous local GGUF load — blocks until the model is loaded.
    #[allow(dead_code)]
    pub fn load_local_sync(&self, path: &str, app: &AppHandle) -> Result<ModelInfo, String> {
        let p = PathBuf::from(path);
        if !p.is_file() {
            return Err(format!("Model file not found: {path}"));
        }
        let params = ModelInitParams::default();
        let event_tx = self
            .worker_tx
            .blocking_lock()
            .clone()
            .unwrap_or_else(|| spawn_emitter(app.clone()));
        let app_clone = app.clone();
        let pool = build_local_pool(&p, &params, event_tx, &app_clone)?;
        let info = pool.info();
        let workers = params.n_workers.unwrap_or(1).clamp(1, 32) as usize;
        *self.pool.blocking_lock() = Some(Arc::new(pool));
        *self.info.blocking_lock() = Some(info.clone());
        *self.loaded_path.blocking_lock() = Some(path.to_string());
        *self.load_config.blocking_lock() = Some(params.clone());
        *self.worker_count.blocking_lock() = Some(workers);
        Ok(info)
    }
}

/// The token-budget engine managed as Tauri state.
pub struct ContextState {
    pub(crate) inner: Mutex<ContextManager>,
}

impl Default for ContextState {
    fn default() -> Self {
        Self {
            inner: Mutex::new(ContextManager::new(DEFAULT_LIMIT)),
        }
    }
}

/// Per-download control handle: cancellation + cooperative pause flag that
/// the streaming loop polls between chunks. Pausing keeps the `*.part` file so
/// a later `hf_resume_download` continues from the same byte offset.
#[derive(Clone)]
pub(crate) struct DownloadControl {
    pub(crate) cancel: CancellationToken,
    pub(crate) paused: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Wake token so the download loop can block for resume instead of spinning.
    pub(crate) resume: std::sync::Arc<tokio::sync::Notify>,
    /// Commit SHA the download is pinned to; `None` means `main`.
    pub(crate) revision: std::sync::Arc<std::sync::Mutex<Option<String>>>,
}

impl DownloadControl {
    pub(crate) fn new() -> Self {
        Self {
            cancel: CancellationToken::new(),
            paused: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            resume: std::sync::Arc::new(tokio::sync::Notify::new()),
            revision: std::sync::Arc::new(std::sync::Mutex::new(None)),
        }
    }

    pub(crate) fn with_revision(revision: Option<String>) -> Self {
        let control = Self::new();
        *control.revision.lock().unwrap() = revision;
        control
    }

    pub(crate) fn revision(&self) -> Option<String> {
        self.revision.lock().unwrap().clone()
    }
}

/// Hugging Face download registry: one control per active `{repo}::{file}`
/// download so the UI can cancel, pause or resume it.
pub(crate) struct HubState {
    pub(crate) active: Arc<Mutex<HashMap<String, DownloadControl>>>,
}

impl Default for HubState {
    fn default() -> Self {
        Self {
            active: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

/// Local OpenAI-compatible API server state: the shared engine handle the
/// server thread reads from + the optional running listener.
pub(crate) struct ApiServerState {
    pub(crate) engine: api_server::SharedEngine,
    pub(crate) server: Mutex<Option<api_server::ApiServerHandle>>,
}

impl Default for ApiServerState {
    fn default() -> Self {
        Self {
            engine: api_server::SharedEngine::default(),
            server: Mutex::new(None),
        }
    }
}

/// Frontend -> worker bridge. This channel is *bounded*: llama.cpp decode
/// pauses when the webview cannot keep up, which is exactly the backpressure
/// we want. The receiving loop forwards every event to the emitter task.
///
/// This loop is also the console-log observer: it mirrors every lifecycle
/// event (first token, throttled streaming progress, steps, subtasks, tool
/// results, completion stats, errors) to stderr so `tauri dev` / a terminal
/// launch shows live LLM progress without touching the engine or UI code.
pub(crate) fn spawn_emitter(app: AppHandle) -> crossbeam_channel::Sender<WorkerEvent> {
    let (tx, rx) = bounded::<WorkerEvent>(256);
    let app_sink = app.clone();
    std::thread::spawn(move || {
        let mut streams: HashMap<u64, logging::StreamProgress> = HashMap::new();
        while let Ok(event) = rx.recv() {
            match event {
                WorkerEvent::Started {
                    session_id,
                    prompt_tokens,
                } => {
                    // Reset the clock at the real start of the turn so the
                    // "first token after N ms" line below measures prompt
                    // evaluation instead of reporting 0 ms.
                    let _ = streams.insert(session_id, logging::StreamProgress::new());
                    if prompt_tokens > 0 {
                        logging::info(
                            Some(session_id),
                            "llm.stream",
                            &format!("prompt eval · {prompt_tokens} tok"),
                        );
                    }
                    let event = PromptEvalEvent {
                        session_id,
                        prompt_tokens,
                    };
                    if let Ok(mut value) = serde_json::to_value(&event) {
                        if let Some(obj) = value.as_object_mut() {
                            obj.insert("type".into(), serde_json::json!("promptEval"));
                        }
                        mirror_api_event(&app_sink, session_id, value);
                    }
                    let _ = app_sink.emit("inference-prompt-eval", event);
                }
                WorkerEvent::Token { session_id, delta } => {
                    let chars = delta.chars().count() as u64;
                    let progress = streams.entry(session_id).or_default();
                    if let Some(line) = progress.record(chars) {
                        logging::info(Some(session_id), "llm.stream", &line);
                    }
                    // Background tasks keep a per-session output ring buffer;
                    // unbound sessions are ignored by the store.
                    if let Some(ts) = app_sink.try_state::<std::sync::Arc<ToolState>>() {
                        ts.background_output.record_token(session_id, &delta);
                    }
                    let event = TokenEvent {
                        session_id,
                        delta: delta.clone(),
                    };
                    if let Some(ts) = app_sink.try_state::<std::sync::Arc<ToolState>>() {
                        // The loopback SSE feed must see the same live deltas as
                        // the webview, not just the final response.
                        ts.push_api_event(
                            session_id,
                            serde_json::json!({
                                "type": "token",
                                "sessionId": session_id,
                                "delta": delta,
                            }),
                        );
                    }
                    let _ = app_sink.emit("inference-token", event);
                }
                WorkerEvent::Step { session_id, step } => {
                    logging::info(
                        Some(session_id),
                        "llm.step",
                        &format!(
                            "step {} · {} · {} tok · {} ms · {} tool call(s)",
                            step.step, step.group, step.tokens, step.elapsed_ms, step.tool_calls
                        ),
                    );
                    if let Some(ts) = app_sink.try_state::<std::sync::Arc<ToolState>>() {
                        ts.background_output.record(
                            session_id,
                            &format!(
                                "step {} · {} tool call(s) · {} ms",
                                step.step, step.tool_calls, step.elapsed_ms
                            ),
                        );
                    }
                    let event = StepEvent {
                        session_id,
                        step: step.clone(),
                    };
                    if let Some(ts) = app_sink.try_state::<std::sync::Arc<ToolState>>() {
                        if let Ok(mut value) = serde_json::to_value(&event) {
                            if let Some(obj) = value.as_object_mut() {
                                obj.insert("type".into(), serde_json::json!("step"));
                            }
                            ts.push_api_event(session_id, value);
                        }
                    }
                    let _ = app_sink.emit("agent-step", event);
                }
                WorkerEvent::ToolParseError { session_id, issue } => {
                    logging::info(
                        Some(session_id),
                        "llm.toolParse",
                        &format!("{}: {}", issue.kind, issue.message),
                    );
                    let mut value = serde_json::to_value(&issue)
                        .unwrap_or_else(|_| serde_json::json!({ "message": issue.message }));
                    if let Some(obj) = value.as_object_mut() {
                        obj.insert("sessionId".into(), serde_json::json!(session_id));
                        obj.insert("type".into(), serde_json::json!("toolParseError"));
                    }
                    mirror_api_event(&app_sink, session_id, value.clone());
                    let _ = app_sink.emit("agent://tool-parse-error", value);
                }
                WorkerEvent::Subtask {
                    session_id,
                    subtask,
                } => {
                    logging::info(
                        Some(session_id),
                        "llm.subtask",
                        &format!(
                            "subtask {}/{} `{}` {}",
                            subtask.index, subtask.total, subtask.title, subtask.status
                        ),
                    );
                    let event = SubtaskEvent {
                        session_id,
                        subtask,
                    };
                    if let Ok(mut value) = serde_json::to_value(&event) {
                        if let Some(obj) = value.as_object_mut() {
                            obj.insert("type".into(), serde_json::json!("subtask"));
                        }
                        mirror_api_event(&app_sink, session_id, value);
                    }
                    let _ = app_sink.emit("agent-subtask", event);
                }
                WorkerEvent::Done { session_id, done } => {
                    streams.remove(&session_id);
                    logging::info(
                        Some(session_id),
                        "llm.done",
                        &format!(
                            "{} in {:.1} s — out={} tok ({:.1} tok/s) in={} cache_r={} cache_w={} reasoning={}",
                            done.outcome,
                            done.elapsed_ms as f64 / 1000.0,
                            done.output_tokens,
                            done.tokens_per_sec,
                            done.input_tokens,
                            done.cache_read_tokens,
                            done.cache_write_tokens,
                            done.reasoning_tokens
                        ),
                    );
                    let event = DoneEvent {
                        session_id,
                        done: done.clone(),
                    };
                    if let Ok(mut value) = serde_json::to_value(&event) {
                        if let Some(obj) = value.as_object_mut() {
                            obj.insert("type".into(), serde_json::json!("done"));
                        }
                        mirror_api_event(&app_sink, session_id, value);
                    }
                    let _ = app_sink.emit("inference-done", event);
                }
                WorkerEvent::Error {
                    session_id,
                    message,
                } => {
                    streams.remove(&session_id);
                    logging::error(
                        Some(session_id),
                        "llm.error",
                        &logging::preview(&message, 300),
                    );
                    let event = ErrorEvent {
                        session_id,
                        message,
                    };
                    if let Ok(mut value) = serde_json::to_value(&event) {
                        if let Some(obj) = value.as_object_mut() {
                            obj.insert("type".into(), serde_json::json!("error"));
                        }
                        mirror_api_event(&app_sink, session_id, value);
                    }
                    let _ = app_sink.emit("inference-error", event);
                }
            }
        }
    });
    tx
}

/// Mirror a Tauri lifecycle event into the bounded per-session SSE feed. The
/// emitter thread is also used for plain chat completions, which have no
/// `ToolState` in scope yet, so a missing state is a no-op.
fn mirror_api_event(app: &AppHandle, session_id: u64, event: serde_json::Value) {
    if let Some(state) = app.try_state::<Arc<ToolState>>() {
        state.push_api_event(session_id, event);
    }
}

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct TokenEvent {
    session_id: u64,
    delta: String,
}

/// Prompt evaluation began. Lets the UI show how large the prompt is and start
/// an elapsed timer *before* the first token, which on a CPU-only model is
/// usually the longest part of a turn.
#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct PromptEvalEvent {
    session_id: u64,
    /// 0 when the backend cannot report it (remote providers tokenize
    /// server-side).
    prompt_tokens: usize,
}

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct StepEvent {
    session_id: u64,
    step: engine::StepStat,
}

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct SubtaskEvent {
    session_id: u64,
    subtask: engine::SubtaskStat,
}

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct DoneEvent {
    session_id: u64,
    done: InferenceDone,
}

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct ErrorEvent {
    session_id: u64,
    message: String,
}

// ---------------------------------------------------------------------------
// Model lifecycle
// ---------------------------------------------------------------------------

/// Thread count to use when the user has not pinned one.
///
/// Counts **physical** cores, not logical ones. llama.cpp decode is
/// memory-bandwidth bound rather than compute bound, so SMT siblings add no
/// throughput and actively hurt: measured on an i5-11300H (4C/8T) running
/// qwen2.5-0.5b-q4, decode went 37.1 tok/s at 4 threads but *down* to 25.0
/// tok/s at 8. The logical count is only used when the physical count cannot
/// be determined.
fn default_compute_threads() -> u32 {
    use sysinfo::System;
    let mut sys = System::new();
    sys.refresh_cpu();
    sys.physical_core_count()
        .filter(|n| *n > 0)
        .map(|n| n as u32)
        .or_else(|| {
            std::thread::available_parallelism()
                .ok()
                .map(|n| n.get() as u32)
        })
        .unwrap_or(4)
}

/// Local pool: load the GGUF once, then spawn `n_workers` contexts (each on
/// its own worker thread). Compute threads are split across workers so the
/// machine isn't oversubscribed. Returns the pool, whose `info()` is the model
/// metadata.
///
/// Defaults to a **single** worker. A generation is memory-bandwidth bound, so
/// a lone stream scaling across every physical core is strictly faster than
/// two half-width streams; extra workers only pay off when subtasks actually run
/// concurrently. Splitting by default halved the thread count and cost roughly
/// 1.7x decode throughput. Raise `nWorkers` only if you routinely fan out to
/// parallel subagents.
pub(crate) fn build_local_pool(
    path: &std::path::Path,
    params: &ModelInitParams,
    event_tx: Sender<WorkerEvent>,
    app: &AppHandle,
) -> Result<EnginePool, String> {
    let workers = params.n_workers.unwrap_or(1).clamp(1, 32) as usize;
    let app_progress = app.clone();
    let mut last_progress = 0.0f32;
    let model = engine::load_model_with_progress(path, params, move |progress: f32| {
        if progress - last_progress >= 0.01 || progress >= 1.0 {
            last_progress = progress;
            let _ = app_progress.emit_to(
                "main",
                "model-load-progress",
                LoadProgressEvent {
                    stage: "load",
                    progress,
                },
            );
        }
        true
    })?;
    let total_threads = params.n_threads.unwrap_or_else(default_compute_threads) as i32;
    let per_threads = (total_threads as usize / workers).max(1) as i32;

    let factory = || {
        model
            .new_engine_with_threads(per_threads)
            .map(|e| Box::new(LocalGenerator::new(e)) as Box<dyn TextGenerator>)
    };
    let pool = EnginePool::spawn_with(factory, event_tx, workers)?;
    Ok(pool)
}

/// Load a local GGUF file into the pool, align the context budget and fire
/// the standard `model-loaded` event flow. Shared by the file-picker flow and
/// the hub "load downloaded model" flow.
pub(crate) async fn install_local_model(
    app: AppHandle,
    inference: &InferenceState,
    context_state: &ContextState,
    api: Option<&ApiServerState>,
    path: PathBuf,
    params: ModelInitParams,
) -> Result<ModelInfo, String> {
    let event_tx = inference
        .worker_tx
        .lock()
        .await
        .clone()
        .unwrap_or_else(|| spawn_emitter(app.clone()));

    // A split GGUF can only be opened from its first shard, and every sibling
    // must be present. Catching it here gives an actionable message instead of
    // llama.cpp's "illegal split file idx" — and, when the siblings exist, we
    // quietly redirect to the first shard so the load just works.
    if let Some((part, total)) = crate::hub::parse_shard(&path.to_string_lossy()) {
        let dir = path.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let base = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        // Rebuild the sibling names from the *on-disk* filename (the path is a
        // real filesystem path, not the HF-relative name `shard_group` expects).
        let sibling = |k: u32| dir.join(crate::hub::replace_shard_part(&base, k, total));
        if part > 1 {
            return Err(format!(
                "`{base}` is shard {part} of {total} of a split model. A split GGUF must be \
                 loaded from its first shard (…-00001-of-{total:05}.gguf) with every part in the \
                 same folder — re-download the model so all {total} shards are fetched."
            ));
        }
        let missing: Vec<String> = (1..=total)
            .map(sibling)
            .filter(|p| !p.is_file())
            .map(|p| {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
            })
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "this model is split across {total} shards but {} of them {} missing \
                 (e.g. `{}`). Every shard must be in the same folder — re-download the model.",
                missing.len(),
                if missing.len() == 1 { "is" } else { "are" },
                missing[0]
            ));
        }
    }

    let load_started = std::time::Instant::now();
    logging::info(None, "model", &format!("loading {} …", path.display()));
    let app_for_load = app.clone();
    let path_for_event = path.clone();
    let path_for_state = path.display().to_string();
    // Peek for a sibling `tokenizer.json` before `path` is moved into the
    // load task so we can register it below for exact-count compaction.
    let tokenizer_candidate = path
        .parent()
        .map(|d| d.join("tokenizer.json"))
        .filter(|p| p.is_file());
    // Fold the legacy settings, the persisted `"default"` config and the
    // per-path config together, then persist the resolved result under this
    // path so it becomes the baseline for future loads of the same model.
    let mut resolved =
        crate::commands::settings::resolve_and_persist(&app, &path_for_state, &params).await;
    // Some GGUFs omit `tokenizer.chat_template` metadata. If the companion
    // tokenizer.json declares one, keep it as the last fallback so requests
    // are still rendered in the format the model was tuned with.
    if let Some(tok_path) = &tokenizer_candidate {
        if let Ok(text) = tokio::fs::read_to_string(tok_path).await {
            if let Some(template) = crate::commands::model::tokenizer_chat_template(&text) {
                logging::info(
                    None,
                    "model.template",
                    &format!("using chat template from `{}`", tok_path.display()),
                );
                resolved.tokenizer_chat_template = Some(template);
            }
        }
    }
    let workers = resolved.n_workers.unwrap_or(1).clamp(1, 32) as usize;
    // Keep a copy of the resolved config: the original is moved into the load
    // task, but the inspector needs it to report what llama.cpp is running.
    let resolved_for_load = resolved.clone();
    let pool = tokio::task::spawn_blocking(move || {
        build_local_pool(&path, &resolved_for_load, event_tx, &app_for_load)
    })
    .await
    .map_err(|e| format!("Model load task panicked: {e}"))?
    .inspect_err(|_| {
        let _ = app.emit_to(
            "main",
            "model-load-progress",
            LoadProgressEvent {
                stage: "error",
                progress: 0.0,
            },
        );
    })?;

    let info = pool.info();
    logging::info(
        None,
        "model",
        &format!(
            "loaded {} in {:.1}s",
            info.name,
            load_started.elapsed().as_secs_f32()
        ),
    );
    *inference.loaded_path.lock().await = Some(path_for_state);
    let mut pool_guard = inference.pool.lock().await;
    let mut info_guard = inference.info.lock().await;
    *pool_guard = Some(Arc::new(pool));
    *info_guard = Some(info.clone());
    drop(pool_guard);
    drop(info_guard);
    // Record the resolved load config + worker count so the llama.cpp
    // internals inspector reports exactly what the engine is running with.
    *inference.load_config.lock().await = Some(resolved.clone());
    *inference.worker_count.lock().await = Some(workers);

    // Align the eviction engine's budget with the loaded model's context.
    context_state
        .inner
        .lock()
        .await
        .set_limit(info.context_size as usize);

    // Never carry a previous model's tokenizer into the new one. If a
    // `tokenizer.json` ships next to the model, register it for exact counts;
    // otherwise the chars/4 heuristic keeps the engine model-agnostic.
    context_state.inner.lock().await.clear_tokenizer();
    if let Some(tok_path) = tokenizer_candidate {
        match context_state.inner.lock().await.load_tokenizer(&tok_path) {
            Ok(()) => logging::info(
                None,
                "context.tokenizer",
                &format!("registered `{}`", tok_path.display()),
            ),
            Err(e) => logging::info(
                None,
                "context.tokenizer",
                &format!("tokenizer load failed: {e}"),
            ),
        }
    }

    // Keep the API server's view of the engine in sync, and auto-start the
    // loopback OpenAI-compatible server when the `localApiServer` setting is
    // enabled (default). An already-running server keeps its own port.
    if let Some(api) = api {
        let shared_pool = inference.pool.lock().await.clone();
        api.engine.set(shared_pool);
        let local_api = crate::commands::settings::read_settings(&app).local_api_server();
        if local_api.enabled && api.server.lock().await.is_none() {
            let auth = crate::api_server::auth_token_from_settings(&app);
            match auth.and_then(|token| {
                crate::api_server::start_with_auth(
                    api.engine.clone(),
                    local_api.port,
                    app.clone(),
                    token,
                )
            }) {
                Ok(handle) => {
                    let port = handle.port;
                    *api.server.lock().await = Some(handle);
                    logging::info(
                        None,
                        "api",
                        &format!("local OpenAI-compatible server listening on 127.0.0.1:{port}/v1"),
                    );
                }
                Err(e) => logging::warn(
                    None,
                    "api",
                    &format!("local API server failed to start: {e}"),
                ),
            }
        }

        // Route the in-app assistant through the loopback server exactly like
        // an Ollama/LM Studio connection: the API server keeps serving the
        // native pool above, while the assistant's pool becomes an
        // OpenAI-compatible client pointed at it. Generation output flows back
        // through the server verbatim, so the response text is unchanged.
        if local_api.enabled && local_api.route_assistant {
            let server_port = {
                let guard = api.server.lock().await;
                guard.as_ref().map(|h| h.port)
            };
            if let Some(port) = server_port {
                if let Ok(pool) = build_local_route_pool(&app, inference, &info, port).await {
                    *inference.pool.lock().await = Some(Arc::new(pool));
                    logging::info(
                        None,
                        "api",
                        &format!(
                            "assistant routed via http://127.0.0.1:{port}/v1 (OpenAI-compatible), \
                             model '{}'",
                            info.name
                        ),
                    );
                }
            }
        }
    }

    let _ = app.emit_to(
        "main",
        "model-load-progress",
        LoadProgressEvent {
            stage: "done",
            progress: 1.0,
        },
    );
    let _ = app.emit("model-loaded", &info);
    let _ = app.emit("model-path", &path_for_event);
    crate::commands::settings::persist_model_path(&app, &path_for_event).await;
    Ok(info)
}

/// Build the assistant pool for loopback routing: an OpenAI-compatible client
/// pointed at `http://127.0.0.1:{port}/v1`, which serves the just-loaded local
/// model. The in-app chat therefore takes the identical path an Ollama / LM
/// Studio connection takes (one client per worker, like `configure_remote_model`).
async fn build_local_route_pool(
    app: &AppHandle,
    inference: &InferenceState,
    info: &ModelInfo,
    port: u16,
) -> Result<EnginePool, String> {
    let workers = 4usize;
    let event_tx = inference
        .worker_tx
        .lock()
        .await
        .clone()
        .unwrap_or_else(|| spawn_emitter(app.clone()));
    let config = crate::remote::RemoteModelConfig {
        provider: "custom".into(),
        base_url: format!("http://127.0.0.1:{port}/v1"),
        api_key: String::new(),
        model: info.name.clone(),
        context_size: Some(info.context_size),
        supports_thinking: false,
        thinking_flag: None,
        supports_tools: None,
    };
    let factory = || {
        crate::remote::RemoteGenerator::new(config.clone())
            .map(|g| Box::new(g) as Box<dyn TextGenerator>)
    };
    EnginePool::spawn_with(factory, event_tx, workers)
}

// ---------------------------------------------------------------------------
// Paths + knowledge/rule plumbing
// ---------------------------------------------------------------------------

pub(crate) fn app_config_dir(app: &AppHandle) -> PathBuf {
    app.path()
        .app_config_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("ai-editor"))
}

pub(crate) fn app_data_dir(app: &AppHandle) -> PathBuf {
    app.path()
        .app_data_dir()
        .unwrap_or_else(|_| std::env::temp_dir().join("ai-editor-data"))
}

/// Push rules + active skills into the context manager as pinned buffers.
pub(crate) async fn sync_knowledge(context_state: &ContextState, knowledge: &KnowledgeState) {
    let report = knowledge.report();
    let mut inner = context_state.inner.lock().await;
    if report.rules.trim().is_empty() {
        inner.remove_pinned("rules");
    } else {
        inner.upsert_pinned("rules", report.rules.clone());
    }
    // Layer 4: do NOT pin all skills globally. Skills are selected per task
    // in agent_run_task_inner based on the user's request. Keep memory/rules.
    // (UI/knowledge scan still reports skills; model gets relevant ones on demand.)
    inner.remove_pinned("skill");
    let memory = knowledge.memory_content(&knowledge.workspace());
    if memory.trim().is_empty() {
        inner.remove_pinned("memory");
    } else {
        let labeled = format!("### Memory (auto-extracted)\n{}\n\n", memory.trim());
        inner.upsert_pinned("memory", labeled);
    }
}

/// Load custom agent modes (`.ai/modes/*.md`) from `workspace` into the global
/// thread-local registry so tool-call enforcement sees them. Registered data is
/// `'static` (leaked) on purpose — see [`crate::agent::subagent::register_modes`]
/// and [`crate::agent::subagent::build_mode_profile`]. Returns the loaded modes.
pub(crate) fn sync_modes(workspace: &std::path::Path) -> Vec<crate::agent::subagent::Mode> {
    let modes = crate::agent::subagent::load_modes(workspace);
    crate::agent::subagent::register_modes(&modes);
    if !modes.is_empty() {
        logging::info(
            None,
            "agent.modes",
            &format!(
                "{} custom mode(s) registered from {}",
                modes.len(),
                workspace.display()
            ),
        );
    }
    modes
}

/// Load user-created AI workers (`.ai/workers/*.md`) from `workspace` and
/// publish them to both the process-global `task` lookup and the thread-local
/// permission registry. Returns the custom workers (built-ins are compiled in).
pub(crate) fn sync_workers(workspace: &std::path::Path) -> Vec<crate::agent::subagent::Worker> {
    let workers = crate::agent::subagent::load_workers(workspace);
    crate::agent::subagent::register_workers(&workers);
    if !workers.is_empty() {
        logging::info(
            None,
            "agent.workers",
            &format!(
                "{} custom worker(s) registered from {}",
                workers.len(),
                workspace.display()
            ),
        );
    }
    workers
}

pub(crate) fn knowledge_report(knowledge: &KnowledgeState) -> KnowledgeReport {
    knowledge.report()
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Headless boot-smoke mode (CI / BN-12): with `AI_EDITOR_SMOKE=1` the app
/// boots for real (plugins, state, window, webview) and the frontend reports
/// a successful mount via `smoke_boot_ok`, which prints a marker and exits 0.
/// A watchdog thread fails the run if the webview never reports.
pub(crate) fn smoke_enabled() -> bool {
    std::env::var("AI_EDITOR_SMOKE")
        .map(|v| !v.trim().is_empty() && v.trim() != "0")
        .unwrap_or(false)
}

/// Show + focus the main window (tray menu / tray click).
fn show_main_window(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

/// Build the system-tray icon with a Show/Quit menu (BN-11).
fn build_tray(app: &tauri::App) -> Result<(), tauri::Error> {
    use tauri::menu::{Menu, MenuItem};
    use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
    let show = MenuItem::with_id(app, "show", "Show Vencoder", true, None::<&str>)?;
    let quit = MenuItem::with_id(app, "quit", "Quit Vencoder", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show, &quit])?;
    let mut builder = TrayIconBuilder::with_id("ai-editor-tray")
        .tooltip("Vencoder")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, ev| match ev.id.as_ref() {
            "show" => show_main_window(app),
            "quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|tray, ev| {
            // Left click toggles the window back into view.
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = ev
            {
                show_main_window(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }
    builder.build(app)?;
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // One shared knowledge snapshot backs both the UI commands and the agent's
    // `read_skill` tool, so a scan is immediately visible to both sides.
    let knowledge: std::sync::Arc<KnowledgeState> = std::sync::Arc::new(KnowledgeState::default());
    // The updater is opt-in: the plugin is only registered when a minisign
    // public key is provided (release builds set AI_EDITOR_UPDATER_PUBKEY).
    // Without it the app simply runs with auto-update disabled — no dead
    // endpoints, no signature errors on developer machines. `update_check`
    // mirrors this guard so the frontend can probe support safely.
    let builder = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_process::init());
    let builder = match std::env::var("AI_EDITOR_UPDATER_PUBKEY") {
        Ok(pubkey) if !pubkey.trim().is_empty() => builder.plugin(
            tauri_plugin_updater::Builder::new()
                .pubkey(pubkey.trim())
                .build(),
        ),
        _ => builder,
    };
    let lsp_manager = std::sync::Arc::new(lsp::LspManager::default());
    let search_index = std::sync::Arc::new(commands::index::SearchIndex::default());
    let automation_state = std::sync::Arc::new(automations::AutomationState::default());
    let job_registry = agent::jobs::JobRegistry::default();
    builder
        .manage(InferenceState::default())
        .manage(embed::global())
        .manage(HubState::default())
        .manage(ProviderRegistryState::default())
        .manage(ApiServerState::default())
        .manage(std::sync::Arc::clone(&automation_state))
        .manage(std::sync::Arc::new(ToolState {
            knowledge: knowledge.clone(),
            lsp: std::sync::Arc::clone(&lsp_manager),
            jobs: job_registry.clone(),
            automations: std::sync::Arc::clone(&automation_state),
            search_index: Some(std::sync::Arc::clone(&search_index)),
            ..ToolState::default()
        }))
        .manage(InterruptState::default())
        .manage(job_registry.clone())
        .manage(ContextState::default())
        .manage(search_index)
        .manage(watcher::WatcherState::new())
        .manage(knowledge)
        .manage(std::sync::Arc::new(terminal::TerminalSessions::new()))
        .manage(lsp_manager)
        .manage(std::sync::Arc::new(
            commands::llama_server::LlamaServerState::default(),
        ))
        .setup(|app| {
            // Route every [BE]/[LLM] log line into (a) the rolling file
            // appender under the app-data `logs/` dir and (b) the in-app
            // Console window via a `console-log` event to the webview.
            let setup_handle = app.handle().clone();
            let handle = setup_handle.clone();
            let log_dir = app_data_dir(&handle).join("logs");
            logging::init(
                log_dir,
                Box::new(move |line| {
                    let _ = handle.emit("console-log", line.to_string());
                }),
            );
            // Forward native llama.cpp/ggml logs (model load, KV cache,
            // backend init) into the same pipeline.
            engine::install_native_model_logs();
            // C2: Privacy Mode is a persisted setting, so apply the stored value
            // before any hub/media/update work can run on the first frame.
            hub::set_privacy_mode(commands::settings::privacy_mode(&setup_handle));
            // Apply persisted per-role reasoning modes before any generation.
            commands::settings::apply_role_thinking_from_disk(&setup_handle);
            let automation_state = std::sync::Arc::clone(
                app.state::<std::sync::Arc<automations::AutomationState>>()
                    .inner(),
            );
            automation_state.init(app_config_dir(app.handle()).join(automations::AUTOMATIONS_JSON));
            automation_state.start(app.handle().clone());
            commands::automations::wire_event_producers(app.handle().clone());
            build_tray(app)?;
            if smoke_enabled() {
                // Watchdog: if the webview never reports a successful boot
                // (blank page, asset error, crash), fail the smoke run.
                // std::process::exit so the failure code cannot be swallowed
                // by event-loop teardown (AppHandle::exit proved unreliable).
                std::thread::spawn(move || {
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
                    while std::time::Instant::now() < deadline {
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    }
                    eprintln!("AI_EDITOR_SMOKE_TIMEOUT: webview never reported boot");
                    let _ = std::io::Write::flush(&mut std::io::stderr());
                    std::process::exit(1);
                });
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::automations::automation_list,
            commands::automations::automation_save,
            commands::automations::automation_delete,
            commands::automations::automation_set_enabled,
            commands::automations::automation_run_now,
            commands::automations::automation_mark_read,
            commands::automations::automation_mark_all_read,
            commands::automations::automation_fire_event,
            commands::automations::automation_status,
            commands::automations::automation_preview_next_run,
            commands::model::pick_and_load_model,
            commands::model::pick_embedding_folder,
            commands::model::list_models_in_folder,
            commands::model::load_model_from_path,
            commands::model::auto_load_model,
            commands::misc::console_history,
            commands::misc::log_dir,
            commands::misc::log_files,
            commands::misc::log_read,
            commands::misc::log_open_dir,
            commands::misc::log_clear,
            commands::model::loaded_model_path,
            commands::model::hf_search,
            commands::model::hf_download_model,
            commands::model::hf_pause_download,
            commands::model::hf_resume_download,
            commands::model::hf_list_active,
            commands::model::hf_cancel_download,
            commands::model::hf_model_info,
            commands::model::hf_verify_model,
            commands::model::hf_token_status,
            commands::model::hf_token_save,
            commands::model::hf_token_clear,
            commands::model::list_downloaded_models,
            commands::model::delete_downloaded_model,
            commands::misc::system_info,
            commands::model::api_server_start,
            commands::model::api_server_stop,
            commands::model::api_server_status,
            commands::model::api_auth_token_set,
            commands::model::security_status,
            commands::settings::privacy_mode_set,
            commands::agent::agent_attach_file,
            commands::agent::agent_detach_file,
            commands::agent::agent_list_attachments,
            commands::agent::voice_transcribe_data,
            commands::misc::updater_configured,
            commands::misc::update_check,
            commands::model::configure_remote_model,
            commands::model::list_remote_models,
            commands::model::providers_upsert,
            commands::model::providers_remove,
            commands::model::providers_set_role,
            commands::model::providers_clear_role,
            commands::model::providers_route,
            commands::model::providers_list,
            commands::model::remote_config_load,
            commands::model::unload_model,
            commands::model::model_status,
            embed::embedding_model_status,
            embed::embedding_model_load,
            embed::embedding_model_unload,
            embed::embed_texts,
            commands::model::llama_runtime_info,
            commands::llama_settings::llama_bindings_update_check,
            commands::llama_settings::media_engine_settings_load,
            commands::llama_settings::media_engine_settings_save,
            commands::llama_server::llama_server_latest_release,
            commands::llama_server::llama_server_status,
            commands::llama_server::llama_server_download,
            commands::llama_server::llama_server_cancel_download,
            commands::llama_server::llama_server_start,
            commands::llama_server::llama_server_stop,
            commands::llama_server::llama_server_open_dir,
            commands::media::media_engine_status,
            commands::media::media_generate_image,
            commands::media::media_generate_video,
            commands::agent::stream_inference,
            commands::agent::autocomplete_generate,
            commands::agent::cancel_inference,
            commands::agent::abort_agent_execution,
            commands::agent::pause_agent_execution,
            commands::agent::resume_agent_execution,
            commands::agent::agent_steer,
            commands::editor::terminal_spawn,
            commands::editor::terminal_write,
            commands::editor::terminal_kill,
            commands::editor::terminal_list,
            commands::agent::agent_run_task,
            commands::agent::agent_run_background,
            commands::agent::list_background_tasks,
            commands::agent::abort_background_task,
            commands::agent::background_task_output,
            commands::editor::pick_workspace_folder,
            commands::editor::pick_text_file,
            commands::editor::list_directory,
            commands::editor::read_text_file,
            commands::editor::write_text_file,
            commands::editor::revert_file,
            commands::editor::path_exists,
            commands::editor::save_file_as,
            commands::editor::save_file_as_bytes,
            commands::workspace_fs::workspace_create_entry,
            commands::workspace_fs::workspace_rename_entry,
            commands::workspace_fs::workspace_delete_entry,
            commands::workspace_fs::workspace_duplicate_entry,
            commands::workspace_fs::workspace_copy_entry,
            commands::workspace_fs::workspace_move_entry,
            commands::workspace_fs::workspace_reveal_path,
            commands::git::git_status,
            commands::git::git_diff,
            commands::git::git_history,
            commands::git::git_commit_diff,
            commands::editor::agent_set_workspace,
            commands::editor::agent_get_workspace,
            commands::editor::agent_get_workspaces,
            commands::editor::agent_add_workspace,
            commands::editor::agent_remove_workspace,
            commands::agent::agent_execute_tool,
            commands::agent::agent_batch_execute,
            commands::agent::agent_tool_schemas,
            commands::agent::agent_browser_response,
            commands::agent::agent_reset_mcp,
            commands::misc::mcp_catalog_load,
            commands::misc::mcp_status,
            commands::misc::mcp_catalog_save,
            commands::misc::mcp_server_probe,
            commands::agent::knowledge_scan,
            commands::agent::knowledge_report_cmd,
            commands::agent::skill_set_active,
            commands::agent::skill_install,
            commands::agent::skill_import_dialog,
            commands::agent::skill_install_sample,
            commands::agent::skill_uninstall,
            commands::agent::agent_modes,
            commands::agent::agent_workflows,
            commands::agent::agent_workflow_save,
            commands::agent::agent_workflow_delete,
            commands::agent::agent_workers,
            commands::agent::agent_worker_save,
            commands::agent::agent_worker_delete,
            commands::agent::workflow_enforce_tools,
            commands::agent::agent_respond_permission,
            commands::agent::agent_respond_question,
            commands::agent::agent_respond_hitl,
            commands::agent::agent_audit_log,
            commands::agent::agent_policy_snapshot,
            commands::agent::agent_policy_save,
            commands::agent::agent_set_yolo,
            commands::agent::agent_grant_path,
            commands::agent::agent_revoke_path,
            commands::agent::agent_git_checkpoint_cmd,
            commands::agent::agent_git_checkpoints_cmd,
            commands::agent::agent_git_revert_cmd,
            commands::agent::agent_checkpoint_names_cmd,
            commands::agent::agent_list_pending_edits,
            commands::agent::agent_apply_edits,
            commands::agent::agent_reject_edits,
            commands::agent::agent_apply_edit_hunks,
            commands::agent::agent_reject_edit_hunks,
            commands::agent::agent_resolve_edit_conflict,
            commands::agent::agent_run_verify,
            commands::agent::agent_checkpoint_list,
            commands::agent::agent_checkpoint_restore,
            commands::settings::settings_load,
            commands::settings::settings_save,
            commands::settings::models_dir_info,
            commands::settings::open_models_dir,
            commands::settings::local_model_configs_load,
            commands::settings::local_model_config_save,
            commands::session::session_append,
            commands::session::session_load,
            commands::session::session_projects,
            commands::session::session_delete_chat,
            commands::session::session_fork,
            commands::session::session_tail,
            commands::misc::smoke_active,
            commands::misc::smoke_boot_ok,
            commands::misc::smoke_fail,
            commands::context::context_status,
            commands::context::context_set_system_prompt,
            commands::context::context_set_file_buffer,
            commands::context::context_set_selection,
            commands::context::context_push_turn,
            commands::index::index_status,
            commands::index::index_rebuild,
            commands::index::index_search,
            commands::index::index_semantic_search,
            commands::lsp::lsp_diagnostics,
            commands::lsp::lsp_format,
            watcher::start_file_watcher,
            watcher::stop_file_watcher,
            watcher::file_watcher_active,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Vencoder")
        .run(|app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                if let Some(state) =
                    app_handle.try_state::<std::sync::Arc<automations::AutomationState>>()
                {
                    state.cancel();
                }
                if let Some(mgr) = app_handle.try_state::<std::sync::Arc<lsp::LspManager>>() {
                    mgr.shutdown_all();
                }
                if let Some(server) = app_handle
                    .try_state::<std::sync::Arc<commands::llama_server::LlamaServerState>>()
                {
                    commands::llama_server::shutdown(server.inner());
                }
            }
        });
}

fn main() {
    run();
}
