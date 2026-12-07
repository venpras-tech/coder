//! Agent runtime IPC: task/stream/background execution, tool dispatch, RAG
//! attachments, knowledge & skills, permissions/audit/policy and git
//! checkpoints (moved out of `main.rs` during the command-layer split).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;
use tokio_util::sync::CancellationToken;

use crate::agent::background::start_background_task;
use crate::agent::core::tool_schemas;
use crate::agent::edits::{
    apply_edit_hunks, apply_edits, list_checkpoints, list_pending_edits, reject_edit_hunks,
    reject_edits, resolve_conflict_edits, restore_checkpoints,
};
use crate::agent::interrupt::{AbortPayload, InterruptState, PauseGate};
use crate::agent::jobs::{job_id_for_session, JobInfo, JobKind, JobRegistry, JobStatus};
use crate::agent::orchestrator::{run_agent_loop_pool, AgentTaskRequest};
use crate::agent::policy::{save_policy_with_matrix, snapshot, PolicyRule, PolicySnapshot};
use crate::agent::skills::{KnowledgeReport, KnowledgeState};
use crate::agent::subagent::{
    builtin_modes, builtin_workers, delete_worker, register_workflow_tools, save_worker, Mode,
    Worker, WorkerInput,
};
use crate::agent::tools::{dispatch, git_checkpoint, git_checkpoints, git_revert, transcribe_file};
use crate::agent::workflows::{
    delete_workflow, directive_for, load_workflows, save_workflow, slugify_name, Workflow,
    WorkflowInput,
};
use crate::agent::{
    now_ms, BackgroundTaskEvent, BackgroundTaskInfo, EventSink, FileCheckpoint, FileEdit,
    PathGrant, PendingEditGroup, PermissionDecision, ToolCall, ToolContext, ToolResult, ToolState,
};
use crate::engine::{
    ChatTurn, EnginePool, InferenceRequest, RuntimeRouter, TextGenerator, WorkerEvent,
};
use crate::remote::{ProviderKind, ProviderRole, RemoteGenerator};
use crate::{
    app_config_dir, app_data_dir, knowledge_report, spawn_emitter, sync_knowledge, sync_modes,
    sync_workers, ContextState, InferenceState, ProviderRegistryState,
};

// ---------------------------------------------------------------------------
// EventSink adapter — bridges agent/ events to the Tauri frontend
// ---------------------------------------------------------------------------

/// Wraps a Tauri [`AppHandle`] behind [`agent::EventSink`] so the agent
/// core stays free of `tauri`/`Emitter` imports.
struct TauriEventSink(AppHandle);

impl EventSink for TauriEventSink {
    fn emit_value(&self, event: &str, payload: &serde_json::Value) {
        let _ = self.0.emit(event, payload);
    }
}

/// Build a [`ToolContext`] from the current Tauri [`AppHandle`]. Called once
/// per command invocation; the `Arc` and `PathBuf` are cheap to clone.
fn tool_ctx(app: &AppHandle) -> ToolContext {
    ToolContext {
        sink: Arc::new(TauriEventSink(app.clone())),
        config_dir: app
            .path()
            .app_config_dir()
            .unwrap_or_else(|_| std::env::temp_dir().join("ai-editor")),
        data_dir: app
            .path()
            .app_data_dir()
            .unwrap_or_else(|_| std::env::temp_dir().join("ai-editor-data")),
    }
}

/// Push one job event to both the webview and the loopback SSE feed.
fn emit_job(app: &AppHandle, tool_state: &ToolState, job: &JobInfo, cancel: bool) {
    let payload = tool_state.push_job_event(job, cancel);
    let event = if cancel {
        "agent://job-cancel"
    } else {
        "agent://job-updated"
    };
    let _ = app.emit(event, payload);
}

/// Mark a registered job terminal and mirror the change to all subscribers.
pub(crate) fn finish_job(
    app: &AppHandle,
    session_id: u64,
    status: JobStatus,
    error: Option<String>,
    usage: Option<Value>,
) -> Option<JobInfo> {
    let jobs = app.state::<JobRegistry>();
    let tool_state = app.state::<Arc<ToolState>>();
    let id = job_id_for_session(session_id);
    let current = jobs.get(&id)?;
    if current.status.is_terminal() {
        return Some(current);
    }
    jobs.update(&id, status, error);
    if let Some(usage) = usage {
        jobs.set_usage(&id, usage);
    }
    let job = jobs.get(&id)?;
    emit_job(app, &tool_state, &job, false);
    Some(job)
}

/// Targeted cancellation used by both the Tauri stop button and the loopback
/// API. The per-job token reaches the worker; the master interrupt is only
/// cancelled when this job is the currently armed foreground run.
pub(crate) fn cancel_job_by_session(app: &AppHandle, session_id: u64) -> Option<JobInfo> {
    let jobs = app.state::<JobRegistry>();
    let interrupt = app.state::<InterruptState>();
    let tool_state = app.state::<Arc<ToolState>>();
    let id = job_id_for_session(session_id);
    let current = jobs.get(&id)?;
    if current.status.is_terminal() {
        return Some(current);
    }
    let token = jobs.token(&id).unwrap_or_else(|| CancellationToken::new());
    let was_current = interrupt.cancel_session(session_id, &token);
    if was_current {
        // Tools that route through `InterruptState::current()` (terminal, MCP,
        // direct dispatch) still need to observe an abort of the active run.
        interrupt.trigger();
    }
    if let Some(bg) = tool_state.background_tasks.abort_session(session_id) {
        let event = BackgroundTaskEvent {
            task_id: bg.id,
            session_id,
            label: bg.label,
            status: "aborted".into(),
            detail: None,
        };
        if let Ok(value) = serde_json::to_value(&event) {
            tool_state.push_api_event(session_id, value);
        }
        let _ = app.emit("agent://bg-task-event", event);
    }
    jobs.cancel(&id);
    let job = jobs.get(&id)?;
    emit_job(app, &tool_state, &job, false);
    emit_job(app, &tool_state, &job, true);
    Some(job)
}

/// Cancel by stable job id (`job-{sessionId}`), returning the resolved row.
pub(crate) fn cancel_job_by_id(app: &AppHandle, job_id: &str) -> Option<JobInfo> {
    let session_id = app.state::<JobRegistry>().get(job_id)?.session_id;
    cancel_job_by_session(app, session_id)
}

/// Refresh workspace-authored modes/workers before an agent loop starts.
///
/// The orchestrator resolves `task` profiles on its own native thread, while
/// CRUD commands run on Tauri threads. Reloading here guarantees a worker
/// created seconds ago is callable in the next run, and also makes a selected
/// workflow's `allowedTools:` authoritative even for loopback API callers that
/// never went through the composer.
async fn sync_agent_definitions(
    tool_state: &Arc<ToolState>,
    context_state: &State<'_, ContextState>,
    request: &mut AgentTaskRequest,
) -> Result<(), String> {
    let workspaces = tool_state.workspace.lock().await.clone();
    let Some(workspace) = workspaces.first() else {
        return Ok(());
    };
    sync_modes(workspace);
    sync_workers(workspace);

    let workflow_name = request
        .workflow
        .as_deref()
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::to_string);
    let workflows = load_workflows(workspace);
    let workflow = workflow_name
        .as_deref()
        .map(|name| {
            let slug = slugify_name(name).unwrap_or_else(|| name.to_ascii_lowercase());
            workflows
                .iter()
                .find(|w| w.name == slug)
                .ok_or_else(|| format!("Unknown workflow `{name}`"))
        })
        .transpose()?;
    if let Some(name) = workflow_name.as_deref() {
        register_workflow_tools(
            name,
            workflow
                .map(|w| w.allowed_tools.clone())
                .unwrap_or_default(),
        );
    }

    // A worker selected in the composer behaves like a custom mode for this
    // run: its brief is pinned into context and its step budget is respected.
    let worker_name = request
        .agent_mode
        .as_deref()
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(str::to_string);
    let worker = worker_name.as_deref().and_then(|name| {
        crate::agent::subagent::load_workers(workspace)
            .into_iter()
            .find(|w| w.name.eq_ignore_ascii_case(name))
    });
    if let Some(worker) = worker.as_ref() {
        let budget = worker.max_steps.max(1);
        request.max_steps = Some(request.max_steps.unwrap_or(budget).min(budget));
    }

    {
        let mut ctx = context_state.inner.lock().await;
        if worker_name.is_some() || workflow_name.is_some() {
            let catalog_text = format!(
                "## Delegation catalog\nUse `task` with one of these worker names:\n{}",
                crate::agent::subagent::catalog()
            );
            ctx.upsert_pinned("workers", catalog_text);
        } else {
            ctx.remove_pinned("workers");
        }
        if let Some(wf) = workflow {
            ctx.upsert_pinned("workflow", directive_for(wf));
        } else {
            ctx.remove_pinned("workflow");
        }
        if let Some(worker) = worker {
            let brief = if worker.system_prompt.trim().is_empty() {
                format!("Active worker `{}`: {}", worker.name, worker.description)
            } else {
                worker.system_prompt.clone()
            };
            ctx.upsert_pinned("worker", brief);
        } else {
            ctx.remove_pinned("worker");
        }
    }
    Ok(())
}

/// Resolve the model pool a task should run against. Returns the loaded pool
/// when one exists; otherwise — if the Settings → Providers registry routes
/// the Editor role to a remote provider — builds and memorises a
/// `RemoteGenerator` pool from that config. That lets chat reach an external
/// provider immediately after it is registered, without a separate load step.
async fn active_pool(
    app: &AppHandle,
    state: &State<'_, InferenceState>,
    providers: &State<'_, ProviderRegistryState>,
) -> Result<Arc<EnginePool>, String> {
    {
        let held = state.pool.lock().await.clone();
        if let Some(p) = held {
            return Ok(p);
        }
    }
    let reg = providers.0.lock().await.clone();
    let Some(provider) = reg.route(ProviderRole::Editor) else {
        return Err("No model loaded — load a model or register an Editor provider first.".into());
    };
    if provider.kind == ProviderKind::Local {
        return Err("No model loaded — load a local GGUF from the Models page first.".into());
    }
    let config = provider
        .to_remote_model_config()
        .map_err(|e| format!("Provider '{}' cannot be used: {}", provider.id, e))?;
    let event_tx = state
        .worker_tx
        .lock()
        .await
        .clone()
        .unwrap_or_else(|| spawn_emitter(app.clone()));
    let factory =
        || RemoteGenerator::new(config.clone()).map(|g| Box::new(g) as Box<dyn TextGenerator>);
    let pool = EnginePool::spawn_with(factory, event_tx, 4usize)
        .map_err(|e| format!("Failed to start remote provider '{}': {e}", provider.id))?;
    let info = pool.info();
    *state.pool.lock().await = Some(Arc::new(pool));
    *state.info.lock().await = Some(info.clone());
    let activated = state
        .pool
        .lock()
        .await
        .clone()
        .ok_or_else(|| "remote pool vanished".to_string())?;
    let _ = app.emit("model-loaded", activated.info());
    crate::logging::info(
        None,
        "llm.request",
        &format!(
            "auto-activated remote provider `{}` (model {})",
            provider.id, provider.model
        ),
    );
    Ok(activated)
}

// ---------------------------------------------------------------------------
// RAG attachments (UI paperclip flow shares the agent's index)
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AttachedFileInfo {
    path: String,
    bytes: u64,
    // Serialized as `chunkCount` via rename_all above.
    chunk_count: usize,
}

/// Attach a file from the UI into the same session index used by the agent.
#[tauri::command]
pub async fn agent_attach_file(
    state: State<'_, Arc<ToolState>>,
    path: String,
) -> Result<AttachedFileInfo, String> {
    let text = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| format!("Failed to read: {e}"))?;
    let file = { state.rag.lock().unwrap().attach(&path, &text)? };
    Ok(AttachedFileInfo {
        path,
        bytes: file.bytes,
        chunk_count: file.chunk_count,
    })
}

/// Detach a file from the session index (UI chip ✕).
#[tauri::command]
pub async fn agent_detach_file(
    state: State<'_, Arc<ToolState>>,
    path: String,
) -> Result<(), String> {
    if !state.rag.lock().unwrap().detach(&path) {
        return Err(format!("`{path}` is not attached"));
    }
    Ok(())
}

/// List currently attached files.
#[tauri::command]
pub async fn agent_list_attachments(
    state: State<'_, Arc<ToolState>>,
) -> Result<Vec<AttachedFileInfo>, String> {
    let rag = state.rag.lock().unwrap();
    Ok(rag
        .list()
        .iter()
        .map(|f| AttachedFileInfo {
            path: f.path.clone(),
            bytes: f.bytes,
            chunk_count: f.chunk_count,
        })
        .collect())
}

/// UI dictation: persist a webview-recorded audio blob and transcribe it with
/// the same whisper pipeline the `transcribe_audio` tool uses.
#[tauri::command]
pub async fn voice_transcribe_data(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    data: Vec<u8>,
    ext: Option<String>,
) -> Result<String, String> {
    let dir = app_data_dir(&app).join("voice");
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("mkdir failed: {e}"))?;
    let safe_ext = ext
        .unwrap_or_else(|| "webm".into())
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect::<String>();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let path = dir.join(format!("dictation-{nanos}.{safe_ext}"));
    tokio::fs::write(&path, &data)
        .await
        .map_err(|e| format!("Write failed: {e}"))?;
    transcribe_file(&state, &path).await
}

// ---------------------------------------------------------------------------
// Streaming + agent task execution
// ---------------------------------------------------------------------------

#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct StartedEvent {
    session_id: u64,
}

/// Streaming inference. Dispatches to a worker in the pool (round-robin); the
/// worker's own thread holds the generator for the whole generation. A fresh
/// circuit-breaker token is armed per run so an old cancellation can never leak
/// into this one.
///
/// Also serves as the Ask-mode chat-complete path (single turn, zero tool
/// loop): the frontend calls it directly when "Ask uses chat completion" is
/// enabled. Resolves the engine through [`active_pool`], so a registered
/// remote Editor provider works without a local model.
///
/// The conversation snapshot from the [`crate::ContextState`] manager (which the
/// frontend populates before invoking — the user turn is already the last
/// entry) is attached as structured messages so the engine can render it
/// through the model's own chat template; the flat `request.prompt` remains
/// the fallback for template-less models.
#[tauri::command]
pub async fn stream_inference(
    app: AppHandle,
    state: State<'_, InferenceState>,
    providers: State<'_, ProviderRegistryState>,
    interrupt_state: State<'_, InterruptState>,
    context_state: State<'_, ContextState>,
    request: InferenceRequest,
) -> Result<u64, String> {
    let pool = active_pool(&app, &state, &providers).await?;

    // Plain-chat turns get the same orientation as agent runs, otherwise the
    // model answers "I can't see your files" to questions about the open project.
    if let Some(tool_state) = app.try_state::<Arc<crate::agent::ToolState>>() {
        let primary = tool_state.workspace.lock().await.first().cloned();
        let mut ctx = context_state.inner.lock().await;
        match primary {
            Some(root) => ctx.upsert_pinned(
                "workspace",
                format!(
                    "Working directory: `{}`\nRelative paths resolve against it.",
                    root.display()
                ),
            ),
            None => ctx.remove_pinned("workspace"),
        }
    }

    // Attach the conversation (system prompt + pinned buffers + history).
    let mut messages = {
        let snapshot = context_state.inner.lock().await.messages();
        snapshot
            .into_iter()
            .map(|m| ChatTurn {
                role: m.role,
                content: m.content,
            })
            .collect::<Vec<_>>()
    };
    // The frontend pushes the user turn before invoking; only append when the
    // snapshot does not already end with this exact turn (dedup mirrors
    // orchestrator's build_prompt behaviour).
    let tail_dupes = matches!(
        messages.last(),
        Some(m) if m.role == "user" && m.content.trim() == request.prompt.trim()
    );
    if !tail_dupes {
        messages.push(ChatTurn {
            role: "user".into(),
            content: request.prompt.clone(),
        });
    }
    let mut request = request;
    request.messages = Some(messages);
    // Plain chat is an Editor-role generation. An explicit value from an API
    // client wins; otherwise apply the user's Editor thinking mode.
    if request.enable_thinking.is_none() {
        request.enable_thinking =
            crate::commands::settings::thinking_for_role(ProviderRole::Editor);
    }

    let session_id = interrupt_state.next_session();
    let _interrupt = interrupt_state.arm();
    let (chat_job, chat_token) = {
        let jobs = app.state::<JobRegistry>();
        jobs.register_with_token(session_id, JobKind::Chat)
    };
    if let Some(tool_state) = app.try_state::<Arc<ToolState>>() {
        emit_job(&app, &tool_state, &chat_job, false);
    }
    let _ = app.emit("inference-started", StartedEvent { session_id });
    crate::logging::info(
        Some(session_id),
        "llm.request",
        &format!(
            "chat request · {} chars · max_tokens={} · {}",
            request.prompt.chars().count(),
            request.max_tokens,
            if crate::logging::prompt_preview_enabled() {
                format!("prompt: {}", crate::logging::preview(&request.prompt, 80))
            } else {
                String::new()
            }
        ),
    );

    let tx = state
        .worker_tx
        .lock()
        .await
        .clone()
        .unwrap_or_else(|| spawn_emitter(app.clone()));

    let mut gen = pool.handle(0);
    let tx_clone = tx.clone();
    let active = interrupt_state.active_handle();
    let app_for_job = app.clone();

    std::thread::spawn(move || {
        let result = gen.generate(&request, session_id, &chat_token, &tx_clone);
        active.store(false, Ordering::SeqCst);
        // Guard against silent empty generations: a completed run with zero
        // output would leave the chat bubble empty and look like a hang.
        if let Ok(outcome) = &result {
            if outcome.done.generated_chars == 0 && outcome.done.stop_reason == "done" {
                crate::logging::warn(
                    Some(session_id),
                    "llm.request",
                    "model returned an empty response",
                );
                let _ = tx_clone.send(WorkerEvent::Token {
                    session_id,
                    delta: "(the model returned an empty response — try rephrasing or loading a larger model)".to_string(),
                });
            }
        }
        let job_result = match &result {
            Ok(outcome) => (
                JobStatus::Completed,
                None,
                serde_json::to_value(&outcome.done).ok(),
            ),
            Err(message) => (JobStatus::Error, Some(message.clone()), None),
        };
        finish_job(
            &app_for_job,
            session_id,
            job_result.0,
            job_result.1,
            job_result.2,
        );
        let _ = tx_clone.send(match result {
            Ok(outcome) => WorkerEvent::Done {
                session_id,
                done: outcome.done,
            },
            Err(message) => WorkerEvent::Error {
                session_id,
                message,
            },
        });
    });

    Ok(session_id)
}

/// Agentic task execution: an orchestrated generate → tool-call → feedback
/// loop (see `agent::orchestrator`). The whole loop runs on one native thread;
/// every generation dispatches to an engine-pool worker, and a decomposed task
/// with spare workers runs its subtasks concurrently. The circuit breaker token
/// is armed once and shared with both generation and tool sub-processes.
#[tauri::command]
pub async fn agent_run_task(
    app: AppHandle,
    state: State<'_, InferenceState>,
    providers: State<'_, ProviderRegistryState>,
    interrupt_state: State<'_, InterruptState>,
    context_state: State<'_, ContextState>,
    tool_state: State<'_, Arc<ToolState>>,
    request: AgentTaskRequest,
) -> Result<u64, String> {
    run_agent_task_inner(
        app,
        &state,
        &providers,
        &interrupt_state,
        &context_state,
        &tool_state,
        request,
    )
    .await
}

/// Shared core of [`agent_run_task`], also driving `POST /v1/agent/tasks` on the
/// loopback HTTP server (P3.2). The HTTP route builds the same managed `State`
/// handles from its `AppHandle` via `Manager::state`.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_agent_task_inner(
    app: AppHandle,
    state: &State<'_, InferenceState>,
    providers: &State<'_, ProviderRegistryState>,
    interrupt_state: &State<'_, InterruptState>,
    context_state: &State<'_, ContextState>,
    tool_state: &State<'_, Arc<ToolState>>,
    mut request: AgentTaskRequest,
) -> Result<u64, String> {
    let pool = active_pool(&app, state, providers).await?;
    sync_agent_definitions(tool_state, context_state, &mut request).await?;
    {
        let mut ctx = context_state.inner.lock().await;
        let snapshot = ctx.messages();
        let system_text = snapshot
            .iter()
            .find(|m| m.role == "system")
            .map(|m| m.content.as_str())
            .unwrap_or("");
        // Layer 1: compact core prompt. Layer 2 (tool catalog) is appended here;
        // Layer 4 (skills) is selected per task below.
        if !crate::agent::prompt::ensure_system_prompt(system_text) {
            ctx.set_system_prompt(crate::commands::context::with_tool_catalog(
                crate::agent::prompt::DEFAULT_AGENT_SYSTEM,
                Some("agent"),
            ));
        }

        // Layer 4: on-demand skills. Select only relevant active skills for this request.
        let meta = tool_state.knowledge.skill_metadata();
        let selected = crate::agent::prompt::select_skill_names(&request.prompt, &meta);
        let skills = tool_state.knowledge.active_skills_content_filtered(Some(&selected));
        if !skills.trim().is_empty() {
            ctx.upsert_pinned("skill", skills);
        } else if !meta.is_empty() {
            // Keep discovery cheap: expose names only (no bodies) so the model can
            // call read_skill(name) when a specialized workflow is actually needed.
            let names = meta.iter().map(|(n, _, _)| n.as_str()).collect::<Vec<_>>().join(", ");
            ctx.upsert_pinned("skill", format!("Available skills (load on demand with read_skill): {names}"));
        } else {
            ctx.remove_pinned("skill");
        }
    }
    // Orientation pinned for every run: the model must know its real working
    // directory and what is already there. Without this it invents absolute
    // paths ("D:\\test\\HelloWorld.java"), which then land outside the
    // workspace and get denied as "file not found".
    {
        let roots = tool_state.workspace.lock().await.clone();
        let mut ctx = context_state.inner.lock().await;
        match roots.first() {
            Some(root) => {
                let mut entries: Vec<String> = std::fs::read_dir(root)
                    .map(|rd| {
                        rd.filter_map(|e| e.ok())
                            .filter_map(|e| {
                                let name = e.file_name().to_string_lossy().into_owned();
                                if matches!(name.as_str(), ".git" | "node_modules" | "target") {
                                    return None;
                                }
                                match e.file_type() {
                                    Ok(ft) if ft.is_dir() => Some(format!("{name}/")),
                                    Ok(_) => Some(name),
                                    Err(_) => None,
                                }
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                entries.sort();
                let total = entries.len();
                entries.truncate(40);
                let mut listing = if entries.is_empty() {
                    "(empty)".to_string()
                } else {
                    entries.join("  ")
                };
                if total > 40 {
                    listing.push_str(&format!("  … ({} more)", total - 40));
                }
                let extra = roots
                    .iter()
                    .skip(1)
                    .map(|p| format!("`{}`", p.display()))
                    .collect::<Vec<_>>()
                    .join(", ");
                let extra_note = if extra.is_empty() {
                    String::new()
                } else {
                    format!("\nAdditional roots: {extra}")
                };
                ctx.upsert_pinned(
                    "workspace",
                    format!(
                        "Working directory: `{}`{extra_note}\nTop-level entries: {listing}\n\
                         Relative paths in tool calls resolve against the working directory.",
                        root.display()
                    ),
                );
            }
            None => ctx.remove_pinned("workspace"),
        }
    }
    let session_id = interrupt_state.next_session();
    let (foreground_job, foreground_token) = {
        let jobs = app.state::<JobRegistry>();
        jobs.register_with_token(session_id, JobKind::Foreground)
    };
    emit_job(&app, tool_state, &foreground_job, false);
    // MCP tools are discovered lazily: `tool_search` probes servers on demand
    // and caches only the tools the model actually asked about. Drop the legacy
    // pin from older runs so every third-party schema no longer ships in each
    // prompt; persisted health still comes from `mcp-status.json`.
    {
        let mut ctx = context_state.inner.lock().await;
        ctx.remove_pinned("mcp");
    }
    // P3.1 session_start hooks: run once per task before the loop starts. Any
    // stdout is pinned into the context as a "hooks" buffer so the model sees
    // it (build_prompt renders it under "## Session hook output").
    {
        let workspaces = tool_state.workspace.lock().await.clone();
        if let Some(ws) = workspaces.first() {
            let cfg = crate::agent::hooks::load(ws);
            if !cfg.session_start.is_empty() {
                let payload = crate::agent::hooks::payload("session_start", ws, None, session_id);
                if let Some(out) =
                    crate::agent::hooks::run_session_start(ws, &cfg.session_start, &payload).await
                {
                    context_state
                        .inner
                        .lock()
                        .await
                        .upsert_pinned("hooks", out.clone());
                    let _ = app.emit(
                        "agent://hook",
                        serde_json::json!({
                            "event": "session_start",
                            "status": "ok",
                            "detail": out,
                            "sessionId": session_id,
                        }),
                    );
                }
            }
        }
    }
    // Snapshot the role→provider registry so the worker thread can route
    // plan/memory phases to a different provider at runtime (P0 hand-off).
    let role_registry = providers.0.lock().await.clone();

    let session_id_for_feed = session_id;
    tool_state.push_api_event(
        session_id_for_feed,
        serde_json::json!({ "type": "session", "status": "started", "sessionId": session_id_for_feed }),
    );

    let _interrupt = interrupt_state.arm();
    let _ = app.emit("inference-started", StartedEvent { session_id });
    crate::logging::info(
        Some(session_id),
        "llm.request",
        &format!(
            "agent task · {} chars · max_steps={} plan_mode={} decompose={} verify={}{}",
            request.prompt.chars().count(),
            request.max_steps.unwrap_or(6),
            request.plan_mode,
            request.decompose,
            request.verify,
            if crate::logging::prompt_preview_enabled() {
                format!(
                    " · prompt: {}",
                    crate::logging::preview(&request.prompt, 80)
                )
            } else {
                String::new()
            }
        ),
    );

    let tx = state
        .worker_tx
        .lock()
        .await
        .clone()
        .unwrap_or_else(|| spawn_emitter(app.clone()));

    let tool_state_arc = Arc::clone(tool_state);

    let context_snapshot = context_state.inner.lock().await.messages();
    // Share the ContextManager's registered HF tokenizer (if any) so the
    // orchestrator compacts its working history with exact token counts.
    let context_tokenizer = context_state.inner.lock().await.tokenizer();
    let ctx = tool_ctx(&app);
    let tx_clone = tx.clone();
    let context_budget = pool.info().context_size as usize;
    let pool_for_thread = pool.clone();
    let active = interrupt_state.active_handle();
    let app_for_job = app.clone();

    std::thread::spawn(move || {
        let result = run_agent_loop_pool(
            &pool_for_thread,
            &tool_state_arc,
            &ctx,
            &foreground_token,
            &tx_clone,
            session_id,
            &context_snapshot,
            &request,
            context_budget,
            Some(role_registry),
            context_tokenizer,
        );
        active.store(false, Ordering::SeqCst);
        let job_result = match &result {
            Ok(outcome) => (
                JobStatus::Completed,
                None,
                serde_json::to_value(&outcome.done).ok(),
            ),
            Err(message) => (JobStatus::Error, Some(message.clone()), None),
        };
        finish_job(
            &app_for_job,
            session_id,
            job_result.0,
            job_result.1,
            job_result.2,
        );
        let _ = tx_clone.send(match &result {
            Ok(outcome) => WorkerEvent::Done {
                session_id,
                done: outcome.done.clone(),
            },
            Err(message) => WorkerEvent::Error {
                session_id,
                message: message.clone(),
            },
        });
        tool_state_arc.push_api_event(
            session_id,
            serde_json::json!({
                "type": "session",
                "status": if result.is_ok() { "completed" } else { "error" },
                "sessionId": session_id,
            }),
        );
    });

    Ok(session_id)
}

// ---------------------------------------------------------------------------
// Background tasks (P2-12)
// ---------------------------------------------------------------------------

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AutocompleteRequest {
    prefix: String,
    suffix: Option<String>,
    max_tokens: Option<u32>,
}

/// Monaco inline AI completion: given the code before the cursor (`prefix`)
/// and optionally the text after it (`suffix`), generate a short fill-in
/// snippet. Routed through the `Autocomplete` provider role when one is
/// configured (falls back to the local pool). Runs non-streaming with
/// session id 0 so it never renders into a chat stream.
#[tauri::command]
pub async fn autocomplete_generate(
    state: State<'_, InferenceState>,
    providers: State<'_, ProviderRegistryState>,
    request: AutocompleteRequest,
) -> Result<String, String> {
    let pool = state.pool.lock().await.clone().ok_or("No model loaded")?;
    let role_registry = providers.0.lock().await.clone();
    // Throwaway sender: completions are invisible to the UI event bus.
    let (tx, _) = crossbeam_channel::unbounded();

    let interrupt = CancellationToken::new();
    let mut router = RuntimeRouter::new(&pool, role_registry, tx.clone());
    let mut gen = router.resolve(ProviderRole::Autocomplete)?;

    // FIM is only used when the loaded backend declares its own markers. No
    // model-specific tokens are invented; a plain continuation works for every
    // chat or code model, and llama.cpp already stops on the model's EOG token.
    let info = gen.info();
    let suffix = request.suffix.as_deref().filter(|s| !s.trim().is_empty());
    let fim = match (
        info.supports_fim,
        info.fim_prefix.as_deref(),
        info.fim_suffix.as_deref(),
        info.fim_middle.as_deref(),
        suffix,
    ) {
        (true, Some(prefix_tag), Some(suffix_tag), Some(middle_tag), Some(suffix)) => {
            Some((prefix_tag, suffix_tag, middle_tag, suffix))
        }
        _ => None,
    };
    let (prompt, stop_words) = match fim {
        Some((prefix_tag, suffix_tag, middle_tag, suffix)) => (
            format!(
                "{prefix_tag}{prefix}{suffix_tag}{suffix}{middle_tag}",
                prefix = request.prefix
            ),
            vec![middle_tag.to_string()],
        ),
        None => (
            format!(
                "Continue the following code. Return only the missing text right after the cursor, with no explanation or code fences.\n\n{}",
                request.prefix
            ),
            Vec::new(),
        ),
    };

    let max_tokens = request.max_tokens.unwrap_or(128).clamp(16, 512);
    let gen_request = InferenceRequest {
        prompt,
        messages: None,
        images: None,
        max_tokens,
        stop_words: if stop_words.is_empty() {
            None
        } else {
            Some(stop_words)
        },
        cached_prefix_tokens: None,
        enable_thinking: crate::commands::settings::thinking_for_role(ProviderRole::Autocomplete),
        ..Default::default()
    };
    // Session id 0 keeps the completion off the chat stream. `generate` is
    // CPU-bound (llama.cpp) so run it on the blocking pool instead of stalling
    // the async runtime that drives the rest of the app.
    let outcome =
        tokio::task::spawn_blocking(move || gen.generate(&gen_request, 0, &interrupt, &tx))
            .await
            .map_err(|e| format!("autocomplete task failed: {e}"))??;
    Ok(outcome.full_text.trim().to_string())
}

/// Start an agent task that runs in the background, independent of the
/// foreground chat. The task gets its own cancellation token and is tracked
/// in `ToolState.background_tasks` until completion or abort.
#[tauri::command]
pub async fn agent_run_background(
    app: AppHandle,
    state: State<'_, InferenceState>,
    providers: State<'_, ProviderRegistryState>,
    interrupt_state: State<'_, InterruptState>,
    context_state: State<'_, ContextState>,
    tool_state: State<'_, Arc<ToolState>>,
    mut request: AgentTaskRequest,
) -> Result<u64, String> {
    let pool = active_pool(&app, &state, &providers).await?;
    sync_agent_definitions(&tool_state, &context_state, &mut request).await?;
    let role_registry = providers.0.lock().await.clone();
    let tx = state
        .worker_tx
        .lock()
        .await
        .clone()
        .unwrap_or_else(|| spawn_emitter(app.clone()));
    let context_snapshot = context_state.inner.lock().await.messages();
    let context_budget = pool.info().context_size as usize;
    // Share the registered HF tokenizer so the orchestrator compacts history
    // with exact token counts (falls back to the chars/4 heuristic when absent).
    let context_tokenizer = context_state.inner.lock().await.tokenizer();

    // Match the foreground path: no eager MCP catalog. Background runs can
    // still call `tool_search` / `call_mcp_tool` and share the discovered set.
    {
        let mut ctx = context_state.inner.lock().await;
        ctx.remove_pinned("mcp");
    }

    let ctx = tool_ctx(&app);
    let jobs = app.state::<JobRegistry>();
    start_background_task(
        pool,
        &tool_state,
        &ctx,
        &jobs,
        &interrupt_state,
        &tx,
        &request,
        &context_snapshot,
        context_budget,
        Some(role_registry),
        context_tokenizer,
    )
}

/// List all currently running background tasks.
#[tauri::command]
pub async fn list_background_tasks(
    tool_state: State<'_, Arc<ToolState>>,
) -> Result<Vec<BackgroundTaskInfo>, String> {
    Ok(tool_state.background_tasks.list())
}

/// Abort a specific background task by its id.
#[tauri::command]
pub async fn abort_background_task(
    app: AppHandle,
    tool_state: State<'_, Arc<ToolState>>,
    task_id: String,
) -> Result<(), String> {
    let info = tool_state
        .background_tasks
        .abort(&task_id)
        .ok_or_else(|| format!("Unknown background task: {task_id}"))?;
    tool_state
        .background_output
        .record(info.session_id, "aborted");
    tool_state.background_output.flush(info.session_id);

    // Emit lifecycle event so the frontend and SSE clients clean up.
    let event = BackgroundTaskEvent {
        task_id: info.id,
        session_id: info.session_id,
        label: info.label,
        status: "aborted".into(),
        detail: None,
    };
    if let Ok(mut value) = serde_json::to_value(&event) {
        if let Some(obj) = value.as_object_mut() {
            obj.insert("type".into(), serde_json::json!("background"));
        }
        tool_state.push_api_event(info.session_id, value);
    }
    tool_state.push_api_event(
        info.session_id,
        serde_json::json!({
            "type": "session",
            "status": "aborted",
            "sessionId": info.session_id,
        }),
    );
    let _ = app.emit("agent://bg-task-event", event);
    finish_job(
        &app,
        info.session_id,
        JobStatus::Cancelled,
        Some("aborted".into()),
        None,
    );

    Ok(())
}

/// Tail the captured output ring buffer of a background task. Works for
/// finished tasks too — the buffer outlives the registry entry.
#[tauri::command]
pub async fn background_task_output(
    tool_state: State<'_, Arc<ToolState>>,
    task_id: String,
    tail_lines: Option<usize>,
) -> Result<Vec<String>, String> {
    Ok(tool_state.background_output.tail(&task_id, tail_lines))
}

/// Acknowledgement for a queued steer: the id that will come back on the
/// `agent://steer-applied` event, and the session it was queued against.
#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SteerAck {
    pub id: String,
    pub session_id: u64,
}

/// Cancel the in-flight generation (if any) via the circuit breaker. Registered
/// jobs get their per-job token cancelled too, so a foreground agent loop that
/// drives tools cannot outlive the Stop action.
#[tauri::command]
pub async fn cancel_inference(
    app: AppHandle,
    state: State<'_, InterruptState>,
) -> Result<(), String> {
    let session_id = state.current_session();
    if session_id == 0 || cancel_job_by_session(&app, session_id).is_none() {
        state.trigger();
    }
    Ok(())
}

/// Emergency abort for any running job (LLM generation, terminal sub-process,
/// MCP call). Cancels the circuit breaker instantly and returns an
/// "Execution Aborted" payload to the UI.
#[tauri::command]
pub async fn abort_agent_execution(
    app: AppHandle,
    state: State<'_, InterruptState>,
) -> Result<AbortPayload, String> {
    let session_id = state.current_session();
    if session_id == 0 || cancel_job_by_session(&app, session_id).is_none() {
        state.trigger();
    }
    let payload = state.payload(session_id);
    // Keep the legacy name for external listeners and the `agent://` name used
    // by the shipping UI subscription map.
    let _ = app.emit("execution-aborted", &payload);
    let _ = app.emit("agent://aborted", &payload);
    Ok(payload)
}

fn ensure_active_run(state: &InterruptState) -> Result<u64, String> {
    let session_id = state.current_session();
    if session_id == 0 || !state.is_active() || state.current().is_cancelled() {
        return Err("No agent run is in progress.".into());
    }
    Ok(session_id)
}

/// Park the active run between prompt chunks / tokens. Unlike Stop this keeps
/// the generation and its KV cache intact; `agent_resume_execution` continues
/// from exactly the point where it paused.
#[tauri::command]
pub async fn pause_agent_execution(
    app: AppHandle,
    state: State<'_, InterruptState>,
) -> Result<u64, String> {
    let session_id = ensure_active_run(&state)?;
    PauseGate::global().pause(session_id);
    let _ = app.emit(
        "agent://paused",
        json!({ "sessionId": session_id, "paused": true }),
    );
    Ok(session_id)
}

/// Release a run parked by `pause_agent_execution`. Safe when nothing is paused.
#[tauri::command]
pub async fn resume_agent_execution(
    app: AppHandle,
    state: State<'_, InterruptState>,
) -> Result<u64, String> {
    let session_id = state.current_session();
    PauseGate::global().resume(session_id);
    let _ = app.emit(
        "agent://resumed",
        json!({ "sessionId": session_id, "paused": false }),
    );
    Ok(session_id)
}

/// Queue a message to be injected into the run that is already in flight.
///
/// Unlike `abort_agent_execution` this does not cancel anything: the message is
/// folded into the conversation at the top of the next agent step, so the
/// current generation finishes and the agent then reacts to the new
/// instruction. The returned id is echoed back on the `agent://steer-applied`
/// event, letting the UI move the message out of its queue.
///
/// Rejected when no run is active, because a message queued against a finished
/// run would silently never be applied and the user would think it was sent.
#[tauri::command]
pub async fn agent_steer(
    tool_state: State<'_, Arc<ToolState>>,
    interrupt_state: State<'_, InterruptState>,
    text: String,
) -> Result<SteerAck, String> {
    let text = text.trim().to_string();
    if text.is_empty() {
        return Err("Nothing to steer with — the message is empty.".into());
    }
    let session_id = interrupt_state.current_session();
    if session_id == 0 || !interrupt_state.is_active() || interrupt_state.current().is_cancelled() {
        return Err("No agent run is in progress to steer.".into());
    }
    let id = tool_state.enqueue_steer(session_id, text);
    Ok(SteerAck { id, session_id })
}

// ---------------------------------------------------------------------------
// Direct tool dispatch (bypasses the orchestrator loop)
// ---------------------------------------------------------------------------

/// Execute a single tool call. Real-time progress is pushed over the
/// `agent://tool-event` event channel; the returned `ToolResult` is the
/// authoritative outcome. The circuit breaker token is handed to the tool so
/// sub-processes can be aborted mid-flight.
#[tauri::command]
pub async fn agent_execute_tool(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    interrupt_state: State<'_, InterruptState>,
    call: ToolCall,
) -> Result<ToolResult, String> {
    let ctx = tool_ctx(&app);
    dispatch(&ctx, &state, &call, interrupt_state.current()).await
}

/// Execute a batch of tool calls sequentially, returning results in order.
/// The orchestrator can fire multiple independent reads/writes in one trip.
#[tauri::command]
pub async fn agent_batch_execute(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    interrupt_state: State<'_, InterruptState>,
    calls: Vec<ToolCall>,
) -> Result<Vec<ToolResult>, String> {
    let ctx = tool_ctx(&app);
    let mut results = Vec::with_capacity(calls.len());
    for call in calls {
        results.push(dispatch(&ctx, &state, &call, interrupt_state.current()).await?);
    }
    Ok(results)
}

/// JSON schemas describing every tool, for orchestrator-side validation.
#[tauri::command]
pub async fn agent_tool_schemas() -> Result<HashMap<String, serde_json::Value>, String> {
    let mut schemas = HashMap::new();
    for (name, schema) in tool_schemas() {
        schemas.insert(name.to_string(), schema);
    }
    Ok(schemas)
}

/// Resolve a pending browser action emitted by a `browser_*` agent tool.
/// The webview listens for `agent://browser-action`, performs the action and
/// replies through this command with either a JSON result or an error string.
#[tauri::command]
pub async fn agent_browser_response(
    app: tauri::AppHandle,
    id: String,
    response: serde_json::Value,
    error: Option<String>,
) -> bool {
    let Some(state) = app.try_state::<Arc<ToolState>>() else {
        return false;
    };
    let outcome = match error {
        Some(message) if !message.trim().is_empty() => Err(message),
        _ => Ok(response),
    };
    state.browser.respond(&id, outcome)
}

/// Drop all cached MCP server connections (they respawn on demand).
#[tauri::command]
pub async fn agent_reset_mcp(state: State<'_, Arc<ToolState>>) -> Result<(), String> {
    state.mcp_servers.lock().await.clear();
    Ok(())
}

// ---------------------------------------------------------------------------
// Custom modes, workflows, skills & rules
// ---------------------------------------------------------------------------

/// List the custom agent modes available in the active workspace
/// (`.ai/modes/*.md`). The registry is refreshed on every call so editing a
/// mode file takes effect without restarting the app.
#[tauri::command]
pub async fn agent_modes(state: State<'_, Arc<ToolState>>) -> Result<Vec<Mode>, String> {
    let workspace = state.primary_workspace().await.unwrap_or_default();
    let mut modes = builtin_modes();
    modes.extend(sync_modes(&workspace));
    Ok(modes)
}

/// List the user-defined workflows available in the active workspace
/// (`.ai/workflows/*.md`) as a `/command` picker catalog.
#[tauri::command]
pub async fn agent_workflows(state: State<'_, Arc<ToolState>>) -> Result<Vec<Workflow>, String> {
    let workspace = state.primary_workspace().await.unwrap_or_default();
    Ok(load_workflows(&workspace))
}

/// Create or update a workflow from the in-app workflow editor.
#[tauri::command]
pub async fn agent_workflow_save(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    input: WorkflowInput,
) -> Result<Workflow, String> {
    let workspace = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    let workflow = save_workflow(&workspace, &input)?;
    let _ = app.emit(
        "agent://workflows-changed",
        json!({ "name": workflow.name, "action": "saved" }),
    );
    Ok(workflow)
}

/// Delete a user-created workflow from the active workspace.
#[tauri::command]
pub async fn agent_workflow_delete(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    name: String,
) -> Result<(), String> {
    let workspace = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    delete_workflow(&workspace, &name)?;
    let _ = app.emit(
        "agent://workflows-changed",
        json!({ "name": name, "action": "deleted" }),
    );
    Ok(())
}

/// List built-in subagents plus user-created AI workers (`.ai/workers/*.md`).
#[tauri::command]
pub async fn agent_workers(state: State<'_, Arc<ToolState>>) -> Result<Vec<Worker>, String> {
    let workspace = state.primary_workspace().await.unwrap_or_default();
    let mut workers = builtin_workers();
    workers.extend(sync_workers(&workspace));
    Ok(workers)
}

/// Create or update a user-created AI worker from the in-app worker editor.
#[tauri::command]
pub async fn agent_worker_save(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    input: WorkerInput,
) -> Result<Worker, String> {
    let workspace = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    let worker = save_worker(&workspace, &input)?;
    let _ = sync_workers(&workspace);
    let _ = app.emit(
        "agent://workers-changed",
        json!({ "name": worker.name, "action": "saved" }),
    );
    Ok(worker)
}

/// Delete a user-created AI worker from the active workspace.
#[tauri::command]
pub async fn agent_worker_delete(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    name: String,
) -> Result<(), String> {
    let workspace = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    delete_worker(&workspace, &name)?;
    let _ = sync_workers(&workspace);
    let _ = app.emit(
        "agent://workers-changed",
        json!({ "name": name, "action": "deleted" }),
    );
    Ok(())
}

/// Activate a workflow's tool allow-list for the current run scope so
/// `allowedTools:` enforcement applies to the invoking session.
#[tauri::command]
pub async fn workflow_enforce_tools(
    name: String,
    allowed_tools: Vec<String>,
) -> Result<(), String> {
    register_workflow_tools(&name, allowed_tools);
    Ok(())
}

/// (Re)scan the workspace for `.ai/skills`, `.ai/rules`, AGENTS.md, etc.
#[tauri::command]
pub async fn knowledge_scan(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    context_state: State<'_, ContextState>,
    knowledge_state: State<'_, Arc<KnowledgeState>>,
) -> Result<KnowledgeReport, String> {
    let ws = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    let config_dir = app_config_dir(&app);
    knowledge_state.scan(&ws, &config_dir)?;
    sync_knowledge(&context_state, &knowledge_state).await;
    Ok(knowledge_report(&knowledge_state))
}

/// Current knowledge snapshot (rules + all skills with active flags).
#[tauri::command]
pub async fn knowledge_report_cmd(
    knowledge_state: State<'_, Arc<KnowledgeState>>,
) -> Result<KnowledgeReport, String> {
    Ok(knowledge_report(&knowledge_state))
}

/// Toggle a skill in/out of the active context.
#[tauri::command]
pub async fn skill_set_active(
    app: AppHandle,
    knowledge_state: State<'_, Arc<KnowledgeState>>,
    context_state: State<'_, ContextState>,
    name: String,
    active: bool,
) -> Result<KnowledgeReport, String> {
    knowledge_state.set_active(&name, active)?;
    sync_knowledge(&context_state, &knowledge_state).await;
    let _ = app.emit("agent-knowledge", knowledge_report(&knowledge_state));
    let _ = app.emit("agent://skills-changed", ());
    Ok(knowledge_report(&knowledge_state))
}

/// Install a skill from a `.md` file or a folder containing `SKILL.md`.
/// `global` targets the user-global skills dir; otherwise the workspace's
/// `.ai/skills` is used. Rescans and returns the fresh report.
#[tauri::command]
pub async fn skill_install(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    context_state: State<'_, ContextState>,
    knowledge_state: State<'_, Arc<KnowledgeState>>,
    source: String,
    global: bool,
) -> Result<KnowledgeReport, String> {
    let ws = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    let config_dir = app_config_dir(&app);
    KnowledgeState::install(&ws, &config_dir, Path::new(&source), global)?;
    knowledge_state.scan(&ws, &config_dir)?;
    sync_knowledge(&context_state, &knowledge_state).await;
    let _ = app.emit("agent-knowledge", knowledge_report(&knowledge_state));
    let _ = app.emit("agent://skills-changed", ());
    Ok(knowledge_report(&knowledge_state))
}

/// Open a native picker for a skill — a `.md` file (`kind = "file"`) or a
/// folder containing `SKILL.md` (`kind = "folder"`) — then install it into
/// the workspace skills dir (`global = false`) or the user-global skills dir
/// (`global = true`) and rescan. Returns `None` when the dialog is cancelled.
#[tauri::command]
pub async fn skill_import_dialog(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    context_state: State<'_, ContextState>,
    knowledge_state: State<'_, Arc<KnowledgeState>>,
    kind: String,
    global: bool,
) -> Result<Option<KnowledgeReport>, String> {
    let picked = if kind == "folder" {
        app.dialog()
            .file()
            .set_title("Select a skill folder (must contain SKILL.md)")
            .blocking_pick_folder()
    } else {
        app.dialog()
            .file()
            .set_title("Select a skill file (.md)")
            .add_filter("Skill markdown", &["md"])
            .blocking_pick_file()
    };
    let Some(entry) = picked.and_then(|p| p.into_path().ok()) else {
        return Ok(None);
    };
    let source = entry.to_string_lossy().into_owned();
    let ws = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a project first")?;
    let config_dir = app_config_dir(&app);
    KnowledgeState::install(&ws, &config_dir, Path::new(&source), global)?;
    knowledge_state.scan(&ws, &config_dir)?;
    sync_knowledge(&context_state, &knowledge_state).await;
    let report = knowledge_report(&knowledge_state);
    let _ = app.emit("agent-knowledge", &report);
    let _ = app.emit("agent://skills-changed", ());
    Ok(Some(report))
}

/// Install a sample skill directly from a name + markdown body (Settings →
/// Skills → "Install sample skill"). Writes `<name>.md` into the workspace
/// skills dir (or the global dir when `global`), validates and rescans.
#[tauri::command]
pub async fn skill_install_sample(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    context_state: State<'_, ContextState>,
    knowledge_state: State<'_, Arc<KnowledgeState>>,
    name: String,
    content: String,
    global: bool,
) -> Result<KnowledgeReport, String> {
    let ws = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    let config_dir = app_config_dir(&app);
    knowledge_state.install_sample(&ws, &config_dir, &name, &content, global)?;
    knowledge_state.scan(&ws, &config_dir)?;
    sync_knowledge(&context_state, &knowledge_state).await;
    let report = knowledge_report(&knowledge_state);
    let _ = app.emit("agent-knowledge", &report);
    let _ = app.emit("agent://skills-changed", ());
    Ok(report)
}

/// Delete a skill (file or folder) from disk. Rescans and returns the report.
#[tauri::command]
pub async fn skill_uninstall(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    context_state: State<'_, ContextState>,
    knowledge_state: State<'_, Arc<KnowledgeState>>,
    name: String,
) -> Result<KnowledgeReport, String> {
    let ws = state
        .primary_workspace()
        .await
        .ok_or("No workspace set - open a workspace first")?;
    let config_dir = app_config_dir(&app);
    knowledge_state.uninstall(&name)?;
    knowledge_state.scan(&ws, &config_dir)?;
    sync_knowledge(&context_state, &knowledge_state).await;
    let _ = app.emit("agent-knowledge", knowledge_report(&knowledge_state));
    let _ = app.emit("agent://skills-changed", ());
    Ok(knowledge_report(&knowledge_state))
}

// ---------------------------------------------------------------------------
// Permissions
// ---------------------------------------------------------------------------

/// Complete a pending permission-approval request from the UI. The decision
/// selects the remembered scope: `allow_once`, `allow_session`,
/// `always_allow` or `deny` (anything else is treated as a deny).
#[tauri::command]
pub async fn agent_respond_permission(
    state: State<'_, Arc<ToolState>>,
    request_id: String,
    decision: String,
) -> Result<(), String> {
    let decision = match decision.as_str() {
        "allow_once" => PermissionDecision::AllowOnce,
        "allow_session" => PermissionDecision::AllowSession,
        "always_allow" => PermissionDecision::AlwaysAllow,
        _ => PermissionDecision::Deny,
    };
    let mut reqs = state.permission_requests.lock().await;
    if let Some(tx) = reqs.remove(&request_id) {
        let _ = tx.send(decision);
    }
    Ok(())
}

/// Complete a pending `ask_question` request from the UI (P1-9). The answer
/// (a preset choice or free text) is delivered to the blocked agent loop.
#[tauri::command]
pub async fn agent_respond_question(
    state: State<'_, Arc<ToolState>>,
    request_id: String,
    answer: String,
) -> Result<(), String> {
    let mut reqs = state.pending_questions.lock().await;
    if let Some(tx) = reqs.remove(&request_id) {
        let _ = tx.send(answer);
    }
    Ok(())
}

/// Complete a pending `<hitl_gate>` approval request from the UI. The verdict
/// (`approved = true/false`) is delivered to the blocked agent loop, which
/// either dispatches the queued tool-call batch or bounces the model toward a
/// safer alternative.
#[tauri::command]
pub async fn agent_respond_hitl(
    state: State<'_, Arc<ToolState>>,
    request_id: String,
    approved: bool,
) -> Result<(), String> {
    let mut reqs = state.pending_hitl.lock().await;
    let tx = reqs
        .remove(&request_id)
        .ok_or_else(|| "No pending approval request with that id".to_string())?;
    let _ = tx.send(crate::agent::HitlDecision { approve: approved });
    Ok(())
}

/// One tool-decision record from `{workspace}/.ai/audit.jsonl` (camelCase,
/// matching the `AuditEntry` type the frontend renders).
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AuditEntry {
    ts: u64,
    id: String,
    tool: String,
    summary: String,
    decision: String,
    #[serde(default)]
    started_at: Option<u64>,
    #[serde(default)]
    latency_ms: u64,
    #[serde(default)]
    success: Option<bool>,
    #[serde(default)]
    error: Option<String>,
}

/// Recent audit-log entries (`{workspace}/.ai/audit.jsonl`), newest first.
#[tauri::command]
pub async fn agent_audit_log(
    state: State<'_, Arc<ToolState>>,
    limit: Option<usize>,
) -> Result<Vec<AuditEntry>, String> {
    let ws = state.primary_workspace().await;
    let Some(ws) = ws else { return Ok(Vec::new()) };
    let path = ws.join(".ai/audit.jsonl");
    let text = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| format!("Failed to read the audit log: {e}"))?;
    let mut entries: Vec<AuditEntry> = text
        .lines()
        .rev()
        .filter_map(|l| serde_json::from_str(l.trim_end()).ok())
        .collect();
    let limit = limit.unwrap_or(100).clamp(1, 500);
    entries.truncate(limit);
    Ok(entries)
}

/// Effective policy snapshot for the UI (includes session-only YOLO flag and
/// per-session path grants).
#[tauri::command]
pub async fn agent_policy_snapshot(
    state: State<'_, Arc<ToolState>>,
) -> Result<PolicySnapshot, String> {
    let ws = state.primary_workspace().await;
    let mut snap = snapshot(ws.as_deref());
    snap.yolo = Some(state.yolo.load(std::sync::atomic::Ordering::SeqCst));
    snap.path_grants = state.path_grants.lock().unwrap().iter().cloned().collect();
    Ok(snap)
}

/// Toggle the YOLO sub-mode (Bionic §3.3): ROUTINE shell commands skip the
/// approval dialog; red-zone stays denied unconditionally. Session-only.
#[tauri::command]
pub async fn agent_set_yolo(state: State<'_, Arc<ToolState>>, on: bool) -> Result<(), String> {
    state.yolo.store(on, std::sync::atomic::Ordering::SeqCst);
    Ok(())
}

/// Persist the workspace policy from the policy editor. The injected
/// `__red_zone__` rule is dropped before writing (it is UI-read-only and is
/// re-injected on every load; `save_policy` would reject it outright).
#[tauri::command]
pub async fn agent_policy_save(
    state: State<'_, Arc<ToolState>>,
    default: String,
    rules: Vec<PolicyRule>,
    auto_approve: Option<std::collections::BTreeMap<String, bool>>,
) -> Result<(), String> {
    let ws = state.primary_workspace().await;
    let editable: Vec<PolicyRule> = rules
        .into_iter()
        .filter(|r| r.tool != "__red_zone__")
        .collect();
    save_policy_with_matrix(
        ws.as_deref(),
        &default,
        &editable,
        &auto_approve.unwrap_or_default(),
    )
}

/// Grant a per-session `{path, mode}` allowance for a path OUTSIDE the
/// workspace (Bionic §3.3). mode: "read" | "write". Session-only — never
/// persisted to disk.
#[tauri::command]
pub async fn agent_grant_path(
    state: State<'_, Arc<ToolState>>,
    path: String,
    mode: String,
) -> Result<(), String> {
    if mode != "read" && mode != "write" {
        return Err("mode must be \"read\" or \"write\".".into());
    }
    let p = PathBuf::from(path.trim());
    if !p.is_absolute() {
        return Err("path must be absolute.".into());
    }
    let mut grants = state.path_grants.lock().unwrap();
    grants.retain(|g| g.path != p);
    grants.push(PathGrant { path: p, mode });
    Ok(())
}

/// Revoke every grant covering `path` (exact match or descendant).
#[tauri::command]
pub async fn agent_revoke_path(
    state: State<'_, Arc<ToolState>>,
    path: String,
) -> Result<(), String> {
    let p = PathBuf::from(path.trim());
    let mut grants = state.path_grants.lock().unwrap();
    grants.retain(|g| g.path != p && !g.path.starts_with(&p));
    Ok(())
}

// ---------------------------------------------------------------------------
// Git checkpoints / named snapshots
// ---------------------------------------------------------------------------

/// A checkpoint commit shown by the revert UI (`agent_git_checkpoints_cmd`).
#[derive(serde::Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CheckpointInfo {
    hash: String,
    subject: String,
    relative: String,
    /// User-given name when this checkpoint was created with `name`,
    /// resolved from `.ai/checkpoints.json`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

/// A user-named snapshot (`.ai/checkpoints.json`), keyed by commit hash.
#[derive(serde::Serialize, serde::Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NamedCheckpoint {
    hash: String,
    name: String,
    time_ms: u64,
}

fn checkpoint_names_path(ws: &Path) -> PathBuf {
    ws.join(".ai").join("checkpoints.json")
}

/// Load the name registry (`{workspace}/.ai/checkpoints.json`).
async fn load_named_checkpoints(ws: &Path) -> Vec<NamedCheckpoint> {
    tokio::fs::read_to_string(checkpoint_names_path(ws))
        .await
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// Persist the name registry, creating `.ai` as needed.
async fn save_named_checkpoints(ws: &Path, list: &[NamedCheckpoint]) -> Result<(), String> {
    let dir = ws.join(".ai");
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("Failed to create {}: {e}", dir.display()))?;
    let text = serde_json::to_string_pretty(list).map_err(|e| e.to_string())?;
    tokio::fs::write(checkpoint_names_path(ws), text)
        .await
        .map_err(|e| e.to_string())
}

/// Full HEAD hash in `ws`, after a checkpoint commit wrote it. Best-effort:
/// anything that prevents git from answering yields `None` and the name is
/// simply not recorded.
async fn git_head_hash(ws: &Path) -> Option<String> {
    let mut cmd = tokio::process::Command::new("git");
    cmd.args(["rev-parse", "HEAD"])
        .current_dir(ws)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let out = cmd.output().await.ok()?;
    if !out.status.success() {
        return None;
    }
    let hash = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if hash.is_empty() {
        None
    } else {
        Some(hash)
    }
}

/// Create a git checkpoint commit directly from the UI (bypasses the agent
/// tool loop; safe, additive — `git add -A` + `git commit`). An optional
/// `name` records a friendly label for the snapshot in
/// `.ai/checkpoints.json` (backward-compatible: unnamed checkpoints are
/// simply not registered, and a name-record failure never fails the commit).
#[tauri::command]
pub async fn agent_git_checkpoint_cmd(
    state: State<'_, Arc<ToolState>>,
    interrupt_state: State<'_, InterruptState>,
    message: Option<String>,
    name: Option<String>,
) -> Result<ToolResult, String> {
    let result = git_checkpoint(&state, &interrupt_state.current(), message.as_deref()).await?;
    let label = name.map(|n| n.trim().to_string()).filter(|n| !n.is_empty());
    if result.success {
        if let Some(label) = label {
            if let Some(ws) = state.primary_workspace().await {
                if let Some(hash) = git_head_hash(&ws).await {
                    let mut list = load_named_checkpoints(&ws).await;
                    list.retain(|c| c.hash != hash);
                    list.push(NamedCheckpoint {
                        hash,
                        name: label,
                        time_ms: now_ms(),
                    });
                    if let Err(e) = save_named_checkpoints(&ws, &list).await {
                        crate::logging::warn(
                            None,
                            "checkpoint",
                            &format!("checkpoint created but name not persisted: {e}"),
                        );
                    }
                }
            }
        }
    }
    Ok(result)
}

/// List existing checkpoints (hash/subject/relative age/user name), newest
/// first, for the one-click revert UI.
#[tauri::command]
pub async fn agent_git_checkpoints_cmd(
    state: State<'_, Arc<ToolState>>,
    interrupt_state: State<'_, InterruptState>,
) -> Result<Vec<CheckpointInfo>, String> {
    let ws = state.primary_workspace().await;
    let names: HashMap<String, String> = match ws.as_deref() {
        Some(ws) => load_named_checkpoints(ws)
            .await
            .into_iter()
            .map(|c| (c.hash, c.name))
            .collect(),
        None => HashMap::new(),
    };
    let values = git_checkpoints(&state, &interrupt_state.current()).await?;
    Ok(values
        .into_iter()
        .map(|v| {
            let hash = v
                .get("hash")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let name = names.get(&hash).cloned();
            CheckpointInfo {
                hash,
                subject: v
                    .get("subject")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                relative: v
                    .get("relative")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name,
            }
        })
        .collect())
}

/// Browse user-named snapshots (`{workspace}/.ai/checkpoints.json`), newest
/// first. Unnamed git checkpoints are excluded (see `agent_git_checkpoints_cmd`
/// for the full list).
#[tauri::command]
pub async fn agent_checkpoint_names_cmd(
    state: State<'_, Arc<ToolState>>,
) -> Result<Vec<NamedCheckpoint>, String> {
    let mut list = match state.primary_workspace().await {
        Some(ws) => load_named_checkpoints(&ws).await,
        None => Vec::new(),
    };
    list.sort_by_key(|c| std::cmp::Reverse(c.time_ms));
    Ok(list)
}

/// Hard-reset to a checkpoint commit. Destructive by nature — the frontend
/// confirms before calling; the workspace policy's `git_revert` ask-rule does
/// not apply here because this is an explicit user action, not a model call.
#[tauri::command]
pub async fn agent_git_revert_cmd(
    state: State<'_, Arc<ToolState>>,
    interrupt_state: State<'_, InterruptState>,
    commit: Option<String>,
) -> Result<ToolResult, String> {
    git_revert(&state, &interrupt_state.current(), commit.as_deref()).await
}

// ---------------------------------------------------------------------------
// Proposed-edit review (Cursor/Claude-style chat + apply pipeline)
// ---------------------------------------------------------------------------

/// Every proposed-edit batch currently waiting on the user's review, for the
/// review pane (the "Review changes" panel).
#[tauri::command]
pub async fn agent_list_pending_edits(
    state: State<'_, Arc<ToolState>>,
) -> Result<Vec<PendingEditGroup>, String> {
    let mut groups: Vec<PendingEditGroup> = list_pending_edits(&state).into_values().collect();
    groups.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(groups)
}

/// Apply an approved edit batch (or only the selected edits within it):
/// conflict-check each file against its proposed snapshot, take a pre-apply
/// checkpoint, write, then unblock the proposing tool. Returns final statuses.
#[tauri::command]
pub async fn agent_apply_edits(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    group_id: String,
    edit_ids: Option<Vec<String>>,
) -> Result<Vec<FileEdit>, String> {
    let ctx = tool_ctx(&app);
    apply_edits(&ctx, &state, &group_id, &edit_ids.unwrap_or_default()).await
}

/// Reject an edit batch (or selected edits) and unblock the proposing tool so
/// it can self-correct.
#[tauri::command]
pub async fn agent_reject_edits(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    group_id: String,
    edit_ids: Option<Vec<String>>,
    reason: Option<String>,
) -> Result<Vec<FileEdit>, String> {
    let ctx = tool_ctx(&app);
    reject_edits(
        &state,
        &ctx,
        &group_id,
        &edit_ids.unwrap_or_default(),
        reason,
    )
    .await
}

/// Resolve conflict-status edits in one group: `overwrite=true` force-writes
/// the proposed content (checkpointed like a normal apply); `overwrite=false`
/// ("reload from disk") keeps the on-disk file and rejects the proposal so the
/// model re-proposes against the current content.
#[tauri::command]
pub async fn agent_resolve_edit_conflict(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    group_id: String,
    overwrite: bool,
    edit_ids: Option<Vec<String>>,
) -> Result<Vec<FileEdit>, String> {
    let ctx = tool_ctx(&app);
    resolve_conflict_edits(
        &ctx,
        &state,
        &group_id,
        overwrite,
        &edit_ids.unwrap_or_default(),
    )
    .await
}

/// Apply individual hunks of a proposed edit (D7). `editIds` and `hunkIds`
/// narrow the selection; empty lists mean every eligible hunk of the group.
/// `overwrite=true` force-applies hunks whose context drifted on disk (each
/// write is still checkpointed first). Emits `agent://edit-hunk-decided` and
/// `agent://file-changed`; the group's decision channel only resolves once no
/// hunk remains Pending/Conflict.
#[tauri::command]
pub async fn agent_apply_edit_hunks(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    group_id: String,
    edit_ids: Option<Vec<String>>,
    hunk_ids: Option<Vec<String>>,
    overwrite: Option<bool>,
) -> Result<Vec<FileEdit>, String> {
    let ctx = tool_ctx(&app);
    apply_edit_hunks(
        &ctx,
        &state,
        &group_id,
        &edit_ids.unwrap_or_default(),
        &hunk_ids.unwrap_or_default(),
        overwrite.unwrap_or(false),
    )
    .await
}

/// Reject individual hunks of a proposed edit (D7). Stable hunk ids are
/// persisted to `{config_dir}/edit-hunk-decisions.json` (TTL-pruned), so the
/// same hunk is auto-marked Rejected and skipped if a later run proposes it
/// again. Emits `agent://edit-hunk-decided`.
#[tauri::command]
pub async fn agent_reject_edit_hunks(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    group_id: String,
    edit_ids: Option<Vec<String>>,
    hunk_ids: Option<Vec<String>>,
    reason: Option<String>,
) -> Result<Vec<FileEdit>, String> {
    let ctx = tool_ctx(&app);
    reject_edit_hunks(
        &ctx,
        &state,
        &group_id,
        &edit_ids.unwrap_or_default(),
        &hunk_ids.unwrap_or_default(),
        reason,
    )
    .await
}

/// Run the post-edit verify harness on demand (`.ai/verify.json` or a
/// per-language default) for the given files, emitting `agent://verify-result`.
#[tauri::command]
pub async fn agent_run_verify(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    files: Option<Vec<String>>,
) -> Result<crate::agent::verify::VerifyRun, String> {
    let workspace = state
        .primary_workspace()
        .await
        .ok_or_else(|| "No workspace set".to_string())?;
    let files = files.unwrap_or_default();
    let run = crate::agent::verify::run(&workspace, &files, Some(&state.lsp))
        .await
        .ok_or_else(|| {
            "Nothing to verify (no .ai/verify.json and no matching default check)".to_string()
        })?;
    let _ = app.emit(
        "agent://verify-result",
        crate::agent::VerifyResultEvent {
            session_id: state.session_id.load(std::sync::atomic::Ordering::SeqCst),
            ok: run.ok,
            command: run.command.clone(),
            exit_code: run.exit_code,
            output: run.report.clone(),
            timestamp_ms: crate::agent::now_ms(),
        },
    );
    Ok(run)
}

/// Pre-apply file snapshots taken during the session (`checkpoint_restore` can
/// roll a file back), newest first.
#[tauri::command]
pub async fn agent_checkpoint_list(
    state: State<'_, Arc<ToolState>>,
) -> Result<Vec<FileCheckpoint>, String> {
    Ok(list_checkpoints(&state))
}

/// Restore one or more files from their pre-apply snapshots (per file or batch).
#[tauri::command]
pub async fn agent_checkpoint_restore(
    app: AppHandle,
    state: State<'_, Arc<ToolState>>,
    ids: Option<Vec<String>>,
) -> Result<usize, String> {
    let ctx = tool_ctx(&app);
    restore_checkpoints(&ctx, &state, &ids.unwrap_or_default()).await
}
