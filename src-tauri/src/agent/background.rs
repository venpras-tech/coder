//! Background agent tasks (P2-12).
//!
//! Background tasks run the same agent loop as foreground tasks but with
//! independent cancellation tokens and lifecycle tracking. Token/step/tool
//! events flow through the same channels as foreground tasks (the frontend
//! filters by `sessionId` to keep background turns separate from the chat).

use super::ToolContext;
use crossbeam_channel::Sender;

use super::context::ContextMessage;
use super::interrupt::InterruptState;
use super::jobs::{JobKind, JobRegistry, JobStatus};
use super::orchestrator::{run_agent_loop_pool, AgentTaskRequest};
use super::{BackgroundTaskEvent, ToolState};
use crate::engine::{EnginePool, WorkerEvent};
use crate::logging;
use crate::remote::ProviderRegistry;

/// Emit a background lifecycle event to both the UI and the loopback SSE feed.
fn emit_task_event(app: &ToolContext, state: &ToolState, event: BackgroundTaskEvent) {
    let session_id = event.session_id;
    if let Ok(mut value) = serde_json::to_value(&event) {
        if let Some(obj) = value.as_object_mut() {
            obj.insert("type".into(), serde_json::json!("background"));
        }
        state.push_api_event(session_id, value);
    }
    // Close `/v1/agent/sessions/{id}/stream` for finished background runs too;
    // otherwise headless clients wait for the idle timeout after the work is
    // already over.
    if matches!(event.status.as_str(), "completed" | "error" | "aborted") {
        state.push_api_event(
            session_id,
            serde_json::json!({
                "type": "session",
                "status": event.status,
                "sessionId": session_id,
            }),
        );
    }
    app.emit("agent://bg-task-event", event);
}

/// Start a background agent task. The task runs on a dedicated native thread
/// with its own cancellation token, completely independent of the foreground
/// interrupt state. Returns the session id. `role_registry` is an optional
/// provider snapshot for runtime role routing (same as foreground tasks).
pub fn start_background_task(
    pool: std::sync::Arc<EnginePool>,
    tool_state: &std::sync::Arc<ToolState>,
    app: &ToolContext,
    jobs: &JobRegistry,
    interrupt_state: &InterruptState,
    tx: &Sender<WorkerEvent>,
    request: &AgentTaskRequest,
    context_messages: &[ContextMessage],
    context_budget: usize,
    role_registry: Option<ProviderRegistry>,
    tokenizer: Option<tokenizers::Tokenizer>,
) -> Result<u64, String> {
    let session_id = interrupt_state.next_session();
    let job = jobs.register(session_id, JobKind::Background);
    let job_payload = tool_state.push_job_event(&job, false);
    app.emit("agent://job-updated", job_payload);
    let label: String = request.prompt.chars().take(48).collect();

    let (task_id, cancel) = tool_state
        .background_tasks
        .register(session_id, label.clone());
    tool_state.background_output.bind(&task_id, session_id);
    tool_state
        .background_output
        .record(session_id, &format!("started: {}", label));

    logging::info(
        Some(session_id),
        "llm.request",
        &format!(
            "background task bg-{} · {} chars · max_steps={}",
            &task_id[3..],
            request.prompt.chars().count(),
            request.max_steps.unwrap_or(6),
        ),
    );

    let app_clone = app.clone();
    let tool_state_arc = std::sync::Arc::clone(tool_state);
    let context_snapshot = context_messages.to_vec();
    let request_clone = request.clone();
    let bg_task_id = task_id.clone();
    let tx_clone = tx.clone();
    let jobs_for_thread = jobs.clone();

    // Emit "started" immediately.
    emit_task_event(
        &app_clone,
        tool_state,
        BackgroundTaskEvent {
            task_id: task_id.clone(),
            session_id,
            label: label.clone(),
            status: "started".into(),
            detail: None,
        },
    );

    std::thread::spawn(move || {
        let result = run_agent_loop_pool(
            &pool,
            &tool_state_arc,
            &app_clone,
            &cancel,
            &tx_clone,
            session_id,
            &context_snapshot,
            &request_clone,
            context_budget,
            role_registry,
            tokenizer,
        );

        match result {
            Ok(outcome) => {
                let _ = tx_clone.send(WorkerEvent::Done {
                    session_id,
                    done: outcome.done,
                });
                tool_state_arc
                    .background_output
                    .record(session_id, "completed");
                tool_state_arc
                    .background_tasks
                    .finish(&bg_task_id, "completed", None);
                if jobs_for_thread.update(&job.job_id, JobStatus::Completed, None) {
                    let updated = jobs_for_thread.get(&job.job_id).unwrap_or(job.clone());
                    let payload = tool_state_arc.push_job_event(&updated, false);
                    app_clone.emit("agent://job-updated", payload);
                }
                emit_task_event(
                    &app_clone,
                    &tool_state_arc,
                    BackgroundTaskEvent {
                        task_id: bg_task_id,
                        session_id,
                        label,
                        status: "completed".into(),
                        detail: None,
                    },
                );
            }
            Err(message) => {
                let _ = tx_clone.send(WorkerEvent::Error {
                    session_id,
                    message: message.clone(),
                });
                tool_state_arc
                    .background_output
                    .record(session_id, &format!("error: {message}"));
                tool_state_arc
                    .background_tasks
                    .finish(&bg_task_id, "error", Some(message.clone()));
                if jobs_for_thread.update(&job.job_id, JobStatus::Error, Some(message.clone())) {
                    let updated = jobs_for_thread.get(&job.job_id).unwrap_or(job.clone());
                    let payload = tool_state_arc.push_job_event(&updated, false);
                    app_clone.emit("agent://job-updated", payload);
                }
                emit_task_event(
                    &app_clone,
                    &tool_state_arc,
                    BackgroundTaskEvent {
                        task_id: bg_task_id,
                        session_id,
                        label,
                        status: "error".into(),
                        detail: Some(message),
                    },
                );
            }
        }
    });

    Ok(session_id)
}
