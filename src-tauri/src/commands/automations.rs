use crate::automations::{
    launch, Automation, AutomationState, AutomationTrigger, EVENT_AUTOMATION,
};
use serde_json::{json, Value};
use std::sync::Arc;
use tauri::{AppHandle, Emitter, Listener, Manager, State};

#[tauri::command]
pub fn automation_list(state: State<'_, Arc<AutomationState>>) -> Result<Vec<Automation>, String> {
    Ok(state.list())
}

#[tauri::command]
pub fn automation_save(
    automation: Automation,
    state: State<'_, Arc<AutomationState>>,
) -> Result<Automation, String> {
    state.upsert(automation)
}

#[tauri::command]
pub fn automation_delete(
    id: String,
    state: State<'_, Arc<AutomationState>>,
) -> Result<bool, String> {
    Ok(state.delete(&id))
}

#[tauri::command]
pub fn automation_set_enabled(
    id: String,
    enabled: bool,
    state: State<'_, Arc<AutomationState>>,
) -> Result<Option<Automation>, String> {
    Ok(state.set_enabled(&id, enabled))
}

#[tauri::command]
pub fn automation_run_now(
    id: String,
    app: AppHandle,
    state: State<'_, Arc<AutomationState>>,
) -> Result<bool, String> {
    let automation = state
        .begin(&id)
        .ok_or_else(|| format!("Automation not found or already running: {id}"))?;
    launch(app, Arc::clone(state.inner()), automation);
    Ok(true)
}

#[tauri::command]
pub fn automation_mark_read(
    id: String,
    state: State<'_, Arc<AutomationState>>,
) -> Result<bool, String> {
    Ok(state.mark_read(&id))
}

#[tauri::command]
pub fn automation_mark_all_read(state: State<'_, Arc<AutomationState>>) -> Result<usize, String> {
    Ok(state.mark_all_read())
}

fn fire_event(app: &AppHandle, state: &Arc<AutomationState>, name: &str) -> usize {
    let matching = state.matching_event(name);
    let count = matching.len();
    for automation in matching {
        launch(app.clone(), Arc::clone(state), automation);
    }
    count
}

#[tauri::command]
pub fn automation_fire_event(
    name: String,
    app: AppHandle,
    state: State<'_, Arc<AutomationState>>,
) -> Result<usize, String> {
    let count = fire_event(&app, state.inner(), &name);
    let _ = app.emit(
        EVENT_AUTOMATION,
        json!({ "id": "", "name": name, "status": "event", "detail": format!("{count} automation(s) triggered"), "exitCode": null, "output": "", "at": chrono::Local::now().timestamp() }),
    );
    Ok(count)
}

fn event_segment(value: &str) -> String {
    let mut out: String = value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect();
    out.shrink_to_fit();
    out
}

fn event_names(event: &str, payload: &str) -> Vec<String> {
    let value = serde_json::from_str::<Value>(payload).unwrap_or(Value::Null);
    match event {
        "agent://tool-event" => {
            let status = value.get("status").and_then(Value::as_str).unwrap_or("");
            let tool = value.get("tool").and_then(Value::as_str).unwrap_or("");
            let mut names = Vec::new();
            if status.is_empty() {
                return names;
            }
            names.push(format!("agent.tool.{status}"));
            if !tool.is_empty() {
                let tool = event_segment(tool);
                names.push(format!("agent.tool.{tool}.{status}"));
                if tool == "call_mcp_tool" {
                    names.push(format!("mcp.tool.{status}"));
                    if let Some(summary) = value.get("summary").and_then(Value::as_str) {
                        if let Some(mcp_tool) = summary.split('`').nth(1) {
                            if !mcp_tool.is_empty() {
                                names.push(format!("mcp.{}.{}", event_segment(mcp_tool), status));
                            }
                        }
                    }
                }
            }
            names
        }
        "inference-done" => vec!["agent.done".to_string()],
        "inference-error" => vec!["agent.error".to_string()],
        "agent://step" => vec!["agent.step".to_string()],
        "agent://subtask" => vec!["agent.subtask".to_string()],
        "workspace://file-changed" => vec!["workspace.changed".to_string()],
        // Never re-fire automation results: a prompt automation that emits its
        // own tool events could otherwise trigger another event automation.
        _ => Vec::new(),
    }
}

/// Wire selected native lifecycle/tool events into `event` automations.
///
/// These are opt-in: nothing is launched unless an enabled automation has an
/// exactly matching event name. The manual `automation_fire_event` command
/// remains available for arbitrary/plugin-sourced events.
pub fn wire_event_producers(app: AppHandle) {
    let Some(state) = app
        .try_state::<Arc<AutomationState>>()
        .map(|s| Arc::clone(s.inner()))
    else {
        return;
    };
    for event in [
        "agent://tool-event",
        "inference-done",
        "inference-error",
        "agent://step",
        "agent://subtask",
        "workspace://file-changed",
    ] {
        let listener = app.clone();
        let handler_app = app.clone();
        let state = Arc::clone(&state);
        listener.listen(event, move |e| {
            for name in event_names(event, e.payload()) {
                fire_event(&handler_app, &state, &name);
            }
        });
    }
}

#[tauri::command]
pub fn automation_status(state: State<'_, Arc<AutomationState>>) -> Result<Value, String> {
    let items = state.list();
    let total = items.len();
    let enabled = items.iter().filter(|a| a.enabled).count();
    let unread = items.iter().filter(|a| a.unread).count();
    let failed = items
        .iter()
        .filter(|a| a.last_status == "failed" || a.last_status == "paused")
        .count();
    Ok(json!({
        "total": total,
        "enabled": enabled,
        "unread": unread,
        "needsAttention": failed,
        "nextRunAt": items.iter().filter_map(|a| a.next_run_at).min(),
    }))
}

#[tauri::command]
pub fn automation_preview_next_run(trigger: AutomationTrigger) -> Result<Option<i64>, String> {
    Ok(crate::automations::next_run(&trigger, chrono::Local::now()))
}

#[cfg(test)]
mod tests {
    use super::event_names;

    #[test]
    fn tool_events_map_to_lifecycle_and_mcp_names() {
        let names = event_names(
            "agent://tool-event",
            r#"{"tool":"call_mcp_tool","status":"done","summary":"Calling MCP tool `filesystem__list_directory`…"}"#,
        );
        assert!(names.iter().any(|n| n == "mcp.tool.done"));
        assert!(names
            .iter()
            .any(|n| n == "mcp.filesystem__list_directory.done"));
        assert!(names.iter().any(|n| n == "agent.tool.done"));
    }

    #[test]
    fn lifecycle_events_map_and_automation_events_are_ignored() {
        assert_eq!(event_names("inference-done", "null"), vec!["agent.done"]);
        assert_eq!(event_names("agent://step", "{}"), vec!["agent.step"]);
        assert!(event_names("automation://event", "{}").is_empty());
    }
}
