//! Context eviction-queue control (`ContextState`/`agent::context`): token
//! budget reporting, system-prompt and file-buffer pinning, and appending
//! evictable conversation turns. Moved out of `main.rs`.

use tauri::State;

use crate::agent::context::UsageReport;
use crate::agent::registry::{
    tool_catalog_markdown_minimal, AGENT_CATALOG_TOOL_NAMES, PLAN_TOOL_NAMES,
    READ_ONLY_TOOL_NAMES,
};
use crate::ContextState;

/// Build the pinned system prompt with a token-cheap, mode-aware tool catalog.
///
/// The full registry has >100 tools with long argument prose; inlining all of
/// it costs thousands of prefill tokens on every turn (seconds to minutes on a
/// CPU-only host). We advertise the everyday core only and let `tool_search`
/// surface the rest with full schemas on demand.
pub(crate) fn with_tool_catalog(content: &str, profile: Option<&str>) -> String {
    let base = content.trim();
    let names: &[&str] = match profile.map(str::trim) {
        Some("none") => &[],
        Some("ask") => READ_ONLY_TOOL_NAMES,
        Some("plan") => PLAN_TOOL_NAMES,
        _ => AGENT_CATALOG_TOOL_NAMES,
    };
    let catalog = if names.is_empty() {
        String::new()
    } else {
        tool_catalog_markdown_minimal(names)
    };
    match (base.is_empty(), catalog.is_empty()) {
        (true, _) => catalog,
        (_, true) => base.to_string(),
        _ => format!("{base}\n\n{catalog}"),
    }
}

/// Current token-budget report (total, limit, 80% threshold, evictions).
#[tauri::command]
pub async fn context_status(state: State<'_, ContextState>) -> Result<UsageReport, String> {
    Ok(state.inner.lock().await.usage())
}

/// Pin (or replace) the system prompt; it is never evicted.
/// `include_tools` controls whether the live tool catalog is appended.
/// `catalog_profile` selects the catalog breadth: `ask` (read-only),
/// `plan` (read + plan writers), `agent`/unset (core coding tools), or `none`
/// (no catalog at all, e.g. plain chat). All omitted tools remain callable and
/// discoverable through `tool_search`.
#[tauri::command]
pub async fn context_set_system_prompt(
    state: State<'_, ContextState>,
    content: String,
    include_tools: Option<bool>,
    catalog_profile: Option<String>,
) -> Result<UsageReport, String> {
    let mut inner = state.inner.lock().await;
    let prompt = if include_tools.unwrap_or(true) {
        with_tool_catalog(&content, catalog_profile.as_deref())
    } else {
        content.trim().to_string()
    };
    inner.set_system_prompt(prompt);
    Ok(inner.usage())
}

/// Pin (or replace) the active-file context buffer; it is never evicted.
#[tauri::command]
pub async fn context_set_file_buffer(
    state: State<'_, ContextState>,
    content: String,
) -> Result<UsageReport, String> {
    let mut inner = state.inner.lock().await;
    inner.set_file_buffer(content);
    Ok(inner.usage())
}

/// Pin an editor code selection with its location; it stays in context like
/// the file buffer and survives sliding-window eviction. Re-pinning with the
/// same path replaces the previous selection slot. Returns the updated report.
#[tauri::command]
pub async fn context_set_selection(
    state: State<'_, ContextState>,
    path: String,
    start_line: Option<u64>,
    end_line: Option<u64>,
    content: String,
) -> Result<UsageReport, String> {
    let mut inner = state.inner.lock().await;
    let range = match (start_line, end_line) {
        (Some(s), Some(e)) if e > s => format!(":{s}-{e}"),
        (Some(s), None) => format!(":{s}"),
        _ => String::new(),
    };
    let labeled = format!("### {path}{range}\n{content}");
    inner.upsert_pinned("selection", labeled);
    Ok(inner.usage())
}

/// Append an evictable conversation turn; auto-triggers sliding-window
/// truncation when usage crosses 80% of the model's context limit.
#[tauri::command]
pub async fn context_push_turn(
    state: State<'_, ContextState>,
    role: String,
    content: String,
) -> Result<UsageReport, String> {
    let mut inner = state.inner.lock().await;
    Ok(inner.push(&role, content))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::prompt::DEFAULT_AGENT_SYSTEM;

    #[test]
    fn default_system_prompt_includes_live_tool_catalog() {
        let prompt = with_tool_catalog(DEFAULT_AGENT_SYSTEM, Some("agent"));
        assert!(prompt.contains("`list_dir`"));
        assert!(prompt.contains("`list_files`"));
        assert!(prompt.contains("`write_file`"));
        assert!(prompt.contains("<execute_tool>"));
        assert!(prompt.contains("`tool_search`"));
    }

    #[test]
    fn ask_profile_omits_mutating_tools() {
        let prompt = with_tool_catalog(DEFAULT_AGENT_SYSTEM, Some("ask"));
        assert!(prompt.contains("`read_file_range`"));
        assert!(!prompt.contains("`write_file`"));
        assert!(!prompt.contains("`execute_terminal_command`"));
    }

    #[test]
    fn none_profile_appends_no_catalog() {
        let prompt = with_tool_catalog(DEFAULT_AGENT_SYSTEM, Some("none"));
        assert!(!prompt.contains("## Available tools"));
    }
}
