use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Duration;

use sha2::{Digest, Sha256};

use super::tools;
use super::{
    now_ms, EditBatchEvent, EditDecision, EditHunk, EditHunkDecisionEvent, EditStatus,
    FileChangedEvent, FileCheckpoint, FileEdit, PendingEditGroup, ToolContext, ToolResult,
    ToolState,
};

/// Number of seconds a file-edit tool call waits for the user's review
/// (Apply / Reject) before timing out and reporting failure to the model.
const EDIT_REVIEW_TIMEOUT_SECS: u64 = 600;

/// Persisted hunk verdicts (D7). Only rejected ids are stored; pending diffs
/// are never replayed on startup. Entries expire after `ttl_ms` so a file that
/// has since been rewritten does not stay "rejected" forever.
const HUNK_DECISION_FILE: &str = "edit-hunk-decisions.json";
const HUNK_DECISION_VERSION: u32 = 1;
const HUNK_DECISION_TTL_MS: u64 = 30 * 24 * 60 * 60 * 1000;

/// Deserialized body of one proposed edit: exactly one of `patch`,
/// `search`+`replace`, or `full_content` drives the change.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FileEditSpec {
    /// Workspace-relative or absolute path.
    pub path: String,
    #[serde(default)]
    pub line_start: Option<u64>,
    #[serde(default)]
    pub line_end: Option<u64>,
    #[serde(default)]
    pub patch: Option<String>,
    #[serde(default)]
    pub search: Option<String>,
    #[serde(default)]
    pub replace: Option<String>,
    #[serde(default)]
    pub full_content: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
}

/// Canonicalize `raw` against `root`. Relative paths must stay inside the
/// workspace; absolute paths pass through unchanged (they were already vetted
/// by the policy layer before the edit was proposed).
pub fn resolve_path(root: &Path, raw: &str) -> Result<PathBuf, String> {
    let p = PathBuf::from(raw);
    let absolute = p.is_absolute();
    let candidate = if absolute { p.clone() } else { root.join(&p) };
    let root_canon = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());

    let mut ancestor = candidate.as_path();
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    loop {
        match std::fs::canonicalize(ancestor) {
            Ok(c) => {
                let mut out = c;
                for seg in missing.iter().rev() {
                    out.push(seg);
                }
                if absolute {
                    return Ok(out);
                }
                if out.starts_with(&root_canon) {
                    return Ok(out);
                }
                return Err(format!(
                    "Path escapes the workspace `{}`: `{raw}`",
                    root_canon.display()
                ));
            }
            Err(_) => match ancestor.file_name() {
                Some(name) => {
                    missing.push(name.to_os_string());
                    match ancestor.parent() {
                        Some(parent) if parent.as_os_str().is_empty() => {
                            return Err(format!("Cannot resolve path `{raw}`"));
                        }
                        Some(parent) => ancestor = parent,
                        None => return Err(format!("Cannot resolve path `{raw}`")),
                    }
                }
                None => return Err(format!("Cannot resolve path `{raw}`")),
            },
        }
    }
}

/// Workspace-relative display path (forward slashes), falling back to the
/// absolute path for anything outside the workspace.
pub fn rel_path(root: Option<&Path>, path: &Path) -> String {
    match root.and_then(|r| path.strip_prefix(r).ok()) {
        Some(rel) => rel.to_string_lossy().replace('\\', "/"),
        None => path.to_string_lossy().replace('\\', "/"),
    }
}

/// sha256 of a file's text content, for conflict detection.
pub fn file_hash(content: &str) -> String {
    let mut h = Sha256::new();
    h.update(content.as_bytes());
    format!("{:x}", h.finalize())
}

fn default_decision_version() -> u32 {
    HUNK_DECISION_VERSION
}

fn default_decision_ttl_ms() -> u64 {
    HUNK_DECISION_TTL_MS
}

/// One persisted rejected-hunk verdict. No file contents or diffs are stored.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RejectedHunkEntry {
    pub hunk_id: String,
    pub rejected_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Versioned, TTL-bounded verdict file at `{config_dir}/edit-hunk-decisions.json`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EditHunkDecisionFile {
    #[serde(default = "default_decision_version")]
    pub version: u32,
    #[serde(default = "default_decision_ttl_ms")]
    pub ttl_ms: u64,
    #[serde(default)]
    pub entries: Vec<RejectedHunkEntry>,
}

/// Path of the persisted hunk-decision file for this app config directory.
pub fn hunk_decision_path(config_dir: &Path) -> PathBuf {
    config_dir.join(HUNK_DECISION_FILE)
}

/// Read (and TTL-prune) persisted hunk decisions. Corrupt or unknown-version
/// files are treated as empty so a damaged store can never block editing.
pub fn read_hunk_decisions(config_dir: &Path) -> EditHunkDecisionFile {
    let default = EditHunkDecisionFile {
        version: HUNK_DECISION_VERSION,
        ttl_ms: HUNK_DECISION_TTL_MS,
        entries: Vec::new(),
    };
    let Ok(text) = std::fs::read_to_string(hunk_decision_path(config_dir)) else {
        return default;
    };
    let Ok(mut file) = serde_json::from_str::<EditHunkDecisionFile>(&text) else {
        return default;
    };
    if file.version != HUNK_DECISION_VERSION {
        return default;
    }
    if file.ttl_ms == 0 {
        file.ttl_ms = HUNK_DECISION_TTL_MS;
    }
    let now = now_ms();
    file.entries
        .retain(|e| now.saturating_sub(e.rejected_at_ms) < file.ttl_ms);
    file
}

/// Sorted rejected hunk ids, exposed for tests and diagnostics.
pub fn read_rejected_hunk_ids(config_dir: &Path) -> Vec<String> {
    let mut ids: Vec<String> = read_hunk_decisions(config_dir)
        .entries
        .into_iter()
        .map(|e| e.hunk_id)
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

/// Whether one stable hunk id is currently persisted as rejected.
pub fn is_hunk_rejected(config_dir: &Path, hunk_id: &str) -> bool {
    read_hunk_decisions(config_dir)
        .entries
        .iter()
        .any(|e| e.hunk_id == hunk_id)
}

fn write_hunk_decisions(config_dir: &Path, file: &EditHunkDecisionFile) -> Result<(), String> {
    std::fs::create_dir_all(config_dir)
        .map_err(|e| format!("Could not create `{}`: {e}", config_dir.display()))?;
    let text = serde_json::to_string_pretty(file).map_err(|e| e.to_string())?;
    std::fs::write(hunk_decision_path(config_dir), text)
        .map_err(|e| format!("Could not write hunk decisions: {e}"))
}

/// Persist newly rejected hunk ids. Already-recorded ids are left untouched so
/// an auto-skip at proposal time never moves the original rejection timestamp.
fn record_rejected_hunks(app: &ToolContext, hunks: &[EditHunk]) {
    let new: Vec<&EditHunk> = hunks
        .iter()
        .filter(|h| h.status == EditStatus::Rejected && !h.id.is_empty())
        .collect();
    if new.is_empty() {
        return;
    }
    let mut file = read_hunk_decisions(&app.config_dir);
    let known: HashSet<String> = file.entries.iter().map(|e| e.hunk_id.clone()).collect();
    let now = now_ms();
    for h in new {
        if known.contains(&h.id) {
            continue;
        }
        file.entries.push(RejectedHunkEntry {
            hunk_id: h.id.clone(),
            rejected_at_ms: now,
            reason: h.reason.clone(),
        });
    }
    // Bound the store; the oldest verdicts are the least likely to matter.
    const MAX_ENTRIES: usize = 1000;
    if file.entries.len() > MAX_ENTRIES {
        let excess = file.entries.len() - MAX_ENTRIES;
        file.entries.drain(0..excess);
    }
    if let Err(e) = write_hunk_decisions(&app.config_dir, &file) {
        crate::logging::warn(None, "edit.hunks", &e);
    }
}

fn hash_field(hash: &mut Sha256, field: &str) {
    hash.update((field.len() as u64).to_be_bytes());
    hash.update(field.as_bytes());
}

/// Content-addressed hunk id: normalized path + full pre-edit content hash +
/// `@@` header + hunk body. No process counters, so a fresh `ToolState` (or a
/// restarted app) computes exactly the same id for the same proposed hunk.
pub fn stable_hunk_id(path: &str, before: &str, hunk: &tools::DiffHunk) -> String {
    let mut hash = Sha256::new();
    hash_field(&mut hash, &path.replace('\\', "/"));
    hash_field(&mut hash, &file_hash(before));
    hash_field(&mut hash, hunk.header.trim_end_matches('\r'));
    let body = hunk
        .lines
        .iter()
        .map(|l| l.trim_end_matches('\r'))
        .collect::<Vec<_>>()
        .join("\n");
    hash_field(&mut hash, &body);
    let digest = format!("{:x}", hash.finalize());
    format!("h-{}", &digest[..20])
}

/// Turn parsed diff hunks into review entries, auto-marking ids that were
/// rejected by an earlier proposal.
fn build_edit_hunks(
    edit_id: &str,
    path: &str,
    before: &str,
    diff: &str,
    rejected: &HashSet<String>,
) -> Result<Vec<EditHunk>, String> {
    let parsed = tools::split_unified_diff_hunks(diff)?;
    let mut out = Vec::with_capacity(parsed.len());
    for hunk in parsed {
        let id = stable_hunk_id(path, before, &hunk);
        let was_rejected = rejected.contains(&id);
        out.push(EditHunk {
            id,
            edit_id: edit_id.to_string(),
            header: hunk.header.clone(),
            old_start: hunk.old_start as u64,
            new_start: hunk.new_start as u64,
            old_lines: hunk.old_lines as u64,
            new_lines: hunk.new_lines as u64,
            diff: hunk.fragment(),
            status: if was_rejected {
                EditStatus::Rejected
            } else {
                EditStatus::Pending
            },
            error: None,
            reason: if was_rejected {
                Some("Previously rejected hunk — skipped on this proposal".into())
            } else {
                None
            },
        });
    }
    Ok(out)
}

/// Emit the hunk-level verdict event. The group-level events keep their old
/// payloads, so existing UI code does not need to change.
fn emit_hunk_decisions(app: &ToolContext, session_id: u64, group_id: &str, edit: &FileEdit) {
    if edit.hunks.is_empty() {
        return;
    }
    let _ = app.emit(
        "agent://edit-hunk-decided",
        EditHunkDecisionEvent {
            session_id,
            group_id: group_id.to_string(),
            edit_id: edit.id.clone(),
            hunks: edit.hunks.clone(),
            timestamp_ms: now_ms(),
        },
    );
}

/// Unified diff of before -> after; `None` when there is no change.
pub fn compute_unified_diff(before: &str, after: &str) -> Option<String> {
    if before == after {
        return None;
    }
    let d = similar::TextDiff::from_lines(before, after);
    Some(d.unified_diff().header("before", "after").to_string())
}

/// Snapshot path for a checkpoint id: `{workspace}/.ai/undo/<id>.snap`.
pub fn snapshot_path(root: &Path, id: &str) -> PathBuf {
    root.join(".ai").join("undo").join(format!("{id}.snap"))
}

/// Compute what the file should contain after applying `spec`, without writing.
pub fn content_to_apply(original: &str, spec: &FileEditSpec) -> Result<String, String> {
    if let Some(full) = spec.full_content.as_deref() {
        return Ok(full.to_string());
    }
    if let Some(patch) = spec.patch.as_deref() {
        if original.trim().is_empty() {
            return tools::apply_new_file(patch);
        }
        return tools::apply_unified_diff(original, patch);
    }
    if let Some(search) = spec.search.as_deref() {
        if search.is_empty() {
            return Err("`search` cannot be empty for a search/replace edit".into());
        }
        let replace = spec.replace.as_deref().unwrap_or("");
        let idx = original
            .find(search)
            .ok_or_else(|| format!("Search text not found in `{}`", spec.path))?;
        let mut out = String::with_capacity(original.len() + replace.len().max(search.len()));
        out.push_str(&original[..idx]);
        out.push_str(replace);
        out.push_str(&original[idx + search.len()..]);
        return Ok(out);
    }
    Err("Edit has no body (none of patch / search / full_content supplied)".into())
}

/// Register a proposed edit, block until the user reviews it, and run or abort.
///
/// The actual disk write happens in `apply` (driven by the user clicking Apply
/// in the review pane); this future only reports the outcome back to the tool.
#[allow(clippy::too_many_arguments)]
pub async fn propose_edit(
    app: &ToolContext,
    state: &ToolState,
    tool: &str,
    root: &Path,
    spec: &FileEditSpec,
    before: Option<String>,
) -> Result<ToolResult, String> {
    propose_edit_inner(
        app,
        state,
        tool,
        root,
        spec,
        before,
        Duration::from_secs(EDIT_REVIEW_TIMEOUT_SECS),
    )
    .await
}

/// Body of `propose_edit` with an injectable review timeout (the public entry
/// point uses `EDIT_REVIEW_TIMEOUT_SECS`; tests shrink it to milliseconds).
#[allow(clippy::too_many_arguments)]
pub async fn propose_edit_inner(
    app: &ToolContext,
    state: &ToolState,
    tool: &str,
    root: &Path,
    spec: &FileEditSpec,
    before: Option<String>,
    review_timeout: Duration,
) -> Result<ToolResult, String> {
    let before_text = before.clone().unwrap_or_default();
    let full_after = content_to_apply(&before_text, spec)?;
    let kind = match (&spec.full_content, &spec.patch, &spec.search) {
        (Some(_), _, _) => "full_content",
        (None, Some(_), _) => "patch",
        (None, None, Some(_)) => "search_replace",
        (None, None, None) => return Err("Edit has no body".into()),
    };

    let group_id = state.next_edit_group_id();
    let edit_id = state.next_edit_id();
    let session_id = state.session_id.load(std::sync::atomic::Ordering::SeqCst);
    // `resolve_path` canonicalizes the target; compare it against the
    // canonical root too, otherwise Windows casing/short-path differences make
    // `rel_path` fall back to an absolute path and destabilize hunk ids.
    let canonical_root = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());
    let path = rel_path(Some(&canonical_root), &resolve_path(root, &spec.path)?);
    let full_diff = compute_unified_diff(&before_text, &full_after);

    // D7: split the *proposed* patch into content-hashed hunks and honour
    // verdicts from earlier proposals before computing the content a user
    // would apply. Use `spec.patch`, not the recomputed review diff: `similar`
    // uses a wider context and can merge distinct hunks, which would change
    // both the ids and what "one hunk of three" means.
    let rejected = read_rejected_hunk_ids(&app.config_dir)
        .into_iter()
        .collect::<HashSet<String>>();
    let mut hunks = Vec::new();
    let mut after = full_after;
    if kind == "patch" && !before_text.trim().is_empty() {
        if let Some(patch) = spec.patch.as_deref() {
            hunks = build_edit_hunks(&edit_id, &path, &before_text, patch, &rejected)?;
            if hunks.iter().any(|h| h.status == EditStatus::Rejected) {
                let parsed = tools::split_unified_diff_hunks(patch)?;
                let accepted: Vec<tools::DiffHunk> = parsed
                    .into_iter()
                    .zip(hunks.iter())
                    .filter(|(_, h)| h.status != EditStatus::Rejected)
                    .map(|(d, _)| d)
                    .collect();
                after = tools::apply_diff_hunks(&before_text, &accepted, false)?;
            }
        }
    }
    let all_rejected = !hunks.is_empty() && hunks.iter().all(|h| h.status == EditStatus::Rejected);
    // The effective change (accepted hunks only) is surfaced to the chat
    // transcript as a `<diff>` block once the user approves, so the review UI
    // does not disappear the moment the file is written.
    let applied_diff = if all_rejected {
        None
    } else {
        compute_unified_diff(&before_text, &after)
    };

    let edit = FileEdit {
        id: edit_id,
        path,
        line_start: spec.line_start,
        line_end: spec.line_end,
        kind: kind.to_string(),
        diff: full_diff,
        before,
        after: Some(after),
        reason: spec.reason.clone(),
        hunks,
        status: if all_rejected {
            EditStatus::Rejected
        } else {
            EditStatus::Pending
        },
        error: if all_rejected {
            Some("All hunks were previously rejected".into())
        } else {
            None
        },
    };

    let group = PendingEditGroup {
        id: group_id.clone(),
        session_id,
        tool: tool.to_string(),
        edits: vec![edit.clone()],
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    state
        .pending_edits
        .lock()
        .unwrap()
        .insert(group_id.clone(), group);
    state
        .edit_decisions
        .lock()
        .await
        .insert(group_id.clone(), tx);

    let _ = app.emit(
        "agent://edit-proposed",
        EditBatchEvent {
            session_id,
            group_id: group_id.clone(),
            edits: vec![edit.clone()],
            timestamp_ms: now_ms(),
        },
    );

    // Every hunk was already rejected: do not leave the tool blocked on a
    // patch that has nothing left to apply (and never replay it on restart).
    if all_rejected {
        emit_hunk_decisions(app, session_id, &group_id, &edit);
        let _ = app.emit(
            "agent://edit-applied",
            EditBatchEvent {
                session_id,
                group_id: group_id.clone(),
                edits: vec![edit],
                timestamp_ms: now_ms(),
            },
        );
        if let Some(tx) = state.edit_decisions.lock().await.remove(&group_id) {
            let _ = tx.send(EditDecision::Reject);
        }
        state.pending_edits.lock().unwrap().remove(&group_id);
        return Ok(ToolResult::err(
            tool,
            "All hunks were previously rejected".into(),
            "The proposed change was skipped because every hunk had already been declined.".into(),
        ));
    }

    let decision = tokio::time::timeout(review_timeout, rx).await;

    match decision {
        Ok(Ok(EditDecision::Approve)) => {
            state.edit_decisions.lock().await.remove(&group_id);
            state.pending_edits.lock().unwrap().remove(&group_id);
            Ok(ToolResult::ok(
                tool,
                format!("Applied edit to `{}`", &spec.path),
                None,
                Some(serde_json::json!({
                    // `edit.path` is already workspace-relative when possible.
                    "path": edit.path,
                    "diff": applied_diff,
                })),
            ))
        }
        Ok(Ok(EditDecision::Reject)) => {
            state.edit_decisions.lock().await.remove(&group_id);
            state.pending_edits.lock().unwrap().remove(&group_id);
            Ok(ToolResult::err(
                tool,
                "User rejected the edit".into(),
                format!("The proposed change to `{}` was declined.", &spec.path),
            ))
        }
        _ => {
            if let Some(tx) = state.edit_decisions.lock().await.remove(&group_id) {
                let _ = tx.send(EditDecision::Reject);
            }
            if let Some(group) = state.pending_edits.lock().unwrap().remove(&group_id) {
                let edits: Vec<FileEdit> = group
                    .edits
                    .into_iter()
                    .map(|mut e| {
                        e.status = EditStatus::Failed;
                        e.error = Some("Timed out waiting for review".into());
                        e
                    })
                    .collect();
                let _ = app.emit(
                    "agent://edit-failed",
                    EditBatchEvent {
                        session_id,
                        group_id,
                        edits,
                        timestamp_ms: now_ms(),
                    },
                );
            }
            Ok(ToolResult::err(
                tool,
                "Edit review timed out".into(),
                "The proposed edit expired before a decision was made.".into(),
            ))
        }
    }
}

fn hunk_open(status: EditStatus) -> bool {
    matches!(status, EditStatus::Pending | EditStatus::Conflict)
}

/// A group is only unblocked once every hunk (or, for legacy edits without
/// hunks, every file edit) has a final verdict.
fn group_fully_decided(group: &PendingEditGroup) -> bool {
    group.edits.iter().all(|edit| {
        if edit.hunks.is_empty() {
            !hunk_open(edit.status)
        } else {
            edit.hunks.iter().all(|h| !hunk_open(h.status))
        }
    })
}

async fn maybe_resolve_group(state: &ToolState, group_id: &str, group: &PendingEditGroup) {
    if !group_fully_decided(group) {
        return;
    }
    if let Some(tx) = state.edit_decisions.lock().await.remove(group_id) {
        let approve = group.edits.iter().any(|e| {
            e.status == EditStatus::Applied
                || e.hunks.iter().any(|h| h.status == EditStatus::Applied)
        });
        let _ = tx.send(if approve {
            EditDecision::Approve
        } else {
            EditDecision::Reject
        });
    }
}

fn selected_group_edits(group: &PendingEditGroup, edit_ids: &[String]) -> Vec<FileEdit> {
    group
        .edits
        .iter()
        .filter(|e| edit_ids.is_empty() || edit_ids.contains(&e.id))
        .cloned()
        .collect()
}

fn merge_edits(all: &mut [FileEdit], changed: &[FileEdit]) {
    for edit in changed {
        if let Some(stored) = all.iter_mut().find(|e| e.id == edit.id) {
            *stored = edit.clone();
        }
    }
}

fn store_group_edits(state: &ToolState, group_id: &str, edits: &[FileEdit]) {
    if let Ok(mut groups) = state.pending_edits.lock() {
        if let Some(group) = groups.get_mut(group_id) {
            group.edits = edits.to_vec();
        }
    }
}

fn refresh_edit_status(edit: &mut FileEdit) {
    if edit.hunks.is_empty() {
        return;
    }
    let first_error = || {
        edit.hunks
            .iter()
            .find_map(|h| h.error.clone())
            .or_else(|| edit.hunks.iter().find_map(|h| h.reason.clone()))
    };
    if edit.hunks.iter().any(|h| h.status == EditStatus::Applied) {
        edit.status = EditStatus::Applied;
        edit.error = None;
    } else if edit.hunks.iter().any(|h| h.status == EditStatus::Conflict) {
        edit.status = EditStatus::Conflict;
        edit.error = first_error();
    } else if edit.hunks.iter().any(|h| h.status == EditStatus::Failed) {
        edit.status = EditStatus::Failed;
        edit.error = first_error();
    } else if edit.hunks.iter().any(|h| h.status == EditStatus::Pending) {
        edit.status = EditStatus::Pending;
        edit.error = None;
    } else {
        edit.status = EditStatus::Rejected;
        edit.error = first_error();
    }
}

/// Take a checkpoint of the *current* disk content and write `new_content`.
/// The checkpoint (not the stale proposal base) is what a restore must bring
/// back if this write overwrote drifted content.
fn checkpoint_and_write(
    app: &ToolContext,
    state: &ToolState,
    root: &Path,
    edit: &FileEdit,
    abs: &Path,
    disk_before: &str,
    new_content: &str,
    diff: Option<String>,
) -> Result<(), String> {
    if let Some(parent) = abs.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Could not create directory `{}`: {e}", parent.display()))?;
    }
    let checkpoint_id = state.next_checkpoint_id();
    let snap = snapshot_path(root, &checkpoint_id);
    if let Some(parent) = snap.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Could not create `{}`: {e}", parent.display()))?;
    }
    std::fs::write(&snap, disk_before)
        .map_err(|e| format!("Could not write checkpoint `{}`: {e}", snap.display()))?;
    std::fs::write(abs, new_content)
        .map_err(|e| format!("Failed to write `{}`: {e}", edit.path))?;
    state.invalidate_read_cache_path(abs);
    state.file_checkpoints.lock().unwrap().push(FileCheckpoint {
        id: checkpoint_id,
        path: edit.path.clone(),
        timestamp_ms: now_ms(),
        edit_id: edit.id.clone(),
        content_hash: file_hash(disk_before),
    });
    let _ = app.emit(
        "agent://file-changed",
        FileChangedEvent {
            path: edit.path.clone(),
            kind: "diff".into(),
            diff,
            before: Some(disk_before.to_string()),
        },
    );
    Ok(())
}

/// Apply the selected hunks (or all eligible hunks when `hunk_ids` is empty)
/// bottom-up to the file currently on disk. Conflict detection is per hunk but
/// the disk is read once per file. `overwrite=true` force-applies drifted hunks
/// by line number, matching the legacy conflict-overwrite behaviour.
pub async fn apply_edit_hunks(
    app: &ToolContext,
    state: &ToolState,
    group_id: &str,
    edit_ids: &[String],
    hunk_ids: &[String],
    overwrite: bool,
) -> Result<Vec<FileEdit>, String> {
    let root = state
        .primary_workspace()
        .await
        .ok_or_else(|| "No workspace set".to_string())?;
    let group = state
        .pending_edits
        .lock()
        .unwrap()
        .get(group_id)
        .cloned()
        .ok_or_else(|| format!("No pending edit group `{group_id}`"))?;
    let mut edits = selected_group_edits(&group, edit_ids);
    // One disk read per file, reused across every hunk/edit on that path.
    let mut disk_cache: HashMap<String, String> = HashMap::new();

    for edit in edits.iter_mut() {
        let abs = match resolve_path(&root, &edit.path) {
            Ok(p) => p,
            Err(e) => {
                edit.status = EditStatus::Failed;
                edit.error = Some(e);
                for h in edit.hunks.iter_mut() {
                    if !hunk_ids.is_empty() && !hunk_ids.contains(&h.id) {
                        continue;
                    }
                    h.status = EditStatus::Failed;
                    h.error = Some(edit.error.clone().unwrap_or_default());
                }
                continue;
            }
        };
        let disk = match disk_cache.get(&edit.path) {
            Some(text) => Some(text.clone()),
            None => {
                let text = std::fs::read_to_string(&abs).ok();
                disk_cache.insert(edit.path.clone(), text.clone().unwrap_or_default());
                text
            }
        };
        let drifted = match (&disk, edit.before.as_deref()) {
            (None, Some(_)) => true,
            (Some(cur), Some(before)) => file_hash(cur) != file_hash(before),
            _ => false,
        };
        let disk_text = disk.clone().unwrap_or_default();

        // Legacy full-content / search-replace edits have no hunks: preserve
        // the group-level semantics exactly.
        if edit.hunks.is_empty() {
            if drifted && !overwrite {
                edit.status = EditStatus::Conflict;
                edit.error = Some(format!(
                    "File changed on disk since the edit was proposed (`{}` differs).",
                    edit.path
                ));
                continue;
            }
            let Some(after) = edit.after.clone() else {
                edit.status = EditStatus::Failed;
                edit.error = Some("Edit has no computed content".into());
                continue;
            };
            if let Err(e) = checkpoint_and_write(
                app,
                state,
                &root,
                edit,
                &abs,
                &disk_text,
                &after,
                edit.diff.clone(),
            ) {
                edit.status = EditStatus::Failed;
                edit.error = Some(e);
                continue;
            }
            disk_cache.insert(edit.path.clone(), after);
            edit.status = EditStatus::Applied;
            edit.error = None;
            continue;
        }

        // Reconstruct the original patch from the stored hunk fragments. The
        // review `edit.diff` is recomputed with a wider context, so re-parsing
        // it would not reproduce the ids/line numbers chosen at proposal time.
        let patch = edit
            .hunks
            .iter()
            .map(|h| h.diff.as_str())
            .collect::<String>();
        let parsed = match tools::split_unified_diff_hunks(&patch) {
            Ok(p) => p,
            Err(e) => {
                edit.status = EditStatus::Failed;
                edit.error = Some(e);
                continue;
            }
        };
        let before_text = edit.before.as_deref().unwrap_or("");
        let by_id: HashMap<String, tools::DiffHunk> = parsed
            .iter()
            .map(|d| (stable_hunk_id(&edit.path, before_text, d), d.clone()))
            .collect();

        let mut pairs: Vec<(usize, tools::DiffHunk)> = Vec::new();
        let hunk_meta: Vec<(usize, String, EditStatus)> = edit
            .hunks
            .iter()
            .enumerate()
            .map(|(i, h)| (i, h.id.clone(), h.status))
            .collect();
        for (i, hunk_id, status) in hunk_meta {
            if !hunk_ids.is_empty() && !hunk_ids.contains(&hunk_id) {
                continue;
            }
            // A rejected/applied hunk is final; a conflict hunk can be retried.
            if matches!(
                status,
                EditStatus::Rejected | EditStatus::Applied | EditStatus::Failed
            ) {
                continue;
            }
            match by_id.get(&hunk_id) {
                Some(d) => pairs.push((i, d.clone())),
                None => {
                    edit.hunks[i].status = EditStatus::Failed;
                    edit.hunks[i].error = Some("Missing diff body for this hunk".into());
                }
            }
        }
        if pairs.is_empty() {
            refresh_edit_status(edit);
            emit_hunk_decisions(app, group.session_id, group_id, edit);
            continue;
        }

        let mut working: Vec<String> = disk_text.lines().map(|l| l.to_string()).collect();
        let mut applied: Vec<usize> = Vec::new();
        let mut accepted_fragments: Vec<(usize, String)> = Vec::new();
        // Reverse order keeps earlier line numbers valid while splicing.
        for (i, d) in pairs.iter().rev() {
            if overwrite || tools::hunk_context_matches(&working, d) {
                tools::splice_hunk(&mut working, d);
                applied.push(*i);
                accepted_fragments.push((*i, d.fragment()));
            } else {
                edit.hunks[*i].status = EditStatus::Conflict;
                edit.hunks[*i].error = Some(format!(
                    "Hunk `{}` no longer matches the file on disk (`{}`).",
                    edit.hunks[*i].id, edit.path
                ));
            }
        }
        if applied.is_empty() {
            refresh_edit_status(edit);
            emit_hunk_decisions(app, group.session_id, group_id, edit);
            continue;
        }
        let new_content = working.join("\n");
        accepted_fragments.sort_by_key(|(i, _)| *i);
        let accepted_diff = accepted_fragments
            .into_iter()
            .map(|(_, fragment)| fragment)
            .collect::<String>();
        if let Err(e) = checkpoint_and_write(
            app,
            state,
            &root,
            edit,
            &abs,
            &disk_text,
            &new_content,
            Some(accepted_diff),
        ) {
            for i in &applied {
                edit.hunks[*i].status = EditStatus::Failed;
                edit.hunks[*i].error = Some(e.clone());
            }
        } else {
            for i in &applied {
                edit.hunks[*i].status = EditStatus::Applied;
                edit.hunks[*i].error = None;
            }
            disk_cache.insert(edit.path.clone(), new_content);
        }
        refresh_edit_status(edit);
        emit_hunk_decisions(app, group.session_id, group_id, edit);
    }

    let mut stored = group.edits.clone();
    merge_edits(&mut stored, &edits);
    let mut resolved_group = group.clone();
    resolved_group.edits = stored.clone();
    store_group_edits(state, group_id, &stored);
    maybe_resolve_group(state, group_id, &resolved_group).await;
    Ok(edits)
}

/// Reject the selected hunks (or all hunks when `hunk_ids` is empty), persist
/// their stable ids, and unblock the proposing tool once no hunk is open.
pub async fn reject_edit_hunks(
    app: &ToolContext,
    state: &ToolState,
    group_id: &str,
    edit_ids: &[String],
    hunk_ids: &[String],
    reason: Option<String>,
) -> Result<Vec<FileEdit>, String> {
    let group = state
        .pending_edits
        .lock()
        .unwrap()
        .get(group_id)
        .cloned()
        .ok_or_else(|| format!("No pending edit group `{group_id}`"))?;
    let mut edits = selected_group_edits(&group, edit_ids);

    for edit in edits.iter_mut() {
        if edit.hunks.is_empty() {
            edit.status = EditStatus::Rejected;
            edit.error = reason.clone();
            continue;
        }
        for h in edit.hunks.iter_mut() {
            if !hunk_ids.is_empty() && !hunk_ids.contains(&h.id) {
                continue;
            }
            h.status = EditStatus::Rejected;
            h.reason = reason.clone().or_else(|| h.reason.clone());
            h.error = None;
        }
        record_rejected_hunks(app, &edit.hunks);
        refresh_edit_status(edit);
        emit_hunk_decisions(app, group.session_id, group_id, edit);
    }

    let mut stored = group.edits.clone();
    merge_edits(&mut stored, &edits);
    let mut resolved_group = group.clone();
    resolved_group.edits = stored.clone();
    store_group_edits(state, group_id, &stored);
    maybe_resolve_group(state, group_id, &resolved_group).await;
    Ok(edits)
}

/// Apply one already-approved edit group (thin wrapper: selects every hunk of
/// the chosen edits). Existing file/group commands keep their signatures.
pub async fn apply_edits(
    app: &ToolContext,
    state: &ToolState,
    group_id: &str,
    edit_ids: &[String],
) -> Result<Vec<FileEdit>, String> {
    let session_id = state
        .pending_edits
        .lock()
        .unwrap()
        .get(group_id)
        .map(|g| g.session_id)
        .ok_or_else(|| format!("No pending edit group `{group_id}`"))?;
    let edits = apply_edit_hunks(app, state, group_id, edit_ids, &[], false).await?;
    let applied_any = edits.iter().any(|e| e.status == EditStatus::Applied);
    let _ = app.emit(
        if applied_any {
            "agent://edit-applied"
        } else {
            "agent://edit-failed"
        },
        EditBatchEvent {
            session_id,
            group_id: group_id.to_string(),
            edits: edits.clone(),
            timestamp_ms: now_ms(),
        },
    );
    Ok(edits)
}

/// Reject a pending edit group (thin wrapper: selects every hunk of the chosen
/// edits) and unblock the tool call that proposed it.
pub async fn reject_edits(
    state: &ToolState,
    app: &ToolContext,
    group_id: &str,
    edit_ids: &[String],
    reason: Option<String>,
) -> Result<Vec<FileEdit>, String> {
    let session_id = state
        .pending_edits
        .lock()
        .unwrap()
        .get(group_id)
        .map(|g| g.session_id)
        .ok_or_else(|| format!("No pending edit group `{group_id}`"))?;
    let edits = reject_edit_hunks(app, state, group_id, edit_ids, &[], reason).await?;
    let _ = app.emit(
        "agent://edit-applied",
        EditBatchEvent {
            session_id,
            group_id: group_id.to_string(),
            edits: edits.clone(),
            timestamp_ms: now_ms(),
        },
    );
    Ok(edits)
}

/// Resolve conflict-status hunks in one group. Thin wrapper over the hunk
/// helpers: only hunks currently in `Conflict` (or legacy conflict edits) are
/// selected, and every edit in the group is returned so unselected conflicts
/// remain actionable.
pub async fn resolve_conflict_edits(
    app: &ToolContext,
    state: &ToolState,
    group_id: &str,
    overwrite: bool,
    edit_ids: &[String],
) -> Result<Vec<FileEdit>, String> {
    let group = state
        .pending_edits
        .lock()
        .unwrap()
        .get(group_id)
        .cloned()
        .ok_or_else(|| format!("No pending edit group `{group_id}`"))?;
    let selected: Vec<FileEdit> = group
        .edits
        .iter()
        .filter(|e| edit_ids.is_empty() || edit_ids.contains(&e.id))
        .filter(|e| {
            e.status == EditStatus::Conflict
                || e.hunks.iter().any(|h| h.status == EditStatus::Conflict)
        })
        .cloned()
        .collect();
    let selected_ids: Vec<String> = selected.iter().map(|e| e.id.clone()).collect();
    let conflict_hunk_ids: Vec<String> = selected
        .iter()
        .flat_map(|e| {
            e.hunks
                .iter()
                .filter(|h| h.status == EditStatus::Conflict)
                .map(|h| h.id.clone())
        })
        .collect();

    let changed = if overwrite {
        apply_edit_hunks(
            app,
            state,
            group_id,
            &selected_ids,
            &conflict_hunk_ids,
            true,
        )
        .await?
    } else {
        reject_edit_hunks(
            app,
            state,
            group_id,
            &selected_ids,
            &conflict_hunk_ids,
            Some(
                "File reloaded from disk — re-apply the edit against the current file content."
                    .into(),
            ),
        )
        .await?
    };
    let mut all = group.edits.clone();
    merge_edits(&mut all, &changed);
    let _ = app.emit(
        "agent://edit-applied",
        EditBatchEvent {
            session_id: group.session_id,
            group_id: group_id.to_string(),
            edits: all.clone(),
            timestamp_ms: now_ms(),
        },
    );
    Ok(all)
}

/// All currently pending edit groups (for `list_pending_edits`).
pub fn list_pending_edits(state: &ToolState) -> HashMap<String, PendingEditGroup> {
    state.pending_edits.lock().unwrap().clone()
}

/// Snapshot content back to disk for one or more checkpoint ids.
pub async fn restore_checkpoints(
    app: &ToolContext,
    state: &ToolState,
    ids: &[String],
) -> Result<usize, String> {
    let root = state
        .primary_workspace()
        .await
        .ok_or_else(|| "No workspace set".to_string())?;
    let checkpoints: Vec<FileCheckpoint> = {
        let all = state.file_checkpoints.lock().unwrap();
        all.iter()
            .filter(|c| ids.is_empty() || ids.contains(&c.id))
            .cloned()
            .collect()
    };
    if checkpoints.is_empty() && !ids.is_empty() {
        return Err("No matching checkpoint(s) found".into());
    }
    let mut restored = 0usize;
    for cp in checkpoints {
        let snap = snapshot_path(&root, &cp.id);
        let Ok(content) = std::fs::read_to_string(&snap) else {
            return Err(format!("Snapshot file missing for `{}`", cp.id));
        };
        let abs = resolve_path(&root, &cp.path)?;
        if let Some(parent) = abs.parent() {
            if std::fs::create_dir_all(parent).is_err() {
                return Err(format!("Could not create directory `{}`", parent.display()));
            }
        }
        if std::fs::write(&abs, &content).is_err() {
            return Err(format!("Failed to restore `{}`", cp.path));
        }
        let _ = app.emit(
            "agent://file-changed",
            FileChangedEvent {
                path: cp.path.clone(),
                kind: "write".into(),
                diff: None,
                before: Some(content),
            },
        );
        restored += 1;
    }
    Ok(restored)
}

/// All checkpoints in the current session.
pub fn list_checkpoints(state: &ToolState) -> Vec<FileCheckpoint> {
    let mut all = state.file_checkpoints.lock().unwrap().clone();
    all.sort_by_key(|c| std::cmp::Reverse(c.timestamp_ms));
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn spec(path: &str) -> FileEditSpec {
        FileEditSpec {
            path: path.to_string(),
            line_start: None,
            line_end: None,
            patch: None,
            search: None,
            replace: None,
            full_content: None,
            reason: None,
        }
    }

    #[test]
    fn relative_path_resolves_inside_workspace() {
        let root = std::env::temp_dir().join("ai-edits-test-rel");
        std::fs::create_dir_all(&root).unwrap();
        let p = resolve_path(&root, "src/lib.rs").unwrap();
        assert!(p.starts_with(std::fs::canonicalize(&root).unwrap()));
        assert!(p.ends_with("lib.rs"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn traversal_escapes_workspace() {
        let root = std::env::temp_dir().join("ai-edits-test-traversal");
        std::fs::create_dir_all(&root).unwrap();
        let err = resolve_path(&root, "../secret.txt").unwrap_err();
        assert!(err.contains("escapes"), "{err}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn patch_edit_applies() {
        let original = "fn main() {\n    println!(\"hi\");\n}\n";
        let diff = "@@ -1,3 +1,3 @@\n fn main() {\n-    println!(\"hi\");\n+    println!(\"hello\");\n }\n";
        let mut s = spec("main.rs");
        s.patch = Some(diff.to_string());
        let after = content_to_apply(original, &s).unwrap();
        assert!(after.contains("hello"));
        assert!(!after.contains("hi"));
    }

    #[test]
    fn search_replace_replaces_first_occurrence() {
        let mut s = spec("x.txt");
        s.search = Some("foo".into());
        s.replace = Some("bar".into());
        let after = content_to_apply("foo foo foo", &s).unwrap();
        assert_eq!(after, "bar foo foo");
    }

    #[test]
    fn search_replace_requires_match() {
        let mut s = spec("x.txt");
        s.search = Some("nope".into());
        let err = content_to_apply("body", &s).unwrap_err();
        assert!(err.contains("not found"));
    }

    #[test]
    fn full_content_overrides_everything() {
        let mut s = spec("x.txt");
        s.full_content = Some("brand new".into());
        s.patch = Some("@@ -1 +1 @@\n-old\n+new\n".into());
        assert_eq!(content_to_apply("old", &s).unwrap(), "brand new");
    }

    #[test]
    fn hash_is_stable_and_differs() {
        let a = file_hash("hello");
        let b = file_hash("hello");
        let c = file_hash("hello!");
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn unified_diff_computed() {
        let d = compute_unified_diff("a\n", "b\n").expect("diff present");
        assert!(d.contains("@@"));
    }

    struct Sink;
    impl crate::agent::EventSink for Sink {
        fn emit_value(&self, _event: &str, _payload: &serde_json::Value) {}
    }

    fn ctx() -> ToolContext {
        ToolContext {
            sink: Arc::new(Sink),
            config_dir: std::env::temp_dir().join("ai-edits-test-ctx"),
            data_dir: std::env::temp_dir().join("ai-edits-test-data"),
        }
    }

    /// A module-scope uid so parallel tests never share a pending group.
    fn fresh_ctx() -> ToolContext {
        ctx()
    }

    #[tokio::test]
    async fn propose_reject_roundtrip_returns_ok() {
        let state = Arc::new(ToolState::default());
        let tmp = std::env::temp_dir().join("ai-edits-test-propose");
        std::fs::create_dir_all(&tmp).unwrap();
        std::fs::write(tmp.join("a.txt"), "hello").unwrap();
        let path = tmp.join("a.txt");
        let mut s = spec(&path.to_string_lossy());
        s.full_content = Some("goodbye".into());

        let state2 = state.clone();
        let s2 = s.clone();
        let tmp2 = tmp.clone();
        let handle = tokio::spawn(async move {
            propose_edit(
                &ctx(),
                &state2,
                "write_file",
                &tmp2,
                &s2,
                Some("hello".into()),
            )
            .await
        });

        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let groups = list_pending_edits(&state);
        assert_eq!(groups.len(), 1, "must register a pending group");
        let gid = groups.keys().next().cloned().unwrap();
        reject_edits(&state, &fresh_ctx(), &gid, &[], Some("no thanks".into()))
            .await
            .unwrap();

        let res = handle.await.unwrap().unwrap();
        assert!(!res.success, "rejected edit must fail the tool call");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn approved_edit_reports_diff_for_the_chat_transcript() {
        let state = Arc::new(ToolState::default());
        let tmp = std::env::temp_dir().join("ai-edits-test-diff-stats");
        std::fs::create_dir_all(&tmp).unwrap();
        state.workspace.lock().await.push(tmp.clone());
        std::fs::write(tmp.join("a.txt"), "hello\n").unwrap();
        let path = tmp.join("a.txt");
        let mut s = spec(&path.to_string_lossy());
        s.full_content = Some("hello\nworld\n".into());

        let state2 = state.clone();
        let s2 = s.clone();
        let tmp2 = tmp.clone();
        let handle = tokio::spawn(async move {
            propose_edit(
                &ctx(),
                &state2,
                "write_file",
                &tmp2,
                &s2,
                Some("hello\n".into()),
            )
            .await
        });

        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let groups = list_pending_edits(&state);
        let gid = groups.keys().next().cloned().unwrap();
        apply_edits(&ctx(), &state, &gid, &[]).await.unwrap();

        let res = handle.await.unwrap().unwrap();
        assert!(res.success);
        let stats = res.stats.expect("approved edits expose their diff");
        assert_eq!(stats["path"], "a.txt", "path is workspace-relative");
        let diff = stats["diff"].as_str().expect("diff string");
        assert!(diff.contains("+world"), "diff carries the added line: {diff}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn propose_timeout_fails_the_tool_call_and_clears_the_group() {
        let state = Arc::new(ToolState::default());
        let tmp = std::env::temp_dir().join("ai-edits-test-timeout");
        std::fs::create_dir_all(&tmp).unwrap();
        let path = tmp.join("a.txt");
        std::fs::write(&path, "hello").unwrap();
        let mut s = spec(&path.to_string_lossy());
        s.full_content = Some("goodbye".into());

        let res = propose_edit_inner(
            &ctx(),
            &state,
            "write_file",
            &tmp,
            &s,
            Some("hello".into()),
            Duration::from_millis(30),
        )
        .await
        .unwrap();

        assert!(!res.success, "timeout must fail the tool call");
        // The model-facing failure text = summary + error; assert it conveys
        // a user-review timeout.
        let combined =
            format!("{} {}", res.summary, res.error.as_deref().unwrap_or("")).to_lowercase();
        assert!(
            combined.contains("timed out") && combined.contains("review"),
            "model must receive a review-timeout failure text, got: {combined}"
        );
        assert_eq!(
            &res.summary, "Edit review timed out",
            "summary surfaces the failure to the model"
        );
        assert!(
            list_pending_edits(&state).is_empty(),
            "timeout must evict the pending group"
        );
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "hello");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn conflict_resolution_overwrites_or_keeps_disk() {
        let state = Arc::new(ToolState::default());
        let tmp = std::env::temp_dir().join("ai-edits-test-conflict");
        std::fs::create_dir_all(&tmp).unwrap();
        let path = tmp.join("a.txt");
        std::fs::write(&path, "v1").unwrap();
        state.workspace.lock().await.push(tmp.clone());

        let pending_gid = |state: &Arc<ToolState>| -> String {
            list_pending_edits(state)
                .into_values()
                .find(|g| g.edits.iter().any(|e| e.status == EditStatus::Pending))
                .expect("a pending group must exist")
                .id
        };

        // Cycle 1: "reload from disk" keeps the on-disk file and rejects.
        let mut s = spec(&path.to_string_lossy());
        s.full_content = Some("v2".into());
        let s2 = s.clone();
        let state2 = state.clone();
        let tmp2 = tmp.clone();
        let handle = tokio::spawn(async move {
            propose_edit(&ctx(), &state2, "write_file", &tmp2, &s2, Some("v1".into())).await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let gid = pending_gid(&state);
        std::fs::write(&path, "v3").unwrap();
        let applied = apply_edits(&fresh_ctx(), &state, &gid, &[]).await.unwrap();
        assert_eq!(applied[0].status, EditStatus::Conflict);
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v3");

        let resolved = resolve_conflict_edits(&fresh_ctx(), &state, &gid, false, &[])
            .await
            .unwrap();
        assert_eq!(resolved[0].status, EditStatus::Rejected);
        assert!(
            resolved[0]
                .error
                .as_deref()
                .unwrap_or("")
                .contains("reloaded"),
            "reload reason explains the action"
        );
        let _ = handle.await.unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "v3",
            "disk untouched"
        );

        // Cycle 2: overwrite force-writes the proposal and takes a checkpoint.
        let mut s = spec(&path.to_string_lossy());
        s.full_content = Some("v4".into());
        let s2 = s.clone();
        let state2 = state.clone();
        let tmp2 = tmp.clone();
        let handle = tokio::spawn(async move {
            propose_edit(&ctx(), &state2, "write_file", &tmp2, &s2, Some("v3".into())).await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let gid = pending_gid(&state);
        std::fs::write(&path, "v5").unwrap();
        let applied = apply_edits(&fresh_ctx(), &state, &gid, &[]).await.unwrap();
        assert_eq!(applied[0].status, EditStatus::Conflict);
        let resolved = resolve_conflict_edits(&fresh_ctx(), &state, &gid, true, &[])
            .await
            .unwrap();
        assert_eq!(resolved[0].status, EditStatus::Applied);
        let _ = handle.await.unwrap();
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "v4",
            "overwrite wrote the proposal over the drifted disk content"
        );
        assert!(
            list_checkpoints(&state)
                .iter()
                .any(|c| c.content_hash == file_hash("v5")),
            "overwrite checkpoints the disk content it replaced (`v5`), not the proposal base"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Resolving one edit of a multi-conflict group must leave the other
    /// conflicts in place, both in the returned set and in stored state.
    #[tokio::test]
    async fn conflict_resolution_keeps_unselected_conflicts() {
        let state = Arc::new(ToolState::default());
        let tmp = std::env::temp_dir().join("ai-edits-test-conflict-multi");
        std::fs::create_dir_all(&tmp).unwrap();
        let path = tmp.join("a.txt");
        std::fs::write(&path, "v1").unwrap();
        state.workspace.lock().await.push(tmp.clone());

        let mut s = spec(&path.to_string_lossy());
        s.full_content = Some("v2".into());
        let s2 = s.clone();
        let state2 = state.clone();
        let tmp2 = tmp.clone();
        let handle = tokio::spawn(async move {
            propose_edit(&ctx(), &state2, "write_file", &tmp2, &s2, Some("v1".into())).await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let gid = list_pending_edits(&state)
            .into_values()
            .find(|g| g.edits.iter().any(|e| e.status == EditStatus::Pending))
            .expect("a pending group must exist")
            .id;
        std::fs::write(&path, "v3").unwrap();
        let applied = apply_edits(&fresh_ctx(), &state, &gid, &[]).await.unwrap();
        assert_eq!(applied[0].status, EditStatus::Conflict);
        let conflicting_id = applied[0].id.clone();

        // A second conflict edit is appended to the same group by hand, the way
        // a multi-file proposal would arrive.
        let mut group = state
            .pending_edits
            .lock()
            .unwrap()
            .get(&gid)
            .cloned()
            .unwrap();
        let mut second = group.edits[0].clone();
        second.id = "edit-second".into();
        second.status = EditStatus::Conflict;
        group.edits.push(second);
        state
            .pending_edits
            .lock()
            .unwrap()
            .get_mut(&gid)
            .unwrap()
            .edits = group.edits.clone();

        let resolved = resolve_conflict_edits(
            &fresh_ctx(),
            &state,
            &gid,
            true,
            std::slice::from_ref(&conflicting_id),
        )
        .await
        .unwrap();
        assert_eq!(resolved.len(), 2, "no edit is dropped from the group");
        assert_eq!(resolved[0].status, EditStatus::Applied);
        assert_eq!(resolved[1].status, EditStatus::Conflict, "unselected stays");

        let stored = state
            .pending_edits
            .lock()
            .unwrap()
            .get(&gid)
            .cloned()
            .unwrap();
        assert_eq!(stored.edits.len(), 2);
        assert_eq!(stored.edits[1].status, EditStatus::Conflict);

        // The remaining conflict keeps the group open. Reject it explicitly so
        // the proposing tool is unblocked rather than waiting for its timeout.
        let second_id = "edit-second".to_string();
        reject_edits(
            &state,
            &fresh_ctx(),
            &gid,
            std::slice::from_ref(&second_id),
            None,
        )
        .await
        .unwrap();
        let _ = handle.await.unwrap();
        let _ = std::fs::remove_dir_all(&tmp);
    }

    // ---- D7: per-hunk review ------------------------------------------------

    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    const HUNK_BEFORE: &str =
        "line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8\nline9\nline10\nline11";
    const THREE_HUNKS: &str = "@@ -1,2 +1,2 @@\n line1\n-line2\n+two\n@@ -5,2 +5,2 @@\n line5\n-line6\n+six\n@@ -9,2 +9,2 @@\n line9\n-line10\n+ten\n";

    fn unique_dir(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, AtomicOrdering::SeqCst);
        std::env::temp_dir().join(format!("ai-hunk-{label}-{}-{seq}", std::process::id()))
    }

    fn hunk_ctx(config_dir: &Path) -> ToolContext {
        ToolContext {
            sink: Arc::new(Sink),
            config_dir: config_dir.to_path_buf(),
            data_dir: config_dir.to_path_buf(),
        }
    }

    /// Spawn a patch proposal and wait until it is registered as pending.
    async fn spawn_patch(
        state: &Arc<ToolState>,
        root: &Path,
        config_dir: &Path,
    ) -> (tokio::task::JoinHandle<Result<ToolResult, String>>, String) {
        let mut s = spec("a.txt");
        s.patch = Some(THREE_HUNKS.to_string());
        let state2 = state.clone();
        let root2 = root.to_path_buf();
        let cfg = config_dir.to_path_buf();
        let handle = tokio::spawn(async move {
            propose_edit(
                &hunk_ctx(&cfg),
                &state2,
                "apply_file_diff",
                &root2,
                &s,
                Some(HUNK_BEFORE.to_string()),
            )
            .await
        });
        let gid = tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if let Some(g) = list_pending_edits(state).into_values().next() {
                    return g.id;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("proposal must register a pending group");
        (handle, gid)
    }

    async fn setup_patch(
        config_dir: &Path,
    ) -> (
        Arc<ToolState>,
        PathBuf,
        tokio::task::JoinHandle<Result<ToolResult, String>>,
        String,
        Vec<String>,
    ) {
        let root = unique_dir("root");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("a.txt"), HUNK_BEFORE).unwrap();
        let state = Arc::new(ToolState::default());
        state.workspace.lock().await.push(root.clone());
        std::fs::create_dir_all(config_dir).unwrap();
        let (handle, gid) = spawn_patch(&state, &root, config_dir).await;
        let ids: Vec<String> = state.pending_edits.lock().unwrap().get(&gid).unwrap().edits[0]
            .hunks
            .iter()
            .map(|h| h.id.clone())
            .collect();
        (state, root, handle, gid, ids)
    }

    fn open_hunk_ids(state: &ToolState, gid: &str) -> Vec<String> {
        state
            .pending_edits
            .lock()
            .unwrap()
            .get(gid)
            .map(|g| {
                g.edits[0]
                    .hunks
                    .iter()
                    .filter(|h| hunk_open(h.status))
                    .map(|h| h.id.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Reject anything still open so the proposing tool returns promptly.
    async fn unblock(state: &ToolState, config_dir: &Path, gid: &str) {
        let remaining = open_hunk_ids(state, gid);
        if !remaining.is_empty() {
            let _ =
                reject_edit_hunks(&hunk_ctx(config_dir), state, gid, &[], &remaining, None).await;
        }
    }

    /// Apply anything still open, which also unblocks the proposing tool without
    /// writing extra rejected ids into the persistence file.
    async fn unblock_by_applying(state: &ToolState, config_dir: &Path, gid: &str) {
        let remaining = open_hunk_ids(state, gid);
        if !remaining.is_empty() {
            let _ =
                apply_edit_hunks(&hunk_ctx(config_dir), state, gid, &[], &remaining, false).await;
        }
    }

    #[tokio::test]
    async fn stable_hunk_ids_survive_fresh_state_and_reload() {
        let cfg1 = unique_dir("cfg1");
        let (state1, root1, handle1, gid1, ids1) = setup_patch(&cfg1).await;
        assert_eq!(ids1.len(), 3, "a three-hunk patch must expose three ids");
        unblock(&state1, &cfg1, &gid1).await;
        let _ = handle1.await.unwrap();
        let _ = std::fs::remove_dir_all(&root1);
        let _ = std::fs::remove_dir_all(&cfg1);

        // A different ToolState (and config dir, i.e. no persisted verdicts)
        // must produce byte-identical ids for the same path/content/patch.
        let cfg2 = unique_dir("cfg2");
        let (state2, root2, handle2, gid2, ids2) = setup_patch(&cfg2).await;
        assert_eq!(ids1, ids2);
        let parsed = tools::split_unified_diff_hunks(THREE_HUNKS).unwrap();
        assert_eq!(ids2[0], stable_hunk_id("a.txt", HUNK_BEFORE, &parsed[0]));
        unblock(&state2, &cfg2, &gid2).await;
        let _ = handle2.await.unwrap();
        let _ = std::fs::remove_dir_all(&root2);
        let _ = std::fs::remove_dir_all(&cfg2);
    }

    #[tokio::test]
    async fn applying_one_hunk_leaves_the_others_pending() {
        let cfg = unique_dir("cfg-apply-one");
        let (state, root, handle, gid, ids) = setup_patch(&cfg).await;
        let ctx = hunk_ctx(&cfg);

        let edits = apply_edit_hunks(&ctx, &state, &gid, &[], &[ids[1].clone()], false)
            .await
            .unwrap();
        assert_eq!(edits.len(), 1);
        let statuses: Vec<EditStatus> = edits[0].hunks.iter().map(|h| h.status).collect();
        assert_eq!(statuses[0], EditStatus::Pending);
        assert_eq!(statuses[1], EditStatus::Applied);
        assert_eq!(statuses[2], EditStatus::Pending);

        let text = std::fs::read_to_string(root.join("a.txt")).unwrap();
        assert!(!text.contains("two"), "hunk 1 untouched");
        assert!(text.contains("six"), "selected hunk applied");
        assert!(!text.contains("ten"), "hunk 3 untouched");

        // Two hunks are still open, so the tool call must stay blocked.
        assert!(
            state.edit_decisions.lock().await.contains_key(&gid),
            "group verdict must wait for every hunk"
        );
        unblock(&state, &cfg, &gid).await;
        assert!(
            !state.edit_decisions.lock().await.contains_key(&gid),
            "group is resolved once all hunks are final"
        );
        let _ = handle.await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&cfg);
    }

    #[tokio::test]
    async fn rejected_hunk_is_persisted_and_skipped_on_reproposal() {
        let cfg = unique_dir("cfg-reject");
        let (state, root, handle1, gid, ids) = setup_patch(&cfg).await;
        let ctx = hunk_ctx(&cfg);

        reject_edit_hunks(
            &ctx,
            &state,
            &gid,
            &[],
            &[ids[1].clone()],
            Some("do not want this".into()),
        )
        .await
        .unwrap();
        let persisted = read_rejected_hunk_ids(&cfg);
        assert!(persisted.contains(&ids[1]), "stable id persisted: {ids:?}");
        assert!(is_hunk_rejected(&cfg, &ids[1]));
        // Finish the other two hunks by applying them: rejecting them here would
        // persist their ids too and make the reproposal skip the whole patch.
        unblock_by_applying(&state, &cfg, &gid).await;
        let _ = handle1.await.unwrap();

        // Fresh ToolState, same config dir: the rejected hunk is auto-marked
        // and excluded from the computed `after`, while the others stay ready.
        let state2 = Arc::new(ToolState::default());
        state2.workspace.lock().await.push(root.clone());
        let (handle2, gid2) = spawn_patch(&state2, &root, &cfg).await;
        let ids2: Vec<String> = state2
            .pending_edits
            .lock()
            .unwrap()
            .get(&gid2)
            .unwrap()
            .edits[0]
            .hunks
            .iter()
            .map(|h| h.id.clone())
            .collect();
        assert_eq!(ids, ids2, "ids are deterministic across reload");
        let edit = state2
            .pending_edits
            .lock()
            .unwrap()
            .get(&gid2)
            .unwrap()
            .edits[0]
            .clone();
        assert_eq!(edit.hunks[1].status, EditStatus::Rejected);
        assert_eq!(edit.hunks[0].status, EditStatus::Pending);
        assert_eq!(edit.hunks[2].status, EditStatus::Pending);
        let after = edit.after.unwrap();
        assert!(after.contains("two") && after.contains("ten"));
        assert!(!after.contains("six"), "rejected hunk is skipped");
        assert!(after.contains("line6"));
        unblock(&state2, &cfg, &gid2).await;
        let _ = handle2.await.unwrap();

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&cfg);
    }

    #[tokio::test]
    async fn conflict_is_scoped_to_the_selected_hunk() {
        let cfg = unique_dir("cfg-conflict");
        let (state, root, handle, gid, ids) = setup_patch(&cfg).await;
        let ctx = hunk_ctx(&cfg);
        let file = root.join("a.txt");

        // Drift inside hunk 2 only; hunks 1 and 3 still match their context.
        std::fs::write(&file, HUNK_BEFORE.replace("line6", "DRIFTED")).unwrap();

        let first = apply_edit_hunks(&ctx, &state, &gid, &[], &[ids[0].clone()], false)
            .await
            .unwrap();
        assert_eq!(first[0].hunks[0].status, EditStatus::Applied);
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.contains("two") && text.contains("DRIFTED"));
        assert!(!text.contains("six") && !text.contains("ten"));

        let second = apply_edit_hunks(&ctx, &state, &gid, &[], &[ids[1].clone()], false)
            .await
            .unwrap();
        let statuses: Vec<EditStatus> = second[0].hunks.iter().map(|h| h.status).collect();
        assert_eq!(statuses[0], EditStatus::Applied, "earlier verdict survives");
        assert_eq!(statuses[1], EditStatus::Conflict, "drifted hunk conflicts");
        assert_eq!(statuses[2], EditStatus::Pending, "other hunk stays pending");
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(!text.contains("six"), "conflicting hunk was not written");

        // Force-applying the drifted hunk checkpoints the current disk content.
        let forced = apply_edit_hunks(&ctx, &state, &gid, &[], &[ids[1].clone()], true)
            .await
            .unwrap();
        assert_eq!(forced[0].hunks[1].status, EditStatus::Applied);
        assert!(std::fs::read_to_string(&file).unwrap().contains("six"));
        assert!(
            list_checkpoints(&state)
                .iter()
                .any(|c| c.content_hash == file_hash(&text)),
            "current disk content was checkpointed before overwrite"
        );
        unblock(&state, &cfg, &gid).await;
        let _ = handle.await.unwrap();
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&cfg);
    }

    #[tokio::test]
    async fn file_and_group_apis_still_work_with_hunks() {
        let cfg = unique_dir("cfg-group");
        let (state, root, handle1, gid, _ids) = setup_patch(&cfg).await;
        let ctx = hunk_ctx(&cfg);

        let applied = apply_edits(&ctx, &state, &gid, &[]).await.unwrap();
        assert_eq!(applied.len(), 1);
        assert!(applied[0]
            .hunks
            .iter()
            .all(|h| h.status == EditStatus::Applied));
        let text = std::fs::read_to_string(root.join("a.txt")).unwrap();
        assert!(text.contains("two") && text.contains("six") && text.contains("ten"));
        assert!(
            !state.edit_decisions.lock().await.contains_key(&gid),
            "group verdict resolved after all hunks applied"
        );
        let res1 = handle1.await.unwrap().unwrap();
        assert!(res1.success, "group apply still succeeds the tool call");

        // A fresh proposal on the original state/group path still rejects as a
        // group and marks every hunk Rejected.
        let root3 = unique_dir("root-group3");
        std::fs::create_dir_all(&root3).unwrap();
        std::fs::write(root3.join("a.txt"), HUNK_BEFORE).unwrap();
        state.workspace.lock().await.push(root3.clone());
        let (handle, gid3) = spawn_patch(&state, &root3, &cfg).await;
        let rejected = reject_edits(&state, &ctx, &gid3, &[], None).await.unwrap();
        assert_eq!(rejected.len(), 1);
        assert!(rejected[0]
            .hunks
            .iter()
            .all(|h| h.status == EditStatus::Rejected));
        assert_eq!(
            std::fs::read_to_string(root3.join("a.txt")).unwrap(),
            HUNK_BEFORE
        );
        let res = handle.await.unwrap().unwrap();
        assert!(!res.success, "group reject still fails the tool call");

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root3);
        let _ = std::fs::remove_dir_all(&cfg);
    }
}
