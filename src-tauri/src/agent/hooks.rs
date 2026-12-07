//! Workspace hooks (Claude PreToolUse parity, P3.1).
//!
//! `.ai/hooks.json` in the workspace root declares shell commands the agent
//! runs at lifecycle points. Every hook is executed with the workspace as its
//! cwd and receives a JSON payload on stdin:
//!
//! ```json
//! {
//!   "hooks": {
//!     "pre_tool_use":  [{ "command": "node check.js", "matcher": "write_file|apply_diff", "timeoutMs": 5000 }],
//!     "post_tool_use": [{ "command": "node log.js" }],
//!     "session_start": [{ "command": "node init.js" }]
//!   }
//! }
//! ```
//!
//! Payload fields: `hook_event_name`, `session_id`, `workspace`, and for tool
//! events `tool_name` + `tool_input` (the serialized [`ToolCall`]);
//! `post_tool_use` additionally carries `tool_output`.
//!
//! A `pre_tool_use` hook blocks the call by printing
//! `{"decision":"deny","reason":"..."}` on stdout or by exiting with code 2
//! (stderr becomes the reason). Everything else — empty output, unparsable
//! JSON, spawn failure, timeout — fails open so a broken hook can never brick
//! the agent. `matcher` is a regex on the tool name (absent = every tool).

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;

use super::ToolCall;

/// Default per-hook wall-clock budget.
const DEFAULT_TIMEOUT_MS: u64 = 10_000;
/// Hard cap so a malicious or buggy hook cannot stall a task indefinitely.
const MAX_TIMEOUT_MS: u64 = 60_000;
/// Cap on tool stdout echoed into `post_tool_use` payloads.
const POST_OUTPUT_LIMIT: usize = 2_000;
/// Hard cap on stdout/stderr retained from a single hook (and on the aggregate
/// `run_session_start` result). A hook printing forever is drained to EOF but
/// only the first ~50k characters are kept in memory / model context.
const HOOK_OUTPUT_LIMIT: usize = 50_000;
/// Marker appended when retained output was clipped.
const TRUNCATION_MARKER: &str = " …[hook output truncated]";

#[derive(Debug, Clone, Deserialize)]
pub struct HookSpec {
    pub command: String,
    /// Regex matched against the tool name; absent or empty = every tool.
    #[serde(default)]
    pub matcher: Option<String>,
    #[serde(default, rename = "timeoutMs")]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
pub struct HooksConfig {
    #[serde(default, rename = "pre_tool_use")]
    pub pre_tool_use: Vec<HookSpec>,
    #[serde(default, rename = "post_tool_use")]
    pub post_tool_use: Vec<HookSpec>,
    #[serde(default, rename = "session_start")]
    pub session_start: Vec<HookSpec>,
}

/// Result of evaluating one or more hooks.
#[derive(Debug, PartialEq, Eq)]
pub enum HookOutcome {
    Pass,
    Deny(String),
}

struct HookOutput {
    stdout: String,
    stderr: String,
    /// True when stdout exceeded [`HOOK_OUTPUT_LIMIT`] while being drained.
    stdout_truncated: bool,
    /// True when stderr exceeded [`HOOK_OUTPUT_LIMIT`] while being drained.
    stderr_truncated: bool,
    exit_code: Option<i32>,
    timed_out: bool,
    spawn_error: Option<String>,
}

/// Drain `reader` all the way to EOF, retaining at most `limit` bytes.
///
/// The read loop deliberately continues after the cap is reached: stopping at
/// the cap would leave the pipe unread and deadlock a hook that is still
/// writing. Returns the retained (lossily decoded) text and a truncation flag.
async fn read_capped<R: AsyncRead + Unpin>(
    mut reader: R,
    limit: usize,
) -> std::io::Result<(String, bool)> {
    let mut chunk = [0u8; 8 * 1024];
    let mut kept: Vec<u8> = Vec::new();
    let mut truncated = false;
    loop {
        let n = reader.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        let room = limit.saturating_sub(kept.len());
        let keep = n.min(room);
        kept.extend_from_slice(&chunk[..keep]);
        if keep < n {
            truncated = true;
        }
        // Keep draining to EOF even after the cap — never leave the child
        // blocked on a full pipe.
    }
    Ok((String::from_utf8_lossy(&kept).into_owned(), truncated))
}

/// Same as [`read_capped`] for an optional piped child stream.
async fn read_optional<R: AsyncRead + Unpin>(
    reader: Option<R>,
    limit: usize,
) -> std::io::Result<(String, bool)> {
    match reader {
        Some(mut reader) => read_capped(&mut reader, limit).await,
        None => Ok((String::new(), false)),
    }
}

/// Append at most `limit` characters, reporting whether anything was clipped.
fn push_capped(dst: &mut String, text: &str, limit: usize) -> bool {
    let room = limit.saturating_sub(dst.chars().count());
    if room == 0 {
        return !text.is_empty();
    }
    if text.chars().count() <= room {
        dst.push_str(text);
        false
    } else {
        dst.extend(text.chars().take(room));
        true
    }
}

/// Bound a user-visible string (deny reason / aggregate hook output) and make
/// clipping explicit instead of silently handing the model a partial command.
fn cap_with_marker(text: &str, truncated: bool) -> String {
    if !truncated && text.chars().count() <= HOOK_OUTPUT_LIMIT {
        return text.to_string();
    }
    let keep = HOOK_OUTPUT_LIMIT.saturating_sub(TRUNCATION_MARKER.chars().count());
    let mut capped = String::with_capacity(HOOK_OUTPUT_LIMIT);
    push_capped(&mut capped, text, keep);
    capped.push_str(TRUNCATION_MARKER);
    capped
}

/// Load `.ai/hooks.json` from the workspace root. A missing or unparsable
/// file yields an empty config (fail open) with a log line for the latter.
pub fn load(workspace: &Path) -> HooksConfig {
    let path = workspace.join(".ai").join("hooks.json");
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(_) => return HooksConfig::default(),
    };
    match serde_json::from_str::<HooksConfig>(&raw) {
        Ok(cfg) => cfg,
        Err(e) => {
            crate::logging::warn(None, "hooks", &format!("invalid hooks.json: {e}"));
            HooksConfig::default()
        }
    }
}

/// Build the JSON payload handed to a hook on stdin.
pub fn payload(event: &str, workspace: &Path, call: Option<&ToolCall>, session_id: u64) -> Value {
    let mut v = json!({
        "hook_event_name": event,
        "session_id": session_id,
        "workspace": workspace.display().to_string(),
    });
    if let Some(call) = call {
        v["tool_name"] = json!(call.name());
        v["tool_input"] = serde_json::to_value(call).unwrap_or(Value::Null);
    }
    v
}

/// Attach a completed tool's outcome to a `post_tool_use` payload.
pub fn with_tool_output(
    mut payload: Value,
    success: bool,
    error: Option<&str>,
    stdout: Option<&str>,
) -> Value {
    let out = stdout
        .map(|s| {
            let trimmed: String = s.chars().take(POST_OUTPUT_LIMIT).collect();
            Value::String(trimmed)
        })
        .unwrap_or(Value::Null);
    payload["tool_output"] = json!({
        "success": success,
        "error": error.map(|e| Value::String(e.to_string())).unwrap_or(Value::Null),
        "stdout": out,
    });
    payload
}

/// Run every matching hook in `specs` in order. The first explicit deny wins;
/// passes and failures fall through to the next hook.
pub async fn run_hooks(
    workspace: &Path,
    specs: &[HookSpec],
    payload: &Value,
    tool_name: Option<&str>,
) -> HookOutcome {
    for spec in specs {
        if let Some(pat) = spec.matcher.as_deref().filter(|p| !p.trim().is_empty()) {
            let Some(name) = tool_name else { continue };
            match Regex::new(pat) {
                Ok(re) if re.is_match(name) => {}
                Ok(_) => continue,
                Err(e) => {
                    crate::logging::warn(None, "hooks", &format!("invalid matcher `{pat}`: {e}"));
                    continue;
                }
            }
        }
        let out = run_hook(workspace, spec, payload).await;
        if let HookOutcome::Deny(reason) = decide(&out) {
            return HookOutcome::Deny(reason);
        }
    }
    HookOutcome::Pass
}

/// Run `session_start` hooks and collect their combined stdout (trimmed
/// non-empty chunks joined by newlines). Deny is not meaningful here. The
/// aggregate is capped at [`HOOK_OUTPUT_LIMIT`] so several chatty hooks cannot
/// flood the first turn's context.
pub async fn run_session_start(
    workspace: &Path,
    specs: &[HookSpec],
    payload: &Value,
) -> Option<String> {
    let mut combined = String::new();
    let mut truncated = false;
    for spec in specs {
        let out = run_hook(workspace, spec, payload).await;
        if let Some(e) = &out.spawn_error {
            crate::logging::warn(None, "hooks", &format!("session_start hook failed: {e}"));
        }
        let stdout = out.stdout.trim();
        truncated |= out.stdout_truncated;
        if stdout.is_empty() {
            continue;
        }
        if !combined.is_empty() {
            push_capped(&mut combined, "\n", HOOK_OUTPUT_LIMIT);
        }
        if push_capped(&mut combined, stdout, HOOK_OUTPUT_LIMIT) {
            truncated = true;
        }
        if combined.chars().count() >= HOOK_OUTPUT_LIMIT {
            truncated = true;
            break;
        }
    }
    if combined.is_empty() {
        None
    } else {
        Some(cap_with_marker(&combined, truncated))
    }
}

/// Interpret one hook run: only an explicit deny (exit 2 or
/// `{"decision":"deny"}`) blocks; every other outcome fails open.
fn decide(out: &HookOutput) -> HookOutcome {
    if let Some(e) = &out.spawn_error {
        crate::logging::warn(None, "hooks", &format!("hook spawn failed: {e}"));
        return HookOutcome::Pass;
    }
    if out.timed_out {
        crate::logging::warn(None, "hooks", "hook timed out — ignored (fail-open)");
        return HookOutcome::Pass;
    }
    if out.exit_code == Some(2) {
        let reason = if !out.stderr.trim().is_empty() {
            cap_with_marker(out.stderr.trim(), out.stderr_truncated)
        } else {
            "blocked by a pre_tool_use hook (exit code 2)".to_string()
        };
        return HookOutcome::Deny(reason);
    }
    if let Ok(v) = serde_json::from_str::<Value>(&out.stdout) {
        if v.get("decision").and_then(|d| d.as_str()) == Some("deny") {
            let reason = v
                .get("reason")
                .and_then(|r| r.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| "blocked by a pre_tool_use hook".to_string());
            return HookOutcome::Deny(cap_with_marker(&reason, out.stdout_truncated));
        }
    }
    HookOutcome::Pass
}

/// Spawn one hook command with the payload on stdin; capture stdout/stderr
/// and the exit code. Runs through the platform shell (`cmd /C` / `sh -c`).
async fn run_hook(workspace: &Path, spec: &HookSpec, payload: &Value) -> HookOutput {
    let timeout_ms = spec
        .timeout_ms
        .unwrap_or(DEFAULT_TIMEOUT_MS)
        .clamp(1, MAX_TIMEOUT_MS);
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.arg("/C").arg(&spec.command);
        c
    } else {
        let mut c = Command::new("sh");
        c.arg("-c").arg(&spec.command);
        c
    };
    cmd.current_dir(workspace)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return HookOutput {
                stdout: String::new(),
                stderr: String::new(),
                stdout_truncated: false,
                stderr_truncated: false,
                exit_code: None,
                timed_out: false,
                spawn_error: Some(e.to_string()),
            }
        }
    };

    if let Some(mut stdin) = child.stdin.take() {
        let bytes = payload.to_string().into_bytes();
        let _ = stdin.write_all(&bytes).await;
        let _ = stdin.shutdown().await;
    }

    // Stream both pipes while waiting, keeping only bounded prefixes. Polling
    // all three futures together is essential: a hook that floods one stream
    // cannot block the other stream or the wait, and we never hold the whole
    // output in memory. The timeout covers the drain too, so a hook whose
    // grandchildren keep the pipes open cannot freeze the agent.
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let collect = async {
        tokio::try_join!(
            read_optional(stdout_pipe, HOOK_OUTPUT_LIMIT),
            read_optional(stderr_pipe, HOOK_OUTPUT_LIMIT),
            child.wait()
        )
    };

    match tokio::time::timeout(Duration::from_millis(timeout_ms), collect).await {
        Ok(Ok(((stdout, stdout_truncated), (stderr, stderr_truncated), status))) => HookOutput {
            stdout,
            stderr,
            stdout_truncated,
            stderr_truncated,
            exit_code: status.code(),
            timed_out: false,
            spawn_error: None,
        },
        Ok(Err(e)) => HookOutput {
            stdout: String::new(),
            stderr: String::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            exit_code: None,
            timed_out: false,
            spawn_error: Some(e.to_string()),
        },
        // Timed out: the child is dropped (kill_on_drop) and the hook ignored.
        Err(_) => HookOutput {
            stdout: String::new(),
            stderr: String::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            exit_code: None,
            timed_out: true,
            spawn_error: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(command: &str) -> HookSpec {
        HookSpec {
            command: command.to_string(),
            matcher: None,
            timeout_ms: Some(5_000),
        }
    }

    fn hook_output(stdout: &str, stderr: &str) -> HookOutput {
        HookOutput {
            stdout: stdout.to_string(),
            stderr: stderr.to_string(),
            stdout_truncated: false,
            stderr_truncated: false,
            exit_code: Some(0),
            timed_out: false,
            spawn_error: None,
        }
    }

    fn temp_workspace(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ai-hooks-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join(".ai")).unwrap();
        dir
    }

    #[test]
    fn parses_hooks_config() {
        let cfg: HooksConfig = serde_json::from_str(
            r#"{
                "pre_tool_use":  [{"command": "a", "matcher": "write_file", "timeoutMs": 1234}],
                "post_tool_use": [{"command": "b"}],
                "session_start": [{"command": "c"}]
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.pre_tool_use.len(), 1);
        assert_eq!(cfg.pre_tool_use[0].timeout_ms, Some(1234));
        assert_eq!(cfg.pre_tool_use[0].matcher.as_deref(), Some("write_file"));
        assert_eq!(cfg.post_tool_use.len(), 1);
        assert_eq!(cfg.session_start.len(), 1);
    }

    #[test]
    fn missing_file_yields_empty_config() {
        let dir = temp_workspace("missing");
        let cfg = load(&dir);
        assert!(cfg.pre_tool_use.is_empty());
        assert!(cfg.post_tool_use.is_empty());
        assert!(cfg.session_start.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn invalid_json_yields_empty_config() {
        let dir = temp_workspace("invalid");
        std::fs::write(dir.join(".ai").join("hooks.json"), "{not json").unwrap();
        let cfg = load(&dir);
        assert!(cfg.pre_tool_use.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn decide_denies_on_exit_code_two() {
        let out = HookOutput {
            stderr: "no writes allowed".into(),
            exit_code: Some(2),
            ..hook_output("", "")
        };
        assert_eq!(decide(&out), HookOutcome::Deny("no writes allowed".into()));
    }

    #[test]
    fn decide_denies_on_json_deny() {
        let out = hook_output(r#"{"decision":"deny","reason":"policy says no"}"#, "");
        assert_eq!(decide(&out), HookOutcome::Deny("policy says no".into()));
    }

    #[test]
    fn decide_fails_open_on_garbage_timeout_and_spawn_error() {
        let garbage = hook_output("not json", "");
        assert_eq!(decide(&garbage), HookOutcome::Pass);
        let timed = HookOutput {
            timed_out: true,
            ..garbage
        };
        assert_eq!(decide(&timed), HookOutcome::Pass);
        let spawn = HookOutput {
            exit_code: None,
            spawn_error: Some("boom".into()),
            ..hook_output("", "")
        };
        assert_eq!(decide(&spawn), HookOutcome::Pass);
    }

    #[test]
    fn matcher_filters_tools() {
        let dir = temp_workspace("matcher");
        let payload = payload("pre_tool_use", &dir, None, 1);
        let mut s = spec("exit 2");
        s.matcher = Some("read_file_range".into());
        // The hook would deny (exit 2) but its matcher excludes this tool.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let outcome = rt.block_on(run_hooks(
            &dir,
            std::slice::from_ref(&s),
            &payload,
            Some("write_file"),
        ));
        assert_eq!(outcome, HookOutcome::Pass);
        // Matching tool is denied.
        let outcome = rt.block_on(run_hooks(
            &dir,
            std::slice::from_ref(&s),
            &payload,
            Some("read_file_range"),
        ));
        assert_eq!(
            outcome,
            HookOutcome::Deny("blocked by a pre_tool_use hook (exit code 2)".into())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn live_hook_exit_code_two_denies() {
        let dir = temp_workspace("live-deny");
        let payload = payload("pre_tool_use", &dir, None, 7);
        let outcome = run_hooks(&dir, &[spec("exit 2")], &payload, Some("write_file")).await;
        assert_eq!(
            outcome,
            HookOutcome::Deny("blocked by a pre_tool_use hook (exit code 2)".into())
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn live_hook_pass_when_exit_zero() {
        let dir = temp_workspace("live-pass");
        let payload = payload("pre_tool_use", &dir, None, 7);
        let outcome = run_hooks(&dir, &[spec("exit 0")], &payload, Some("write_file")).await;
        assert_eq!(outcome, HookOutcome::Pass);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn session_start_collects_stdout() {
        let dir = temp_workspace("session-start");
        let p = payload("session_start", &dir, None, 3);
        let out = run_session_start(&dir, &[spec("echo hello-hooks")], &p).await;
        assert_eq!(out.as_deref(), Some("hello-hooks"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn print_file_command(name: &str) -> String {
        if cfg!(windows) {
            format!("type {name}")
        } else {
            format!("cat {name}")
        }
    }

    #[tokio::test]
    async fn capped_reader_keeps_prefix_and_reports_truncation() {
        let data = "abcdef".repeat(10);
        let mut cursor = std::io::Cursor::new(data.as_bytes().to_vec());
        let (text, truncated) = read_capped(&mut cursor, 10).await.unwrap();
        assert_eq!(text, "abcdefabcd");
        assert!(truncated);
        assert_eq!(
            cursor.position() as usize,
            data.len(),
            "the reader must consume the stream past the cap"
        );

        let mut cursor = std::io::Cursor::new(b"short".to_vec());
        let (text, truncated) = read_capped(&mut cursor, 10).await.unwrap();
        assert_eq!(text, "short");
        assert!(!truncated);
        assert_eq!(cursor.position(), 5);
    }

    #[tokio::test]
    async fn capped_reader_drains_past_cap_without_deadlock() {
        // A small duplex buffer makes the writer block unless the reader keeps
        // consuming after its retention cap is reached.
        let (mut writer, reader) = tokio::io::duplex(1024);
        let producer = tokio::spawn(async move {
            for _ in 0..64 {
                writer.write_all(&[b'z'; 1024]).await.unwrap();
            }
            writer.shutdown().await.unwrap();
        });
        let (text, truncated) = read_capped(reader, 100).await.unwrap();
        assert_eq!(text.len(), 100);
        assert!(truncated);
        tokio::time::timeout(Duration::from_secs(5), producer)
            .await
            .expect("writer should finish once the reader drains to EOF")
            .unwrap();
    }

    #[tokio::test]
    async fn live_hook_emitting_over_50k_stdout_is_capped() {
        let dir = temp_workspace("flood-stdout");
        std::fs::write(
            dir.join("flood.txt"),
            "x".repeat(HOOK_OUTPUT_LIMIT + 10_000),
        )
        .unwrap();
        let p = payload("pre_tool_use", &dir, None, 9);
        let out = run_hook(&dir, &spec(&print_file_command("flood.txt")), &p).await;
        assert_eq!(out.stdout.chars().count(), HOOK_OUTPUT_LIMIT);
        assert!(out.stdout_truncated);
        assert!(out.stderr.is_empty());
        assert_eq!(out.exit_code, Some(0));
        // The oversized garbage output must not turn into a deny.
        assert_eq!(decide(&out), HookOutcome::Pass);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn long_stderr_deny_reason_is_capped() {
        let out = HookOutput {
            stderr: "y".repeat(HOOK_OUTPUT_LIMIT + 10_000),
            stderr_truncated: true,
            exit_code: Some(2),
            ..hook_output("", "")
        };
        match decide(&out) {
            HookOutcome::Deny(reason) => {
                assert!(
                    reason.chars().count() <= HOOK_OUTPUT_LIMIT,
                    "deny reason must stay bounded: {}",
                    reason.chars().count()
                );
                assert!(reason.contains("truncated"));
            }
            other => panic!("expected Deny, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn live_long_stderr_deny_reason_is_capped() {
        let dir = temp_workspace("flood-stderr");
        std::fs::write(dir.join("loud.txt"), "y".repeat(HOOK_OUTPUT_LIMIT + 10_000)).unwrap();
        let p = payload("pre_tool_use", &dir, None, 9);
        let command = if cfg!(windows) {
            "type loud.txt 1>&2 & exit /B 2"
        } else {
            "cat loud.txt 1>&2; exit 2"
        };
        let out = run_hook(&dir, &spec(command), &p).await;
        assert_eq!(out.exit_code, Some(2));
        assert!(out.stderr_truncated);
        match decide(&out) {
            HookOutcome::Deny(reason) => {
                assert!(reason.chars().count() <= HOOK_OUTPUT_LIMIT);
                assert!(reason.contains("truncated"));
            }
            other => panic!("expected Deny, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn session_start_aggregate_output_is_capped() {
        let dir = temp_workspace("session-start-cap");
        let chunk = "z".repeat(20_000);
        std::fs::write(dir.join("chunk.txt"), &chunk).unwrap();
        let command = spec(&print_file_command("chunk.txt"));
        let p = payload("session_start", &dir, None, 3);
        let out = run_session_start(&dir, &[command.clone(), command.clone(), command], &p)
            .await
            .expect("non-empty hook output");
        assert!(
            out.chars().count() <= HOOK_OUTPUT_LIMIT,
            "aggregate must stay bounded: {}",
            out.chars().count()
        );
        assert!(out.contains("truncated"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
