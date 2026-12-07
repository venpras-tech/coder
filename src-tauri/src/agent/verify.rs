//! Post-edit verify harness: runs an explicit `.ai/verify.json` command or a
//! per-language default and reports the outcome. Output is always text — a
//! failed spawn / timeout / non-zero exit is reported, never propagated.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::Deserialize;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Schema for `{workspace}/.ai/verify.json`.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct VerifyConfig {
    pub command: String,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

/// Outcome of one verify process (or the aggregate for a verify pass).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VerifyRun {
    pub ok: bool,
    /// Human-readable command that ran (empty for LSP-only passes).
    pub command: String,
    pub exit_code: Option<i32>,
    pub report: String,
}

/// Read `.ai/verify.json` from `workspace`. Returns `None` when the file is
/// absent, unparseable, or has a blank command.
pub fn load_verify_config(workspace: &Path) -> Option<VerifyConfig> {
    let raw = std::fs::read_to_string(workspace.join(".ai").join("verify.json")).ok()?;
    let cfg: VerifyConfig = serde_json::from_str(&raw).ok()?;
    if cfg.command.trim().is_empty() {
        return None;
    }
    Some(cfg)
}

impl VerifyConfig {
    /// `cwd` relative to the workspace (absolute paths are used as-is).
    pub fn resolved_cwd(&self, workspace: &Path) -> PathBuf {
        match self.cwd.as_deref() {
            Some(c) if !c.trim().is_empty() => {
                let p = PathBuf::from(c);
                if p.is_absolute() {
                    p
                } else {
                    workspace.join(p)
                }
            }
            _ => workspace.to_path_buf(),
        }
    }

    pub fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_secs.unwrap_or(120))
    }

    /// Wrap the configured command string in the platform shell.
    pub fn shell_command(&self) -> (&'static str, Vec<String>) {
        if cfg!(windows) {
            ("cmd", vec!["/C".into(), self.command.clone()])
        } else {
            ("sh", vec!["-c".into(), self.command.clone()])
        }
    }
}

/// Per-language default verify command for the edited files, or `None` when no
/// manifest / toolchain marker matches.
pub fn default_command(
    workspace: &Path,
    edited_files: &[String],
) -> Option<(&'static str, Vec<String>)> {
    let has_rs = edited_files.iter().any(|p| p.ends_with(".rs"));
    let has_ts = edited_files.iter().any(|p| {
        p.ends_with(".ts") || p.ends_with(".tsx") || p.ends_with(".js") || p.ends_with(".jsx")
    });
    let has_py = edited_files.iter().any(|p| p.ends_with(".py"));

    if has_rs && workspace.join("Cargo.toml").is_file() {
        Some(("cargo", vec!["check".into()]))
    } else if has_ts && workspace.join("tsconfig.json").is_file() {
        Some(("npx", vec!["tsc".into(), "--noEmit".into()]))
    } else if has_py {
        let mut args = vec!["-m".into(), "py_compile".into()];
        args.extend(edited_files.iter().cloned());
        Some(("python", args))
    } else {
        None
    }
}

fn is_cancelled(cancel: Option<&CancellationToken>) -> bool {
    cancel.is_some_and(|token| token.is_cancelled())
}

/// Pump one piped stream into a channel in bounded chunks. The `None` sentinel
/// marks EOF; the cancel token lets a dead job stop reading between chunks.
fn spawn_output_reader<R>(
    mut reader: R,
    tx: mpsc::UnboundedSender<Option<Vec<u8>>>,
    cancel: Option<CancellationToken>,
) where
    R: AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut chunk = [0u8; 8192];
        loop {
            if is_cancelled(cancel.as_ref()) {
                let _ = tx.send(None);
                return;
            }
            match reader.read(&mut chunk).await {
                Ok(0) => {
                    let _ = tx.send(None);
                    return;
                }
                Ok(n) => {
                    if tx.send(Some(chunk[..n].to_vec())).is_err() {
                        return;
                    }
                }
                Err(_) => {
                    let _ = tx.send(None);
                    return;
                }
            }
        }
    });
}

/// Best-effort kill + bounded reap, used on cancel/timeout so no child is left
/// running after the job returns.
async fn terminate(child: &mut tokio::process::Child) {
    let _ = tokio::time::timeout(Duration::from_millis(500), child.kill()).await;
    let _ = tokio::time::timeout(Duration::from_millis(200), child.wait()).await;
}

fn append_output(report: &mut String, stdout: &[u8], stderr: &[u8]) {
    let stdout = String::from_utf8_lossy(stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(stderr).trim().to_string();
    if !stdout.is_empty() {
        report.push_str("\n--- stdout ---\n");
        report.push_str(&truncate(&stdout));
    }
    if !stderr.is_empty() {
        report.push_str("\n--- stderr ---\n");
        report.push_str(&truncate(&stderr));
    }
}

fn interrupted_run(display: &str, stdout: &[u8], stderr: &[u8], reason: &str) -> VerifyRun {
    let mut report = format!("ran `{display}` ({reason})");
    append_output(&mut report, stdout, stderr);
    report.push_str(match reason {
        "cancelled" => "\n(verify cancelled)",
        "timeout" => "\n(verify timed out)",
        _ => "\n(verify process wait failed)",
    });
    VerifyRun {
        ok: false,
        command: display.to_string(),
        exit_code: None,
        report,
    }
}

/// Run `program args` in `cwd`, capturing combined output within `timeout`.
pub async fn run_process(
    program: &str,
    args: &[String],
    cwd: &Path,
    timeout: Duration,
) -> VerifyRun {
    run_process_with_cancel(program, args, cwd, timeout, None).await
}

/// Cancellation-aware form of [`run_process`]: the token is checked before
/// spawn, between output chunks and during every short bounded wait; the child
/// is killed when a cancel (or the timeout) lands.
pub async fn run_process_with_cancel(
    program: &str,
    args: &[String],
    cwd: &Path,
    timeout: Duration,
    cancel: Option<&CancellationToken>,
) -> VerifyRun {
    let display = format!("{program} {}", args.join(" "));
    if is_cancelled(cancel) {
        return interrupted_run(&display, &[], &[], "cancelled");
    }

    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    #[cfg(windows)]
    {
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            return VerifyRun {
                ok: false,
                command: display,
                exit_code: None,
                report: format!("could not start `{program}` (is it installed?): {e}"),
            }
        }
    };

    let (out_tx, mut out_rx) = mpsc::unbounded_channel();
    let (err_tx, mut err_rx) = mpsc::unbounded_channel();
    let reader_cancel = cancel.cloned();
    if let Some(stdout) = child.stdout.take() {
        spawn_output_reader(stdout, out_tx, reader_cancel.clone());
    }
    if let Some(stderr) = child.stderr.take() {
        spawn_output_reader(stderr, err_tx, reader_cancel);
    }

    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut stdout_done = false;
    let mut stderr_done = false;
    let mut status: Option<std::process::ExitStatus> = None;
    let mut interrupted: Option<&str> = None;
    let deadline = Instant::now() + timeout;

    'wait: loop {
        if is_cancelled(cancel) {
            interrupted = Some("cancelled");
            break 'wait;
        }
        // Drain every chunk already available, but stay responsive to cancel
        // even when a noisy command produces output faster than we consume it.
        while let Ok(msg) = out_rx.try_recv() {
            if is_cancelled(cancel) {
                interrupted = Some("cancelled");
                break 'wait;
            }
            match msg {
                Some(chunk) => stdout.extend_from_slice(&chunk),
                None => stdout_done = true,
            }
        }
        while let Ok(msg) = err_rx.try_recv() {
            if is_cancelled(cancel) {
                interrupted = Some("cancelled");
                break 'wait;
            }
            match msg {
                Some(chunk) => stderr.extend_from_slice(&chunk),
                None => stderr_done = true,
            }
        }

        if stdout_done && stderr_done {
            // A short bounded wait keeps a wedged child from holding the job;
            // if it has not exited yet we come back around and re-check cancel.
            let budget = deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(200));
            match tokio::time::timeout(budget, child.wait()).await {
                Ok(Ok(exit)) => {
                    status = Some(exit);
                    break 'wait;
                }
                Ok(Err(_)) => {
                    interrupted = Some("wait error");
                    break 'wait;
                }
                Err(_) if is_cancelled(cancel) => {
                    interrupted = Some("cancelled");
                    break 'wait;
                }
                Err(_) if Instant::now() >= deadline => {
                    interrupted = Some("timeout");
                    break 'wait;
                }
                Err(_) => continue 'wait,
            }
        }

        if Instant::now() >= deadline {
            interrupted = Some("timeout");
            break 'wait;
        }
        // Short bounded sleep rather than a single long wait, so cancel lands
        // within ~25ms even for a quiet process.
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    if interrupted.is_some() {
        terminate(&mut child).await;
        let reason = interrupted.unwrap_or("cancelled");
        return interrupted_run(&display, &stdout, &stderr, reason);
    }

    let exit = status.expect("verify process must have exited");
    let success = exit.success();
    let exit_code = exit.code();
    let mut report = format!("ran `{display}` (exit {})", exit_code.unwrap_or(-1));
    append_output(&mut report, &stdout, &stderr);
    report.push_str(if success {
        "\n(no errors detected)"
    } else {
        "\n(verify found errors/warnings — see above)"
    });
    VerifyRun {
        ok: success,
        command: display,
        exit_code,
        report,
    }
}

/// Run the verify pass for `workspace`: `.ai/verify.json` if present, else a
/// per-language default, plus LSP diagnostics for the edited files. Returns
/// `None` when nothing applies (no command and no diagnostics).
pub async fn run(
    workspace: &Path,
    edited_files: &[String],
    lsp: Option<&std::sync::Arc<crate::lsp::LspManager>>,
) -> Option<VerifyRun> {
    run_with_cancel(workspace, edited_files, lsp, None).await
}

fn cancelled_verify(command: &str) -> VerifyRun {
    VerifyRun {
        ok: false,
        command: command.to_string(),
        exit_code: None,
        report: if command.is_empty() {
            "verify cancelled".to_string()
        } else {
            format!("verify cancelled while running `{command}`")
        },
    }
}

/// Cancellation-aware form of [`run`]. The same token reaches the spawned
/// verify process and every LSP diagnostics wait; a cancelled pass always
/// reports a failed, cancelled run instead of partial success.
pub async fn run_with_cancel(
    workspace: &Path,
    edited_files: &[String],
    lsp: Option<&std::sync::Arc<crate::lsp::LspManager>>,
    cancel: Option<&CancellationToken>,
) -> Option<VerifyRun> {
    if is_cancelled(cancel) {
        return Some(cancelled_verify(""));
    }

    let mut parts: Vec<String> = Vec::new();
    let mut ok = true;
    let mut command = String::new();
    let mut exit_code = None;

    if let Some(cfg) = load_verify_config(workspace) {
        let (program, args) = cfg.shell_command();
        command = cfg.command.clone();
        let run = run_process_with_cancel(
            program,
            &args,
            &cfg.resolved_cwd(workspace),
            cfg.timeout(),
            cancel,
        )
        .await;
        if is_cancelled(cancel) {
            return Some(cancelled_verify(&command));
        }
        ok &= run.ok;
        exit_code = run.exit_code;
        parts.push(run.report);
    }
    // NOTE: the per-language default (`cargo check` / `tsc --noEmit`) is
    // intentionally NOT run here. It sits on the agent's critical path before
    // the next model step and can take minutes on a large project, while the
    // model is already instructed to run the relevant test/typecheck itself.
    // A workspace can opt in with `.ai/verify.json`; otherwise this pass stays
    // fast (LSP diagnostics only). `default_command` is retained for API/tests
    // and for callers that explicitly want the heuristic.

    if let Some(lsp) = lsp {
        for path in edited_files {
            if is_cancelled(cancel) {
                return Some(cancelled_verify(&command));
            }
            if let Some(res) = lsp.diagnostics_path_with_cancel(Path::new(path), cancel) {
                let lines = lsp_diag_lines(res);
                if !lines.is_empty() {
                    ok = false;
                    let mut block = "LSP diagnostics for edited files:".to_string();
                    for l in lines {
                        block.push('\n');
                        block.push_str(&l);
                    }
                    parts.push(block);
                }
            }
        }
    }

    if is_cancelled(cancel) {
        return Some(cancelled_verify(&command));
    }

    if parts.is_empty() {
        None
    } else {
        Some(VerifyRun {
            ok,
            command,
            exit_code,
            report: parts.join("\n"),
        })
    }
}

/// One line per finding from a resolved [`crate::lsp::LspDiagnostics`] probe,
/// formatted for the verify report. Empty when the server reported nothing
/// (clean file skips the block entirely).
pub fn lsp_diag_lines(res: crate::lsp::LspDiagnostics) -> Vec<String> {
    let Some(server) = res.server.as_deref() else {
        return Vec::new();
    };
    let mut lines = Vec::new();
    for d in res.diagnostics {
        let rel = std::path::Path::new(&d.path)
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| d.path.clone());
        let code = d
            .code
            .as_deref()
            .map(|c| format!(" ({c})"))
            .unwrap_or_default();
        lines.push(format!(
            "- {rel}:{line}:{col} [{severity}] {message}{code} (via {server})",
            rel = rel,
            line = d.line,
            col = d.column,
            severity = d.severity,
            message = d.message,
            code = code,
            server = server,
        ));
    }
    lines
}

fn truncate(s: &str) -> String {
    const LIMIT: usize = 4000;
    if s.len() <= LIMIT {
        return s.to_string();
    }
    let mut end = LIMIT;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}… [truncated]", &s[..end])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_parses_camel_case_and_defaults() {
        let cfg: VerifyConfig =
            serde_json::from_str(r#"{ "command": "npm test", "cwd": ".", "timeoutSecs": 30 }"#)
                .unwrap();
        assert_eq!(cfg.command, "npm test");
        assert_eq!(
            cfg.resolved_cwd(Path::new("D:/ws")),
            PathBuf::from("D:/ws/.")
        );
        assert_eq!(cfg.timeout(), Duration::from_secs(30));

        let bare: VerifyConfig = serde_json::from_str(r#"{ "command": "make" }"#).unwrap();
        assert_eq!(bare.cwd, None);
        assert_eq!(bare.timeout(), Duration::from_secs(120));
        assert_eq!(
            bare.resolved_cwd(Path::new("D:/ws")),
            PathBuf::from("D:/ws")
        );
    }

    #[test]
    fn load_verify_config_reads_and_rejects_blank() {
        let root = std::env::temp_dir().join(format!("verify-cfg-{}", std::process::id()));
        let ai = root.join(".ai");
        std::fs::create_dir_all(&ai).unwrap();

        std::fs::write(ai.join("verify.json"), r#"{ "command": "npm test" }"#).unwrap();
        assert_eq!(load_verify_config(&root).unwrap().command, "npm test");

        std::fs::write(ai.join("verify.json"), r#"{ "command": "  " }"#).unwrap();
        assert!(load_verify_config(&root).is_none());

        std::fs::write(ai.join("verify.json"), "not json").unwrap();
        assert!(load_verify_config(&root).is_none());

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn default_command_matches_by_language_and_manifest() {
        let root = std::env::temp_dir().join(format!("verify-def-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]").unwrap();

        assert_eq!(
            default_command(&root, &["src/main.rs".into()]),
            Some(("cargo", vec!["check".to_string()]))
        );
        assert!(default_command(&root, &["README.md".into()]).is_none());

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn lsp_diag_lines_formats_findings_only() {
        let res = crate::lsp::LspDiagnostics {
            server: Some("rust-analyzer".into()),
            diagnostics: vec![crate::lsp::LspDiagnostic {
                path: "src/main.rs".into(),
                line: 2,
                column: 13,
                severity: "error".into(),
                message: "expected expression, found `;`".into(),
                code: Some("syntax-error".into()),
            }],
        };
        let lines = lsp_diag_lines(res);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("main.rs:2:13"));
        assert!(lines[0].contains("[error] expected expression, found `;` (syntax-error)"));
        assert!(lines[0].contains("(via rust-analyzer)"));

        let none = lsp_diag_lines(crate::lsp::LspDiagnostics {
            server: None,
            diagnostics: Vec::new(),
        });
        assert!(none.is_empty());

        let clean = lsp_diag_lines(crate::lsp::LspDiagnostics {
            server: Some("rust-analyzer".into()),
            diagnostics: Vec::new(),
        });
        assert!(clean.is_empty());
    }

    fn echo_command() -> (&'static str, Vec<String>) {
        #[cfg(windows)]
        {
            ("cmd", vec!["/C".into(), "echo verify-ok".into()])
        }
        #[cfg(not(windows))]
        {
            ("sh", vec!["-c".into(), "echo verify-ok".into()])
        }
    }

    fn long_command() -> (&'static str, Vec<String>) {
        #[cfg(windows)]
        {
            ("ping", vec!["-n".into(), "30".into(), "127.0.0.1".into()])
        }
        #[cfg(not(windows))]
        {
            ("sleep", vec!["30".into()])
        }
    }

    #[tokio::test]
    async fn run_process_without_a_token_reports_output() {
        let (program, args) = echo_command();
        let run = run_process(
            program,
            &args,
            &std::env::temp_dir(),
            Duration::from_secs(10),
        )
        .await;
        assert!(run.ok, "{}", run.report);
        assert!(run.report.contains("verify-ok"));
        assert_eq!(run.exit_code, Some(0));
    }

    #[tokio::test]
    async fn pre_cancelled_token_skips_the_process() {
        let (program, args) = echo_command();
        let token = CancellationToken::new();
        token.cancel();
        let started = Instant::now();
        let run = run_process_with_cancel(
            program,
            &args,
            &std::env::temp_dir(),
            Duration::from_secs(10),
            Some(&token),
        )
        .await;
        assert!(!run.ok);
        assert!(run.report.contains("cancelled"), "{}", run.report);
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn cancel_kills_a_running_process() {
        let (program, args) = long_command();
        let token = CancellationToken::new();
        let worker_token = token.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            worker_token.cancel();
        });
        let started = Instant::now();
        let run = tokio::time::timeout(
            Duration::from_secs(8),
            run_process_with_cancel(
                program,
                &args,
                &std::env::temp_dir(),
                Duration::from_secs(60),
                Some(&token),
            ),
        )
        .await
        .expect("verify must return promptly after cancel");
        assert!(!run.ok);
        assert!(run.report.contains("cancelled"), "{}", run.report);
        assert!(
            started.elapsed() < Duration::from_secs(6),
            "cancel took {:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn run_with_cancel_honours_a_pre_cancelled_token() {
        let root = std::env::temp_dir().join(format!("verify-cancelled-{}", std::process::id()));
        let ai = root.join(".ai");
        std::fs::create_dir_all(&ai).unwrap();
        std::fs::write(ai.join("verify.json"), r#"{ "command": "echo nope" }"#).unwrap();

        let token = CancellationToken::new();
        token.cancel();
        let run = run_with_cancel(&root, &[], None, Some(&token))
            .await
            .expect("cancelled verify pass still reports a run");
        assert!(!run.ok);
        assert!(run.report.contains("cancelled"), "{}", run.report);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
