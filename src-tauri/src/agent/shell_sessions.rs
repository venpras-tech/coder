//! Persistent line-oriented shell sessions for agent tools.
//!
//! This module is deliberately Tauri-free: it owns long-lived shell processes,
//! pumps their stdout/stderr into a bounded per-session ring buffer, and exposes
//! a small async API (`start` / `list` / `tail` / `write` / `stop`).
//!
//! On Windows we spawn `cmd` with **no arguments** (never `cmd /C`) so the
//! process stays alive between writes. Elsewhere we spawn `sh`.

use std::collections::{HashMap, VecDeque};
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::Mutex;

/// Maximum number of retained output lines per shell session.
const MAX_SHELL_LINES: usize = 400;
/// Maximum number of characters retained per output line.
const MAX_SHELL_LINE_CHARS: usize = 8_000;

/// Serializable snapshot of one persistent shell.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShellInfo {
    pub id: String,
    pub cwd: String,
    /// `"running"` | `"exited"` | `"stopped"`.
    pub status: String,
    pub started_at_ms: u64,
}

/// State shared between the registry, the stdin writer and the output pumps.
struct SessionInner {
    id: String,
    cwd: String,
    started_at_ms: u64,
    status: Mutex<String>,
    output: Mutex<VecDeque<String>>,
    stdin: Mutex<Option<ChildStdin>>,
}

impl SessionInner {
    async fn info(&self) -> ShellInfo {
        ShellInfo {
            id: self.id.clone(),
            cwd: self.cwd.clone(),
            status: self.status.lock().await.clone(),
            started_at_ms: self.started_at_ms,
        }
    }

    async fn set_status(&self, status: &str) {
        let mut current = self.status.lock().await;
        *current = status.to_string();
    }
}

/// One live process plus its shared, lockable state.
struct ShellSession {
    inner: Arc<SessionInner>,
    child: Child,
}

/// Registry of persistent shells. Safe to share behind an `Arc`.
#[derive(Default)]
pub struct ShellSessions {
    sessions: Mutex<HashMap<String, ShellSession>>,
    next_id: AtomicU64,
}

impl ShellSessions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawn a persistent interactive shell, optionally seeding it with one
    /// command line. The command is written to stdin (with a trailing newline
    /// when needed); output is buffered asynchronously and readable via `tail`.
    pub async fn start(
        &self,
        command: Option<&str>,
        cwd: Option<&std::path::Path>,
    ) -> Result<ShellInfo, String> {
        let cwd = match cwd {
            Some(path) => path.to_path_buf(),
            None => std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from(".")),
        };

        let mut cmd = Command::new(shell_program());
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .current_dir(&cwd)
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to start shell session: {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Shell session stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Shell session stdout unavailable".to_string())?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| "Shell session stderr unavailable".to_string())?;

        let seq = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        let inner = Arc::new(SessionInner {
            id: format!("shell-{seq}"),
            cwd: cwd.to_string_lossy().into_owned(),
            started_at_ms: now_ms(),
            status: Mutex::new("running".to_string()),
            output: Mutex::new(VecDeque::new()),
            stdin: Mutex::new(Some(stdin)),
        });
        let id = inner.id.clone();

        {
            let mut sessions = self.sessions.lock().await;
            sessions.insert(
                id.clone(),
                ShellSession {
                    inner: Arc::clone(&inner),
                    child,
                },
            );
        }

        tokio::spawn(pump(BufReader::new(stdout), Arc::clone(&inner)));
        tokio::spawn(pump(BufReader::new(stderr), Arc::clone(&inner)));

        if let Some(command) = command {
            if let Err(err) = self.write(&id, command).await {
                let _ = self.stop(&id).await;
                return Err(err);
            }
        }

        Ok(inner.info().await)
    }

    /// Snapshot all shells, oldest first.
    pub async fn list(&self) -> Vec<ShellInfo> {
        let inners: Vec<Arc<SessionInner>> = {
            let sessions = self.sessions.lock().await;
            sessions
                .values()
                .map(|session| Arc::clone(&session.inner))
                .collect()
        };

        let mut infos = Vec::with_capacity(inners.len());
        for inner in inners {
            infos.push(inner.info().await);
        }
        infos.sort_by(|a, b| {
            a.started_at_ms
                .cmp(&b.started_at_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        infos
    }

    /// Return the last `lines` buffered output lines (oldest of the window
    /// first). Returns an error for an unknown session.
    pub async fn tail(&self, id: &str, lines: usize) -> Result<Vec<String>, String> {
        let inner = {
            let sessions = self.sessions.lock().await;
            Arc::clone(
                &sessions
                    .get(id)
                    .ok_or_else(|| format!("Unknown shell session: {id}"))?
                    .inner,
            )
        };
        if lines == 0 {
            return Ok(Vec::new());
        }

        let output = inner.output.lock().await;
        Ok(output
            .iter()
            .rev()
            .take(lines)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect())
    }

    /// Write one line to a running shell's stdin.
    pub async fn write(&self, id: &str, line: &str) -> Result<(), String> {
        let inner = {
            let sessions = self.sessions.lock().await;
            Arc::clone(
                &sessions
                    .get(id)
                    .ok_or_else(|| format!("Unknown shell session: {id}"))?
                    .inner,
            )
        };

        let status = inner.status.lock().await.clone();
        if status != "running" {
            return Err(format!("Shell session {id} is {status}"));
        }

        let mut stdin_guard = inner.stdin.lock().await;
        let stdin = stdin_guard
            .as_mut()
            .ok_or_else(|| format!("Shell session {id} stdin unavailable"))?;
        stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|e| format!("Failed to write to shell session {id}: {e}"))?;
        if !line.ends_with('\n') {
            stdin
                .write_all(b"\n")
                .await
                .map_err(|e| format!("Failed to write to shell session {id}: {e}"))?;
        }
        stdin
            .flush()
            .await
            .map_err(|e| format!("Failed to flush shell session {id}: {e}"))?;
        Ok(())
    }

    /// Terminate and forget a shell. Missing sessions are reported clearly.
    pub async fn stop(&self, id: &str) -> Result<(), String> {
        let session = {
            let mut sessions = self.sessions.lock().await;
            sessions
                .remove(id)
                .ok_or_else(|| format!("Unknown shell session: {id}"))?
        };

        session.inner.set_status("stopped").await;
        let mut child = session.child;
        let _ = child.kill().await;
        Ok(())
    }
}

fn shell_program() -> &'static str {
    #[cfg(windows)]
    {
        "cmd"
    }
    #[cfg(not(windows))]
    {
        "sh"
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

/// Read a stream line by line and append each (truncated) line to the shared
/// ring buffer. EOF or a read error means the shell is gone; the pumps never
/// overwrite an explicit `"stopped"` status set by `stop`.
async fn pump(
    reader: impl tokio::io::AsyncBufRead + Unpin + Send + 'static,
    inner: Arc<SessionInner>,
) {
    let mut lines = reader.lines();
    loop {
        match lines.next_line().await {
            Ok(Some(line)) => append_line(&inner, line).await,
            Ok(None) => break,
            Err(_) => break,
        }
    }

    let mut status = inner.status.lock().await;
    if status.as_str() == "running" {
        *status = "exited".to_string();
    }
}

async fn append_line(inner: &SessionInner, line: String) {
    let line = truncate_line(&line);
    let mut output = inner.output.lock().await;
    while output.len() >= MAX_SHELL_LINES {
        output.pop_front();
    }
    output.push_back(line);
}

/// Truncate on char boundaries, keeping the result at or below the limit. When
/// truncation happens the final character is replaced with an ellipsis.
fn truncate_line(line: &str) -> String {
    let mut chars = line.chars();
    let mut out: String = chars.by_ref().take(MAX_SHELL_LINE_CHARS).collect();
    if chars.next().is_some() && !out.is_empty() {
        out.pop();
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_inner() -> SessionInner {
        SessionInner {
            id: "shell-test".into(),
            cwd: ".".into(),
            started_at_ms: 7,
            status: Mutex::new("running".into()),
            output: Mutex::new(VecDeque::new()),
            stdin: Mutex::new(None),
        }
    }

    #[tokio::test]
    async fn list_is_empty_by_default() {
        assert!(ShellSessions::default().list().await.is_empty());
    }

    #[tokio::test]
    async fn tail_missing_session_errors() {
        let sessions = ShellSessions::default();
        let err = sessions.tail("missing", 10).await.unwrap_err();
        assert!(err.contains("missing"));
        assert!(err.to_lowercase().contains("unknown"));
    }

    #[tokio::test]
    async fn write_missing_session_errors() {
        let sessions = ShellSessions::default();
        let err = sessions.write("missing", "echo hi").await.unwrap_err();
        assert!(err.contains("missing"));
        assert!(err.to_lowercase().contains("unknown"));
    }

    #[tokio::test]
    async fn stop_missing_session_errors() {
        let sessions = ShellSessions::default();
        let err = sessions.stop("missing").await.unwrap_err();
        assert!(err.contains("missing"));
        assert!(err.to_lowercase().contains("unknown"));
    }

    #[test]
    fn truncates_long_lines_on_char_boundaries() {
        let long = "漢".repeat(MAX_SHELL_LINE_CHARS + 10);
        let short = truncate_line(&long);
        assert_eq!(short.chars().count(), MAX_SHELL_LINE_CHARS);
        assert!(short.ends_with('…'));

        let exact = "a".repeat(MAX_SHELL_LINE_CHARS);
        assert_eq!(truncate_line(&exact), exact);
    }

    #[tokio::test]
    async fn ring_buffer_keeps_only_newest_lines() {
        let inner = test_inner();
        for i in 0..(MAX_SHELL_LINES + 5) {
            append_line(&inner, format!("line {i}")).await;
        }
        let output = inner.output.lock().await;
        assert_eq!(output.len(), MAX_SHELL_LINES);
        assert_eq!(output.front().unwrap(), "line 5");
        assert_eq!(
            output.back().unwrap(),
            &format!("line {}", MAX_SHELL_LINES + 4)
        );
    }
}
