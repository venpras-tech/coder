//! Read-only git views for the workspace explorer.
//!
//! Every command shells out to `git` with an argument vector (never a shell
//! string), runs it with `current_dir(root)`, and only ever executes read-only
//! subcommands: `rev-parse`, `status`, `diff`, `log` and `show`. Paths coming
//! from the frontend are validated with [`crate::commands::workspace_fs::resolve_within`].

use std::collections::HashMap;
use std::path::Path;

use crate::commands::workspace_fs::resolve_within;

/// ~200 KB is enough for a review pane while keeping IPC fast.
const DIFF_LIMIT: usize = 200 * 1024;
/// Untracked files larger than 1 MiB are reported with 0 lines.
const UNTRACKED_LINE_LIMIT: u64 = 1024 * 1024;

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GitFileChange {
    pub path: String,
    pub status: String,
    pub staged: bool,
    pub insertions: i64,
    pub deletions: i64,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GitStatus {
    pub branch: Option<String>,
    pub ahead: i32,
    pub behind: i32,
    pub files: Vec<GitFileChange>,
}

#[derive(serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GitCommit {
    pub hash: String,
    pub short_hash: String,
    pub subject: String,
    pub author: String,
    pub date: String,
}

/// Run git with an argument vector. No shell interpolation is involved.
async fn run_git(root: &str, args: &[&str]) -> Result<String, String> {
    let output = tokio::process::Command::new("git")
        .args(args)
        .current_dir(root)
        .output()
        .await
        .map_err(|e| format!("Failed to run git: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout)
        .replace("\r\n", "\n")
        .trim_end_matches('\r')
        .to_string();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr)
            .replace("\r\n", "\n")
            .trim()
            .to_string();
        let command = args.first().copied().unwrap_or("git");
        return Err(if stderr.is_empty() {
            format!("git {command} failed (exit {:?})", output.status.code())
        } else {
            stderr
        });
    }
    Ok(stdout)
}

/// Friendly "not a repository" error shared by all git commands.
async fn ensure_repo(root: &str) -> Result<(), String> {
    if !Path::new(root).is_dir() {
        return Err(format!("Not a git repository: {root}"));
    }
    let inside = run_git(root, &["-C", root, "rev-parse", "--is-inside-work-tree"]).await?;
    if inside.trim() == "true" {
        Ok(())
    } else {
        Err(format!("Not a git repository: {root}"))
    }
}

/// Git quotes unusual paths with C-style escaping. Decode the common escapes
/// so the UI sees the real path.
fn unquote_git_path(raw: &str) -> String {
    let text = raw.trim();
    if text.len() < 2 || !text.starts_with('"') || !text.ends_with('"') {
        return text.to_string();
    }
    let body: Vec<char> = text[1..text.len() - 1].chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < body.len() {
        if body[i] == '\\' && i + 1 < body.len() {
            i += 1;
            match body[i] {
                'n' => out.push('\n'),
                't' => out.push('\t'),
                'r' => out.push('\r'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                c @ '0'..='7' => {
                    let mut value = c.to_digit(8).unwrap_or(0);
                    let mut consumed = 1;
                    while consumed < 3 && i + 1 < body.len() {
                        match body[i + 1].to_digit(8) {
                            Some(v) => {
                                value = value * 8 + v;
                                i += 1;
                                consumed += 1;
                            }
                            None => break,
                        }
                    }
                    if let Some(ch) = char::from_u32(value) {
                        out.push(ch);
                    }
                }
                other => out.push(other),
            }
        } else {
            out.push(body[i]);
        }
        i += 1;
    }
    out
}

/// Pull a decimal count out of a tracking label such as `ahead 2`.
fn tracking_count(text: &str, label: &str) -> i32 {
    text.split_once(label)
        .and_then(|(_, tail)| tail.split(|c: char| !c.is_ascii_digit()).next())
        .filter(|digits| !digits.is_empty())
        .and_then(|digits| digits.parse().ok())
        .unwrap_or(0)
}

fn parse_branch_header(info: &str) -> (Option<String>, i32, i32) {
    let ahead = tracking_count(info, "ahead ");
    let behind = tracking_count(info, "behind ");
    // Drop `...origin/main` and the `[ahead n, behind m]` suffix.
    let name_part = match info.find(" [") {
        Some(i) => &info[..i],
        None => info,
    };
    let name_part = name_part
        .strip_prefix("No commits yet on ")
        .unwrap_or(name_part);
    let branch_name = name_part.split_once("...").map_or(name_part, |(b, _)| b);
    let branch_name = branch_name.trim();
    let branch =
        if branch_name.is_empty() || branch_name == "HEAD" || branch_name.contains("(no branch)") {
            None
        } else {
            Some(branch_name.to_string())
        };
    (branch, ahead, behind)
}

/// Porcelain v1 status codes: X = index, Y = worktree.
fn status_label(code: char, staged: bool) -> &'static str {
    match code {
        'M' | 'T' => "modified",
        'A' => "added",
        'D' => "deleted",
        'R' => "renamed",
        'C' => "added",
        '?' => "untracked",
        _ if staged => "staged",
        _ => "unknown",
    }
}

/// Parse `git status --porcelain=v1 --branch` output.
fn parse_porcelain(output: &str) -> (Option<String>, i32, i32, Vec<GitFileChange>) {
    let mut branch = None;
    let mut ahead = 0;
    let mut behind = 0;
    let mut files = Vec::new();

    for raw in output.lines() {
        let line = raw.trim_end_matches('\r');
        if line.is_empty() {
            continue;
        }
        if let Some(info) = line.strip_prefix("## ") {
            let (b, a, be) = parse_branch_header(info);
            branch = b;
            ahead = a;
            behind = be;
            continue;
        }
        let bytes = line.as_bytes();
        if bytes.len() < 3 {
            continue;
        }
        let x = bytes[0] as char;
        let y = bytes[1] as char;
        let mut path_part = &line[3..];
        // Rename/copy entries are printed as `old -> new`; keep the new name.
        if let Some((_, new)) = path_part.split_once(" -> ") {
            path_part = new;
        }
        let conflict = x == 'U' || y == 'U' || (x == 'A' && y == 'A') || (x == 'D' && y == 'D');
        let staged = x != ' ' && x != '?' && !conflict;
        let code = if x != ' ' && x != '?' { x } else { y };
        let status = if conflict {
            "conflict".to_string()
        } else {
            status_label(code, staged).to_string()
        };
        files.push(GitFileChange {
            path: unquote_git_path(path_part),
            status,
            staged,
            insertions: 0,
            deletions: 0,
        });
    }
    (branch, ahead, behind, files)
}

/// Parse `git diff --numstat` (or `--cached --numstat`). Binary files use `-`
/// for both counts and are reported as 0/0.
fn parse_numstat(output: &str) -> HashMap<String, (i64, i64)> {
    let mut stats = HashMap::new();
    for raw in output.lines() {
        let line = raw.trim_end_matches('\r');
        let mut parts = line.splitn(3, '\t');
        let (Some(added), Some(removed), Some(path)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        if path.is_empty() {
            continue;
        }
        let mut path = unquote_git_path(path);
        // Rename numstats are printed as `old => new`; align with the status path.
        if let Some((_, new)) = path.split_once(" => ") {
            path = new.to_string();
        }
        let added = if added == "-" {
            0
        } else {
            added.parse().unwrap_or(0)
        };
        let removed = if removed == "-" {
            0
        } else {
            removed.parse().unwrap_or(0)
        };
        let entry = stats.entry(path).or_insert((0, 0));
        entry.0 += added;
        entry.1 += removed;
    }
    stats
}

fn count_lines(bytes: &[u8]) -> i64 {
    let newlines = bytes.iter().filter(|&&b| b == b'\n').count() as i64;
    if !bytes.is_empty() && !bytes.ends_with(b"\n") {
        newlines + 1
    } else {
        newlines
    }
}

fn cap_diff(mut text: String) -> String {
    if text.len() <= DIFF_LIMIT {
        return text;
    }
    while text.len() > DIFF_LIMIT {
        text.pop();
    }
    text.push_str("\n… [diff truncated at 200 KB]\n");
    text
}

/// Synthesize a unified diff for a file git has never tracked.
fn untracked_diff(root: &str, path: &Path) -> String {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(_) => return String::new(),
    };
    let relative = std::path::absolute(root)
        .ok()
        .and_then(|r| path.strip_prefix(&r).ok())
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/");
    let content = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = content.lines().collect();
    let mut out = format!(
        "--- /dev/null\n+++ b/{relative}\n@@ -0,0 +1,{} @@\n",
        lines.len()
    );
    for line in lines {
        out.push('+');
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Read-only status: branch tracking, staged/unstaged paths and line counts.
#[tauri::command]
pub async fn git_status(root: String) -> Result<GitStatus, String> {
    ensure_repo(&root).await?;
    let porcelain = run_git(&root, &["status", "--porcelain=v1", "--branch"]).await?;
    let (branch, ahead, behind, mut files) = parse_porcelain(&porcelain);

    let staged = run_git(&root, &["diff", "--cached", "--numstat"]).await?;
    let unstaged = run_git(&root, &["diff", "--numstat"]).await?;
    let mut stats = parse_numstat(&staged);
    for (path, (added, removed)) in parse_numstat(&unstaged) {
        let entry = stats.entry(path).or_insert((0, 0));
        entry.0 += added;
        entry.1 += removed;
    }

    for file in &mut files {
        if let Some((added, removed)) = stats.get(&file.path) {
            file.insertions = *added;
            file.deletions = *removed;
        } else if file.status == "untracked" {
            if let Ok(path) = resolve_within(&root, &file.path) {
                if let Ok(meta) = std::fs::metadata(&path) {
                    if meta.is_file() && meta.len() < UNTRACKED_LINE_LIMIT {
                        if let Ok(bytes) = std::fs::read(&path) {
                            file.insertions = count_lines(&bytes);
                        }
                    }
                }
            }
        }
    }

    Ok(GitStatus {
        branch,
        ahead,
        behind,
        files,
    })
}

/// Read-only unified diff for one path (or all paths when `path` is `None`).
#[tauri::command]
pub async fn git_diff(root: String, path: Option<String>) -> Result<String, String> {
    ensure_repo(&root).await?;
    let resolved = match path.as_deref() {
        Some(p) => Some(resolve_within(&root, p)?),
        None => None,
    };
    let diff = match &resolved {
        Some(p) => {
            let arg = p.to_string_lossy();
            run_git(&root, &["diff", "HEAD", "--", &arg]).await?
        }
        None => run_git(&root, &["diff", "HEAD"]).await?,
    };
    if diff.is_empty() {
        // `git diff HEAD` reports nothing for untracked files. Show their
        // content as additions instead of an empty pane.
        if let Some(p) = resolved {
            if p.is_file() {
                return Ok(cap_diff(untracked_diff(&root, &p)));
            }
        }
    }
    Ok(cap_diff(diff))
}

/// Parse the `record-separator` log format used by `git_history`.
fn parse_history(output: &str) -> Vec<GitCommit> {
    output
        .lines()
        .filter_map(|raw| {
            let line = raw.trim_end_matches('\r');
            if line.is_empty() {
                return None;
            }
            let mut fields = line.splitn(5, '\x1f');
            Some(GitCommit {
                hash: fields.next()?.to_string(),
                short_hash: fields.next()?.to_string(),
                subject: fields.next()?.to_string(),
                author: fields.next()?.to_string(),
                date: fields.next()?.to_string(),
            })
        })
        .collect()
}

/// Read-only commit list, newest first (default 30 commits).
#[tauri::command]
pub async fn git_history(root: String, limit: Option<usize>) -> Result<Vec<GitCommit>, String> {
    ensure_repo(&root).await?;
    let n = limit.unwrap_or(30).clamp(1, 200);
    let out = run_git(
        &root,
        &[
            "log",
            "-n",
            &n.to_string(),
            "--pretty=format:%H%x1f%h%x1f%s%x1f%an%x1f%cI",
        ],
    )
    .await?;
    Ok(parse_history(&out))
}

/// Read-only stat + patch for one commit. The hash is hex-validated so it can
/// never be interpreted as a git option.
#[tauri::command]
pub async fn git_commit_diff(root: String, hash: String) -> Result<String, String> {
    if hash.is_empty() || hash.len() > 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Invalid commit hash: expected 1–64 hexadecimal characters".into());
    }
    ensure_repo(&root).await?;
    let out = run_git(&root, &["show", "--format=", "--stat", "--patch", &hash]).await?;
    Ok(cap_diff(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_porcelain_status_and_tracking() {
        let sample = concat!(
            "## main...origin/main [ahead 2, behind 1]\n",
            " M src/main.rs\n",
            "A  new.txt\n",
            "?? scratch.md\n",
            "R  old.rs -> new.rs\n",
            "UU conflict.rs\n",
        );
        let (branch, ahead, behind, files) = parse_porcelain(sample);
        assert_eq!(branch.as_deref(), Some("main"));
        assert_eq!(ahead, 2);
        assert_eq!(behind, 1);
        assert_eq!(files.len(), 5);

        assert_eq!(files[0].path, "src/main.rs");
        assert_eq!(files[0].status, "modified");
        assert!(!files[0].staged);

        assert_eq!(files[1].path, "new.txt");
        assert_eq!(files[1].status, "added");
        assert!(files[1].staged);

        assert_eq!(files[2].path, "scratch.md");
        assert_eq!(files[2].status, "untracked");
        assert!(!files[2].staged);

        assert_eq!(files[3].path, "new.rs");
        assert_eq!(files[3].status, "renamed");
        assert!(files[3].staged);

        assert_eq!(files[4].path, "conflict.rs");
        assert_eq!(files[4].status, "conflict");
        assert!(!files[4].staged);
    }

    #[test]
    fn parses_detached_and_bare_branch_headers() {
        assert_eq!(parse_branch_header("HEAD (no branch)").0, None);
        assert_eq!(
            parse_branch_header("No commits yet on trunk").0.as_deref(),
            Some("trunk")
        );
        assert_eq!(
            parse_branch_header("feature/no-tracking").0.as_deref(),
            Some("feature/no-tracking")
        );
    }

    #[test]
    fn parses_numstat_counts() {
        let stats = parse_numstat("12\t3\tsrc/a.rs\n-\t-\tbinary.png\n");
        assert_eq!(stats.get("src/a.rs"), Some(&(12, 3)));
        assert_eq!(stats.get("binary.png"), Some(&(0, 0)));
    }

    #[test]
    fn parses_history_records() {
        let line = "abcdef0123456789abcdef0123456789abcdef01\u{1f}abcdef0\u{1f}fix a bug\u{1f}Ada\u{1f}2026-01-02T03:04:05+00:00";
        let commits = parse_history(line);
        assert_eq!(commits.len(), 1);
        assert_eq!(commits[0].short_hash, "abcdef0");
        assert_eq!(commits[0].subject, "fix a bug");
        assert_eq!(commits[0].author, "Ada");
    }

    #[test]
    fn counts_lines_without_a_trailing_newline() {
        assert_eq!(count_lines(b"a\nb\n"), 2);
        assert_eq!(count_lines(b"a\nb"), 2);
        assert_eq!(count_lines(b""), 0);
    }

    #[test]
    fn validates_commit_hashes_before_passing_them_to_git() {
        let valid =
            |h: &str| !h.is_empty() && h.len() <= 64 && h.bytes().all(|b| b.is_ascii_hexdigit());
        assert!(valid("abc123"));
        assert!(valid(&"a".repeat(64)));
        assert!(!valid("--all"));
        assert!(!valid(&"a".repeat(65)));
    }
}
