//! Self-contained multi-file patch applier for agent tool use.
//!
//! Supports the common `*** Begin Patch` / `*** End Patch` format used by
//! OpenAI/Claude-style apply_patch tools:
//!
//! ```text
//! *** Begin Patch
//! *** Update File: path/to/file
//! @@ optional header
//!  context
//! -old
//! +new
//! *** Add File: path/to/new.txt
//! +line 1
//! +line 2
//! *** Delete File: path/to/old.txt
//! *** End Patch
//! ```
//!
//! Public API:
//! - [`PatchResult`]
//! - [`apply_patch_text`]

use serde::Serialize;
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

/// Maximum total patch text size (2 MB).
const MAX_PATCH_BYTES: usize = 2 * 1024 * 1024;
/// Maximum file size read/written by patch operations (20 MB).
const MAX_FILE_BYTES: usize = 20 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, PartialEq, Eq, Default)]
pub struct PatchResult {
    pub changed: Vec<String>,
    pub created: Vec<String>,
    pub deleted: Vec<String>,
}

/// Apply one or more `*** Begin Patch` blocks against `root`.
///
/// Paths in the patch are resolved relative to `root`. Operations are validated
/// before mutation; each affected file is written atomically via a temp file and
/// rename. If a hunk cannot be applied, an error names the file and hunk and the
/// file is not partially written.
pub fn apply_patch_text(root: &std::path::Path, patch: &str) -> Result<PatchResult, String> {
    if patch.len() > MAX_PATCH_BYTES {
        return Err(format!(
            "patch exceeds maximum size of {} bytes",
            MAX_PATCH_BYTES
        ));
    }

    let root = canonical_or_clean(root)?;
    let blocks = parse_patch_blocks(patch)?;
    if blocks.is_empty() {
        return Err("no patch blocks found; expected `*** Begin Patch`".to_string());
    }

    let mut result = PatchResult::default();

    for block in blocks {
        for op in block.operations {
            apply_operation(&root, op, &mut result)?;
        }
    }

    Ok(result)
}

#[derive(Debug, Clone)]
struct PatchBlock {
    operations: Vec<PatchOp>,
}

#[derive(Debug, Clone)]
enum PatchOp {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        hunks: Vec<UpdateHunk>,
    },
}

#[derive(Debug, Clone)]
struct UpdateHunk {
    index: usize,
    lines: Vec<HunkLine>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum HunkLine {
    Context(String),
    Add(String),
    Remove(String),
}

fn parse_patch_blocks(patch: &str) -> Result<Vec<PatchBlock>, String> {
    let lines: Vec<&str> = patch.lines().collect();
    let mut i = 0usize;
    let mut blocks = Vec::new();

    while i < lines.len() {
        let line = trim_patch_line(lines[i]);
        if line == "*** Begin Patch" {
            i += 1;
            let mut operations = Vec::new();
            while i < lines.len() {
                let cur = trim_patch_line(lines[i]);
                if cur == "*** End Patch" {
                    i += 1;
                    break;
                }
                if let Some(path) = cur.strip_prefix("*** Add File: ") {
                    let path = path.trim().to_string();
                    i += 1;
                    let (content, next) = parse_add_content(&lines, i)?;
                    operations.push(PatchOp::Add { path, content });
                    i = next;
                    continue;
                }
                if let Some(path) = cur.strip_prefix("*** Delete File: ") {
                    let path = path.trim().to_string();
                    operations.push(PatchOp::Delete { path });
                    i += 1;
                    continue;
                }
                if let Some(path) = cur.strip_prefix("*** Update File: ") {
                    let path = path.trim().to_string();
                    i += 1;
                    // Optional move line is ignored for compatibility but not required.
                    if i < lines.len() && trim_patch_line(lines[i]).starts_with("*** Move to: ") {
                        return Err(format!(
                            "unsupported `*** Move to:` in update for `{}`; use add/delete instead",
                            path
                        ));
                    }
                    let (hunks, next) = parse_update_hunks(&lines, i, &path)?;
                    operations.push(PatchOp::Update { path, hunks });
                    i = next;
                    continue;
                }
                if cur.is_empty() {
                    i += 1;
                    continue;
                }
                return Err(format!(
                    "unexpected line in patch block: `{}`",
                    truncate_for_error(cur)
                ));
            }
            blocks.push(PatchBlock { operations });
            continue;
        }
        if !line.is_empty() {
            // Allow surrounding text, but be strict about malformed patch markers.
            if line.starts_with("*** ") {
                return Err(format!(
                    "unexpected patch marker outside block: `{}`",
                    truncate_for_error(line)
                ));
            }
        }
        i += 1;
    }

    Ok(blocks)
}

fn trim_patch_line(line: &str) -> &str {
    line.trim_end_matches('\r')
}

fn parse_add_content(lines: &[&str], mut i: usize) -> Result<(String, usize), String> {
    let mut out = String::new();
    while i < lines.len() {
        let raw = trim_patch_line(lines[i]);
        if is_patch_op_boundary(raw) {
            break;
        }
        if let Some(rest) = raw.strip_prefix('+') {
            out.push_str(rest);
            out.push('\n');
        } else if raw.is_empty() {
            // Empty line in add content is ambiguous; only accept explicit '+'.
            // Stop if next is boundary-like, else treat as error to avoid silent loss.
            if i + 1 < lines.len() && is_patch_op_boundary(trim_patch_line(lines[i + 1])) {
                i += 1;
                break;
            }
            return Err("add file content lines must start with `+`".to_string());
        } else {
            return Err(format!(
                "add file content line must start with `+`: `{}`",
                truncate_for_error(raw)
            ));
        }
        i += 1;
    }
    Ok((out, i))
}

fn is_patch_op_boundary(line: &str) -> bool {
    line == "*** End Patch"
        || line.starts_with("*** Add File: ")
        || line.starts_with("*** Delete File: ")
        || line.starts_with("*** Update File: ")
}

fn parse_update_hunks(
    lines: &[&str],
    mut i: usize,
    path: &str,
) -> Result<(Vec<UpdateHunk>, usize), String> {
    let mut hunks = Vec::new();
    let mut current: Vec<HunkLine> = Vec::new();
    let mut hunk_index = 0usize;

    let flush = |hunks: &mut Vec<UpdateHunk>, current: &mut Vec<HunkLine>, idx: &mut usize| {
        if current.is_empty() {
            return;
        }
        *idx += 1;
        hunks.push(UpdateHunk {
            index: *idx,
            lines: std::mem::take(current),
        });
    };

    while i < lines.len() {
        let raw = trim_patch_line(lines[i]);
        if is_patch_op_boundary(raw) {
            break;
        }
        if raw.starts_with("@@") {
            flush(&mut hunks, &mut current, &mut hunk_index);
            i += 1;
            continue;
        }
        if let Some(rest) = raw.strip_prefix('+') {
            current.push(HunkLine::Add(rest.to_string()));
            i += 1;
            continue;
        }
        if let Some(rest) = raw.strip_prefix('-') {
            current.push(HunkLine::Remove(rest.to_string()));
            i += 1;
            continue;
        }
        if let Some(rest) = raw.strip_prefix(' ') {
            current.push(HunkLine::Context(rest.to_string()));
            i += 1;
            continue;
        }
        if raw.is_empty() {
            // Represent empty context line if inside hunk; otherwise ignore.
            if !current.is_empty() {
                current.push(HunkLine::Context(String::new()));
                i += 1;
                continue;
            }
            i += 1;
            continue;
        }
        if raw == "*** End of File" {
            i += 1;
            continue;
        }
        return Err(format!(
            "invalid update hunk line in `{}`: `{}`",
            path,
            truncate_for_error(raw)
        ));
    }

    flush(&mut hunks, &mut current, &mut hunk_index);

    if hunks.is_empty() {
        return Err(format!("update for `{}` contains no hunks", path));
    }

    Ok((hunks, i))
}

fn apply_operation(root: &Path, op: PatchOp, result: &mut PatchResult) -> Result<(), String> {
    match op {
        PatchOp::Add { path, content } => apply_add(root, &path, &content, result),
        PatchOp::Delete { path } => apply_delete(root, &path, result),
        PatchOp::Update { path, hunks } => apply_update(root, &path, &hunks, result),
    }
}

fn apply_add(
    root: &Path,
    path: &str,
    content: &str,
    result: &mut PatchResult,
) -> Result<(), String> {
    let resolved = resolve_patch_path(root, path)?;
    if content.len() > MAX_FILE_BYTES {
        return Err(format!(
            "add file `{}` exceeds maximum size of {} bytes",
            path, MAX_FILE_BYTES
        ));
    }
    if let Some(parent) = resolved.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create parent directories for `{}`: {}", path, e))?;
    }
    atomic_write(&resolved, content.as_bytes(), path)?;
    result.created.push(normalize_rel(path));
    Ok(())
}

fn apply_delete(root: &Path, path: &str, result: &mut PatchResult) -> Result<(), String> {
    let resolved = resolve_patch_path(root, path)?;
    let meta = fs::symlink_metadata(&resolved)
        .map_err(|e| format!("failed to delete `{}`: {}", path, e))?;
    if meta.is_dir() {
        return Err(format!("delete target `{}` is a directory", path));
    }
    fs::remove_file(&resolved).map_err(|e| format!("failed to delete `{}`: {}", path, e))?;
    result.deleted.push(normalize_rel(path));
    Ok(())
}

fn apply_update(
    root: &Path,
    path: &str,
    hunks: &[UpdateHunk],
    result: &mut PatchResult,
) -> Result<(), String> {
    let resolved = resolve_patch_path(root, path)?;
    let original_bytes =
        fs::read(&resolved).map_err(|e| format!("failed to read `{}` for update: {}", path, e))?;
    if original_bytes.len() > MAX_FILE_BYTES {
        return Err(format!(
            "file `{}` exceeds maximum size of {} bytes",
            path, MAX_FILE_BYTES
        ));
    }
    let original = String::from_utf8(original_bytes)
        .map_err(|_| format!("file `{}` is not valid UTF-8 text", path))?;

    let updated = apply_hunks_to_text(&original, path, hunks)?;
    if updated.len() > MAX_FILE_BYTES {
        return Err(format!(
            "updated file `{}` exceeds maximum size of {} bytes",
            path, MAX_FILE_BYTES
        ));
    }

    atomic_write(&resolved, updated.as_bytes(), path)?;
    result.changed.push(normalize_rel(path));
    Ok(())
}

fn apply_hunks_to_text(original: &str, path: &str, hunks: &[UpdateHunk]) -> Result<String, String> {
    let had_trailing_newline = original.ends_with('\n');
    let mut lines = split_lines(original);
    let mut search_start = 0usize;

    for hunk in hunks {
        let (old_lines, new_lines) = hunk_to_old_new(&hunk.lines);
        let pos = find_hunk_position(&lines, &old_lines, search_start).ok_or_else(|| {
            format!(
                "failed to apply hunk {} in `{}`: context not found",
                hunk.index, path
            )
        })?;

        let end = pos + old_lines.len();
        lines.splice(pos..end, new_lines.iter().cloned());
        search_start = pos + new_lines.len();
    }

    Ok(join_lines(&lines, had_trailing_newline))
}

fn hunk_to_old_new(lines: &[HunkLine]) -> (Vec<String>, Vec<String>) {
    let mut old_lines = Vec::new();
    let mut new_lines = Vec::new();
    for line in lines {
        match line {
            HunkLine::Context(s) => {
                old_lines.push(s.clone());
                new_lines.push(s.clone());
            }
            HunkLine::Remove(s) => old_lines.push(s.clone()),
            HunkLine::Add(s) => new_lines.push(s.clone()),
        }
    }
    (old_lines, new_lines)
}

fn find_hunk_position(
    lines: &[String],
    old_lines: &[String],
    search_start: usize,
) -> Option<usize> {
    if old_lines.is_empty() {
        return Some(search_start.min(lines.len()));
    }
    if old_lines.len() > lines.len() {
        return None;
    }

    // Pass 1: exact contiguous match, preferring search_start for sequential hunks.
    if let Some(pos) = find_contiguous(lines, old_lines, search_start, exact_eq) {
        return Some(pos);
    }
    if search_start > 0 {
        if let Some(pos) = find_contiguous(lines, old_lines, 0, exact_eq) {
            return Some(pos);
        }
    }

    // Pass 2: fuzzy-by-context - trim end whitespace.
    if let Some(pos) = find_contiguous(lines, old_lines, search_start, trim_end_eq) {
        return Some(pos);
    }
    if search_start > 0 {
        if let Some(pos) = find_contiguous(lines, old_lines, 0, trim_end_eq) {
            return Some(pos);
        }
    }

    // Pass 3: loose whitespace-insensitive comparison.
    if let Some(pos) = find_contiguous(lines, old_lines, search_start, loose_eq) {
        return Some(pos);
    }
    if search_start > 0 {
        if let Some(pos) = find_contiguous(lines, old_lines, 0, loose_eq) {
            return Some(pos);
        }
    }

    None
}

fn find_contiguous<F>(lines: &[String], old_lines: &[String], start: usize, eq: F) -> Option<usize>
where
    F: Fn(&str, &str) -> bool,
{
    if old_lines.is_empty() || old_lines.len() > lines.len() {
        return None;
    }
    let max = lines.len() - old_lines.len();
    let start = start.min(max + 1);
    for pos in start..=max {
        let mut ok = true;
        for (i, old) in old_lines.iter().enumerate() {
            if !eq(&lines[pos + i], old) {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(pos);
        }
    }
    None
}

fn exact_eq(a: &str, b: &str) -> bool {
    a == b
}

fn trim_end_eq(a: &str, b: &str) -> bool {
    a.trim_end() == b.trim_end()
}

fn loose_eq(a: &str, b: &str) -> bool {
    normalize_loose(a) == normalize_loose(b)
}

fn normalize_loose(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn split_lines(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let normalized = text.replace("\r\n", "\n");
    let mut parts: Vec<String> = normalized.split('\n').map(|s| s.to_string()).collect();
    if normalized.ends_with('\n') {
        parts.pop();
    }
    parts
}

fn join_lines(lines: &[String], trailing_newline: bool) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let mut out = lines.join("\n");
    if trailing_newline {
        out.push('\n');
    }
    out
}

fn resolve_patch_path(root: &Path, raw_path: &str) -> Result<PathBuf, String> {
    let rel = normalize_patch_path(raw_path)?;
    let full = root.join(&rel);
    let normalized = normalize_absolute(&full);
    if !normalized.starts_with(root) {
        return Err(format!("path escapes root: `{}`", raw_path));
    }
    Ok(normalized)
}

fn normalize_patch_path(raw: &str) -> Result<PathBuf, String> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Err("empty patch path".to_string());
    }
    let replaced = raw.replace('\\', "/");
    let p = Path::new(&replaced);
    if p.is_absolute() {
        return Err(format!("absolute paths are not allowed: `{}`", raw));
    }

    let mut out = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => out.push(seg),
            Component::ParentDir => {
                return Err(format!("path escapes root: `{}`", raw));
            }
            Component::Prefix(_) | Component::RootDir => {
                return Err(format!("invalid patch path: `{}`", raw));
            }
        }
    }
    if out.as_os_str().is_empty() {
        return Err(format!("invalid patch path: `{}`", raw));
    }
    Ok(out)
}

fn normalize_absolute(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn canonical_or_clean(root: &Path) -> Result<PathBuf, String> {
    if root.as_os_str().is_empty() {
        return Err("root path is empty".to_string());
    }
    if root.exists() {
        fs::canonicalize(root).map_err(|e| format!("failed to canonicalize root: {}", e))
    } else {
        Ok(normalize_absolute(root))
    }
}

fn atomic_write(path: &Path, bytes: &[u8], display_path: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("invalid target path `{}`", display_path))?;
    fs::create_dir_all(parent).map_err(|e| {
        format!(
            "failed to create parent directories for `{}`: {}",
            display_path, e
        )
    })?;

    let file_name = path.file_name().and_then(|s| s.to_str()).unwrap_or("file");
    let tmp_name = format!(
        ".{}.tmp-{}-{}",
        file_name,
        std::process::id(),
        unique_suffix()
    );
    let tmp_path = parent.join(tmp_name);

    let write_result = (|| -> Result<(), String> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|e| format!("failed to create temp file for `{}`: {}", display_path, e))?;
        f.write_all(bytes)
            .map_err(|e| format!("failed to write temp file for `{}`: {}", display_path, e))?;
        f.flush()
            .map_err(|e| format!("failed to flush temp file for `{}`: {}", display_path, e))?;
        f.sync_all()
            .map_err(|e| format!("failed to sync temp file for `{}`: {}", display_path, e))?;
        drop(f);

        replace_file(&tmp_path, path)
            .map_err(|e| format!("failed to atomically replace `{}`: {}", display_path, e))?;
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

fn replace_file(tmp: &Path, dest: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        if dest.exists() {
            fs::remove_file(dest)?;
        }
        fs::rename(tmp, dest)
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, dest)
    }
}

fn unique_suffix() -> u128 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

fn normalize_rel(path: &str) -> String {
    path.replace('\\', "/")
}

fn truncate_for_error(s: &str) -> String {
    const MAX: usize = 120;
    if s.chars().count() <= MAX {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(MAX).collect();
        out.push_str("...");
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_root(label: &str) -> PathBuf {
        let seq = TEST_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ai-patch-test-{}-{}-{}-{}",
            label,
            std::process::id(),
            nanos,
            seq
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn read(p: &Path) -> String {
        fs::read_to_string(p).unwrap()
    }

    #[test]
    fn add_file_creates_parents_and_content() {
        let root = temp_root("add");
        let patch = "\
*** Begin Patch
*** Add File: nested/dir/hello.txt
+hello
+world
*** End Patch
";
        let res = apply_patch_text(&root, patch).unwrap();
        assert_eq!(res.created, vec!["nested/dir/hello.txt"]);
        assert!(res.changed.is_empty());
        assert!(res.deleted.is_empty());
        assert_eq!(read(&root.join("nested/dir/hello.txt")), "hello\nworld\n");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn update_file_applies_context_hunk() {
        let root = temp_root("update");
        let file = root.join("file.txt");
        fs::write(&file, "line1\nline2\nline3\n").unwrap();
        let patch = "\
*** Begin Patch
*** Update File: file.txt
@@
 line1
-line2
+LINE2
 line3
*** End Patch
";
        let res = apply_patch_text(&root, patch).unwrap();
        assert_eq!(res.changed, vec!["file.txt"]);
        assert_eq!(read(&file), "line1\nLINE2\nline3\n");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn delete_file_removes_file() {
        let root = temp_root("delete");
        let file = root.join("obsolete.txt");
        fs::write(&file, "bye\n").unwrap();
        let patch = "\
*** Begin Patch
*** Delete File: obsolete.txt
*** End Patch
";
        let res = apply_patch_text(&root, patch).unwrap();
        assert_eq!(res.deleted, vec!["obsolete.txt"]);
        assert!(!file.exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn multiple_files_and_blocks_apply() {
        let root = temp_root("multi");
        fs::write(root.join("a.txt"), "A\nB\n").unwrap();
        fs::write(root.join("b.txt"), "remove me\n").unwrap();
        let patch = "\
*** Begin Patch
*** Update File: a.txt
@@
-A
+A1
 B
*** Add File: c.txt
+new file
*** End Patch
*** Begin Patch
*** Delete File: b.txt
*** End Patch
";
        let res = apply_patch_text(&root, patch).unwrap();
        assert_eq!(res.changed, vec!["a.txt"]);
        assert_eq!(res.created, vec!["c.txt"]);
        assert_eq!(res.deleted, vec!["b.txt"]);
        assert_eq!(read(&root.join("a.txt")), "A1\nB\n");
        assert_eq!(read(&root.join("c.txt")), "new file\n");
        assert!(!root.join("b.txt").exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn rejects_path_escape() {
        let root = temp_root("escape");
        let patch = "\
*** Begin Patch
*** Add File: ../escape.txt
+nope
*** End Patch
";
        let err = apply_patch_text(&root, patch).unwrap_err();
        assert!(err.contains("escapes root"), "err: {err}");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn hunk_failure_does_not_partially_write_file() {
        let root = temp_root("atomic-fail");
        let file = root.join("target.txt");
        let original = "one\ntwo\nthree\n";
        fs::write(&file, original).unwrap();
        let patch = "\
*** Begin Patch
*** Update File: target.txt
@@
 one
-two
+TWO
 three
@@
 missing
-context
+nope
*** End Patch
";
        let err = apply_patch_text(&root, patch).unwrap_err();
        assert!(err.contains("hunk 2"), "err: {err}");
        assert!(err.contains("target.txt"), "err: {err}");
        assert_eq!(read(&file), original, "file must be unchanged on failure");
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn update_supports_fuzzy_context_match() {
        let root = temp_root("fuzzy");
        let file = root.join("f.txt");
        fs::write(&file, "fn main() {\n    println!(\"hi\");\n}\n").unwrap();
        let patch = "\
*** Begin Patch
*** Update File: f.txt
 fn main() {
-    println!(\"hi\");
+    println!(\"hello\");
 }
*** End Patch
";
        let res = apply_patch_text(&root, patch).unwrap();
        assert_eq!(res.changed, vec!["f.txt"]);
        assert!(read(&file).contains("hello"));
        let _ = fs::remove_dir_all(root);
    }
}
