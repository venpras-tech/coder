//! Minimal Language Server Protocol client: spawn a per-language server once
//! per project root, open/change documents, and resolve diagnostics for the
//! editor gutter and the post-edit verify pass.
//!
//! Diagnostics come from `textDocument/publishDiagnostics` (all major servers)
//! with an optional pull via `textDocument/diagnostic` when a server advertises
//! it (rust-analyzer, pyright) for a deterministic probe.

use std::collections::HashMap;
use std::env;
use std::ffi::OsStr;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::AppHandle;
use tokio_util::sync::CancellationToken;

use crate::commands::settings::read_settings;

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[cfg(windows)]
const CLANG_FORMAT_NAMES: [&str; 2] = ["clang-format.exe", "clang-format"];
#[cfg(not(windows))]
const CLANG_FORMAT_NAMES: [&str; 1] = ["clang-format"];

/// One diagnostic, display-ready (1-based line/column).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LspDiagnostic {
    pub path: String,
    pub line: usize,
    pub column: usize,
    pub severity: String,
    pub message: String,
    pub code: Option<String>,
}

/// Result of a diagnostics probe: which server produced them (if any).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LspDiagnostics {
    pub server: Option<String>,
    pub diagnostics: Vec<LspDiagnostic>,
}

/// Hard cap on converted navigation results, so a chatty server cannot blow up
/// an agent tool response.
const NAV_RESULT_LIMIT: usize = 200;

/// One source range returned by an LSP navigation request. Positions use the
/// zero-based `line`/`character` values LSP defines — the same basis as the
/// `line`/`column` arguments taken by the navigation APIs on [`LspManager`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspLocation {
    pub path: String,
    pub line: usize,
    pub column: usize,
    pub end_line: usize,
    pub end_column: usize,
}

/// Hover text (MarkupContent/MarkedString flattened to plain text) and the
/// range the server attached to it, when present.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspHover {
    pub contents: String,
    pub range: Option<LspLocation>,
}

/// A symbol from `textDocument/documentSymbol` or `workspace/symbol`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspSymbol {
    pub name: String,
    pub kind: String,
    pub location: LspLocation,
    pub detail: Option<String>,
}

/// One caller or callee from a `callHierarchy/*Calls` response.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspCallEntry {
    pub name: String,
    pub kind: String,
    pub location: LspLocation,
}

/// Callers and callees of the symbol at a position. Requesting a specific
/// direction leaves the other list empty.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LspCallHierarchyItem {
    pub incoming: Vec<LspCallEntry>,
    pub outgoing: Vec<LspCallEntry>,
}

/// Alias for callers that prefer the shorter name.
pub type LspCallHierarchy = LspCallHierarchyItem;

/// A configured language server: which command to run and for which files.
#[derive(Debug, Clone)]
pub struct LspServerSpec {
    pub key: String,
    pub display: String,
    pub command: String,
    pub args: Vec<String>,
    pub pull: bool,
}

/// Built-in server table (overridable via `lspServers` in settings.json).
const BUILTIN: [(&str, &str, &str, &[&str], bool); 3] = [
    ("rust", "rust-analyzer", "rust-analyzer", &[], true),
    (
        "typescript",
        "typescript-language-server",
        "typescript-language-server",
        &["--stdio"],
        false,
    ),
    (
        "python",
        "pyright-langserver",
        "pyright-langserver",
        &["--stdio"],
        true,
    ),
];

/// Map a file extension onto a language key, or `None` when nothing is built
/// in (or configured) for that file type.
pub fn language_for(path: &Path) -> Option<&'static str> {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("rs") => Some("rust"),
        Some("ts" | "tsx" | "js" | "jsx" | "mts" | "cts" | "mjs" | "cjs") => Some("typescript"),
        Some("py" | "pyi") => Some("python"),
        _ => None,
    }
}

/// Built-in spec for a language, as a starting point for `spec_for` overrides.
fn builtin_spec(key: &str) -> Option<LspServerSpec> {
    let (_, display, command, args, pull) = BUILTIN.iter().find(|(k, ..)| *k == key)?;
    Some(LspServerSpec {
        key: key.to_string(),
        display: (*display).to_string(),
        command: (*command).to_string(),
        args: args.iter().map(|s| s.to_string()).collect(),
        pull: *pull,
    })
}

/// Resolve the server for `language`, merging a `lspServers` settings object
/// (per-language: `enabled`, `command`, `args`, `pull`) over the builtin.
pub fn spec_for(app: &AppHandle, language: &str) -> Option<LspServerSpec> {
    let settings = read_settings(app);
    let servers = settings.extra_value("lspServers");
    spec_with_extra(language, servers)
}

/// Pure form of [`spec_for`] — testable without an [`AppHandle`].
fn spec_with_extra(language: &str, servers: Option<&Value>) -> Option<LspServerSpec> {
    let mut spec = builtin_spec(language)?;
    let entry = match servers {
        Some(s) => s.get(language).and_then(Value::as_object),
        None => None,
    };
    let Some(entry) = entry else {
        return Some(spec);
    };
    if entry.get("enabled").and_then(Value::as_bool) == Some(false) {
        return None;
    }
    if let Some(cmd) = entry
        .get("command")
        .and_then(Value::as_str)
        .filter(|c| !c.is_empty())
    {
        spec.command = cmd.to_string();
        spec.display = cmd.to_string();
    }
    if let Some(args) = entry.get("args").and_then(Value::as_array) {
        let flat: Vec<String> = args
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect();
        if !flat.is_empty() {
            spec.args = flat;
        }
    }
    if let Some(pull) = entry.get("pull").and_then(Value::as_bool) {
        spec.pull = pull;
    }
    Some(spec)
}

/// Nearest ancestor directory that looks like the project root for `language`
/// (marker manifest or `.git`), falling back to the file's own directory.
pub fn resolve_root(path: &Path, language: &str) -> PathBuf {
    let mut dir = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    loop {
        let markers: &[&str] = match language {
            "rust" => &["Cargo.toml"],
            "typescript" => &["tsconfig.json", "package.json"],
            "python" => &["pyproject.toml", "setup.py", "requirements.txt"],
            _ => &[],
        };
        if markers.iter().any(|m| dir.join(m).is_file()) || dir.join(".git").is_dir() {
            return dir;
        }
        if !dir.pop() {
            return path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
        }
    }
}

/// Pick a document inside `root` that identifies a builtin language, for
/// `workspace/symbol` calls (which have no target document of their own).
/// Well-known entry points are tried first, then a bounded walk, then a
/// manifest-derived synthetic path that is never opened.
fn workspace_probe_path(root: &Path) -> Option<PathBuf> {
    for rel in [
        "src/lib.rs",
        "src/main.rs",
        "index.ts",
        "src/index.ts",
        "index.js",
        "src/index.js",
        "__init__.py",
        "main.py",
    ] {
        let probe = root.join(rel);
        if probe.is_file() && language_for(&probe).is_some() {
            return Some(probe);
        }
    }
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    let mut visited = 0usize;
    while let Some((dir, depth)) = stack.pop() {
        if visited >= 128 || depth > 3 {
            continue;
        }
        visited += 1;
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = entries.filter_map(Result::ok).collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            if path.is_file() {
                if language_for(&path).is_some() {
                    return Some(path);
                }
            } else if path.is_dir() {
                let file_name = entry.file_name();
                let name = file_name.to_string_lossy();
                if name.starts_with('.')
                    || matches!(
                        name.as_ref(),
                        "target" | "node_modules" | "dist" | "build" | "venv"
                    )
                {
                    continue;
                }
                stack.push((path, depth + 1));
            }
        }
    }
    for (marker, ext) in [
        ("Cargo.toml", "rs"),
        ("tsconfig.json", "ts"),
        ("package.json", "ts"),
        ("pyproject.toml", "py"),
        ("setup.py", "py"),
        ("requirements.txt", "py"),
    ] {
        if root.join(marker).is_file() {
            return Some(root.join(format!("__lsp_workspace_probe__.{ext}")));
        }
    }
    None
}

/// Extract one complete `Content-Length`-framed message body from `buf`,
/// leaving the remainder in place. Returns `None` when a full frame is not yet
/// buffered (pure, so framing can be unit-tested).
fn try_take_message(buf: &mut Vec<u8>) -> Option<Vec<u8>> {
    let head_end = find_subslice(buf, b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&buf[..head_end]);
    let len = head.lines().find_map(|l| {
        let l = l.trim();
        let k = l.to_ascii_lowercase();
        k.strip_prefix("content-length:")?
            .trim()
            .parse::<usize>()
            .ok()
    })?;
    let total = head_end + 4 + len;
    if buf.len() < total {
        return None;
    }
    let body = buf[head_end + 4..total].to_vec();
    buf.drain(..total);
    Some(body)
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn cancelled(cancel: Option<&CancellationToken>) -> bool {
    cancel.is_some_and(|token| token.is_cancelled())
}

/// Sleep in small slices on a blocking thread, returning `true` as soon as a
/// cancel is observed. Used instead of one long `sleep` so a job cancel lands
/// within ~50ms without ever killing the shared language server.
fn sleep_cancelable(total: Duration, cancel: Option<&CancellationToken>) -> bool {
    const SLICE: Duration = Duration::from_millis(50);
    let mut left = total;
    loop {
        if cancelled(cancel) {
            return true;
        }
        if left.is_zero() {
            return false;
        }
        let step = left.min(SLICE);
        std::thread::sleep(step);
        left -= step;
    }
}

/// Convert the LSP `range`/`severity` shape into a display diagnostic.
fn canonicalize(uri: &str, path: &str, value: &Value) -> Option<LspDiagnostic> {
    let range = value.get("range")?;
    let start = range.get("start")?;
    let line = start.get("line")?.as_u64()? as usize + 1;
    let column = start.get("character")?.as_u64()? as usize + 1;
    let severity = match value.get("severity").and_then(Value::as_u64).unwrap_or(1) {
        2 => "warning",
        3 => "info",
        4 => "hint",
        _ => "error",
    };
    let message = value
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .chars()
        .take(2000)
        .collect::<String>();
    let _ = uri;
    Some(LspDiagnostic {
        path: path.to_string(),
        line,
        column,
        severity: severity.to_string(),
        message,
        code: value
            .get("code")
            .and_then(Value::as_u64)
            .map(|n| n.to_string())
            .or_else(|| {
                value
                    .get("code")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            }),
    })
}
/// Parse a `textDocument/publishDiagnostics` notification `params` into the
/// canonical `(case-keyed path, diagnostics)` pair stored on the manager. Pure,
/// so the JSON-RPC → `LspDiagnostic` bridge is testable without a live server.
fn parse_publish_diagnostics(params: &Value) -> Option<(String, Vec<LspDiagnostic>)> {
    let uri = params.get("uri").and_then(Value::as_str)?;
    let rel = uri_to_path(uri);
    let key = case_key(&rel);
    let items = params
        .get("diagnostics")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let diags: Vec<LspDiagnostic> = items
        .iter()
        .filter_map(|d| canonicalize(uri, &rel, d))
        .collect();
    Some((key, diags))
}

/// Items array from a `textDocument/diagnostic` pull response.
fn pull_items(result: &Value) -> Vec<Value> {
    match result.get("kind").and_then(Value::as_str) {
        Some("unchanged") => Vec::new(),
        _ => result
            .get("items")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default(),
    }
}

/// Parse an LSP `Position` out of a `Range`'s `start`/`end`.
fn range_point(range: &Value, key: &str) -> Option<(usize, usize)> {
    let point = range.get(key)?;
    Some((
        point.get("line")?.as_u64()? as usize,
        point.get("character")?.as_u64()? as usize,
    ))
}

fn parse_range(uri: &str, range: &Value) -> Option<LspLocation> {
    let (line, column) = range_point(range, "start")?;
    let (end_line, end_column) = range_point(range, "end").unwrap_or((line, column));
    Some(LspLocation {
        path: uri_to_path(uri),
        line,
        column,
        end_line,
        end_column,
    })
}

/// Convert a `definition`/`implementation`/`references` response. Servers may
/// answer with one `Location`, an array of `Location`s, `LocationLink`s (used
/// by rust-analyzer), or `null`.
fn parse_locations(result: &Value) -> Vec<LspLocation> {
    let values: Vec<&Value> = match result {
        Value::Null => Vec::new(),
        Value::Array(items) => items.iter().take(NAV_RESULT_LIMIT).collect(),
        Value::Object(_) => vec![result],
        _ => Vec::new(),
    };
    values
        .into_iter()
        .filter_map(|v| {
            if let Some(uri) = v.get("uri").and_then(Value::as_str) {
                return v.get("range").and_then(|r| parse_range(uri, r));
            }
            // LocationLink: the selection range is the precise target, with
            // `targetRange` as the wider fallback.
            let uri = v.get("targetUri").and_then(Value::as_str)?;
            let range = v
                .get("targetSelectionRange")
                .or_else(|| v.get("targetRange"))?;
            parse_range(uri, range)
        })
        .collect()
}

/// Flatten any of the three legal `Hover.contents` shapes to display text.
fn hover_text(contents: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut push = |text: &str| {
        let clipped: String = text.chars().take(4000).collect();
        if !clipped.is_empty() {
            parts.push(clipped);
        }
    };
    match contents {
        Value::String(s) => push(s),
        Value::Object(_) => {
            if let Some(s) = contents.get("value").and_then(Value::as_str) {
                push(s);
            }
        }
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(s) => push(s),
                    Value::Object(_) => {
                        if let Some(s) = item.get("value").and_then(Value::as_str) {
                            push(s);
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    parts.join("\n\n").chars().take(8000).collect()
}

fn parse_hover(result: &Value, uri: &str) -> Option<LspHover> {
    Some(LspHover {
        contents: hover_text(result.get("contents")?),
        range: result.get("range").and_then(|r| parse_range(uri, r)),
    })
}

/// Human-readable label for an LSP `SymbolKind` number (or a verbatim string
/// if a server already sent one).
fn symbol_kind(kind: &Value) -> String {
    let Some(n) = kind.as_u64() else {
        return kind.as_str().unwrap_or("symbol").to_string();
    };
    let name = match n {
        1 => "file",
        2 => "module",
        3 => "namespace",
        4 => "package",
        5 => "class",
        6 => "method",
        7 => "property",
        8 => "field",
        9 => "constructor",
        10 => "enum",
        11 => "interface",
        12 => "function",
        13 => "variable",
        14 => "constant",
        15 => "string",
        16 => "number",
        17 => "boolean",
        18 => "array",
        19 => "object",
        20 => "key",
        21 => "null",
        22 => "enumMember",
        23 => "struct",
        24 => "event",
        25 => "operator",
        26 => "typeParameter",
        _ => return format!("kind{n}"),
    };
    name.to_string()
}

/// Both `DocumentSymbol` (selectionRange + children) and `SymbolInformation`
/// (location + containerName) are accepted: with empty client capabilities a
/// server is free to return either shape.
fn parse_symbol(value: &Value, fallback_uri: &str) -> Option<LspSymbol> {
    let name = value
        .get("name")?
        .as_str()?
        .chars()
        .take(300)
        .collect::<String>();
    let location = if let Some(loc) = value.get("location") {
        let uri = loc
            .get("uri")
            .and_then(Value::as_str)
            .unwrap_or(fallback_uri);
        parse_range(uri, loc.get("range")?)?
    } else {
        let range = value.get("selectionRange").or_else(|| value.get("range"))?;
        parse_range(fallback_uri, range)?
    };
    let mut detail = value
        .get("detail")
        .and_then(Value::as_str)
        .map(|s| s.chars().take(300).collect::<String>());
    if let Some(container) = value.get("containerName").and_then(Value::as_str) {
        detail = Some(match detail {
            Some(d) if !d.is_empty() => format!("{container} · {d}"),
            _ => container.to_string(),
        });
    }
    Some(LspSymbol {
        name,
        kind: value
            .get("kind")
            .map(symbol_kind)
            .unwrap_or_else(|| "symbol".to_string()),
        location,
        detail,
    })
}

fn collect_document_symbols(items: &[Value], uri: &str, out: &mut Vec<LspSymbol>, depth: usize) {
    if depth > 6 || out.len() >= NAV_RESULT_LIMIT {
        return;
    }
    for item in items {
        if out.len() >= NAV_RESULT_LIMIT {
            break;
        }
        if let Some(symbol) = parse_symbol(item, uri) {
            out.push(symbol);
        }
        if let Some(children) = item.get("children").and_then(Value::as_array) {
            collect_document_symbols(children, uri, out, depth + 1);
        }
    }
}

fn parse_document_symbols(result: &Value, uri: &str) -> Vec<LspSymbol> {
    let Some(items) = result.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    collect_document_symbols(items, uri, &mut out, 0);
    out
}

fn parse_workspace_symbols(result: &Value) -> Vec<LspSymbol> {
    let Some(items) = result.as_array() else {
        return Vec::new();
    };
    items
        .iter()
        .take(NAV_RESULT_LIMIT)
        .filter_map(|v| {
            // A `WorkspaceSymbol` without a location cannot be navigated to.
            let uri = v.get("location")?.get("uri")?.as_str()?;
            parse_symbol(v, uri)
        })
        .collect()
}

fn parse_call_items(result: &Value) -> Vec<Value> {
    match result {
        Value::Null => Vec::new(),
        // Several items can be returned for an ambiguous position; keep the
        // number of follow-up requests bounded rather than walking a big list.
        Value::Array(items) => items.iter().take(2).cloned().collect(),
        Value::Object(_) => vec![result.clone()],
        _ => Vec::new(),
    }
}

fn parse_call_entry(value: &Value, item_key: &str) -> Option<LspCallEntry> {
    let item = value.get(item_key)?;
    let name = item
        .get("name")?
        .as_str()?
        .chars()
        .take(300)
        .collect::<String>();
    let uri = item.get("uri")?.as_str()?;
    let range = item.get("selectionRange").or_else(|| item.get("range"))?;
    Some(LspCallEntry {
        name,
        kind: item
            .get("kind")
            .map(symbol_kind)
            .unwrap_or_else(|| "symbol".to_string()),
        location: parse_range(uri, range)?,
    })
}

fn push_unique_call(out: &mut Vec<LspCallEntry>, entry: LspCallEntry) {
    let duplicate = out.iter().any(|e| {
        e.name == entry.name
            && e.location.path == entry.location.path
            && e.location.line == entry.location.line
            && e.location.column == entry.location.column
    });
    if !duplicate && out.len() < NAV_RESULT_LIMIT {
        out.push(entry);
    }
}

fn parse_call_calls(result: &Value, item_key: &str) -> Vec<LspCallEntry> {
    let Some(items) = result.as_array() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for call in items.iter().take(NAV_RESULT_LIMIT) {
        if let Some(entry) = parse_call_entry(call, item_key) {
            push_unique_call(&mut out, entry);
        }
    }
    out
}

fn position_params(uri: &str, line: usize, column: usize) -> Value {
    json!({
        "textDocument": { "uri": uri },
        "position": { "line": line, "character": column }
    })
}

fn reference_params(uri: &str, line: usize, column: usize, include_declaration: bool) -> Value {
    let mut params = position_params(uri, line, column);
    params["context"] = json!({ "includeDeclaration": include_declaration });
    params
}

fn offset_at(content: &str, line: u32, character: u32) -> usize {
    let mut idx = 0usize;
    for (i, l) in content.lines().enumerate() {
        if (i as u32) + 1 == line {
            return idx + (character as usize).min(l.chars().count());
        }
        idx += l.chars().count() + 1;
    }
    content.chars().count()
}

fn apply_format_edits(content: &str, result: &Value) -> Result<String, String> {
    let edits = result.as_array().cloned().unwrap_or_default();
    if edits.is_empty() {
        return Ok(content.to_string());
    }
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    for edit in edits {
        let range = edit
            .get("range")
            .ok_or_else(|| "formatting edit missing range".to_string())?;
        let start = range
            .get("start")
            .ok_or_else(|| "formatting edit missing start".to_string())?;
        let end = range
            .get("end")
            .ok_or_else(|| "formatting edit missing end".to_string())?;
        let sl = start.get("line").and_then(Value::as_u64).unwrap_or(0) as u32 + 1;
        let sc = start.get("character").and_then(Value::as_u64).unwrap_or(0) as u32;
        let el = end.get("line").and_then(Value::as_u64).unwrap_or(0) as u32 + 1;
        let ec = end.get("character").and_then(Value::as_u64).unwrap_or(0) as u32;
        let a = offset_at(content, sl, sc);
        let b = offset_at(content, el, ec).max(a);
        let new_text = edit
            .get("newText")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        spans.push((a, b, new_text));
    }
    spans.sort_by(|x, y| y.0.cmp(&x.0));
    let mut out = content.to_string();
    for (a, b, text) in spans {
        if a <= out.chars().count() && b <= out.chars().count() && a <= b {
            let prefix: String = out.chars().take(a).collect();
            let suffix: String = out.chars().skip(b).collect();
            out = format!("{prefix}{text}{suffix}");
        }
    }
    Ok(out)
}

/// A running server connection: stdin/stdout pumped by two OS threads, JSON-RPC
/// responses routed to one-shot waiters, diagnostics stored per URI.
struct LspSession {
    pull: AtomicBool,
    id_seq: AtomicU64,
    #[allow(dead_code)] // held so the server process is reaped / not detached
    child: Mutex<Child>,
    pending: Mutex<HashMap<u64, mpsc::Sender<Value>>>,
    diags: Mutex<HashMap<String, Vec<LspDiagnostic>>>,
    diag_gen: Mutex<HashMap<String, u64>>,
    docs: Mutex<HashMap<String, (i64, Option<String>)>>,
    out_tx: Mutex<Option<mpsc::Sender<Vec<u8>>>>,
    alive: AtomicBool,
    debug: bool,
}

impl LspSession {
    /// Spawn the server, wire the I/O threads, and complete the LSP handshake
    /// (`initialize` request + `initialized` notification).
    fn spawn(spec: &LspServerSpec, root: &Path, path: &Path) -> Result<Arc<Self>, String> {
        let mut cmd = Command::new(&spec.command);
        let debug = std::env::var("AI_EDITOR_LSP_DEBUG").is_ok();
        cmd.args(&spec.args)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(if debug {
                Stdio::inherit()
            } else {
                Stdio::null()
            });
        #[cfg(windows)]
        cmd.creation_flags(CREATE_NO_WINDOW);
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("could not start `{}` (is it installed?): {e}", spec.command))?;

        let stdin = child.stdin.take().expect("stdin piped");
        let stdout = child.stdout.take().expect("stdout piped");

        let (out_tx, out_rx) = mpsc::channel::<Vec<u8>>();
        let session = Arc::new(LspSession {
            pull: AtomicBool::new(spec.pull),
            id_seq: AtomicU64::new(1),
            child: Mutex::new(child),
            pending: Mutex::new(HashMap::new()),
            diags: Mutex::new(HashMap::new()),
            diag_gen: Mutex::new(HashMap::new()),
            docs: Mutex::new(HashMap::new()),
            out_tx: Mutex::new(Some(out_tx)),
            alive: AtomicBool::new(true),
            debug,
        });

        let s = Arc::clone(&session);
        std::thread::spawn(move || s.writer(stdin, out_rx));
        let s = Arc::clone(&session);
        std::thread::spawn(move || s.reader(stdout));

        let root_uri = file_uri(root);
        let s = Arc::clone(&session);
        let init = s
            .request(
                "initialize",
                json!({
                    "processId": null,
                    "clientInfo": { "name": "ai-editor", "version": env!("CARGO_PKG_VERSION") },
                    "rootUri": root_uri,
                    "rootPath": root.to_string_lossy(),
                    "capabilities": {},
                    "workspaceFolders": [ { "uri": root_uri, "name": root.file_name().and_then(|n| n.to_str()).unwrap_or("root") } ]
                }),
            )
            .map_err(|e| format!("`{}` failed to initialize: {e}", spec.command))?;
        // Prefer `textDocument/diagnostic` whenever the server advertises it.
        // Push diagnostics cannot be trusted for a re-analysis: rust-analyzer
        // reuses the pre-edit findings (and sometimes publishes nothing at all)
        // after `didChange`, whereas a pull recomputes and reports the fix.
        if init
            .get("capabilities")
            .and_then(|c| c.get("diagnosticProvider"))
            .is_some()
        {
            s.pull.store(true, Ordering::SeqCst);
        }
        s.send_message(json!({ "jsonrpc": "2.0", "method": "initialized", "params": {} }));
        let _ = file_uri(path);
        Ok(s)
    }

    fn writer(&self, mut stdin: std::process::ChildStdin, rx: mpsc::Receiver<Vec<u8>>) {
        while let Ok(frame) = rx.recv() {
            if stdin.write_all(&frame).is_err() {
                break;
            }
            let _ = stdin.flush();
        }
    }

    fn reader(&self, mut stdout: std::process::ChildStdout) {
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            match stdout.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
                Err(_) => break,
            }
            while let Some(body) = try_take_message(&mut buf) {
                self.handle_message(&body);
            }
        }
        self.alive.store(false, Ordering::SeqCst);
    }

    fn handle_message(&self, body: &[u8]) {
        let value: Value = match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(_) => return,
        };
        if let Some(id) = value.get("id") {
            if let Some(method) = value.get("method").and_then(Value::as_str) {
                // Incoming server request: answer with a harmless default so the
                // server does not stall waiting for us.
                let reply = respond_to_request(id, method);
                self.send_message(reply);
            } else if let Some(id_num) = id.as_u64() {
                let result = value
                    .get("result")
                    .cloned()
                    .unwrap_or_else(|| value.get("error").cloned().unwrap_or(Value::Null));
                if self.debug {
                    eprintln!(
                        "[lsp] resp id={id_num} {}",
                        serde_json::to_string(&result)
                            .unwrap_or_default()
                            .chars()
                            .take(160)
                            .collect::<String>()
                    );
                }
                if let Some(tx) = self.pending.lock().unwrap().remove(&id_num) {
                    let _ = tx.send(result);
                }
            }
        } else if let Some(m) = value.get("method").and_then(Value::as_str) {
            if m == "textDocument/publishDiagnostics" {
                let params = &value["params"];
                if self.debug {
                    let uri = params.get("uri").and_then(Value::as_str).unwrap_or("");
                    let n = params
                        .get("diagnostics")
                        .and_then(Value::as_array)
                        .map(Vec::len)
                        .unwrap_or(0);
                    eprintln!("[lsp] publish uri={uri} n={n}");
                }
                if let Some((key, diags)) = parse_publish_diagnostics(params) {
                    self.diag_gen
                        .lock()
                        .unwrap()
                        .entry(key.clone())
                        .and_modify(|g| *g += 1)
                        .or_insert(1);
                    self.diags.lock().unwrap().insert(key, diags);
                }
            } else if self.debug {
                eprintln!("[lsp] method {m}");
            }
        }
    }

    fn send_message(&self, msg: Value) {
        if self.debug {
            let m = msg
                .get("method")
                .and_then(Value::as_str)
                .unwrap_or("<response>");
            eprintln!("[lsp] send {m}");
        }
        let body = serde_json::to_vec(&msg).unwrap_or_default();
        let mut frame = format!("Content-Length: {}\r\n\r\n", body.len()).into_bytes();
        frame.extend_from_slice(&body);
        let tx = self.out_tx.lock().unwrap().clone();
        if let Some(tx) = tx {
            let _ = tx.send(frame);
        }
    }

    /// Stop the server: drop the writer channel (so its thread exits) and kill
    /// the child process. Idempotent and best-effort.
    fn shutdown(&self) {
        self.alive.store(false, Ordering::SeqCst);
        if let Ok(mut tx) = self.out_tx.lock() {
            *tx = None;
        }
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    fn request(&self, method: &str, params: Value) -> Result<Value, String> {
        self.request_with_cancel(method, params, None)
    }

    /// Wait for one JSON-RPC response in short slices. Cancellation aborts
    /// only this waiter (and removes its pending entry) — the server process
    /// and all other in-flight requests remain untouched.
    fn request_with_cancel(
        &self,
        method: &str,
        params: Value,
        cancel: Option<&CancellationToken>,
    ) -> Result<Value, String> {
        if cancelled(cancel) {
            return Err(format!("cancelled waiting for `{method}` response"));
        }
        let id = self.id_seq.fetch_add(1, Ordering::SeqCst);
        let (tx, rx) = mpsc::channel();
        self.pending.lock().unwrap().insert(id, tx);
        self.send_message(
            json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }),
        );
        let deadline = Instant::now() + Duration::from_secs(20);
        let result = loop {
            if cancelled(cancel) {
                break Err(format!("cancelled waiting for `{method}` response"));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break Err(format!("timed out waiting for `{method}` response"));
            }
            match rx.recv_timeout(remaining.min(Duration::from_millis(50))) {
                Ok(value) => break Ok(value),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    break Err(format!("`{method}` response channel closed"))
                }
            }
        };
        // A cancelled or timed-out waiter must not leak a pending sender: a
        // late response would otherwise be silently dropped forever.
        self.pending.lock().unwrap().remove(&id);
        result
    }

    /// Ensure `uri`'s file is open with the given text; sends `didOpen` on
    /// first sight and updates the open document when the disk content moved on.
    /// Returns `true` when the server was asked to re-analyze.
    fn open_or_change(&self, uri: &str, language: &str, content: &str) -> bool {
        let mut docs = self.docs.lock().unwrap();
        match docs.get_mut(uri) {
            Some((version, last)) => {
                if last.as_deref() == Some(content) {
                    return false;
                }
                // A `contentChanges` entry with no `range` replaces the whole
                // document. That is legal under both full and incremental sync,
                // so the same call reaches every server without having to compute
                // an offset against text the server may already have moved past.
                *version += 1;
                let params = json!({
                    "textDocument": { "uri": uri, "version": *version },
                    "contentChanges": [{ "text": content }],
                });
                self.send_message(json!({ "jsonrpc": "2.0", "method": "textDocument/didChange", "params": params }));
                last.replace(content.to_string());
                return true;
            }
            None => {
                let params = json!({
                    "textDocument": {
                        "uri": uri,
                        "languageId": language,
                        "version": 1,
                        "text": content,
                    }
                });
                self.send_message(
                    json!({ "jsonrpc": "2.0", "method": "textDocument/didOpen", "params": params }),
                );
                docs.insert(uri.to_string(), (1, Some(content.to_string())));
                false
            }
        }
    }

    /// Poll for a fresh `publishDiagnostics` after an open/change, or reuse the
    /// last known set for the URI when the server says nothing new.
    /// `reanalysis` is set when the document was re-sent, where the first fresh
    /// publish can still be transient (a stale echo of the pre-edit state, or
    /// the empty set a close can produce): let the server settle and answer with
    /// the freshest set it published.
    fn wait_publish(&self, uri: &str, reanalysis: bool) -> Vec<LspDiagnostic> {
        self.wait_publish_with_cancel(uri, reanalysis, None)
    }

    /// Cancellation-aware [`Self::wait_publish`]. Every wait is sliced so the
    /// job unwinds promptly; returning no findings on cancel keeps a stale
    /// publish cache from being reported as a fresh verify result.
    fn wait_publish_with_cancel(
        &self,
        uri: &str,
        reanalysis: bool,
        cancel: Option<&CancellationToken>,
    ) -> Vec<LspDiagnostic> {
        let key = case_key(&uri_to_path(uri));
        let baseline = self
            .diag_gen
            .lock()
            .unwrap()
            .get(&key)
            .copied()
            .unwrap_or(0);
        // Poll up to ~5s: language servers usually publish findings 1-3s after
        // `didOpen` (analysis/rustc), which is longer under CPU contention.
        for _ in 0..100 {
            if cancelled(cancel) {
                return Vec::new();
            }
            if !self.alive.load(Ordering::SeqCst) {
                break;
            }
            if self
                .diag_gen
                .lock()
                .unwrap()
                .get(&key)
                .copied()
                .unwrap_or(baseline)
                > baseline
            {
                if reanalysis {
                    if sleep_cancelable(Duration::from_millis(400), cancel) {
                        return Vec::new();
                    }
                    return self.cached_diags(&key);
                }
                let current = self.cached_diags(&key);
                if !current.is_empty() {
                    // Fresh findings right after `didOpen`; servers also echo an
                    // empty set before analysis lands, so only findings are
                    // taken as an early answer.
                    return current;
                }
            }
            if sleep_cancelable(Duration::from_millis(50), cancel) {
                return Vec::new();
            }
        }
        if cancelled(cancel) {
            Vec::new()
        } else {
            self.cached_diags(&key)
        }
    }

    fn cached_diags(&self, key: &str) -> Vec<LspDiagnostic> {
        self.diags
            .lock()
            .unwrap()
            .get(key)
            .cloned()
            .unwrap_or_default()
    }

    /// Preferred route: poll `textDocument/diagnostic` a few times so servers
    /// that answer with an early "still loading" empty snapshot (rust-analyzer)
    /// get a chance to report findings once analysis completes; fall back to the
    /// publish cache for servers without pull support.
    fn diagnostics_for(&self, uri: &str, reanalysis: bool) -> Vec<LspDiagnostic> {
        self.diagnostics_for_with_cancel(uri, reanalysis, None)
    }

    /// Cancellation-aware [`Self::diagnostics_for`] for the pull, retry waits
    /// and publish fallback. The shared server is never shut down here.
    fn diagnostics_for_with_cancel(
        &self,
        uri: &str,
        reanalysis: bool,
        cancel: Option<&CancellationToken>,
    ) -> Vec<LspDiagnostic> {
        if cancelled(cancel) {
            return Vec::new();
        }
        if self.pull.load(Ordering::SeqCst) {
            let mut answered = false;
            for attempt in 0..3 {
                if cancelled(cancel) {
                    return Vec::new();
                }
                match self.request_with_cancel(
                    "textDocument/diagnostic",
                    json!({ "textDocument": { "uri": uri } }),
                    cancel,
                ) {
                    Ok(result) => {
                        answered = true;
                        let items = pull_items(&result);
                        if !items.is_empty() {
                            let rel = uri_to_path(uri);
                            return items
                                .iter()
                                .filter_map(|d| canonicalize(uri, &rel, d))
                                .collect();
                        }
                    }
                    Err(_) => break,
                }
                if attempt < 2 && sleep_cancelable(Duration::from_millis(800), cancel) {
                    return Vec::new();
                }
            }
            if answered {
                // The server owns this document's diagnostics and reported a
                // (possibly clean) snapshot; no need for the publish cache.
                return Vec::new();
            }
        }
        self.wait_publish_with_cancel(uri, reanalysis, cancel)
    }

    fn format_document(&self, uri: &str, language: &str, content: &str) -> Result<String, String> {
        let _reanalyzed = self.open_or_change(uri, language, content);
        let result = self.request(
            "textDocument/formatting",
            json!({
                "textDocument": { "uri": uri },
                "options": { "tabSize": 4, "insertSpaces": true }
            }),
        )?;
        apply_format_edits(content, &result)
    }
}

/// Answer an incoming server request so it never waits on us. LSP servers do
/// not depend on these, so empty/`null` results keep them moving.
fn respond_to_request(id: &Value, method: &str) -> Value {
    let result = match method {
        "workspace/configuration" => Value::Array(Vec::new()),
        "workspace/workspaceFolders" => Value::Array(Vec::new()),
        "workspace/applyEdit" => json!({ "applied": false }),
        _ => Value::Null,
    };
    json!({ "jsonrpc": "2.0", "id": id.clone(), "result": result })
}

/// Extensions `clang-format` can format from stdin via `-assume-filename`.
/// Java/JSON/JS/TS are the common cases in this editor; C-family and C# files
/// are included because the same bundled LLVM tool handles them well.
fn clang_format_supported(path: &Path) -> bool {
    let ext = path
        .extension()
        .and_then(OsStr::to_str)
        .unwrap_or_default()
        .to_ascii_lowercase();
    matches!(
        ext.as_str(),
        "java"
            | "json"
            | "jsonc"
            | "js"
            | "jsx"
            | "mjs"
            | "cjs"
            | "ts"
            | "tsx"
            | "mts"
            | "cts"
            | "c"
            | "cc"
            | "cpp"
            | "cxx"
            | "h"
            | "hh"
            | "hpp"
            | "hxx"
            | "m"
            | "mm"
            | "cs"
            | "proto"
    )
}

/// Locate a `clang-format` binary: explicit override, LLVM portable sibling of
/// `LIBCLANG_PATH`, then PATH. The app is often launched with the portable LLVM
/// bin on PATH, but deriving it from LIBCLANG_PATH covers normal launches too.
fn find_clang_format() -> Option<PathBuf> {
    if let Some(value) = env::var_os("AI_EDITOR_CLANG_FORMAT") {
        let path = PathBuf::from(value);
        if path.is_file() {
            return Some(path);
        }
    }
    if let Some(dir) = env::var_os("LIBCLANG_PATH") {
        for name in CLANG_FORMAT_NAMES {
            let path = Path::new(&dir).join(name);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        for name in CLANG_FORMAT_NAMES {
            let path = dir.join(name);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

fn format_with_clang_format(path: &Path, content: &str) -> Result<String, String> {
    let exe = find_clang_format().ok_or_else(|| {
        "clang-format was not found (set AI_EDITOR_CLANG_FORMAT to its path)".to_string()
    })?;
    let filename = path
        .file_name()
        .and_then(OsStr::to_str)
        .unwrap_or("document");
    let mut child = Command::new(exe)
        .arg("-style={BasedOnStyle: Google, IndentWidth: 4}")
        .arg(format!("-assume-filename={filename}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not start clang-format: {e}"))?;
    {
        let mut stdin = child.stdin.take().ok_or("clang-format stdin unavailable")?;
        stdin
            .write_all(content.as_bytes())
            .map_err(|e| format!("could not write to clang-format: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("clang-format failed: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            "clang-format exited with an error".to_string()
        } else {
            stderr
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Use the LSP failure when there is no usable fallback, otherwise let the
/// bundled formatter handle languages it understands (notably Java and JSON).
fn format_with_fallback(
    path: &Path,
    content: &str,
    lsp_error: Option<String>,
) -> Result<String, String> {
    if !clang_format_supported(path) {
        let ext = path
            .extension()
            .and_then(OsStr::to_str)
            .unwrap_or("unknown")
            .to_ascii_lowercase();
        return Err(match lsp_error {
            Some(e) if !e.contains("No language server mapping") => {
                format!("{e}; no fallback formatter for `.{ext}` files")
            }
            _ => format!(
                "No formatter is available for `.{ext}` files. Configure a language server in Settings."
            ),
        });
    }
    match format_with_clang_format(path, content) {
        Ok(formatted) => Ok(formatted),
        Err(fallback_error) => Err(match lsp_error {
            Some(lsp) => format!("{lsp}; fallback formatter also failed: {fallback_error}"),
            None => fallback_error,
        }),
    }
}

/// `file:///…` URI for a path (spaces et al. percent-encoded by `url`).
fn file_uri(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let display = abs.to_string_lossy().replace('\\', "/");
    url::Url::from_file_path(&abs)
        .map(|u| lower_drive(&u.to_string()))
        .unwrap_or_else(|_| format!("file://{display}"))
}

/// Normalize a `file://` URI to the form servers echo back: a lower-case drive
/// letter. Without this, `file:///D:/x.rs` (from an absolute Windows path) and
/// the server's `file:///d:/x.rs` are different documents, so an open-document
/// overlay is never applied to the file the server actually analyses.
fn lower_drive(uri: &str) -> String {
    #[cfg(windows)]
    {
        // "file:///" is 8 bytes, so the drive letter sits at index 8.
        if uri.len() > 9 && uri.starts_with("file:///") {
            let drive = uri.as_bytes()[8];
            if drive.is_ascii_uppercase() {
                let mut out = uri.as_bytes().to_vec();
                out[8] = drive.to_ascii_lowercase();
                return String::from_utf8(out).unwrap_or_else(|_| uri.to_string());
            }
        }
    }
    uri.to_string()
}

/// Percent-decode a `file://` URI back to a plain path string.
fn uri_to_path(uri: &str) -> String {
    uri.strip_prefix("file://")
        .map(|rest| {
            let decoded = percent_decode(rest);
            #[cfg(windows)]
            let decoded = decoded.strip_prefix('/').unwrap_or(&decoded).to_string();
            decoded.replace('\\', "/")
        })
        .unwrap_or_else(|| uri.to_string())
}

/// Storage key for diagnostics maps: case-folded on Windows so the URI casing
/// the server publishes (e.g. `file:///d:/…`) matches the casing we derive from
/// the on-disk path (e.g. `D:\…`).
fn case_key(path: &str) -> String {
    #[cfg(windows)]
    {
        path.to_lowercase()
    }
    #[cfg(not(windows))]
    {
        path.to_string()
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok());
            if let Some(b) = hex {
                out.push(b);
                i += 3;
                continue;
            }
        }
        if bytes[i] == b'+' {
            // LSP file URIs do not URL-encode spaces as `+`, but be lenient.
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl Drop for LspSession {
    fn drop(&mut self) {
        if let Ok(mut tx) = self.out_tx.lock() {
            *tx = None;
        }
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

/// Per-language server sessions, cached by (server key, project root).
pub struct LspManager {
    sessions: Mutex<HashMap<(String, PathBuf), Arc<LspSession>>>,
}

impl Default for LspManager {
    fn default() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
        }
    }
}

impl LspManager {
    /// Resolve + spawn the server for `path`, open the file, and return its
    /// diagnostics. Never errors on absent servers: it reports `server: None`
    /// and the caller shows the hint instead.
    pub fn diagnostics(&self, app: &AppHandle, path: &str) -> LspDiagnostics {
        let pathbuf = PathBuf::from(path);
        let Some(language) = language_for(&pathbuf) else {
            return LspDiagnostics {
                server: None,
                diagnostics: Vec::new(),
            };
        };
        let Some(spec) = spec_for(app, language) else {
            return LspDiagnostics {
                server: None,
                diagnostics: Vec::new(),
            };
        };
        self.diagnostics_with(&pathbuf, language, &spec)
    }

    /// Same as [`Self::diagnostics`] with the builtin server table only (no
    /// `lspServers` settings overrides) — used by the post-edit verify pass,
    /// which runs outside the command layer and has no [`AppHandle`].
    pub fn diagnostics_path(&self, path: &std::path::Path) -> Option<LspDiagnostics> {
        self.diagnostics_path_with_cancel(path, None)
    }

    /// [`Self::diagnostics_path`] with a per-job cancellation token. A cancel
    /// aborts request/waits but leaves the cached server running for the next
    /// job.
    pub fn diagnostics_path_with_cancel(
        &self,
        path: &std::path::Path,
        cancel: Option<&CancellationToken>,
    ) -> Option<LspDiagnostics> {
        let language = language_for(path)?;
        let spec = builtin_spec(language)?;
        Some(self.diagnostics_with_cancel(path, language, &spec, cancel))
    }

    /// Same as [`Self::diagnostics`] with the spec already resolved (used by
    /// the verify pass and live tests that build specs directly).
    pub fn diagnostics_with(
        &self,
        path: &Path,
        language: &str,
        spec: &LspServerSpec,
    ) -> LspDiagnostics {
        self.diagnostics_with_cancel(path, language, spec, None)
    }

    /// [`Self::diagnostics_with`] with a per-job cancellation token.
    pub fn diagnostics_with_cancel(
        &self,
        path: &Path,
        language: &str,
        spec: &LspServerSpec,
        cancel: Option<&CancellationToken>,
    ) -> LspDiagnostics {
        if cancelled(cancel) {
            return LspDiagnostics {
                server: Some(spec.display.clone()),
                diagnostics: Vec::new(),
            };
        }
        let root = resolve_root(path, language);
        let key = (spec.key.clone(), root.clone());
        let session = {
            let mut sessions = self.sessions.lock().unwrap();
            if let Some(s) = sessions.get(&key) {
                Arc::clone(s)
            } else {
                let s = match LspSession::spawn(spec, &root, path) {
                    Ok(s) => s,
                    Err(_) => {
                        return LspDiagnostics {
                            server: Some(spec.display.clone()),
                            diagnostics: Vec::new(),
                        }
                    }
                };
                sessions.insert(key, Arc::clone(&s));
                s
            }
        };
        if cancelled(cancel) {
            return LspDiagnostics {
                server: Some(spec.display.clone()),
                diagnostics: Vec::new(),
            };
        }
        let uri = file_uri(path);
        let content = std::fs::read_to_string(path).unwrap_or_default();
        let reanalyzed = session.open_or_change(&uri, language, &content);
        let diagnostics = session.diagnostics_for_with_cancel(&uri, reanalyzed, cancel);
        if session.debug {
            eprintln!(
                "[lsp] diagnostics_with uri={uri} n={} server={}",
                diagnostics.len(),
                spec.display
            );
        }
        LspDiagnostics {
            server: Some(spec.display.clone()),
            diagnostics,
        }
    }

    /// Shared plumbing for navigation requests. Resolves the builtin server
    /// for `path`, reuses or spawns its cached session, and opens/refreshes the
    /// document exactly as [`Self::diagnostics_path_with_cancel`] does.
    /// `root_override` is used by workspace queries, which have a root but no
    /// target document.
    ///
    /// `None` means no builtin language/server exists for the file. A server
    /// that cannot start, a cancelled job, or a server that answers with no
    /// data all produce the type's empty/default value instead.
    fn with_navigation_session<T: Default>(
        &self,
        path: &Path,
        root_override: Option<&Path>,
        cancel: Option<&CancellationToken>,
        f: impl FnOnce(&LspSession, &str, &str) -> T,
    ) -> Option<T> {
        let language = language_for(path)?;
        let spec = builtin_spec(language)?;
        if cancelled(cancel) {
            return Some(T::default());
        }
        let root = root_override
            .map(Path::to_path_buf)
            .unwrap_or_else(|| resolve_root(path, language));
        let key = (spec.key.clone(), root.clone());
        let session = {
            let mut sessions = self.sessions.lock().unwrap();
            if let Some(s) = sessions.get(&key) {
                Arc::clone(s)
            } else {
                match LspSession::spawn(&spec, &root, path) {
                    Ok(s) => {
                        sessions.insert(key, Arc::clone(&s));
                        s
                    }
                    Err(_) => return Some(T::default()),
                }
            }
        };
        if cancelled(cancel) {
            return Some(T::default());
        }
        let uri = file_uri(path);
        if path.is_file() {
            let content = std::fs::read_to_string(path).unwrap_or_default();
            session.open_or_change(&uri, language, &content);
        }
        if cancelled(cancel) {
            return Some(T::default());
        }
        Some(f(&session, &uri, language))
    }

    /// `textDocument/definition` for a zero-based line/character position.
    /// Returns `None` only when no builtin server maps to `path`; a server with
    /// no definition (or no server running) yields an empty list.
    pub fn definition_path(
        &self,
        path: &Path,
        line: usize,
        column: usize,
        cancel: Option<&CancellationToken>,
    ) -> Option<Vec<LspLocation>> {
        self.with_navigation_session(path, None, cancel, |session, uri, _language| {
            let result = match session.request_with_cancel(
                "textDocument/definition",
                position_params(uri, line, column),
                cancel,
            ) {
                Ok(result) if !cancelled(cancel) => result,
                _ => return Vec::new(),
            };
            parse_locations(&result)
        })
    }

    /// `textDocument/references` for a zero-based position.
    /// `include_declaration` is passed as `context.includeDeclaration`.
    /// Same `None`/empty semantics as [`Self::definition_path`].
    pub fn references_path(
        &self,
        path: &Path,
        line: usize,
        column: usize,
        include_declaration: bool,
        cancel: Option<&CancellationToken>,
    ) -> Option<Vec<LspLocation>> {
        self.with_navigation_session(path, None, cancel, |session, uri, _language| {
            let result = match session.request_with_cancel(
                "textDocument/references",
                reference_params(uri, line, column, include_declaration),
                cancel,
            ) {
                Ok(result) if !cancelled(cancel) => result,
                _ => return Vec::new(),
            };
            parse_locations(&result)
        })
    }

    /// `textDocument/hover` at a zero-based position. MarkupContent and
    /// MarkedString arrays are flattened into `LspHover.contents`.
    pub fn hover_path(
        &self,
        path: &Path,
        line: usize,
        column: usize,
        cancel: Option<&CancellationToken>,
    ) -> Option<LspHover> {
        self.with_navigation_session(path, None, cancel, |session, uri, _language| {
            let result = match session.request_with_cancel(
                "textDocument/hover",
                position_params(uri, line, column),
                cancel,
            ) {
                Ok(result) if !cancelled(cancel) => result,
                _ => return LspHover::default(),
            };
            parse_hover(&result, uri).unwrap_or_default()
        })
    }

    /// `textDocument/documentSymbol` for a file. Nested `DocumentSymbol`
    /// children are flattened into one bounded list.
    pub fn document_symbols_path(
        &self,
        path: &Path,
        cancel: Option<&CancellationToken>,
    ) -> Option<Vec<LspSymbol>> {
        self.with_navigation_session(path, None, cancel, |session, uri, _language| {
            let result = match session.request_with_cancel(
                "textDocument/documentSymbol",
                json!({ "textDocument": { "uri": uri } }),
                cancel,
            ) {
                Ok(result) if !cancelled(cancel) => result,
                _ => return Vec::new(),
            };
            parse_document_symbols(&result, uri)
        })
    }

    /// `workspace/symbol` under `root`. The language (and therefore server) is
    /// inferred from a source file or manifest marker in that directory.
    pub fn workspace_symbols_path(
        &self,
        root: &Path,
        query: &str,
        cancel: Option<&CancellationToken>,
    ) -> Option<Vec<LspSymbol>> {
        let probe = workspace_probe_path(root)?;
        self.with_navigation_session(&probe, Some(root), cancel, |session, _uri, _language| {
            let result = match session.request_with_cancel(
                "workspace/symbol",
                json!({ "query": query }),
                cancel,
            ) {
                Ok(result) if !cancelled(cancel) => result,
                _ => return Vec::new(),
            };
            parse_workspace_symbols(&result)
        })
    }

    /// `textDocument/implementation` for a zero-based position.
    pub fn implementation_path(
        &self,
        path: &Path,
        line: usize,
        column: usize,
        cancel: Option<&CancellationToken>,
    ) -> Option<Vec<LspLocation>> {
        self.with_navigation_session(path, None, cancel, |session, uri, _language| {
            let result = match session.request_with_cancel(
                "textDocument/implementation",
                position_params(uri, line, column),
                cancel,
            ) {
                Ok(result) if !cancelled(cancel) => result,
                _ => return Vec::new(),
            };
            parse_locations(&result)
        })
    }

    /// `textDocument/prepareCallHierarchy` followed by
    /// `callHierarchy/incomingCalls` and/or `callHierarchy/outgoingCalls`.
    /// `direction` accepts `"incoming"`, `"outgoing"`, or anything else for
    /// both (the opposite list is empty for a specific direction). The result
    /// is serialized as `{"incoming": [{"name","kind","location"}], "outgoing": [...]}`.
    pub fn call_hierarchy_path(
        &self,
        path: &Path,
        line: usize,
        column: usize,
        direction: &str,
        cancel: Option<&CancellationToken>,
    ) -> Option<serde_json::Value> {
        let direction = direction.trim().to_ascii_lowercase();
        let want_in = direction != "outgoing";
        let want_out = direction != "incoming";
        self.with_navigation_session(path, None, cancel, |session, uri, _language| {
            let mut out = LspCallHierarchyItem::default();
            let prepared = match session.request_with_cancel(
                "textDocument/prepareCallHierarchy",
                position_params(uri, line, column),
                cancel,
            ) {
                Ok(result) if !cancelled(cancel) => result,
                _ => return serde_json::Value::Null,
            };
            for item in parse_call_items(&prepared) {
                if cancelled(cancel) {
                    break;
                }
                if want_in {
                    match session.request_with_cancel(
                        "callHierarchy/incomingCalls",
                        json!({ "item": item }),
                        cancel,
                    ) {
                        Ok(result) if !cancelled(cancel) => {
                            for entry in parse_call_calls(&result, "from") {
                                push_unique_call(&mut out.incoming, entry);
                            }
                        }
                        _ => break,
                    }
                }
                if cancelled(cancel) {
                    break;
                }
                if want_out {
                    match session.request_with_cancel(
                        "callHierarchy/outgoingCalls",
                        json!({ "item": item }),
                        cancel,
                    ) {
                        Ok(result) if !cancelled(cancel) => {
                            for entry in parse_call_calls(&result, "to") {
                                push_unique_call(&mut out.outgoing, entry);
                            }
                        }
                        _ => break,
                    }
                }
            }
            serde_json::to_value(out).unwrap_or_default()
        })
    }

    pub fn format_document(
        &self,
        app: &AppHandle,
        path: &str,
        content: &str,
    ) -> Result<String, String> {
        let pathbuf = PathBuf::from(path);

        // Prefer a real language server when one is mapped/configured.
        if let Some(language) = language_for(&pathbuf) {
            if let Some(spec) = spec_for(app, language) {
                let root = resolve_root(&pathbuf, language);
                let key = (spec.key.clone(), root.clone());
                let session = {
                    let mut sessions = self.sessions.lock().unwrap();
                    if let Some(s) = sessions.get(&key) {
                        Arc::clone(s)
                    } else {
                        match LspSession::spawn(&spec, &root, &pathbuf) {
                            Ok(s) => {
                                sessions.insert(key, Arc::clone(&s));
                                s
                            }
                            Err(e) => {
                                return format_with_fallback(
                                    &pathbuf,
                                    content,
                                    Some(format!("Failed to start language server: {e}")),
                                );
                            }
                        }
                    }
                };
                let uri = file_uri(&pathbuf);
                return match session.format_document(&uri, language, content) {
                    Ok(formatted) => Ok(formatted),
                    Err(e) => format_with_fallback(&pathbuf, content, Some(e)),
                };
            }
        }

        format_with_fallback(&pathbuf, content, None)
    }

    /// Kill every cached server and clear the cache. Called on workspace change
    /// and app exit so language servers never outlive the workspace they served.
    pub fn shutdown_all(&self) {
        let sessions: Vec<Arc<LspSession>> = {
            let mut map = self.sessions.lock().unwrap();
            map.drain().map(|(_, s)| s).collect()
        };
        for s in sessions {
            s.shutdown();
        }
    }
}

/// tauri-managed handle passed around (editor gutter + verify pass).
pub type SharedLspManager = Arc<LspManager>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clang_format_supported_detects_fallback_files() {
        assert!(clang_format_supported(Path::new("HelloWorld.java")));
        assert!(clang_format_supported(Path::new("tsconfig.json")));
        assert!(clang_format_supported(Path::new("index.ts")));
        assert!(!clang_format_supported(Path::new("README.md")));
    }

    #[test]
    fn language_for_detects_supported_files() {
        assert_eq!(language_for(Path::new("src/main.rs")), Some("rust"));
        assert_eq!(
            language_for(Path::new("ui/src/App.tsx")),
            Some("typescript")
        );
        assert_eq!(language_for(Path::new("app.py")), Some("python"));
        assert_eq!(language_for(Path::new("README.md")), None);
        assert_eq!(language_for(Path::new("Makefile")), None);
    }

    #[test]
    fn resolve_root_finds_project_markers() {
        let root = std::env::temp_dir().join("lsp-root-test");
        let pkg = root.join("pkg").join("Cargo.toml");
        let file = root.join("pkg").join("src").join("main.rs");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(&pkg, "[package]").unwrap();
        // Cleanup in reverse so dirs unwinds.
        let hit = resolve_root(&file, "rust");
        assert_eq!(hit, root.join("pkg"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn resolve_root_falls_back_to_file_dir() {
        let dir = std::env::temp_dir().join(format!("lsp-fallback-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("orphan.rs");
        std::fs::write(&file, "fn main() {}").unwrap();
        assert_eq!(resolve_root(&file, "rust"), dir);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn framing_parses_content_length() {
        let mut buf = b"Content-Length: 13\r\n\r\n{\"a\":\"bcdef\"}junk".to_vec();
        let body = try_take_message(&mut buf).expect("frame parsed");
        assert_eq!(&body[..], b"{\"a\":\"bcdef\"}");
        assert_eq!(buf, b"junk");
    }

    #[test]
    fn framing_waits_for_incomplete_body() {
        let mut buf = b"Content-Length: 100\r\n\r\nshort".to_vec();
        assert!(try_take_message(&mut buf).is_none());
        assert_eq!(buf.len(), "Content-Length: 100\r\n\r\nshort".len());
    }

    #[test]
    fn canonicalize_maps_lsp_positions_and_severity() {
        let uri = "file:///d%3A/some/file.rs";
        let value = json!({
            "range": { "start": { "line": 3, "character": 0 }, "end": { "line": 3, "character": 5 } },
            "severity": 2,
            "code": "E0502",
            "message": "cannot borrow `x` as mutable"
        });
        let d = canonicalize(uri, "d:/some/file.rs", &value).expect("diag");
        assert_eq!(d.line, 4, "0-based LSP → 1-based display");
        assert_eq!(d.column, 1);
        assert_eq!(d.severity, "warning");
        assert_eq!(d.code.as_deref(), Some("E0502"));
        assert!(d.message.contains("borrow"));
    }

    #[test]
    fn canonicalize_defaults_severity_to_error() {
        let value = json!({
            "range": { "start": { "line": 0, "character": 0 } },
            "message": "syntax error"
        });
        let d = canonicalize("file:///x.py", "x.py", &value).expect("diag");
        assert_eq!(d.severity, "error");
        assert_eq!(d.code, None);
    }

    #[test]
    fn unknown_language_reports_no_server() {
        assert_eq!(language_for(Path::new("README.md")), None);
    }

    #[test]
    fn publish_diagnostics_bridge_maps_a_fake_jsonrpc_notification() {
        // A `textDocument/publishDiagnostics` payload exactly as a server emits it.
        let params = json!({
            "uri": "file:///d%3A/proj/src/lib.rs",
            "diagnostics": [
                {
                    "range": { "start": { "line": 9, "character": 4 }, "end": { "line": 9, "character": 9 } },
                    "severity": 1,
                    "code": "E0308",
                    "message": "mismatched types"
                },
                {
                    "range": { "start": { "line": 1, "character": 0 } },
                    "severity": 2,
                    "message": "unused variable"
                }
            ]
        });

        let (key, diags) = parse_publish_diagnostics(&params).expect("parsed");
        assert_eq!(key, "d:/proj/src/lib.rs", "path is case-keyed + decoded");
        assert_eq!(diags.len(), 2);
        assert_eq!(diags[0].line, 10, "0-based → 1-based");
        assert_eq!(diags[0].column, 5);
        assert_eq!(diags[0].severity, "error");
        assert_eq!(diags[0].code.as_deref(), Some("E0308"));
        assert_eq!(diags[1].severity, "warning");
        assert_eq!(diags[1].path, "d:/proj/src/lib.rs");
    }

    #[test]
    fn publish_diagnostics_tolerates_empty_and_missing_uri() {
        // No URI → no key (nothing to store).
        assert!(parse_publish_diagnostics(&json!({ "diagnostics": [] })).is_none());

        // URI but no diagnostics array → an empty set (clears prior findings).
        let (key, diags) = parse_publish_diagnostics(&json!({ "uri": "file:///x.py" })).unwrap();
        assert_eq!(key, "x.py");
        assert!(diags.is_empty());
    }

    #[test]
    fn spec_for_applies_settings_overrides() {
        let over = json!({
            "rust": { "enabled": false },
            "python": { "command": "basedpyright-langserver", "args": ["--stdio", "-v"], "pull": false }
        });
        assert!(
            spec_with_extra("rust", Some(&over)).is_none(),
            "disabled server is dropped"
        );
        let py = spec_with_extra("python", Some(&over)).expect("python spec");
        assert_eq!(py.command, "basedpyright-langserver");
        assert_eq!(py.args, vec!["--stdio", "-v"]);
        assert!(!py.pull);
        // Untouched language keeps its builtin defaults.
        let ts = spec_with_extra("typescript", Some(&over)).expect("ts spec");
        assert_eq!(ts.command, "typescript-language-server");
        assert!(!ts.pull);
    }

    #[test]
    fn spec_for_falls_back_to_builtin_without_settings() {
        assert_eq!(
            spec_with_extra("rust", None).expect("rust").command,
            "rust-analyzer"
        );
        assert!(spec_with_extra("rust", Some(&json!({}))).is_some());
        assert!(spec_with_extra("unknown", None).is_none());
    }

    /// A session with no running server, used to prove cancellation unwinds
    /// waits without shutting down the (shared) session object.
    fn fake_session() -> Arc<LspSession> {
        let (out_tx, _out_rx) = mpsc::channel::<Vec<u8>>();
        #[cfg(windows)]
        let child = Command::new("cmd")
            .args(["/C", "exit 0"])
            .spawn()
            .expect("dummy child");
        #[cfg(not(windows))]
        let child = Command::new("true").spawn().expect("dummy child");
        Arc::new(LspSession {
            pull: AtomicBool::new(false),
            id_seq: AtomicU64::new(1),
            child: Mutex::new(child),
            pending: Mutex::new(HashMap::new()),
            diags: Mutex::new(HashMap::new()),
            diag_gen: Mutex::new(HashMap::new()),
            docs: Mutex::new(HashMap::new()),
            out_tx: Mutex::new(Some(out_tx)),
            alive: AtomicBool::new(true),
            debug: false,
        })
    }

    #[test]
    fn cancel_breaks_a_request_wait_without_killing_the_session() {
        let session = fake_session();
        let token = CancellationToken::new();
        let worker_token = token.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            worker_token.cancel();
        });
        let started = Instant::now();
        let err = session
            .request_with_cancel("textDocument/diagnostic", json!({}), Some(&token))
            .expect_err("cancelled request must fail");
        assert!(err.contains("cancel"), "{err}");
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(
            session.pending.lock().unwrap().is_empty(),
            "pending waiter must be cleaned up"
        );
        assert!(
            session.alive.load(Ordering::SeqCst),
            "one job cancel must not shut down the shared server"
        );
        canceller.join().unwrap();
    }

    #[test]
    fn cancel_short_circuits_publish_and_diagnostics_waits() {
        let session = fake_session();
        let token = CancellationToken::new();
        token.cancel();
        let started = Instant::now();
        assert!(session
            .wait_publish_with_cancel("file:///x.rs", false, Some(&token))
            .is_empty());
        assert!(session
            .diagnostics_for_with_cancel("file:///x.rs", false, Some(&token))
            .is_empty());
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(session.alive.load(Ordering::SeqCst));
    }

    #[test]
    fn sleep_cancelable_returns_early_and_false_without_cancel() {
        let token = CancellationToken::new();
        let worker_token = token.clone();
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            worker_token.cancel();
        });
        assert!(sleep_cancelable(Duration::from_secs(5), Some(&token)));
        canceller.join().unwrap();
        assert!(!sleep_cancelable(
            Duration::from_millis(1),
            Some(&CancellationToken::new())
        ));
    }

    /// Live tests spawn a real language server and wait on its analysis, so they
    /// must not overlap: two rust-analyzers analysing throwaway projects at once
    /// push the first publish past the poll budget and the run gets flaky.
    static LIVE_LSP: Mutex<()> = Mutex::new(());

    /// Re-query diagnostics until they reach `want_error` (or the budget runs
    /// out) and return the last set. One `diagnostics_with` call waits ~5s for a
    /// publish, which a fully loaded test binary can outrun, so the live tests
    /// assert eventual consistency rather than a single-shot answer.
    fn poll_diagnostics(
        mgr: &LspManager,
        file: &Path,
        spec: &LspServerSpec,
        want_error: bool,
    ) -> Vec<LspDiagnostic> {
        let mut last = Vec::new();
        for _ in 0..20 {
            last = mgr.diagnostics_with(file, "rust", spec).diagnostics;
            if last.iter().any(|d| d.severity == "error") == want_error {
                break;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        last
    }

    /// End-to-end against the real `rust-analyzer` (when installed): a file
    /// with a syntax error must come back with at least one diagnostic. Skipped
    /// silently on machines without the binary so CI stays green.
    #[test]
    fn live_rust_analyzer_reports_syntax_errors() {
        if std::process::Command::new("rust-analyzer")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let _serial = LIVE_LSP.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("lsp-live-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"lsprobe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        let file = dir.join("src").join("broken.rs");
        std::fs::write(
            &file,
            "fn main() {\n    let x = ;\n    println!(\"{x}\");\n}\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("src").join("main.rs"),
            "mod broken;\nfn main() {}\n",
        )
        .unwrap();

        let mgr = LspManager::default();
        let spec = builtin_spec("rust").expect("rust spec");
        let res = mgr.diagnostics_with(&file, "rust", &spec);
        assert_eq!(
            res.server.as_deref(),
            Some("rust-analyzer"),
            "server reported"
        );
        let diags = poll_diagnostics(&mgr, &file, &spec, true);
        assert!(
            diags.iter().any(|d| d.severity == "error"),
            "rust-analyzer should flag `let x = ;` as an error (got {diags:#?})",
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Phase-2 acceptance, end to end against the real `rust-analyzer`: a
    /// syntax error is reported, the agent's fix lands on disk (a re-analysis
    /// of the already-open document), and the next diagnostics call comes back
    /// clean — the "diagnostics show → agent fixes → diagnostics clear" loop.
    /// Skipped silently when the binary is missing.
    #[test]
    fn live_diagnostics_clear_after_the_fix_is_applied() {
        if std::process::Command::new("rust-analyzer")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let _serial = LIVE_LSP.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("lsp-accept-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"acceptprobe\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        std::fs::write(dir.join("src").join("main.rs"), "mod calc;\nfn main() {}\n").unwrap();
        let file = dir.join("src").join("calc.rs");
        std::fs::write(&file, "pub fn add(a: i32, b: i32) -> i32 {\n    a +\n}\n").unwrap();

        let mgr = LspManager::default();
        let spec = builtin_spec("rust").expect("rust spec");
        let broken = mgr.diagnostics_with(&file, "rust", &spec);
        assert_eq!(broken.server.as_deref(), Some("rust-analyzer"));
        let broken_diags = poll_diagnostics(&mgr, &file, &spec, true);
        assert!(
            broken_diags.iter().any(|d| d.severity == "error"),
            "step 1: the broken file must report an error, got {broken_diags:#?}"
        );

        // Step 2: the agent's edit is applied to disk.
        std::fs::write(&file, "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n").unwrap();

        let fixed = poll_diagnostics(&mgr, &file, &spec, false);
        assert!(
            !fixed.iter().any(|d| d.severity == "error"),
            "step 2: diagnostics must clear after the fix is applied, got {fixed:#?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn navigation_parses_locations_and_location_links() {
        let result = json!([
            {
                "uri": "file:///d%3A/proj/src/lib.rs",
                "range": { "start": { "line": 4, "character": 2 }, "end": { "line": 4, "character": 9 } }
            },
            {
                "targetUri": "file:///d%3A/proj/src/main.rs",
                "targetRange": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 20 } },
                "targetSelectionRange": { "start": { "line": 0, "character": 0 }, "end": { "line": 0, "character": 3 } }
            },
            null
        ]);
        let locs = parse_locations(&result);
        assert_eq!(locs.len(), 2);
        assert!(locs[0].path.ends_with("proj/src/lib.rs"));
        assert_eq!((locs[0].line, locs[0].column), (4, 2));
        assert_eq!((locs[0].end_line, locs[0].end_column), (4, 9));
        assert!(locs[1].path.ends_with("proj/src/main.rs"));
        assert_eq!(
            (locs[1].line, locs[1].end_column),
            (0, 3),
            "selection range wins"
        );
        assert!(parse_locations(&Value::Null).is_empty());
        assert_eq!(
            parse_locations(&json!({
                "uri": "file:///x.rs",
                "range": { "start": { "line": 1, "character": 1 } }
            }))
            .len(),
            1,
            "a single Location is accepted too"
        );
    }

    #[test]
    fn navigation_stringifies_hover_contents() {
        let markup = json!({
            "contents": { "kind": "markdown", "value": "**docs**" },
            "range": { "start": { "line": 1, "character": 2 }, "end": { "line": 1, "character": 5 } }
        });
        let hover = parse_hover(&markup, "file:///x.rs").expect("hover");
        assert_eq!(hover.contents, "**docs**");
        assert_eq!(hover.range.expect("range").line, 1);

        let marked = json!({
            "contents": [
                { "language": "rust", "value": "fn f()" },
                { "language": "rust", "value": "second" },
                "plain text"
            ]
        });
        let hover = parse_hover(&marked, "file:///x.rs").expect("hover");
        assert_eq!(hover.contents, "fn f()\n\nsecond\n\nplain text");
        assert!(hover.range.is_none());
        assert!(parse_hover(&Value::Null, "file:///x.rs").is_none());
    }

    #[test]
    fn navigation_flattens_document_symbols_and_maps_kinds() {
        let result = json!([
            {
                "name": "outer",
                "kind": 12,
                "detail": "fn outer()",
                "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 4, "character": 1 } },
                "selectionRange": { "start": { "line": 0, "character": 3 }, "end": { "line": 0, "character": 7 } },
                "children": [{
                    "name": "inner",
                    "kind": 6,
                    "range": { "start": { "line": 1, "character": 4 }, "end": { "line": 2, "character": 5 } },
                    "selectionRange": { "start": { "line": 1, "character": 8 }, "end": { "line": 1, "character": 13 } }
                }]
            }
        ]);
        let syms = parse_document_symbols(&result, "file:///proj.rs");
        assert_eq!(syms.len(), 2, "children are flattened");
        assert_eq!(syms[0].name, "outer");
        assert_eq!(syms[0].kind, "function");
        assert_eq!(syms[0].detail.as_deref(), Some("fn outer()"));
        assert_eq!(syms[0].location.line, 0, "selectionRange is preferred");
        assert_eq!(syms[1].name, "inner");
        assert_eq!(syms[1].kind, "method");
        assert_eq!(syms[1].location.end_line, 1);

        let info = json!([{
            "name": "widget",
            "kind": 5,
            "containerName": "ui",
            "location": {
                "uri": "file:///ui.rs",
                "range": { "start": { "line": 9, "character": 0 }, "end": { "line": 9, "character": 6 } }
            }
        }]);
        let syms = parse_document_symbols(&info, "file:///ui.rs");
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].kind, "class");
        assert_eq!(syms[0].detail.as_deref(), Some("ui"));
        assert!(parse_document_symbols(&Value::Null, "file:///x.rs").is_empty());
    }

    #[test]
    fn navigation_parses_workspace_symbols_and_skips_locationless_entries() {
        let result = json!([
            {
                "name": "add",
                "kind": 12,
                "detail": "i32",
                "location": {
                    "uri": "file:///calc.rs",
                    "range": { "start": { "line": 2, "character": 0 }, "end": { "line": 2, "character": 3 } }
                }
            },
            { "name": "no-location", "kind": 12 }
        ]);
        let syms = parse_workspace_symbols(&result);
        assert_eq!(syms.len(), 1);
        assert_eq!(syms[0].name, "add");
        assert_eq!(syms[0].detail.as_deref(), Some("i32"));
        assert_eq!(syms[0].location.line, 2);
        assert!(parse_workspace_symbols(&Value::Null).is_empty());
    }

    #[test]
    fn navigation_parses_call_hierarchy_entries() {
        let prepared = json!({
            "name": "main",
            "kind": 12,
            "uri": "file:///src/main.rs",
            "range": { "start": { "line": 0, "character": 0 }, "end": { "line": 9, "character": 1 } },
            "selectionRange": { "start": { "line": 0, "character": 3 }, "end": { "line": 0, "character": 7 } }
        });
        assert_eq!(parse_call_items(&prepared).len(), 1);
        assert_eq!(
            parse_call_items(&json!([
                prepared.clone(),
                prepared.clone(),
                prepared.clone()
            ]))
            .len(),
            2
        );

        let incoming = json!([{
            "from": {
                "name": "boot",
                "kind": 12,
                "uri": "file:///src/boot.rs",
                "range": { "start": { "line": 2, "character": 0 }, "end": { "line": 2, "character": 4 } }
            },
            "fromRanges": []
        }]);
        let calls = parse_call_calls(&incoming, "from");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "boot");
        assert_eq!(calls[0].kind, "function");
        assert!(calls[0].location.path.ends_with("boot.rs"));
        assert_eq!(calls[0].location.line, 2);
        assert_eq!(calls[0].location.end_line, 2);

        let outgoing = json!([{
            "to": {
                "name": "run",
                "kind": 6,
                "uri": "file:///src/run.rs",
                "range": { "start": { "line": 5, "character": 0 }, "end": { "line": 5, "character": 9 } }
            }
        }]);
        let calls = parse_call_calls(&outgoing, "to");
        assert_eq!(calls[0].kind, "method");
        assert!(calls[0].location.path.ends_with("run.rs"));
        assert!(parse_call_items(&Value::Null).is_empty());
        assert!(parse_call_calls(&Value::Null, "from").is_empty());
    }

    #[test]
    fn navigation_result_conversion_is_bounded() {
        let many = Value::Array(
            (0..NAV_RESULT_LIMIT + 50)
                .map(|i| {
                    json!({
                        "uri": "file:///x.rs",
                        "range": {
                            "start": { "line": i, "character": 0 },
                            "end": { "line": i, "character": 1 }
                        }
                    })
                })
                .collect(),
        );
        assert_eq!(parse_locations(&many).len(), NAV_RESULT_LIMIT);

        let many_syms = Value::Array(
            (0..NAV_RESULT_LIMIT + 50)
                .map(|i| {
                    json!({
                        "name": format!("symbol{i}"),
                        "kind": 12,
                        "location": {
                            "uri": "file:///x.rs",
                            "range": {
                                "start": { "line": i, "character": 0 },
                                "end": { "line": i, "character": 1 }
                            }
                        }
                    })
                })
                .collect(),
        );
        assert_eq!(parse_workspace_symbols(&many_syms).len(), NAV_RESULT_LIMIT);
    }

    #[test]
    fn navigation_types_serialize_camel_case() {
        let location = LspLocation {
            path: "x.rs".into(),
            line: 1,
            column: 2,
            end_line: 3,
            end_column: 4,
        };
        let value = serde_json::to_value(&location).unwrap();
        assert_eq!(value["endLine"], 3);
        assert_eq!(value["endColumn"], 4);
        assert!(value.get("end_line").is_none());
    }

    #[test]
    fn workspace_probe_finds_a_source_file_or_falls_back_to_manifest() {
        let root = std::env::temp_dir().join(format!("lsp-wsprobe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("Cargo.toml"), "[package]").unwrap();
        std::fs::write(root.join("src").join("lib.rs"), "pub fn f() {}").unwrap();
        assert_eq!(workspace_probe_path(&root), Some(root.join("src/lib.rs")));
        std::fs::remove_file(root.join("src/lib.rs")).unwrap();
        assert_eq!(
            workspace_probe_path(&root),
            Some(root.join("__lsp_workspace_probe__.rs"))
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
