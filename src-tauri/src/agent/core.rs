//! Markdown `<execute_tool>` tag parsing + tool JSON schemas.
//!
//! The orchestrator model emits tool calls as fenced tags inside Markdown:
//!
//! ```markdown
//! I'll inspect the workspace first.
//!
//! <execute_tool>
//! { "type": "glob_search_codebase", "pattern": "**/*.ts", "root": null, "respectGitignore": true }
//! </execute_tool>
//!
//! Found 3 TypeScript entry points…
//! ```
//!
//! [`parse_tool_calls`] extracts every `execute_tool` block from a Markdown
//! stream and deserializes each payload into a [`ToolCall`].

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::ToolCall;

/// Max characters retained in a `raw`/`repaired` snippet sent to the UI/SSE.
/// Malformed model output can be enormous; never echo all of it back.
const PARSE_SNIPPET_CHARS: usize = 2048;

/// A structured, bounded description of a tool-call JSON problem.
///
/// Emitted over `agent://tool-parse-error` (and the loopback SSE feed) and
/// folded back into model context so a bad call becomes a readable correction
/// instead of a silently dropped turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolParseIssue {
    /// Tool name when it could be recovered from the malformed payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    /// Offending argument, derived from serde's message and cross-checked with
    /// the tool schema's required keys when possible.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameter: Option<String>,
    /// Human-readable explanation (also used for the legacy warning text).
    pub message: String,
    /// Bounded excerpt of the model's original payload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw: Option<String>,
    /// Bounded corrected JSON, present only when a repair succeeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repaired: Option<String>,
    /// `"warning"` (legacy), `"repaired"` or `"invalid"`.
    pub kind: String,
}

/// Trim and bound a snippet to [`PARSE_SNIPPET_CHARS`] characters.
pub fn bounded_snippet(text: &str) -> String {
    let text = text.trim();
    let mut chars = text.chars();
    if chars.clone().count() <= PARSE_SNIPPET_CHARS {
        return text.to_string();
    }
    let mut out: String = chars.by_ref().take(PARSE_SNIPPET_CHARS - 1).collect();
    out.push('…');
    out
}

fn snippet_opt(text: &str) -> Option<String> {
    let bounded = bounded_snippet(text);
    if bounded.is_empty() {
        None
    } else {
        Some(bounded)
    }
}

/// Structural facts gathered by one string-aware pass over a JSON payload.
#[derive(Default)]
struct PayloadScan {
    /// Byte ranges of commas immediately followed by `}` / `]`.
    trailing_commas: Vec<(usize, usize)>,
    /// Closers still open at EOF, innermost first (i.e. append in this order).
    closers: Vec<char>,
}

/// Scan braces/brackets while respecting both kinds of quoted string, so a
/// `}` or comma inside a value can never be mistaken for structure.
fn scan_payload(input: &str) -> PayloadScan {
    let mut scan = PayloadScan::default();
    let mut stack: Vec<char> = Vec::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for (idx, ch) in input.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '{' => stack.push('}'),
            '[' => stack.push(']'),
            '}' | ']' => {
                if stack.last() == Some(&ch) {
                    stack.pop();
                }
            }
            ',' => {
                let after = &input[idx + ch.len_utf8()..];
                let after = after.trim_start();
                if after.starts_with('}') || after.starts_with(']') {
                    scan.trailing_commas.push((idx, idx + ch.len_utf8()));
                }
            }
            _ => {}
        }
    }
    scan.closers = stack.into_iter().rev().collect();
    scan
}

fn remove_trailing_commas(input: &str) -> String {
    let scan = scan_payload(input);
    if scan.trailing_commas.is_empty() {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut copied = 0usize;
    for (start, end) in scan.trailing_commas {
        out.push_str(&input[copied..start]);
        copied = end;
    }
    out.push_str(&input[copied..]);
    out
}

/// Convert single-quoted JSON strings to double-quoted ones. Apostrophes that
/// occur inside a genuine double-quoted string (`"what's next"`) are left
/// alone; embedded double quotes are escaped, escaped apostrophes unwrapped.
fn normalize_single_quotes(input: &str) -> String {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut out = String::with_capacity(input.len());
    let mut copied_until = 0usize;
    let mut k = 0usize;
    let mut in_double = false;
    let mut double_escaped = false;

    while k < chars.len() {
        let (idx, ch) = chars[k];
        if in_double {
            if double_escaped {
                double_escaped = false;
            } else if ch == '\\' {
                double_escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            k += 1;
            continue;
        }
        if ch == '"' {
            in_double = true;
            k += 1;
            continue;
        }
        if ch != '\'' {
            k += 1;
            continue;
        }

        // Opening single quote outside a double-quoted string.
        out.push_str(&input[copied_until..idx]);
        out.push('"');
        let mut inner_start = idx + 1;
        k += 1;
        let mut closed = false;
        while k < chars.len() {
            let (j, c) = chars[k];
            if c == '\\' {
                let Some(&(next_idx, next)) = chars.get(k + 1) else {
                    out.push_str(&input[inner_start..]);
                    return out;
                };
                out.push_str(&input[inner_start..j]);
                if next == '\'' {
                    out.push('\'');
                } else if next == '"' {
                    out.push_str("\\\"");
                } else {
                    out.push('\\');
                    out.push(next);
                }
                inner_start = next_idx + next.len_utf8();
                k += 2;
                continue;
            }
            if c == '\'' {
                out.push_str(&input[inner_start..j]);
                out.push('"');
                copied_until = j + 1;
                k += 1;
                closed = true;
                break;
            }
            if c == '"' {
                out.push_str(&input[inner_start..j]);
                out.push_str("\\\"");
                inner_start = j + 1;
            }
            k += 1;
        }
        if !closed {
            out.push_str(&input[inner_start..]);
            return out;
        }
    }
    out.push_str(&input[copied_until..]);
    out
}

/// serde uses these wordings when a payload simply stops early.
fn error_needs_closers(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    lower.contains("eof while parsing")
        || lower.contains("expected `}`")
        || lower.contains("expected `]`")
        || lower.contains("expected }")
        || lower.contains("expected ]")
}

fn push_candidate(
    out: &mut Vec<(String, Vec<&'static str>)>,
    text: String,
    labels: Vec<&'static str>,
) {
    if !out.iter().any(|(existing, _)| existing == &text) {
        out.push((text, labels));
    }
}

/// Conservative repair ladder: cheapest transformations first. Every candidate
/// is only ever accepted if it parses, so a "repair" can never invent arguments
/// the model did not emit.
fn repair_candidates(input: &str) -> Vec<(String, Vec<&'static str>)> {
    let without_commas = remove_trailing_commas(input);
    let single_fixed = normalize_single_quotes(input);
    let both = normalize_single_quotes(&without_commas);
    let mut out = Vec::new();

    for (text, labels) in [
        (without_commas, vec!["trailing comma"]),
        (single_fixed, vec!["single quotes"]),
        (both, vec!["single quotes", "trailing comma"]),
    ] {
        push_candidate(&mut out, text.clone(), labels.clone());
        // Append missing closers only when serde actually reports an early EOF
        // / expected closer for this candidate.
        if let Err(e) = serde_json::from_str::<Value>(&text) {
            if !error_needs_closers(&e.to_string()) {
                continue;
            }
            let scan = scan_payload(&text);
            if scan.closers.is_empty() {
                continue;
            }
            let mut candidate = text.trim_end().to_string();
            for closer in scan.closers {
                candidate.push(closer);
            }
            let mut labeled = remove_trailing_commas(&candidate);
            let mut next_labels = labels.clone();
            if labeled != candidate {
                next_labels.push("trailing comma");
            }
            candidate = std::mem::take(&mut labeled);
            next_labels.push("missing closer");
            push_candidate(&mut out, candidate, next_labels);
        }
    }
    out
}

/// Repair and parse a JSON payload (used by native remote `tool_calls` too).
///
/// `Some(repaired_text)` is returned when the original text did not parse as-is
/// but one of the safe repairs did. The error returned on failure is serde's
/// error for the *original* text, which is what the model should be told about.
pub fn repair_json_value(input: &str) -> Result<(Value, Option<String>), String> {
    match serde_json::from_str::<Value>(input) {
        Ok(value) => return Ok((value, None)),
        Err(e) => {
            let original_error = e.to_string();
            for (candidate, _) in repair_candidates(input) {
                if let Ok(value) = serde_json::from_str::<Value>(&candidate) {
                    return Ok((value, Some(candidate)));
                }
            }
            Err(original_error)
        }
    }
}

fn error_position(error: &str) -> Option<(usize, usize)> {
    let after = error.split_once("at line ")?.1;
    let (line, after) = after.split_once(" column ")?;
    let line: usize = line.trim().parse().ok()?;
    let column: usize = after
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()?;
    Some((line.max(1), column.max(1)))
}

/// Extract a backticked field name from serde messages such as
/// `missing field \`path\` at line 1 column 30` or `unknown field \`foo\``.
fn extract_backticked_field(error: &str, prefix: &str) -> Option<String> {
    let rest = error.split_once(prefix)?.1;
    let end = rest.find('`')?;
    let value = &rest[..end];
    if value.is_empty() {
        None
    } else {
        Some(value.to_string())
    }
}

/// For `invalid type … at line/column`, name the key immediately preceding the
/// failing value so the feedback can say *which* argument is wrong.
fn nearest_key_before(error: &str, raw: &str) -> Option<String> {
    let (line, column) = error_position(error)?;
    let mut line_start = 0usize;
    for _ in 1..line {
        let pos = raw[line_start..].find('\n')?;
        line_start += pos + 1;
    }
    let byte = raw[line_start..]
        .char_indices()
        .nth(column.saturating_sub(1))
        .map(|(offset, _)| line_start + offset)
        .unwrap_or(raw.len());
    let prefix = &raw[..byte];

    let mut found = None;
    for (idx, _) in prefix.char_indices() {
        for quote in ['"', '\''] {
            let Some(after_open) = prefix[idx..].strip_prefix(quote) else {
                continue;
            };
            let Some(end) = after_open.find(quote) else {
                continue;
            };
            let key = &after_open[..end];
            let after_key = &after_open[end + quote.len_utf8()..];
            if !key.is_empty()
                && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                && after_key.trim_start().starts_with(':')
            {
                found = Some(key.to_string());
            }
        }
    }
    found
}

fn raw_has_key(raw: &str, key: &str) -> bool {
    for quote in ['"', '\''] {
        let needle = format!("{quote}{key}{quote}");
        if let Some(pos) = raw.find(&needle) {
            if raw[pos + needle.len()..].trim_start().starts_with(':') {
                return true;
            }
        }
    }
    false
}

/// Recover the tool tag from a payload that may otherwise be unusable.
fn extract_tool_name(raw: &str) -> Option<String> {
    for (idx, _) in raw.char_indices() {
        for quote in ['"', '\''] {
            let Some(after_open) = raw[idx..].strip_prefix(quote) else {
                continue;
            };
            let Some(end) = after_open.find(quote) else {
                continue;
            };
            if &after_open[..end] != "type" {
                continue;
            }
            let Some(value) = after_open[end + quote.len_utf8()..]
                .trim_start()
                .strip_prefix(':')
            else {
                continue;
            };
            let value = value.trim_start();
            for value_quote in ['"', '\''] {
                let Some(rest) = value.strip_prefix(value_quote) else {
                    continue;
                };
                if let Some(vend) = rest.find(value_quote) {
                    if !rest[..vend].is_empty() {
                        return Some(rest[..vend].to_string());
                    }
                }
            }
        }
    }
    None
}

/// Derive the offending parameter, then cross-check it against the advertised
/// schema. When serde gives no usable name, the first required key missing from
/// the raw payload is used instead.
pub fn parameter_from_json_error(error: &str, raw: &str, tool: Option<&str>) -> Option<String> {
    let mut derived = extract_backticked_field(error, "missing field `")
        .or_else(|| extract_backticked_field(error, "unknown field `"))
        .or_else(|| nearest_key_before(error, raw));

    let schemas = tool_schemas();
    if let Some(schema) = tool.and_then(|name| schemas.get(name)) {
        let required: Vec<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let missing = required
            .iter()
            .find(|key| !raw_has_key(raw, key))
            .map(|key| (*key).to_string());
        let properties: Vec<&str> = schema
            .get("properties")
            .and_then(Value::as_object)
            .map(|o| o.keys().map(String::as_str).collect())
            .unwrap_or_default();
        let known =
            |name: &str| required.contains(&name) || properties.contains(&name) || name == "type";
        match derived.take() {
            Some(name) if known(&name) => derived = Some(name),
            _ => derived = missing,
        }
    }
    derived
}

fn invalid_issue(raw: &str, error: &str) -> ToolParseIssue {
    let tool = extract_tool_name(raw);
    let parameter = parameter_from_json_error(error, raw, tool.as_deref());
    let parameter_note = parameter
        .as_ref()
        .map(|p| format!(" for parameter `{p}`"))
        .unwrap_or_default();
    ToolParseIssue {
        tool,
        parameter,
        message: format!("Invalid <execute_tool> arguments{parameter_note}: {error}"),
        raw: snippet_opt(raw),
        repaired: None,
        kind: "invalid".into(),
    }
}

fn repaired_issue(
    raw: &str,
    candidate: &str,
    labels: &[&'static str],
    call: &ToolCall,
) -> ToolParseIssue {
    let error = format!(
        "serde rejected the original payload ({})",
        serde_json::from_str::<ToolCall>(raw)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_else(|| "invalid JSON".into())
    );
    let parameter = parameter_from_json_error(&error, raw, Some(call.name()));
    ToolParseIssue {
        tool: Some(call.name().to_string()),
        parameter,
        message: format!(
            "Repaired malformed <execute_tool> JSON ({}) for `{}`; corrected shape: {}",
            labels.join(", "),
            call.name(),
            bounded_snippet(candidate)
        ),
        raw: snippet_opt(raw),
        repaired: snippet_opt(candidate),
        kind: "repaired".into(),
    }
}

fn decode_tool_call(body: &str) -> Result<ToolCall, String> {
    match serde_json::from_str::<ToolCall>(body) {
        Ok(call) => Ok(call),
        Err(e) => parse_native_mcp_call(body).ok_or_else(|| e.to_string()),
    }
}

const LEGACY_CALL_MARKER: &str = "<|tool_call>";
const LEGACY_CALL_PREFIX: &str = "call:";

fn legacy_call_payloads(markdown: &str) -> Vec<(&str, &str)> {
    let mut out = Vec::new();
    for line in markdown.lines() {
        let raw = line.trim();
        let candidate = match raw.find(LEGACY_CALL_MARKER) {
            Some(idx) => raw[idx + LEGACY_CALL_MARKER.len()..].trim_start(),
            None => raw,
        };
        let Some(rest) = candidate.strip_prefix(LEGACY_CALL_PREFIX) else {
            continue;
        };
        let rest = rest.trim_start();
        if rest.contains('{') {
            out.push((raw, rest));
        }
    }
    out
}

fn legacy_call_name_and_args(rest: &str) -> Option<(&str, &str)> {
    let brace = rest.find('{')?;
    let name = rest[..brace].trim();
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return None;
    }
    Some((name, &rest[brace..]))
}

fn json_object_end(input: &str) -> Option<usize> {
    if !input.starts_with('{') {
        return None;
    }
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (idx, ch) in input.char_indices() {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx + ch.len_utf8());
                }
            }
            _ => {}
        }
    }
    None
}

fn canonicalize_legacy_call(name: &str, args: &str) -> Result<String, String> {
    let payload = json_object_end(args)
        .map(|end| &args[..end])
        .unwrap_or(args);
    let (value, _) = repair_json_value(payload)?;
    let mut object = value
        .as_object()
        .ok_or_else(|| "tool arguments must be a JSON object".to_string())?
        .clone();
    object.insert("type".into(), serde_json::json!(name));
    serde_json::to_string(&Value::Object(object)).map_err(|e| e.to_string())
}

fn legacy_syntax_issue(
    raw: &str,
    message: String,
    tool: Option<String>,
    repaired: Option<String>,
    kind: &str,
) -> ToolParseIssue {
    ToolParseIssue {
        tool,
        parameter: None,
        message,
        raw: snippet_opt(raw),
        repaired,
        kind: kind.into(),
    }
}

/// Extract tool calls **and** structured parse problems from `markdown`.
///
/// The callback receives the same human-readable text carried by each issue,
/// preserving the legacy warning stream used by telemetry/trace callsites.
pub fn parse_tool_calls_detailed(
    markdown: &str,
    on_warn: &mut dyn FnMut(String),
) -> (Vec<ToolCall>, Vec<ToolParseIssue>) {
    let mut calls = Vec::new();
    let mut issues = Vec::new();
    let mut rest = markdown;

    while let Some(start) = rest.find("<execute_tool>") {
        let after = &rest[start + "<execute_tool>".len()..];
        let Some(end_rel) = after.find("</execute_tool>") else {
            let message = "Unclosed <execute_tool> tag ignored".to_string();
            on_warn(message.clone());
            issues.push(ToolParseIssue {
                tool: None,
                parameter: None,
                message,
                raw: snippet_opt(&rest[start..]),
                repaired: None,
                kind: "invalid".into(),
            });
            break;
        };
        let body = strip_json_fence(after[..end_rel].trim());
        rest = &after[end_rel + "</execute_tool>".len()..];

        match decode_tool_call(body) {
            Ok(call) => calls.push(call),
            Err(error) => {
                let mut repaired = None;
                for (candidate, labels) in repair_candidates(body) {
                    if let Ok(call) = decode_tool_call(&candidate) {
                        repaired = Some((candidate, labels, call));
                        break;
                    }
                }
                let issue = match repaired {
                    Some((candidate, labels, call)) => {
                        let issue = repaired_issue(body, &candidate, &labels, &call);
                        calls.push(call);
                        issue
                    }
                    None => invalid_issue(body, &error),
                };
                on_warn(issue.message.clone());
                issues.push(issue);
            }
        }
    }

    for (raw, rest) in legacy_call_payloads(markdown) {
        let Some((name, args)) = legacy_call_name_and_args(rest) else {
            continue;
        };
        let recovered = canonicalize_legacy_call(name, args).and_then(|json| {
            decode_tool_call(&json)
                .map(|call| (json, call))
                .map_err(|e| e.to_string())
        });
        let issue = match recovered {
            Ok((json, call)) => {
                let call_name = call.name().to_string();
                calls.push(call);
                legacy_syntax_issue(
                    raw,
                    format!(
                        "Recovered `{call_name}` from unsupported `call:`/`<|tool_call>` syntax; \
                         corrected shape: {}. Re-emit future calls as <execute_tool> JSON.",
                        bounded_snippet(&json)
                    ),
                    Some(call_name),
                    snippet_opt(&json),
                    "repaired",
                )
            }
            Err(error) => legacy_syntax_issue(
                raw,
                format!(
                    "Unsupported `call:`/`<|tool_call>` syntax for `{name}`: {error}. \
                     Re-emit as <execute_tool> JSON with \"type\":\"{name}\"."
                ),
                Some(name.to_string()),
                None,
                "invalid",
            ),
        };
        on_warn(issue.message.clone());
        issues.push(issue);
    }

    (calls, issues)
}

/// Backwards-compatible wrapper: identical call set and warning stream as
/// before, with repair applied to common JSON near-misses.
pub fn parse_tool_calls(markdown: &str, on_warn: &mut dyn FnMut(String)) -> Vec<ToolCall> {
    parse_tool_calls_detailed(markdown, on_warn).0
}

/// Translate a promoted MCP native call (`{"type":"mcp__server__tool", ...}`)
/// into the canonical `call_mcp_tool` invocation. Local models emit the
/// promoted name; remote providers already use it in `tool_calls`.
fn parse_native_mcp_call(body: &str) -> Option<ToolCall> {
    let value: Value = serde_json::from_str(body).ok()?;
    let object = value.as_object()?;
    let name = object.get("type")?.as_str()?;
    let (server, tool) = super::mcp::parse_native_tool_name(name)?;
    let arguments = match object.get("arguments") {
        Some(Value::Object(_)) => object.get("arguments")?.clone(),
        _ => {
            let mut args = object.clone();
            args.remove("type");
            Value::Object(args)
        }
    };
    Some(ToolCall::CallMcpTool {
        server: Some(server),
        server_bin: None,
        server_args: Vec::new(),
        tool,
        arguments,
        timeout_secs: None,
    })
}

/// Allow the payload to be wrapped in a ```json fenced block for tokenizer
/// friendliness.
fn strip_json_fence(body: &str) -> &str {
    let mut b = body.trim();
    if let Some(stripped) = b.strip_prefix("```json") {
        b = stripped.trim_start();
    } else if let Some(stripped) = b.strip_prefix("```") {
        b = stripped.trim_start();
    }
    if let Some(stripped) = b.strip_suffix("```") {
        b = stripped.trim_end();
    }
    b.trim()
}

/// Count how many characters of `needle` appear verbatim in `haystack` - used
/// by `count_occurrences` in apply_file_diff to report ambiguous matches.
#[allow(dead_code)]
pub fn count_occurrences(haystack: &str, needle: &str) -> usize {
    if needle.is_empty() {
        return 0;
    }
    let mut count = 0;
    let mut rest = haystack;
    while let Some(pos) = rest.find(needle) {
        count += 1;
        rest = &rest[pos + needle.len()..];
    }
    count
}

/// Remove `<hitl_gate>` markers from assistant text. The harness policy gate in
/// `tools::dispatch` is the only approval authority; model-emitted gate prose is
/// never acted on and must not leak into the visible answer.
pub fn strip_hitl_gate_markers(text: &str) -> String {
    let mut out = text.to_string();
    loop {
        let lower = out.to_lowercase();
        let start = match lower.find("<hitl_gate") {
            Some(s) => s,
            None => break,
        };
        let rest = &lower[start..];
        let close = rest.find('>').map(|i| start + i + 1);
        let end_tag = rest
            .find("</hitl_gate>")
            .map(|i| start + i + "</hitl_gate>".len());
        let end = match (close, end_tag) {
            (_, Some(e)) => e,
            (Some(c), None) => c,
            _ => break,
        };
        let end = end.min(out.len());
        if end <= start {
            break;
        }
        out.replace_range(start..end, "");
    }
    out.replace("\n\n\n", "\n\n").trim().to_string()
}

/// JSON schema descriptions for each tool, for orchestrator-side validation.
///
/// Derived entirely from the canonical [`registry`](super::registry) table so
/// the schema set, the permission classes and the dispatcher can never drift:
/// every registered tool MUST carry a schema (enforced by
/// [`registry::validate`](super::registry::validate) via the drift-guard test),
/// which is exactly the property that used to be missing for
/// `analyze_bug` / `review_code` / `browse_web`.
pub fn tool_schemas() -> HashMap<&'static str, Value> {
    crate::agent::registry::tool_schemas()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_tag() {
        let md = "Let me look.\n\n<execute_tool>\n{ \"type\": \"glob_search_codebase\", \"pattern\": \"**/*.ts\", \"root\": null, \"respectGitignore\": true }\n</execute_tool>\n\nDone.";
        let mut warns = Vec::new();
        let calls = parse_tool_calls(md, &mut |w| warns.push(w));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name(), "glob_search_codebase");
        assert!(warns.is_empty());
    }

    #[test]
    fn parses_fenced_json() {
        let md = "<execute_tool>\n```json\n{\"type\":\"read_file_range\",\"path\":\"src/main.rs\",\"startLine\":1,\"endLine\":20}\n```\n</execute_tool>";
        let warns: Vec<String> = Vec::new();
        let calls = parse_tool_calls(md, &mut |_| {});
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name(), "read_file_range");
        assert!(warns.is_empty());
    }

    #[test]
    fn accepts_read_file_alias_as_read_file_chars() {
        let md = "<execute_tool>{\"type\":\"read_file\",\"path\":\"src/main.rs\"}</execute_tool>";
        let mut warns = Vec::new();
        let calls = parse_tool_calls(md, &mut |w| warns.push(w));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name(), "read_file_chars");
        assert!(warns.is_empty());
        match &calls[0] {
            ToolCall::ReadFileChars {
                path,
                offset,
                limit,
            } => {
                assert_eq!(path, "src/main.rs");
                assert_eq!(*offset, None);
                assert_eq!(*limit, None);
            }
            other => panic!("expected ReadFileChars, got {}", other.name()),
        }
    }

    #[test]
    fn skips_invalid_and_continues() {
        let md = "<execute_tool>{not json}</execute_tool>\n<execute_tool>{\"type\":\"execute_terminal_command\",\"command\":\"echo hi\"}</execute_tool>";
        let mut warns: Vec<String> = Vec::new();
        let calls = parse_tool_calls(md, &mut |w| warns.push(w));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name(), "execute_terminal_command");
        assert_eq!(warns.len(), 1);
    }

    #[test]
    fn parses_task_call_with_and_without_profile() {
        let md = "<execute_tool>{\"type\":\"task\",\"subagentType\":\"review\",\"task\":\"Review src/main.rs for bugs\"}</execute_tool>";
        let calls = parse_tool_calls(md, &mut |_| {});
        assert_eq!(calls.len(), 1);
        match &calls[0] {
            ToolCall::Task {
                subagent_type,
                task,
                ..
            } => {
                assert_eq!(subagent_type.as_deref(), Some("review"));
                assert_eq!(task, "Review src/main.rs for bugs");
            }
            other => panic!("expected Task, got {}", other.name()),
        }

        // Profile omitted → None (defaults to explore at dispatch).
        let calls = parse_tool_calls(
            "<execute_tool>{\"type\":\"task\",\"task\":\"Map the repo\"}</execute_tool>",
            &mut |_| {},
        );
        match &calls[0] {
            ToolCall::Task { subagent_type, .. } => assert_eq!(*subagent_type, None),
            other => panic!("expected Task, got {}", other.name()),
        }
    }

    #[test]
    fn task_schema_lists_only_task_props() {
        let schema = tool_schemas().get("task").cloned().unwrap();
        let required = schema["required"].as_array().unwrap();
        assert_eq!(required.len(), 1);
        assert_eq!(required[0], "task");
        assert!(schema["properties"]["subagentType"].is_object());
    }

    #[test]
    fn parses_ask_question_with_and_without_choices() {
        let calls = parse_tool_calls(
            "<execute_tool>{\"type\":\"ask_question\",\"question\":\"Postgres or SQLite?\",\"choices\":[\"Postgres\",\"SQLite\"]}</execute_tool>",
            &mut |_| {},
        );
        match &calls[0] {
            ToolCall::AskQuestion { question, choices } => {
                assert_eq!(question, "Postgres or SQLite?");
                assert_eq!(
                    choices.as_deref(),
                    Some(&["Postgres".to_string(), "SQLite".to_string()][..])
                );
            }
            other => panic!("expected AskQuestion, got {}", other.name()),
        }
        let calls = parse_tool_calls(
            "<execute_tool>{\"type\":\"ask_question\",\"question\":\"Proceed?\"}</execute_tool>",
            &mut |_| {},
        );
        match &calls[0] {
            ToolCall::AskQuestion { choices, .. } => assert_eq!(*choices, None),
            other => panic!("expected AskQuestion, got {}", other.name()),
        }
    }

    #[test]
    fn parses_new_git_and_lint_calls() {
        let cases = [
            (
                "{\"type\":\"git_blame\",\"path\":\"src/lib.ts\",\"startLine\":10,\"endLine\":40}",
                "git_blame",
            ),
            ("{\"type\":\"git_push\",\"branch\":\"feat/x\"}", "git_push"),
            ("{\"type\":\"git_pull\"}", "git_pull"),
            (
                "{\"type\":\"git_create_branch\",\"name\":\"feat/y\"}",
                "git_create_branch",
            ),
            ("{\"type\":\"git_pr_status\"}", "git_pr_status"),
            ("{\"type\":\"git_ci_status\"}", "git_ci_status"),
            (
                "{\"type\":\"create_pr\",\"title\":\"T\",\"body\":\"B\"}",
                "create_pr",
            ),
            (
                "{\"type\":\"read_lints\",\"path\":\"a/b.rs\"}",
                "read_lints",
            ),
            (
                "{\"type\":\"send_to_user\",\"message\":\"hi\"}",
                "send_to_user",
            ),
        ];
        for (payload, expected) in cases {
            let md = format!("<execute_tool>{payload}</execute_tool>");
            let calls = parse_tool_calls(&md, &mut |_| {});
            assert_eq!(calls.len(), 1, "case {expected}");
            assert_eq!(calls[0].name(), expected);
        }
    }

    /// A minimal value matching a schema property's declared type, so the
    /// round-trip check below fails on *name* drift rather than a type
    /// mismatch.
    fn probe_value(spec: &serde_json::Value) -> serde_json::Value {
        match spec.get("type").and_then(|t| t.as_str()) {
            Some("integer") | Some("number") => serde_json::json!(1),
            Some("boolean") => serde_json::json!(true),
            Some("array") => serde_json::json!([]),
            Some("object") => serde_json::json!({}),
            _ => serde_json::json!("probe"),
        }
    }

    #[test]
    fn new_tool_schemas_registered() {
        let schemas = tool_schemas();
        for name in [
            "git_blame",
            "git_push",
            "git_pull",
            "git_create_branch",
            "git_pr_status",
            "git_ci_status",
            "create_pr",
            "read_lints",
            "ask_question",
            "send_to_user",
        ] {
            assert!(schemas.contains_key(name), "missing schema for {name}");
        }
        // ask_question requires only `question`; git_blame only `path`.
        let aq = schemas.get("ask_question").cloned().unwrap();
        assert_eq!(aq["required"].as_array().unwrap().len(), 1);
        assert_eq!(aq["required"][0], "question");
        assert!(aq["properties"]["choices"].is_object());
        let blame = schemas.get("git_blame").cloned().unwrap();
        assert_eq!(blame["required"][0], "path");
    }

    #[test]
    fn repairs_missing_array_and_object_closers() {
        let md = "<execute_tool>{\"type\":\"ask_question\",\"question\":\"Which?\",\"choices\":[\"Yes\",\"No\"</execute_tool>";
        let (calls, issues) = parse_tool_calls_detailed(md, &mut |_| {});
        assert_eq!(calls.len(), 1, "truncated array call should execute");
        assert!(matches!(calls[0], ToolCall::AskQuestion { .. }));
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, "repaired");
        assert_eq!(issues[0].tool.as_deref(), Some("ask_question"));
        let repaired = issues[0].repaired.as_deref().expect("repaired JSON");
        assert!(
            repaired.ends_with("]}"),
            "expected both closers: {repaired}"
        );
    }

    #[test]
    fn repairs_single_quotes_without_touching_double_quoted_apostrophes() {
        let md = "<execute_tool>{'type':'ask_question','question':\"What's next?\",'choices':['Yes','No']}</execute_tool>";
        let (calls, issues) = parse_tool_calls_detailed(md, &mut |_| {});
        assert_eq!(calls.len(), 1);
        match &calls[0] {
            ToolCall::AskQuestion { question, choices } => {
                assert_eq!(question, "What's next?");
                assert_eq!(choices.as_deref().unwrap().len(), 2);
            }
            other => panic!("expected AskQuestion, got {}", other.name()),
        }
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, "repaired");
    }

    #[test]
    fn repairs_trailing_commas_in_objects_and_arrays() {
        let object = "<execute_tool>{\"type\":\"execute_terminal_command\",\"command\":\"echo hi\",}</execute_tool>";
        let (calls, issues) = parse_tool_calls_detailed(object, &mut |_| {});
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name(), "execute_terminal_command");
        assert_eq!(issues[0].kind, "repaired");

        let array = "<execute_tool>{\"type\":\"ask_question\",\"question\":\"Q\",\"choices\":[\"a\",\"b\",]}</execute_tool>";
        let (calls, issues) = parse_tool_calls_detailed(array, &mut |_| {});
        assert_eq!(calls.len(), 1);
        assert_eq!(issues[0].kind, "repaired");
    }

    #[test]
    fn unrepairable_call_names_the_missing_parameter_and_bounds_raw() {
        let md = "<execute_tool>{\"type\":\"read_file_range\",\"startLine\":1,\"endLine\":2}</execute_tool>";
        let (calls, issues) = parse_tool_calls_detailed(md, &mut |_| {});
        assert!(calls.is_empty());
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, "invalid");
        assert_eq!(issues[0].tool.as_deref(), Some("read_file_range"));
        assert_eq!(issues[0].parameter.as_deref(), Some("path"));
        assert!(issues[0].message.contains("path"));
        assert!(issues[0].repaired.is_none());

        let junk = "x".repeat(5000);
        let md = format!(
            "<execute_tool>{{\"type\":\"read_file_range\",\"junk\":\"{junk}\"}}</execute_tool>"
        );
        let (_, issues) = parse_tool_calls_detailed(&md, &mut |_| {});
        assert!(issues[0].raw.as_deref().unwrap().chars().count() <= PARSE_SNIPPET_CHARS);
    }

    #[test]
    fn recovers_legacy_tool_call_syntax_from_assistant_text() {
        let md = "I will list all files.\n\n\
                  <|tool_call>call:glob_search_codebase{\"pattern\":\".*helloworld.java\"}\n\n\
                  <|tool_call>call:list_files{}\n";
        let (calls, issues) = parse_tool_calls_detailed(md, &mut |_| {});
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name(), "glob_search_codebase");
        match &calls[0] {
            ToolCall::GlobSearchCodebase { pattern, .. } => {
                assert_eq!(pattern, ".*helloworld.java");
            }
            other => panic!("expected GlobSearchCodebase, got {}", other.name()),
        }
        assert_eq!(calls[1].name(), "list_files");
        assert_eq!(issues.len(), 2);
        assert!(issues.iter().all(|i| i.kind == "repaired"));
        assert!(issues[0].message.contains("<execute_tool>"));
        assert!(issues[0].repaired.is_some());
    }

    #[test]
    fn unsupported_legacy_call_becomes_a_visible_parse_issue() {
        let md = "<|tool_call>call:not_a_real_tool{\"path\":\"x\"}\n";
        let (calls, issues) = parse_tool_calls_detailed(md, &mut |_| {});
        assert!(calls.is_empty());
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].kind, "invalid");
        assert_eq!(issues[0].tool.as_deref(), Some("not_a_real_tool"));
        assert!(issues[0].message.contains("<execute_tool>"));
    }

    #[test]
    fn call_colon_in_prose_is_not_a_tool_call() {
        let md = "Use call:list_files{} when you want a file listing.";
        let (calls, issues) = parse_tool_calls_detailed(md, &mut |_| {});
        assert!(calls.is_empty());
        assert!(issues.is_empty());
    }

    #[test]
    fn wrapper_still_returns_calls_and_warnings() {
        let md = "<execute_tool>{\"type\":\"git_pull\"}</execute_tool>\
                  <execute_tool>{\"type\":\"read_file_range\",\"startLine\":1}</execute_tool>";
        let mut legacy_warns = Vec::new();
        let legacy = parse_tool_calls(md, &mut |w| legacy_warns.push(w));
        let mut detailed_warns = Vec::new();
        let (calls, issues) = parse_tool_calls_detailed(md, &mut |w| detailed_warns.push(w));
        assert_eq!(legacy.len(), 1);
        assert_eq!(legacy[0].name(), calls[0].name());
        assert_eq!(legacy_warns, detailed_warns);
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].parameter.as_deref(), Some("path"));
    }

    #[test]
    fn repair_json_value_handles_tool_arguments() {
        let (value, repaired) = repair_json_value("{'path':'a.rs','startLine':1,").expect("repair");
        assert!(repaired.is_some());
        assert_eq!(value["path"], "a.rs");
        assert!(repair_json_value("{not json").is_err());
    }

    #[test]
    fn test_registry_matches_dispatcher() {
        use crate::agent::registry;
        use crate::agent::ToolCall;

        // The registry (metadata + schemas) must name exactly the tools the
        // dispatcher can execute — no more, no less.
        let names = ToolCall::all_tool_names();
        registry::validate(&names).expect("registry must match the dispatcher exactly");

        // Every dispatcher tool must be advertised to the model (have a
        // schema) — the drift that previously hidden `analyze_bug`,
        // `review_code` and `browse_web` from agent mode.
        let schemas = tool_schemas();
        for name in &names {
            assert!(
                schemas.contains_key(*name),
                "dispatcher tool `{name}` has no schema — the model cannot call it"
            );
        }
        for name in schemas.keys() {
            assert!(
                names.iter().any(|n| n == name),
                "schema advertised for `{name}` but the dispatcher has no arm for it"
            );
        }

        // Every advertised argument name must be the name serde actually
        // accepts. `ToolCall` is `rename_all = "camelCase"`, so a schema that
        // says `start_line` teaches the model to emit a payload serde rejects
        // ("missing field startLine") — the call is silently dropped.
        //
        // The check round-trips a payload built from the schema itself rather
        // than re-listing the accepted names, so it tracks `rename_all` for
        // free instead of drifting the moment a field is added.
        for (name, schema) in &schemas {
            let props = schema
                .get("properties")
                .and_then(|p| p.as_object())
                .cloned()
                .unwrap_or_default();
            let required: Vec<&str> = schema
                .get("required")
                .and_then(|r| r.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                .unwrap_or_default();

            let mut payload = serde_json::Map::new();
            payload.insert("type".to_string(), serde_json::json!(name));
            for (prop, spec) in &props {
                payload.insert(prop.clone(), probe_value(spec));
            }
            // Only the required fields matter for the "missing field" failure
            // this guards against; optional ones being absent is fine.
            for optional in props
                .keys()
                .filter(|p| !required.contains(&p.as_str()))
                .cloned()
                .collect::<Vec<_>>()
            {
                payload.remove(&optional);
            }

            let md = format!(
                "<execute_tool>{}</execute_tool>",
                serde_json::Value::Object(payload)
            );
            let mut warns = Vec::new();
            let calls = parse_tool_calls(&md, &mut |w| warns.push(w));
            assert!(
                calls.len() == 1,
                "the schema for `{name}` advertises argument names that serde \
                 rejects ({warns:?}) — the model would emit a call that is dropped"
            );
        }
    }
}
