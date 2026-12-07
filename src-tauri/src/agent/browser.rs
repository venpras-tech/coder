//! Tauri-free browser automation bridge for agent tools.
//!
//! Requests are correlated by id over `agent://browser-action`; whoever owns
//! the browser host replies through [`BrowserState::respond`]. For `navigate`
//! actions a best-effort `reqwest` GET is attempted first, so simple pages work
//! even when no interactive browser host is attached.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use tokio::sync::{oneshot, Mutex};

use crate::agent::ToolContext;

/// Event listened for by the browser host / frontend.
const BROWSER_ACTION_EVENT: &str = "agent://browser-action";
/// Hard ceiling on the body read by the HTTP fallback (10 MB).
const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;
/// Keep the agent context bounded even when a page is validly large.
const MAX_TEXT_CHARS: usize = 200_000;

/// Payload emitted on `agent://browser-action` (camelCase over the wire).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BrowserActionEvent {
    pub id: String,
    pub action: String,
    pub params: Value,
    pub timeout_secs: u64,
}

type BrowserReply = Result<Value, String>;

/// Correlated request/response registry for browser actions.
#[derive(Default)]
pub struct BrowserState {
    /// Requests waiting for a reply, keyed by [`BrowserActionEvent::id`].
    pub pending: Mutex<HashMap<String, oneshot::Sender<BrowserReply>>>,
    /// Monotonic id counter (ids are 1-based).
    pub next_id: AtomicU64,
}

impl BrowserState {
    /// Allocate a fresh correlation id.
    fn allocate_id(&self) -> String {
        let n = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        format!("browser-{n}")
    }

    /// Best-effort cleanup after a reply, a dropped channel, or a timeout.
    async fn forget(&self, id: &str) {
        self.pending.lock().await.remove(id);
    }

    /// Ask the host to perform a browser action and wait for its reply.
    ///
    /// For `navigate` only, a successful lightweight HTTP GET short-circuits
    /// the bridge with `{ "url", "title", "text" }`. Any fallback failure
    /// (invalid scheme, network error, non-success status, oversized body)
    /// falls through to the event bridge.
    pub async fn request(
        &self,
        app: &ToolContext,
        action: &str,
        params: Value,
        timeout_secs: u64,
    ) -> Result<Value, String> {
        if action == "navigate" {
            if let Some(result) = navigate_fallback(&params, timeout_secs).await {
                return result;
            }
        }

        let id = self.allocate_id();
        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id.clone(), tx);
        app.emit(
            BROWSER_ACTION_EVENT,
            BrowserActionEvent {
                id: id.clone(),
                action: action.to_string(),
                params,
                timeout_secs,
            },
        );

        match tokio::time::timeout(Duration::from_secs(timeout_secs), rx).await {
            Ok(Ok(result)) => {
                self.forget(&id).await;
                result
            }
            Ok(Err(_)) => {
                self.forget(&id).await;
                Err(format!(
                    "Browser action `{action}` reply channel closed before a response arrived"
                ))
            }
            Err(_) => {
                self.forget(&id).await;
                Err(format!(
                    "Browser action `{action}` timed out after {timeout_secs}s"
                ))
            }
        }
    }

    /// Resolve a pending request.
    ///
    /// Returns `false` when the id is unknown, the registry is momentarily
    /// locked, or the requester already went away (e.g. timed out).
    pub fn respond(&self, id: &str, result: Result<Value, String>) -> bool {
        // `respond` is intentionally synchronous, so it cannot use
        // `tokio::sync::Mutex::blocking_lock` from inside an async runtime.
        let mut pending = match self.pending.try_lock() {
            Ok(guard) => guard,
            Err(_) => return false,
        };
        match pending.remove(id) {
            Some(tx) => tx.send(result).is_ok(),
            None => false,
        }
    }

    /// Number of requests currently waiting for a reply.
    pub fn pending_count(&self) -> usize {
        for _ in 0..8 {
            if let Ok(pending) = self.pending.try_lock() {
                return pending.len();
            }
            std::thread::yield_now();
        }
        0
    }
}

/// Best-effort GET for `navigate`. `None` means "use the event bridge".
async fn navigate_fallback(params: &Value, timeout_secs: u64) -> Option<Result<Value, String>> {
    let url = fallback_url(params)?;
    let (title, text) = fetch_html(&url, timeout_secs).await.ok()?;
    Some(Ok(json!({ "url": url, "title": title, "text": text })))
}

/// Extract and validate the `url` parameter. Non-http(s) schemes and local /
/// private targets are rejected; the caller then falls through to the bridge.
fn fallback_url(params: &Value) -> Option<String> {
    let raw = params.get("url")?.as_str()?;
    let parsed = url::Url::parse(raw).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return None;
    }
    let host = parsed.host_str()?;
    if is_local_host(host.trim_start_matches('[').trim_end_matches(']')) {
        return None;
    }
    Some(raw.to_string())
}

/// Mirrors the SSRF guard used by the native `web_extract` tool.
fn is_local_host(host: &str) -> bool {
    let h = host.to_ascii_lowercase();
    if h == "localhost"
        || h.ends_with(".localhost")
        || h == "::1"
        || h == "0.0.0.0"
        || h.starts_with("127.")
        || h.starts_with("10.")
        || h.starts_with("192.168.")
        || h.starts_with("169.254.")
        || h.starts_with("fe80:")
        || h.starts_with("fd")
        || h.starts_with("fc")
    {
        return true;
    }
    h.starts_with("172.")
        && h.split('.')
            .nth(1)
            .and_then(|part| part.parse::<u8>().ok())
            .is_some_and(|second| (16..=31).contains(&second))
}

/// Stream the response into a bounded buffer, then extract title and text.
async fn fetch_html(url: &str, timeout_secs: u64) -> Result<(String, String), String> {
    let client = reqwest::Client::builder()
        .user_agent("ai-editor-browser-bridge/0.1")
        .timeout(Duration::from_secs(timeout_secs.max(1)))
        .build()
        .map_err(|e| format!("HTTP client: {e}"))?;
    let mut response = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("GET {url}: {e}"))?;
    if !response.status().is_success() {
        return Err(format!("HTTP {} from {url}", response.status()));
    }
    if response.content_length().unwrap_or(0) as usize > MAX_BODY_BYTES {
        return Err(format!("Response from {url} exceeds the 10 MB body cap"));
    }

    let mut body: Vec<u8> = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("Read body from {url}: {e}"))?
    {
        if body.len().saturating_add(chunk.len()) > MAX_BODY_BYTES {
            return Err(format!("Response from {url} exceeds the 10 MB body cap"));
        }
        body.extend_from_slice(&chunk);
    }

    let html = String::from_utf8_lossy(&body);
    Ok((extract_title(&html), html_to_text(&html)))
}

fn extract_title(html: &str) -> String {
    static TITLE: OnceLock<Regex> = OnceLock::new();
    let re = TITLE.get_or_init(|| Regex::new(r"(?is)<title[^>]*>(.*?)</title\s*>").unwrap());
    re.captures(html)
        .and_then(|caps| caps.get(1))
        .map(|m| html_unescape(m.as_str().trim()))
        .unwrap_or_default()
}

fn html_to_text(html: &str) -> String {
    static SCRIPT: OnceLock<Regex> = OnceLock::new();
    static STYLE: OnceLock<Regex> = OnceLock::new();
    static TAGS: OnceLock<Regex> = OnceLock::new();
    static SPACE: OnceLock<Regex> = OnceLock::new();

    let script = SCRIPT.get_or_init(|| Regex::new(r"(?is)<script\b[^>]*>.*?</script\s*>").unwrap());
    let style = STYLE.get_or_init(|| Regex::new(r"(?is)<style\b[^>]*>.*?</style\s*>").unwrap());
    let tags = TAGS.get_or_init(|| Regex::new(r"(?s)<[^>]+>").unwrap());
    let space = SPACE.get_or_init(|| Regex::new(r"\s+").unwrap());

    let no_script = script.replace_all(html, " ");
    let no_style = style.replace_all(&no_script, " ");
    let no_tags = tags.replace_all(&no_style, " ");
    let collapsed = space.replace_all(&no_tags, " ");
    let unescaped = html_unescape(collapsed.trim());
    unescaped.chars().take(MAX_TEXT_CHARS).collect()
}

fn html_unescape(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&nbsp;", " ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn respond_without_pending_returns_false() {
        let state = BrowserState::default();
        assert_eq!(state.pending_count(), 0);
        assert!(!state.respond("missing", Ok(json!({ "ok": true }))));
        assert_eq!(state.pending_count(), 0);
    }

    #[tokio::test]
    async fn respond_resolves_pending_request() {
        let state = BrowserState::default();
        let (tx, rx) = oneshot::channel();
        state
            .pending
            .try_lock()
            .expect("registry is unlocked")
            .insert("browser-1".into(), tx);
        assert_eq!(state.pending_count(), 1);

        assert!(state.respond("browser-1", Ok(json!({ "ok": true }))));
        let value = rx.await.expect("response channel should resolve").unwrap();
        assert_eq!(value, json!({ "ok": true }));
        assert_eq!(state.pending_count(), 0);
        assert!(!state.respond("browser-1", Ok(json!({ "again": true }))));
    }

    #[test]
    fn fallback_rejects_non_http_schemes() {
        assert!(fallback_url(&json!({ "url": "file:///etc/passwd" })).is_none());
        assert!(fallback_url(&json!({ "url": "javascript:alert(1)" })).is_none());
        assert!(fallback_url(&json!({})).is_none());
        assert_eq!(
            fallback_url(&json!({ "url": "https://example.com/page" })).as_deref(),
            Some("https://example.com/page")
        );
    }
}
