use chrono::{DateTime, Datelike, Local, NaiveDateTime, TimeZone, Timelike};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager};
use tokio_util::sync::CancellationToken;

pub const AUTOMATIONS_JSON: &str = "automations.json";
pub const EVENT_AUTOMATION: &str = "automation://event";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum AutomationTrigger {
    At { at: String },
    Every { seconds: u64 },
    Cron { expr: String },
    Event { name: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum AutomationAction {
    Prompt {
        prompt: String,
        #[serde(default)]
        workspace: Option<String>,
    },
    Shell {
        command: String,
        #[serde(default)]
        cwd: Option<String>,
        #[serde(default)]
        approved: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Automation {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    pub trigger: AutomationTrigger,
    pub action: AutomationAction,
    #[serde(default)]
    pub created_at: i64,
    #[serde(default)]
    pub updated_at: i64,
    #[serde(default)]
    pub last_run_at: Option<i64>,
    #[serde(default)]
    pub next_run_at: Option<i64>,
    #[serde(default = "default_status")]
    pub last_status: String,
    #[serde(default)]
    pub last_output: String,
    #[serde(default)]
    pub run_count: u64,
    #[serde(default)]
    pub unread: bool,
}

fn default_enabled() -> bool {
    true
}
fn default_status() -> String {
    "never".to_string()
}
fn now_secs() -> i64 {
    Local::now().timestamp()
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AutomationEvent {
    pub id: String,
    pub name: String,
    pub status: String,
    pub detail: String,
    pub exit_code: Option<i32>,
    pub output: String,
    pub at: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct AutomationFile {
    #[serde(default)]
    automations: Vec<Automation>,
}

struct Inner {
    path: Option<PathBuf>,
    file: AutomationFile,
    running: HashSet<String>,
    tick: Option<std::thread::JoinHandle<()>>,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            path: None,
            file: AutomationFile::default(),
            running: HashSet::new(),
            tick: None,
        }
    }
}

pub struct AutomationState {
    inner: Mutex<Inner>,
    loaded: AtomicBool,
    cancel: CancellationToken,
}

impl Default for AutomationState {
    fn default() -> Self {
        Self {
            inner: Mutex::new(Inner::default()),
            loaded: AtomicBool::new(false),
            cancel: CancellationToken::new(),
        }
    }
}

fn lock(inner: &Mutex<Inner>) -> std::sync::MutexGuard<'_, Inner> {
    inner.lock().unwrap_or_else(|e| e.into_inner())
}

impl AutomationState {
    pub fn init(&self, path: PathBuf) {
        let mut guard = lock(&self.inner);
        guard.path = Some(path);
    }

    fn ensure_loaded(&self) {
        if self.loaded.load(Ordering::Acquire) {
            return;
        }
        let mut guard = lock(&self.inner);
        if let Some(path) = guard.path.clone() {
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(file) = serde_json::from_str::<AutomationFile>(&text) {
                    guard.file = file;
                }
            }
        }
        self.loaded.store(true, Ordering::Release);
    }

    fn persist(&self, guard: &Inner) {
        let Some(path) = guard.path.as_ref() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(text) = serde_json::to_string_pretty(&guard.file) {
            let _ = std::fs::write(path, text);
        }
    }

    pub fn list(&self) -> Vec<Automation> {
        self.ensure_loaded();
        lock(&self.inner).file.automations.clone()
    }

    fn mutate<T>(&self, f: impl FnOnce(&mut Inner) -> T) -> T {
        self.ensure_loaded();
        let mut guard = lock(&self.inner);
        let result = f(&mut guard);
        self.persist(&guard);
        result
    }

    pub fn upsert(&self, mut automation: Automation) -> Result<Automation, String> {
        validate(&automation)?;
        let now = now_secs();
        if automation.id.trim().is_empty() {
            automation.id = format!("auto-{}", now);
        }
        if automation.created_at == 0 {
            automation.created_at = now;
        }
        automation.updated_at = now;
        automation.next_run_at = next_run(&automation.trigger, Local::now());
        if automation.last_status == "never" && automation.last_run_at.is_none() {
            automation.last_status = if automation.next_run_at.is_some() {
                "scheduled".to_string()
            } else {
                "waiting-for-event".to_string()
            };
        }
        self.mutate(|inner| {
            if let Some(existing) = inner
                .file
                .automations
                .iter_mut()
                .find(|a| a.id == automation.id)
            {
                *existing = automation.clone();
            } else {
                inner.file.automations.push(automation.clone());
            }
        });
        Ok(automation)
    }

    pub fn delete(&self, id: &str) -> bool {
        self.mutate(|inner| {
            let before = inner.file.automations.len();
            inner.file.automations.retain(|a| a.id != id);
            inner.running.remove(id);
            before != inner.file.automations.len()
        })
    }

    pub fn set_enabled(&self, id: &str, enabled: bool) -> Option<Automation> {
        self.mutate(|inner| {
            let found = inner.file.automations.iter_mut().find(|a| a.id == id)?;
            found.enabled = enabled;
            found.updated_at = now_secs();
            found.next_run_at = if enabled {
                next_run(&found.trigger, Local::now())
            } else {
                None
            };
            Some(found.clone())
        })
    }

    pub fn mark_read(&self, id: &str) -> bool {
        self.mutate(|inner| {
            if let Some(a) = inner.file.automations.iter_mut().find(|a| a.id == id) {
                a.unread = false;
                true
            } else {
                false
            }
        })
    }

    pub fn mark_all_read(&self) -> usize {
        self.mutate(|inner| {
            let mut count = 0;
            for a in inner.file.automations.iter_mut() {
                if a.unread {
                    a.unread = false;
                    count += 1;
                }
            }
            count
        })
    }

    pub fn begin(&self, id: &str) -> Option<Automation> {
        self.ensure_loaded();
        let mut guard = lock(&self.inner);
        if guard.running.contains(id) {
            return None;
        }
        let automation = guard.file.automations.iter().find(|a| a.id == id)?.clone();
        guard.running.insert(id.to_string());
        if let Some(a) = guard.file.automations.iter_mut().find(|a| a.id == id) {
            a.next_run_at = None;
        }
        self.persist(&guard);
        Some(automation)
    }

    pub fn finish(&self, id: &str, status: &str, output: &str, exit_code: Option<i32>) {
        self.mutate(|inner| {
            inner.running.remove(id);
            if let Some(a) = inner.file.automations.iter_mut().find(|a| a.id == id) {
                let now = now_secs();
                a.last_run_at = Some(now);
                a.last_status = status.to_string();
                a.last_output = truncate(output, 8000);
                a.run_count += 1;
                a.unread = true;
                a.updated_at = now;
                if status == "completed" && matches!(a.trigger, AutomationTrigger::At { .. }) {
                    a.enabled = false;
                }
                if a.enabled
                    && matches!(
                        a.trigger,
                        AutomationTrigger::Cron { .. } | AutomationTrigger::Every { .. }
                    )
                {
                    a.next_run_at = next_run(&a.trigger, Local::now());
                }
                let _ = exit_code;
            }
        });
    }

    pub fn pause_missing_workspace(&self, id: &str) {
        self.mutate(|inner| {
            inner.running.remove(id);
            if let Some(a) = inner.file.automations.iter_mut().find(|a| a.id == id) {
                a.enabled = false;
                a.last_status = "paused".to_string();
                a.last_run_at = Some(now_secs());
                a.unread = true;
                a.next_run_at = None;
            }
        });
    }

    pub fn due(&self) -> Vec<Automation> {
        self.ensure_loaded();
        let now = now_secs();
        let mut guard = lock(&self.inner);
        let candidates: Vec<Automation> = guard
            .file
            .automations
            .iter()
            .filter(|a| {
                a.enabled
                    && !guard.running.contains(&a.id)
                    && a.next_run_at.map(|t| t <= now).unwrap_or(false)
            })
            .cloned()
            .collect();
        let mut due = Vec::new();
        for a in candidates {
            guard.running.insert(a.id.clone());
            if let Some(entry) = guard.file.automations.iter_mut().find(|x| x.id == a.id) {
                entry.next_run_at = None;
            }
            due.push(a);
        }
        if !due.is_empty() {
            self.persist(&guard);
        }
        due
    }

    pub fn matching_event(&self, name: &str) -> Vec<Automation> {
        self.ensure_loaded();
        let mut guard = lock(&self.inner);
        let candidates: Vec<Automation> = guard
            .file
            .automations
            .iter()
            .filter(|a| {
                a.enabled
                    && !guard.running.contains(&a.id)
                    && matches!(&a.trigger, AutomationTrigger::Event { name: n } if n == name)
            })
            .cloned()
            .collect();
        for a in &candidates {
            guard.running.insert(a.id.clone());
        }
        if !candidates.is_empty() {
            self.persist(&guard);
        }
        candidates
    }

    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    pub fn start(&self, app: AppHandle) {
        let state = Arc::clone(app.state::<Arc<AutomationState>>().inner());
        let cancel = self.cancel.clone();
        let handle = std::thread::Builder::new()
            .name("automation-ticker".to_string())
            .spawn(move || {
                while !cancel.is_cancelled() {
                    let due = state.due();
                    for automation in due {
                        launch(app.clone(), Arc::clone(&state), automation);
                    }
                    if cancel.is_cancelled() {
                        break;
                    }
                    std::thread::sleep(Duration::from_secs(1));
                }
            });
        if let Ok(handle) = handle {
            self.set_tick(handle);
        }
    }

    fn set_tick(&self, handle: std::thread::JoinHandle<()>) {
        let mut guard = lock(&self.inner);
        if let Some(old) = guard.tick.take() {
            let _ = old.join();
        }
        guard.tick = Some(handle);
    }
}

fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let head: String = text.chars().take(max).collect();
    format!("{head}\n… truncated")
}

pub fn emit_event(
    app: &AppHandle,
    automation: &Automation,
    status: &str,
    detail: &str,
    exit_code: Option<i32>,
    output: &str,
) {
    let _ = app.emit(
        EVENT_AUTOMATION,
        AutomationEvent {
            id: automation.id.clone(),
            name: automation.name.clone(),
            status: status.to_string(),
            detail: detail.to_string(),
            exit_code,
            output: truncate(output, 2000),
            at: now_secs(),
        },
    );
}

pub fn launch(app: AppHandle, state: Arc<AutomationState>, automation: Automation) {
    emit_event(&app, &automation, "started", "", None, "");
    std::thread::spawn(move || {
        let (status, output, exit_code, missing_workspace) =
            tauri::async_runtime::block_on(execute(&app, &automation));
        if missing_workspace {
            state.pause_missing_workspace(&automation.id);
            emit_event(
                &app,
                &automation,
                "paused",
                "Workspace no longer exists; automation paused.",
                exit_code,
                &output,
            );
            return;
        }
        state.finish(&automation.id, &status, &output, exit_code);
        emit_event(&app, &automation, &status, "", exit_code, &output);
    });
}

async fn execute(app: &AppHandle, automation: &Automation) -> (String, String, Option<i32>, bool) {
    match &automation.action {
        AutomationAction::Shell {
            command,
            cwd,
            approved,
        } => {
            if !*approved {
                return (
                    "failed".into(),
                    "Shell action was not approved".into(),
                    Some(2),
                    false,
                );
            }
            #[cfg(windows)]
            let mut cmd = {
                let mut c = tokio::process::Command::new("cmd");
                c.arg("/C").arg(command);
                c
            };
            #[cfg(not(windows))]
            let mut cmd = {
                let mut c = tokio::process::Command::new("sh");
                c.arg("-c").arg(command);
                c
            };
            if let Some(dir) = cwd.as_ref().filter(|d| !d.trim().is_empty()) {
                if !Path::new(dir).is_dir() {
                    return ("paused".into(), String::new(), None, true);
                }
                cmd.current_dir(dir);
            }
            let started = tokio::time::Instant::now();
            match tokio::time::timeout(Duration::from_secs(120), cmd.output()).await {
                Ok(Ok(out)) => {
                    let code = out.status.code();
                    let mut text = String::new();
                    text.push_str(&String::from_utf8_lossy(&out.stdout));
                    if !out.stderr.is_empty() {
                        text.push_str("\n[stderr]\n");
                        text.push_str(&String::from_utf8_lossy(&out.stderr));
                    }
                    let status = if code == Some(0) {
                        "completed"
                    } else {
                        "failed"
                    };
                    let _ = started;
                    (status.into(), text, code, false)
                }
                Ok(Err(e)) => ("failed".into(), e.to_string(), Some(1), false),
                Err(_) => (
                    "failed".into(),
                    "Timed out after 120s".into(),
                    Some(124),
                    false,
                ),
            }
        }
        AutomationAction::Prompt { prompt, workspace } => {
            if let Some(ws) = workspace.as_ref().filter(|w| !w.trim().is_empty()) {
                if !Path::new(ws).is_dir() {
                    return ("paused".into(), String::new(), None, true);
                }
                let tool = app.state::<Arc<crate::agent::ToolState>>();
                let ctx = app.state::<crate::ContextState>();
                let knowledge = app.state::<Arc<crate::agent::skills::KnowledgeState>>();
                if let Err(e) = crate::commands::editor::agent_set_workspace(
                    app.clone(),
                    tool,
                    ctx,
                    knowledge,
                    ws.clone(),
                )
                .await
                {
                    return ("failed".into(), e, Some(1), false);
                }
            }
            {
                let ctx = app.state::<crate::ContextState>();
                ctx.inner.lock().await.push("user", prompt.clone());
            }
            let request = crate::agent::orchestrator::AgentTaskRequest {
                prompt: prompt.clone(),
                max_tokens: 4096,
                max_steps: Some(8),
                ..Default::default()
            };
            let inference = app.state::<crate::InferenceState>();
            let providers = app.state::<crate::ProviderRegistryState>();
            let interrupt = app.state::<crate::agent::interrupt::InterruptState>();
            let ctx = app.state::<crate::ContextState>();
            let tool = app.state::<Arc<crate::agent::ToolState>>();
            match crate::commands::agent::run_agent_task_inner(
                app.clone(),
                &inference,
                &providers,
                &interrupt,
                &ctx,
                &tool,
                request,
            )
            .await
            {
                Ok(session) => (
                    "completed".into(),
                    format!("agent session {session}"),
                    None,
                    false,
                ),
                Err(e) => ("failed".into(), e, Some(1), false),
            }
        }
    }
}

pub fn validate(automation: &Automation) -> Result<(), String> {
    if automation.name.trim().is_empty() {
        return Err("Automation name is required".into());
    }
    match &automation.trigger {
        AutomationTrigger::Cron { expr } => {
            Cron::parse(expr).map_err(|e| format!("invalid cron expression: {e}"))?;
        }
        AutomationTrigger::At { at } => {
            let ts = parse_at(at)
                .ok_or_else(|| "invalid date/time (use RFC3339 or YYYY-MM-DDTHH:MM)".to_string())?;
            if ts <= Local::now().timestamp() {
                return Err("One-shot time must be in the future".into());
            }
        }
        AutomationTrigger::Every { seconds } => {
            if *seconds < 10 {
                return Err("Minimum interval is 10 seconds".into());
            }
        }
        AutomationTrigger::Event { name } => {
            if name.trim().is_empty() {
                return Err("Event name is required".into());
            }
        }
    }
    match &automation.action {
        AutomationAction::Prompt { prompt, .. } => {
            if prompt.trim().is_empty() {
                return Err("Prompt is required".into());
            }
        }
        AutomationAction::Shell {
            command, approved, ..
        } => {
            if command.trim().is_empty() {
                return Err("Shell command is required".into());
            }
            if !approved {
                return Err("Shell commands must be approved before scheduling".into());
            }
        }
    }
    Ok(())
}

fn parse_at(value: &str) -> Option<i64> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(value) {
        return Some(dt.timestamp());
    }
    for format in [
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(value, format) {
            if let Some(local) = Local.from_local_datetime(&naive).single() {
                return Some(local.timestamp());
            }
        }
    }
    None
}

pub fn next_run(trigger: &AutomationTrigger, now: DateTime<Local>) -> Option<i64> {
    match trigger {
        AutomationTrigger::At { at } => {
            let ts = parse_at(at)?;
            if ts > now.timestamp() {
                Some(ts)
            } else {
                None
            }
        }
        AutomationTrigger::Every { seconds } => Some(now.timestamp() + (*seconds as i64).max(1)),
        AutomationTrigger::Cron { expr } => {
            let cron = Cron::parse(expr).ok()?;
            cron.next_after(now).map(|dt| dt.timestamp())
        }
        AutomationTrigger::Event { .. } => None,
    }
}

#[derive(Debug, Clone)]
struct Cron {
    minute: Vec<u32>,
    hour: Vec<u32>,
    dom: Vec<u32>,
    month: Vec<u32>,
    dow: Vec<u32>,
}

impl Cron {
    fn parse(expr: &str) -> Result<Self, String> {
        let parts: Vec<&str> = expr.split_whitespace().collect();
        if parts.len() != 5 {
            return Err("expected 5 fields: minute hour day-of-month month day-of-week".into());
        }
        Ok(Self {
            minute: parse_field(parts[0], 0, 59)?,
            hour: parse_field(parts[1], 0, 23)?,
            dom: parse_field(parts[2], 1, 31)?,
            month: parse_field(parts[3], 1, 12)?,
            dow: parse_field(parts[4], 0, 7)?,
        })
    }

    fn matches(&self, dt: &DateTime<Local>) -> bool {
        let dow = dt.weekday().num_days_from_sunday();
        self.minute.contains(&dt.minute())
            && self.hour.contains(&dt.hour())
            && self.dom.contains(&dt.day())
            && self.month.contains(&dt.month())
            && (self.dow.contains(&dow) || (dow == 0 && self.dow.contains(&7)))
    }

    fn next_after(&self, now: DateTime<Local>) -> Option<DateTime<Local>> {
        let mut cursor = now
            .with_second(0)
            .and_then(|d| d.with_nanosecond(0))
            .unwrap_or(now)
            + chrono::Duration::minutes(1);
        let limit = now + chrono::Duration::days(366);
        while cursor <= limit {
            if self.matches(&cursor) {
                return Some(cursor);
            }
            cursor += chrono::Duration::minutes(1);
        }
        None
    }
}

fn parse_field(spec: &str, min: u32, max: u32) -> Result<Vec<u32>, String> {
    let mut values = Vec::new();
    for part in spec.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err("empty field".into());
        }
        if part == "*" {
            values.extend(min..=max);
            continue;
        }
        let (range, step) = if let Some((range, step)) = part.split_once('/') {
            let step = step
                .parse::<u32>()
                .map_err(|_| format!("invalid step in {part}"))?;
            if step == 0 {
                return Err("step must be positive".into());
            }
            (range, step)
        } else {
            (part, 1)
        };
        let (start, end) = if range == "*" {
            (min, max)
        } else if let Some((a, b)) = range.split_once('-') {
            (
                a.parse::<u32>()
                    .map_err(|_| format!("invalid range {range}"))?,
                b.parse::<u32>()
                    .map_err(|_| format!("invalid range {range}"))?,
            )
        } else {
            let v = range
                .parse::<u32>()
                .map_err(|_| format!("invalid value {range}"))?;
            (v, v)
        };
        if start < min || end > max || start > end {
            return Err(format!("{range} outside {min}-{max}"));
        }
        values.extend((start..=end).step_by(step as usize));
    }
    values.sort_unstable();
    values.dedup();
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cron_parses_steps_ranges_and_lists() {
        let cron = Cron::parse("*/15 9-17 1,15 1,6-12 1-5").unwrap();
        assert!(cron.minute.contains(&0));
        assert!(cron.minute.contains(&45));
        assert!(cron.hour.contains(&9) && cron.hour.contains(&17));
        assert!(cron.dom.contains(&1) && cron.dom.contains(&15));
        assert!(cron.month.contains(&1) && cron.month.contains(&12));
        assert!(cron.dow.contains(&1) && cron.dow.contains(&5));
        assert!(Cron::parse("61 * * * *").is_err());
        assert!(Cron::parse("* * *").is_err());
    }

    #[test]
    fn every_next_run_is_bounded() {
        let now = Local::now();
        let next = next_run(&AutomationTrigger::Every { seconds: 60 }, now).unwrap();
        assert!(next > now.timestamp());
    }

    #[test]
    fn cron_next_run_matches_schedule() {
        let cron = Cron::parse("0 3 * * *").unwrap();
        let now = Local::now();
        let next = cron.next_after(now).unwrap();
        assert_eq!(next.hour(), 3);
        assert_eq!(next.minute(), 0);
        assert!(next > now);
    }

    #[test]
    fn shell_action_requires_approval() {
        let a = Automation {
            id: String::new(),
            name: "test".into(),
            enabled: true,
            trigger: AutomationTrigger::Every { seconds: 60 },
            action: AutomationAction::Shell {
                command: "echo hi".into(),
                cwd: None,
                approved: false,
            },
            created_at: 0,
            updated_at: 0,
            last_run_at: None,
            next_run_at: None,
            last_status: "never".into(),
            last_output: String::new(),
            run_count: 0,
            unread: false,
        };
        assert!(validate(&a).is_err());
    }
}
