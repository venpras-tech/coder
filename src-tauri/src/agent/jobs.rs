//! Unified job registry for foreground, background and chat jobs.
//!
//! Every host-side job that can outlive a single command registers here and
//! gets a stable `job-{sessionId}` id plus its own [`CancellationToken`].
//! workers clone that token and poll it (or select on it) so a targeted cancel
//! reaches the job without disturbing unrelated sessions. The registry is
//! `Clone` (an `Arc` over a short bounded deque) so it can be installed as Tauri
//! state and handed to API/Tauri handlers alike.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

/// Maximum number of retained job records. Oldest entries are evicted.
pub const MAX_JOBS: usize = 200;

/// Which front-end surface owns a job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobKind {
    Foreground,
    Background,
    Chat,
}

impl JobKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::Background => "background",
            Self::Chat => "chat",
        }
    }
}

/// Lifecycle of a registered job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Running,
    Completed,
    Error,
    Cancelled,
}

impl JobStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Error => "error",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Running)
    }
}

/// Serialisable job snapshot returned to the UI / HTTP clients (camelCase).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobInfo {
    pub job_id: String,
    pub session_id: u64,
    pub kind: JobKind,
    pub status: JobStatus,
    pub started_at: u64,
    pub updated_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Provider/token usage attached by the caller when the job finishes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<serde_json::Value>,
}

struct JobEntry {
    info: JobInfo,
    cancel: CancellationToken,
}

/// Cloneable, thread-safe registry with one cancellation token per job.
#[derive(Clone, Default)]
pub struct JobRegistry {
    jobs: Arc<Mutex<VecDeque<JobEntry>>>,
}

/// Stable id for a session's current job. Reusing a session replaces that row.
pub fn job_id_for_session(session_id: u64) -> String {
    format!("job-{session_id}")
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl JobRegistry {
    /// Register (or re-arm) the job for `session_id`. Reuse resets the status,
    /// error and usage, refreshes timestamps and installs a fresh token, while
    /// keeping the row at its original position in the bounded history.
    pub fn register(&self, session_id: u64, kind: JobKind) -> JobInfo {
        self.register_with_token(session_id, kind).0
    }

    /// As [`Self::register`], but also returns the token to pass into workers.
    pub fn register_with_token(
        &self,
        session_id: u64,
        kind: JobKind,
    ) -> (JobInfo, CancellationToken) {
        let id = job_id_for_session(session_id);
        let now = now_ms();
        let token = CancellationToken::new();
        let info = JobInfo {
            job_id: id.clone(),
            session_id,
            kind,
            status: JobStatus::Running,
            started_at: now,
            updated_at: now,
            error: None,
            usage: None,
        };
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(entry) = jobs.iter_mut().find(|e| e.info.job_id == id) {
            entry.info = info.clone();
            entry.cancel = token.clone();
        } else {
            jobs.push_back(JobEntry {
                info: info.clone(),
                cancel: token.clone(),
            });
            while jobs.len() > MAX_JOBS {
                jobs.pop_front();
            }
        }
        (info, token)
    }

    /// Update status (and optional error message). Returns `false` for unknown ids.
    pub fn update(&self, job_id: &str, status: JobStatus, error: Option<String>) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(entry) = jobs.iter_mut().find(|e| e.info.job_id == job_id) else {
            return false;
        };
        entry.info.status = status;
        entry.info.error = error;
        entry.info.updated_at = now_ms();
        true
    }

    /// Attach token/usage metadata to a job. Returns `false` for unknown ids.
    pub fn set_usage(&self, job_id: &str, usage: serde_json::Value) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(entry) = jobs.iter_mut().find(|e| e.info.job_id == job_id) else {
            return false;
        };
        entry.info.usage = Some(usage);
        entry.info.updated_at = now_ms();
        true
    }

    /// Cancel one job by id. Cancelling a terminal job is harmless.
    /// Returns `false` when no such job is registered.
    pub fn cancel(&self, job_id: &str) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let Some(entry) = jobs.iter_mut().find(|e| e.info.job_id == job_id) else {
            return false;
        };
        entry.cancel.cancel();
        if !entry.info.status.is_terminal() {
            entry.info.status = JobStatus::Cancelled;
        }
        entry.info.updated_at = now_ms();
        true
    }

    /// Cancel every job owned by `session_id`. Returns whether any matched.
    pub fn cancel_session(&self, session_id: u64) -> bool {
        let mut jobs = self.jobs.lock().unwrap();
        let mut found = false;
        for entry in jobs.iter_mut().filter(|e| e.info.session_id == session_id) {
            found = true;
            entry.cancel.cancel();
            if !entry.info.status.is_terminal() {
                entry.info.status = JobStatus::Cancelled;
            }
            entry.info.updated_at = now_ms();
        }
        found
    }

    /// Snapshot of the retained history, oldest first.
    pub fn list(&self) -> Vec<JobInfo> {
        self.jobs
            .lock()
            .unwrap()
            .iter()
            .map(|e| e.info.clone())
            .collect()
    }

    pub fn get(&self, job_id: &str) -> Option<JobInfo> {
        self.jobs
            .lock()
            .unwrap()
            .iter()
            .find(|e| e.info.job_id == job_id)
            .map(|e| e.info.clone())
    }

    /// Clone of a registered job's token, for workers that need to select on it.
    pub fn token(&self, job_id: &str) -> Option<CancellationToken> {
        self.jobs
            .lock()
            .unwrap()
            .iter()
            .find(|e| e.info.job_id == job_id)
            .map(|e| e.cancel.clone())
    }

    /// Convenience lookup for the current job of a session.
    pub fn token_for_session(&self, session_id: u64) -> Option<CancellationToken> {
        self.token(&job_id_for_session(session_id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_assigns_stable_ids_and_lists_history() {
        let registry = JobRegistry::default();
        let a = registry.register(7, JobKind::Foreground);
        let b = registry.register(9, JobKind::Chat);
        assert_eq!(a.job_id, "job-7");
        assert_eq!(b.job_id, "job-9");
        assert_eq!(a.session_id, 7);
        assert_eq!(a.kind, JobKind::Foreground);
        assert_eq!(a.status, JobStatus::Running);
        assert_eq!(a.error, None);
        assert_eq!(a.usage, None);
        assert_eq!(a.started_at, a.updated_at);

        let list = registry.list();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].job_id, "job-7");
        assert_eq!(list[1].job_id, "job-9");
        assert_eq!(registry.get("job-9"), Some(b));
        assert_eq!(registry.get("missing"), None);
    }

    #[test]
    fn reused_session_updates_in_place_with_a_fresh_token() {
        let registry = JobRegistry::default();
        let (first, old_token) = registry.register_with_token(3, JobKind::Background);
        assert!(registry.update("job-3", JobStatus::Error, Some("boom".into())));
        assert!(registry.set_usage("job-3", serde_json::json!({ "totalTokens": 12 })));

        let (second, new_token) = registry.register_with_token(3, JobKind::Foreground);
        assert_eq!(first.job_id, second.job_id);
        assert_eq!(second.status, JobStatus::Running);
        assert_eq!(second.error, None);
        assert_eq!(second.usage, None);
        assert!(!old_token.is_cancelled());
        assert!(!new_token.is_cancelled());

        assert!(registry.cancel("job-3"));
        assert!(new_token.is_cancelled());
        assert!(
            !old_token.is_cancelled(),
            "stale token must not be re-cancelled"
        );
        let list = registry.list();
        assert_eq!(list.len(), 1, "reuse must not append a duplicate row");
        assert_eq!(list[0].status, JobStatus::Cancelled);
    }

    #[test]
    fn update_and_cancel_touch_only_the_named_job() {
        let registry = JobRegistry::default();
        registry.register(1, JobKind::Foreground);
        registry.register(2, JobKind::Chat);
        let token1 = registry.token_for_session(1).unwrap();
        let token2 = registry.token_for_session(2).unwrap();

        assert!(!registry.update("job-404", JobStatus::Completed, None));
        assert!(registry.update("job-1", JobStatus::Completed, None));
        assert_eq!(registry.get("job-1").unwrap().status, JobStatus::Completed);
        assert!(!registry.set_usage("job-404", serde_json::json!(1)));

        assert!(registry.cancel("job-2"));
        assert!(token2.is_cancelled());
        assert!(!token1.is_cancelled());
        assert_eq!(registry.get("job-2").unwrap().status, JobStatus::Cancelled);
        assert_eq!(registry.get("job-1").unwrap().status, JobStatus::Completed);
        assert!(!registry.cancel("job-404"));
    }

    #[test]
    fn cancel_session_targets_all_jobs_of_one_session() {
        let registry = JobRegistry::default();
        registry.register(11, JobKind::Foreground);
        let (chat, chat_token) = registry.register_with_token(12, JobKind::Chat);
        let other = registry.token_for_session(11).unwrap();
        assert_eq!(chat.job_id, "job-12");

        assert!(registry.cancel_session(12));
        assert!(chat_token.is_cancelled());
        assert!(!other.is_cancelled());
        assert_eq!(registry.get("job-12").unwrap().status, JobStatus::Cancelled);
        assert_eq!(registry.get("job-11").unwrap().status, JobStatus::Running);
        assert!(!registry.cancel_session(99));
    }

    #[test]
    fn history_is_bounded_to_the_most_recent_jobs() {
        let registry = JobRegistry::default();
        for session in 0..(MAX_JOBS as u64 + 5) {
            registry.register(session, JobKind::Background);
        }
        let list = registry.list();
        assert_eq!(list.len(), MAX_JOBS);
        assert_eq!(list.first().unwrap().job_id, "job-5");
        assert_eq!(list.last().unwrap().job_id, format!("job-{}", MAX_JOBS + 4));
        assert!(registry.get("job-0").is_none());
        assert!(registry.token("job-0").is_none());
    }

    #[test]
    fn info_serializes_with_camel_case_keys_and_omits_absent_fields() {
        let info = JobRegistry::default().register(42, JobKind::Chat);
        let value = serde_json::to_value(&info).unwrap();
        for key in [
            "jobId",
            "sessionId",
            "kind",
            "status",
            "startedAt",
            "updatedAt",
        ] {
            assert!(value.get(key).is_some(), "missing {key}");
        }
        assert!(value.get("error").is_none());
        assert!(value.get("usage").is_none());
        assert_eq!(value["kind"], "chat");
        assert_eq!(value["status"], "running");
        assert_eq!(value["jobId"], "job-42");
    }
}
