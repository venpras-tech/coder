//! Asynchronous interruption circuit breaker.
//!
//! A single [`CancellationToken`] is the master kill-switch for every
//! long-running host-side job: LLM token generation, terminal sub-processes and
//! MCP tool calls. Workers clone the token at startup and poll
//! `is_cancelled()` on every loop cycle (a cheap atomic load), so a trigger
//! unwinds them within one iteration without ever blocking the async runtime or
//! the UI thread.
//!
//! The token is *re-armed* on every job start ([`InterruptState::arm`]), which
//! guarantees a stale cancellation from a previous run can never leak into the
//! next one - the same property the old `AtomicBool` flag had to implement
//! manually.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio_util::sync::CancellationToken;

/// Fixed reason string returned to the UI when an abort lands.
pub const ABORT_REASON: &str = "Execution Aborted";

/// Payload emitted to the webview when an abort fires.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AbortPayload {
    pub message: &'static str,
    pub session_id: u64,
    pub timestamp_ms: u64,
}

/// Blocking-friendly pause gate for the native generation worker.
///
/// Cancellation is permanent for a run, but a user may also want to park it and
/// continue later. The gate is checked between prompt-evaluation chunks and
/// between sampled tokens; waiting here holds no async runtime, so it is safe
/// on the engine's `spawn_blocking` worker. A cancel or a fresh `arm()` always
/// releases the gate so a paused worker cannot leak into the next turn.
#[derive(Clone, Debug)]
pub struct PauseGate {
    inner: std::sync::Arc<(Mutex<HashMap<u64, bool>>, Condvar)>,
}

impl Default for PauseGate {
    fn default() -> Self {
        Self {
            inner: std::sync::Arc::new((Mutex::new(HashMap::new()), Condvar::new())),
        }
    }
}

impl PauseGate {
    pub fn global() -> &'static Self {
        static GATE: OnceLock<PauseGate> = OnceLock::new();
        GATE.get_or_init(PauseGate::default)
    }

    /// Park one session. Background tasks use their own session ids, so a
    /// foreground pause never stalls an unrelated detached run.
    pub fn pause(&self, session_id: u64) {
        self.inner.0.lock().unwrap().insert(session_id, true);
    }

    pub fn resume(&self, session_id: u64) {
        {
            self.inner.0.lock().unwrap().remove(&session_id);
        }
        self.inner.1.notify_all();
    }

    /// Clear every parked session. Used when a new run arms the circuit breaker
    /// or an abort fires, so a stale pause can never leak into a fresh run.
    pub fn resume_all(&self) {
        {
            self.inner.0.lock().unwrap().clear();
        }
        self.inner.1.notify_all();
    }

    pub fn is_paused(&self, session_id: u64) -> bool {
        matches!(self.inner.0.lock().unwrap().get(&session_id), Some(true))
    }

    /// Block while this session is paused. Returns `true` if the run was
    /// cancelled while waiting, so callers can unwind instead of resuming work.
    pub fn wait_if_paused(&self, session_id: u64, token: &CancellationToken) -> bool {
        let (lock, cv) = &*self.inner;
        let mut paused = lock.lock().unwrap();
        while matches!(paused.get(&session_id), Some(true)) && !token.is_cancelled() {
            // A timed wait makes this robust even if a pause/resume is issued
            // from a process that did not go through `resume()`.
            let (guard, _) = cv.wait_timeout(paused, Duration::from_millis(50)).unwrap();
            paused = guard;
        }
        token.is_cancelled()
    }

    /// Async counterpart for remote streams: polls the same gate without ever
    /// blocking the Tokio worker. Returns `true` when a cancel arrived while
    /// parked, so callers can unwind instead of consuming another chunk.
    pub async fn wait_if_paused_async(&self, session_id: u64, token: &CancellationToken) -> bool {
        while self.is_paused(session_id) && !token.is_cancelled() {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        token.is_cancelled()
    }
}

/// App-managed circuit breaker. `trigger` is safe to call from any thread; the
/// inner lock is only held for the duration of a cancel/arm (nanoseconds), never
/// across a loop iteration.
pub struct InterruptState {
    /// The currently armed token. Replaced on every job start.
    token: Mutex<CancellationToken>,
    session_id: AtomicU64,
    /// True only while a foreground run owns the token. Cancellation alone
    /// cannot express "finished normally", which matters to steer/pause gates.
    active: std::sync::Arc<AtomicBool>,
}

impl Default for InterruptState {
    fn default() -> Self {
        Self {
            token: Mutex::new(CancellationToken::new()),
            session_id: AtomicU64::new(0),
            active: std::sync::Arc::new(AtomicBool::new(false)),
        }
    }
}

impl InterruptState {
    /// Swap in a fresh, uncancelled token and hand a clone to the caller's
    /// worker thread(s). Call once at the start of every job.
    pub fn arm(&self) -> CancellationToken {
        let fresh = CancellationToken::new();
        *self.token.lock().unwrap() = fresh.clone();
        self.active.store(true, Ordering::SeqCst);
        // A pause belongs to exactly one run. Never let a stale pause stall the
        // next task after the previous one finished or was aborted.
        PauseGate::global().resume_all();
        fresh
    }

    /// Whether a foreground run currently owns the armed token.
    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::SeqCst)
    }

    /// Cloneable handle used by worker threads to mark the run finished.
    pub fn active_handle(&self) -> std::sync::Arc<AtomicBool> {
        self.active.clone()
    }

    /// Clone the currently armed token - used by tool dispatch paths that are
    /// not themselves `stream_inference` (terminal + MCP sub-processes).
    pub fn current(&self) -> CancellationToken {
        self.token.lock().unwrap().clone()
    }

    /// Cancel every job armed under the current token. Idempotent; safe with
    /// nothing in flight.
    pub fn trigger(&self) {
        self.token.lock().unwrap().cancel();
        self.active.store(false, Ordering::SeqCst);
        // Wake any worker parked in `wait_if_paused` so it observes the cancel
        // now instead of waiting for Resume.
        PauseGate::global().resume_all();
    }

    /// Targeted cancel for one job/session.
    ///
    /// Unlike [`Self::trigger`] this does not touch the master token, so a
    /// cancel aimed at a background/chat job cannot stop unrelated foreground
    /// work that still shares the master token. Callers pass the per-job token
    /// from `agent::jobs::JobRegistry` to the workers they want to stop.
    ///
    /// Returns `true` when `session_id` was the currently armed session and
    /// the `active` flag was cleared by this call. The pause gate is resumed
    /// for this session alone; other parked sessions stay parked.
    pub fn cancel_session(&self, session_id: u64, token: &CancellationToken) -> bool {
        token.cancel();
        let matched = session_id != 0 && self.session_id.load(Ordering::SeqCst) == session_id;
        if matched {
            self.active.store(false, Ordering::SeqCst);
        }
        PauseGate::global().resume(session_id);
        matched
    }

    /// Monotonic, 1-based session counter.
    pub fn next_session(&self) -> u64 {
        self.session_id.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Most recently allocated session id (0 if none has started).
    pub fn current_session(&self) -> u64 {
        self.session_id.load(Ordering::SeqCst)
    }

    /// Structured "Execution Aborted" payload for the UI.
    pub fn payload(&self, session_id: u64) -> AbortPayload {
        AbortPayload {
            message: ABORT_REASON,
            session_id,
            timestamp_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Instant;

    #[test]
    fn pause_blocks_then_resume_releases_worker() {
        let gate = PauseGate::default();
        let token = CancellationToken::new();
        gate.pause(7);
        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let worker_gate = gate.clone();
        let worker_token = token.clone();
        thread::spawn(move || {
            entered_tx.send(()).unwrap();
            let cancelled = worker_gate.wait_if_paused(7, &worker_token);
            done_tx.send(cancelled).unwrap();
        });

        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        thread::sleep(Duration::from_millis(50));
        assert!(
            done_rx.try_recv().is_err(),
            "paused worker must not advance"
        );
        gate.resume(7);
        assert!(
            !done_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            "resumed worker must continue without a cancel"
        );
    }

    #[test]
    fn cancel_wakes_a_paused_worker() {
        let gate = PauseGate::default();
        let token = CancellationToken::new();
        gate.pause(9);
        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let worker_gate = gate.clone();
        let worker_token = token.clone();
        thread::spawn(move || {
            entered_tx.send(()).unwrap();
            done_tx
                .send(worker_gate.wait_if_paused(9, &worker_token))
                .unwrap();
        });

        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let started = Instant::now();
        token.cancel();
        assert!(
            done_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            "cancel must be reported to the paused worker"
        );
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "cancel took {:?} to wake a parked worker",
            started.elapsed()
        );
    }

    #[test]
    fn arm_clears_a_stale_global_pause() {
        let state = InterruptState::default();
        PauseGate::global().pause(123);
        assert!(PauseGate::global().is_paused(123));
        let token = state.arm();
        assert!(!PauseGate::global().is_paused(123));
        assert!(!token.is_cancelled());
    }

    #[test]
    fn paused_session_does_not_block_another_session() {
        let gate = PauseGate::default();
        let token = CancellationToken::new();
        gate.pause(1);
        assert!(gate.is_paused(1));
        assert!(!gate.is_paused(2));
        assert!(!gate.wait_if_paused(2, &token));
        gate.resume(1);
    }

    #[test]
    fn active_run_state_tracks_start_finish_and_cancel() {
        let state = InterruptState::default();
        assert!(!state.is_active());

        let token = state.arm();
        assert!(state.is_active());
        assert!(!token.is_cancelled());

        // Workers hold this handle and clear it when the run finishes.
        state.active_handle().store(false, Ordering::SeqCst);
        assert!(!state.is_active());
        assert!(!token.is_cancelled(), "finishing must not cancel the token");

        state.arm();
        assert!(state.is_active());
        state.trigger();
        assert!(!state.is_active());
        assert!(state.current().is_cancelled());
    }

    #[test]
    fn cancel_session_cancels_the_job_token_and_resumes_its_gate() {
        let state = InterruptState::default();
        let session = state.next_session();
        let master = state.arm();
        let job_token = CancellationToken::new();
        PauseGate::global().pause(session);

        assert!(state.cancel_session(session, &job_token));
        assert!(
            job_token.is_cancelled(),
            "the supplied job token must be cancelled"
        );
        assert!(
            !master.is_cancelled(),
            "other jobs on the master token survive"
        );
        assert!(
            !PauseGate::global().is_paused(session),
            "pause gate resumed"
        );
        assert!(
            !state.is_active(),
            "the matching session is no longer active"
        );
    }

    #[test]
    fn cancel_session_does_not_clear_active_for_another_session() {
        let state = InterruptState::default();
        let current = state.next_session();
        let master = state.arm();
        let foreign_token = CancellationToken::new();

        assert!(!state.cancel_session(current + 1000, &foreign_token));
        assert!(foreign_token.is_cancelled());
        assert!(
            state.is_active(),
            "a foreign session must not clear `active`"
        );
        assert!(
            !master.is_cancelled(),
            "trigger() semantics must stay unchanged"
        );

        // The right session still clears it.
        assert!(state.cancel_session(current, &CancellationToken::new()));
        assert!(!state.is_active());
    }
}
