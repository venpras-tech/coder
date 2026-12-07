/**
 * Derives a single "what is the model doing right now" label from the agent
 * event stream so the chat can show progress before the first token lands.
 *
 * Kept as a pure reducer (no React, no Tauri) so it can be unit tested the same
 * way as `appendRunTrace` / `mergeEditBatch`.
 */

export type AgentStage =
  | "idle"
  | "queued"
  | "thinking"
  | "responding"
  | "working"
  | "done"
  | "error";

export interface AgentStageState {
  stage: AgentStage;
  label: string;
  detail?: string;
  /** Prompt size in tokens while evaluating it, for the "reading context" row. */
  promptTokens?: number;
  /** Timestamp (ms) the current stage began, for elapsed-time display. */
  since: number;
  /** Completed agent steps so far, for "step N" progress. */
  steps: number;
  /** True while the run is parked by Pause, even if the stage is still thinking/responding. */
  paused?: boolean;
  /** Clock reading when Pause landed; used to freeze the elapsed timer. */
  pausedAt?: number;
  /** Stage label/detail to restore when Resume releases the gate. */
  labelBeforePause?: string;
  detailBeforePause?: string;
}

export type AgentStageEvent =
  | { type: "queued" }
  | { type: "started" }
  | { type: "prompt"; tokens: number }
  | { type: "token" }
  | { type: "step" }
  | { type: "tool"; tool?: string; status?: string }
  | { type: "pause" }
  | { type: "resume" }
  | { type: "done" }
  | { type: "error" };

export const IDLE_STAGE: AgentStageState = { stage: "idle", label: "", since: 0, steps: 0 };

export const QUEUED_STAGE: AgentStageState = {
  stage: "queued",
  label: "Sending request…",
  since: 0,
  steps: 0,
};

/** Stages worth showing a spinner for. `done`/`error`/`idle` are silent: the
 *  finished bubble (or its error fence) is the feedback at that point. */
export function isStageVisible(stage: AgentStageState): boolean {
  return stage.stage === "queued" || stage.stage === "thinking"
    || stage.stage === "responding" || stage.stage === "working";
}

/**
 * The submit → `inference-started` gap has no event of its own, so a run that
 * is flagged as processing but has not reported a stage yet is still "sending".
 */
export function stageOrQueued(stage: AgentStageState, processing: boolean): AgentStageState {
  return stage.stage === "idle" && processing ? QUEUED_STAGE : stage;
}

const FINISHED: AgentStage[] = ["idle", "done", "error"];

function labelForStage(stage: AgentStage): string {
  switch (stage) {
    case "thinking":
      return "Thinking…";
    case "responding":
      return "Responding…";
    case "working":
      return "Working…";
    default:
      return "Working…";
  }
}

export function reduceAgentStage(
  prev: AgentStageState,
  event: AgentStageEvent,
  now = 0,
): AgentStageState {
  switch (event.type) {
    case "queued":
      return {
        stage: "queued",
        label: "Sending request…",
        since: now,
        steps: 0,
        paused: false,
        pausedAt: undefined,
        labelBeforePause: undefined,
        detailBeforePause: undefined,
      };
    case "started":
      return {
        stage: "thinking",
        label: "Thinking…",
        since: now,
        steps: 0,
        paused: false,
        pausedAt: undefined,
        labelBeforePause: undefined,
        detailBeforePause: undefined,
      };
    case "pause":
      // A parked run is still the same stage; only its presentation changes.
      if (FINISHED.includes(prev.stage) || prev.paused) return prev;
      return {
        ...prev,
        paused: true,
        pausedAt: now,
        label: "Paused",
        detail: "Press Resume to continue this run.",
        labelBeforePause: prev.label,
        detailBeforePause: prev.detail,
      };
    case "resume": {
      if (!prev.paused) return prev;
      // Exclude the parked interval from the elapsed timer so it measures work,
      // not wall-clock time spent waiting for the user.
      const pausedMs = prev.pausedAt ? Math.max(0, now - prev.pausedAt) : 0;
      return {
        ...prev,
        paused: false,
        pausedAt: undefined,
        label: prev.labelBeforePause || labelForStage(prev.stage),
        detail: prev.detailBeforePause,
        labelBeforePause: undefined,
        detailBeforePause: undefined,
        since: prev.since + pausedMs,
      };
    }
    case "prompt":
      // Prompt evaluation is the long pole before the first token. Keep the
      // stage's original `since` so an in-flight elapsed timer does not reset
      // when the prompt-size detail arrives a beat after "started".
      if (FINISHED.includes(prev.stage) || prev.paused) return prev;
      return {
        ...prev,
        stage: "thinking",
        label: prev.stage === "thinking" ? prev.label : "Thinking…",
        promptTokens: event.tokens > 0 ? event.tokens : undefined,
        since: prev.since || now,
        steps: 0,
      };
    case "token":
      if (FINISHED.includes(prev.stage) || prev.paused) return prev;
      // Tokens keep streaming for the whole reply: do not restart the timer.
      if (prev.stage === "responding") return prev;
      return {
        ...prev,
        stage: "responding",
        label: "Responding…",
        detail: undefined,
        promptTokens: undefined,
        since: now,
      };
    case "step":
      if (FINISHED.includes(prev.stage) || prev.paused) return prev;
      return {
        ...prev,
        steps: prev.steps + 1,
        label: prev.stage === "responding" ? prev.label : "Working…",
        detail: undefined,
      };
    case "tool": {
      if (FINISHED.includes(prev.stage) || prev.paused) return prev;
      const name = (event.tool ?? "").trim();
      const status = (event.status ?? "").toLowerCase();
      if (status === "running" || status === "pending" || status === "started") {
        return {
          ...prev,
          stage: "working",
          label: name ? `Running ${name}…` : "Running a tool…",
          detail: name || undefined,
          since: now,
        };
      }
      // A finished tool hands control back to the model, which usually needs a
      // moment before the next token — stay on "Working…" instead of claiming
      // it is responding.
      return { ...prev, stage: "working", label: "Working…", detail: undefined, since: now };
    }
    case "done":
      return {
        ...prev,
        stage: "done",
        label: "Done",
        detail: undefined,
        since: now,
        paused: false,
        pausedAt: undefined,
        labelBeforePause: undefined,
        detailBeforePause: undefined,
      };
    case "error":
      return {
        ...prev,
        stage: "error",
        label: "Stopped with an error",
        detail: undefined,
        since: now,
        paused: false,
        pausedAt: undefined,
        labelBeforePause: undefined,
        detailBeforePause: undefined,
      };
    default:
      return prev;
  }
}