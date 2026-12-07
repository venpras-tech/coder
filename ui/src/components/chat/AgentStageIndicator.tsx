import { useEffect, useState } from "react";
import { isStageVisible, type AgentStageState } from "../../lib/agentStages";
import { formatDurationHMS } from "../../lib/formatDuration";

/**
 * The "the model is working on it" row rendered under the latest message.
 *
 * Without it a request looks dead from the moment it is sent until the first
 * token lands, which on a local model can be many seconds — the spinner, the
 * current stage name, and a live elapsed timer are the only signal that
 * anything is happening. Prompt evaluation on a CPU-only model is routinely the
 * longest phase of a turn, so the timer plus the prompt size make that wait
 * legible instead of looking like a hang.
 */
export default function AgentStageIndicator({ stage }: { stage: AgentStageState }) {
  const visible = Boolean(stage.label) && isStageVisible(stage);
  const paused = Boolean(stage.paused);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    // A paused run is parked on the backend: keep the last reading instead of
    // counting wall-clock time the user spent away from the keyboard.
    if (!visible || !stage.since || paused) return;
    setNow(Date.now());
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [visible, stage.since, paused]);

  if (!visible) return null;
  const displayNow = paused && stage.pausedAt ? stage.pausedAt : now;
  const elapsedMs = stage.since ? Math.max(0, displayNow - stage.since) : 0;

  return (
    <div className={`agent-stage${paused ? " paused" : ""}`} role="status" aria-live="polite">
      <span className="agent-stage-dots" aria-hidden>
        <i />
        <i />
        <i />
      </span>
      <span className="agent-stage-label">{stage.label}</span>
      {stage.promptTokens ? (
        <span className="agent-stage-prompt">{stage.promptTokens.toLocaleString()} tok prompt</span>
      ) : null}
      {stage.steps > 0 && <span className="agent-stage-steps">step {stage.steps}</span>}
      {elapsedMs > 0 && <span className="agent-stage-elapsed">{formatDurationHMS(elapsedMs)}</span>}
      {paused && <span className="agent-stage-paused">frozen</span>}
    </div>
  );
}
