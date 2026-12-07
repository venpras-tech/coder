import { useCallback, useEffect, useMemo, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  api,
  type Automation,
  type AutomationAction,
  type AutomationEvent,
  type AutomationStatus,
  type AutomationTrigger,
} from "../../lib/ipc";
import "./AutomationsPanel.css";

type TriggerKind = AutomationTrigger["kind"];
type ActionKind = AutomationAction["kind"];

const emptyAutomation = (): Automation => ({
  id: "",
  name: "",
  enabled: true,
  trigger: { kind: "every", seconds: 300 },
  action: { kind: "prompt", prompt: "", workspace: null },
  createdAt: 0,
  updatedAt: 0,
  lastStatus: "never",
  lastOutput: "",
  runCount: 0,
  unread: false,
});

function formatTime(ts?: number | null): string {
  if (!ts) return "—";
  return new Date(ts * 1000).toLocaleString();
}

function triggerLabel(trigger: AutomationTrigger): string {
  switch (trigger.kind) {
    case "at":
      return `once · ${trigger.at}`;
    case "every":
      return `every ${trigger.seconds}s`;
    case "cron":
      return `cron · ${trigger.expr}`;
    case "event":
      return `event · ${trigger.name}`;
  }
}

function AutomationsPanel() {
  const [items, setItems] = useState<Automation[]>([]);
  const [status, setStatus] = useState<AutomationStatus | null>(null);
  const [draft, setDraft] = useState<Automation>(emptyAutomation);
  const [events, setEvents] = useState<AutomationEvent[]>([]);
  const [eventName, setEventName] = useState("");
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const [editing, setEditing] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const [next, nextStatus] = await Promise.all([
        api.automationList(),
        api.automationStatus(),
      ]);
      setItems(next);
      setStatus(nextStatus);
    } catch (err) {
      setMessage({ text: `Could not load automations: ${String(err)}`, error: true });
    }
  }, []);

  useEffect(() => {
    void refresh();
    let disposed = false;
    void listen<AutomationEvent>("automation://event", (event) => {
      if (disposed) return;
      setEvents((prev) => [event.payload, ...prev].slice(0, 20));
      void refresh();
    }).then((unlisten) => {
      if (disposed) unlisten();
    });
    return () => {
      disposed = true;
    };
  }, [refresh]);

  const sorted = useMemo(
    () => [...items].sort((a, b) => Number(b.unread) - Number(a.unread) || b.updatedAt - a.updatedAt),
    [items],
  );

  const fail = (err: unknown) => {
    setMessage({ text: String(err), error: true });
  };

  const save = async () => {
    setBusy(true);
    setMessage(null);
    try {
      await api.automationSave(draft);
      setDraft(emptyAutomation());
      setEditing(false);
      await refresh();
      setMessage({ text: "Automation saved." });
    } catch (err) {
      fail(err);
    } finally {
      setBusy(false);
    }
  };

  const updateTriggerKind = (kind: TriggerKind) => {
    const trigger: AutomationTrigger =
      kind === "at"
        ? { kind: "at", at: "" }
        : kind === "every"
          ? { kind: "every", seconds: 300 }
          : kind === "cron"
            ? { kind: "cron", expr: "0 9 * * 1-5" }
            : { kind: "event", name: "" };
    setDraft((prev) => ({ ...prev, trigger }));
  };

  const updateActionKind = (kind: ActionKind) => {
    const action: AutomationAction =
      kind === "prompt"
        ? { kind: "prompt", prompt: "", workspace: null }
        : { kind: "shell", command: "", cwd: null, approved: true };
    setDraft((prev) => ({ ...prev, action }));
  };

  const patchPrompt = (patch: Partial<Extract<AutomationAction, { kind: "prompt" }>>) => {
    setDraft((prev) =>
      prev.action.kind === "prompt"
        ? { ...prev, action: { ...prev.action, ...patch } }
        : prev,
    );
  };

  const patchShell = (patch: Partial<Extract<AutomationAction, { kind: "shell" }>>) => {
    setDraft((prev) =>
      prev.action.kind === "shell"
        ? { ...prev, action: { ...prev.action, ...patch } }
        : prev,
    );
  };

  return (
    <div className="settings-panel automations-panel">
      <h3 className="settings-panel-heading">Automations</h3>
      <p className="settings-hint">
        Schedule a prompt or an approved shell command, or trigger it from an event. Runs continue
        in the background and report results on <code>automation://event</code>.
      </p>
      <div className="automation-summary">
        <span>{status?.total ?? 0} total</span>
        <span>{status?.enabled ?? 0} enabled</span>
        <span className={(status?.unread ?? 0) > 0 ? "attention" : ""}>
          {status?.unread ?? 0} unread
        </span>
        <span className={(status?.needsAttention ?? 0) > 0 ? "attention" : ""}>
          {status?.needsAttention ?? 0} need attention
        </span>
        <span>next: {formatTime(status?.nextRunAt)}</span>
      </div>

      <div className="automation-form">
        <div className="automation-form-title">
          <strong>{editing ? "Edit automation" : "New automation"}</strong>
          {editing && (
            <button type="button" className="settings-btn" onClick={() => {
              setDraft(emptyAutomation());
              setEditing(false);
            }}>
              Cancel edit
            </button>
          )}
        </div>
        <div className="automation-form-grid">
          <div className="settings-field">
            <label className="settings-label" htmlFor="auto-name">Name</label>
            <input
              id="auto-name"
              className="settings-input"
              value={draft.name}
              onChange={(e) => setDraft({ ...draft, name: e.target.value })}
              placeholder="Nightly tests"
            />
          </div>
          <div className="settings-field">
            <label className="settings-label" htmlFor="auto-trigger">Trigger</label>
            <select
              id="auto-trigger"
              className="settings-input"
              value={draft.trigger.kind}
              onChange={(e) => updateTriggerKind(e.target.value as TriggerKind)}
            >
              <option value="every">Every N seconds</option>
              <option value="cron">Cron</option>
              <option value="at">Once at</option>
              <option value="event">Event</option>
            </select>
          </div>
          {draft.trigger.kind === "every" && (
            <div className="settings-field">
              <label className="settings-label" htmlFor="auto-every">Interval (seconds)</label>
              <input
                id="auto-every"
                className="settings-input"
                type="number"
                min={10}
                value={draft.trigger.seconds}
                onChange={(e) => setDraft({
                  ...draft,
                  trigger: { kind: "every", seconds: Number(e.target.value) },
                })}
              />
            </div>
          )}
          {draft.trigger.kind === "cron" && (
            <div className="settings-field">
              <label className="settings-label" htmlFor="auto-cron">Cron expression</label>
              <input
                id="auto-cron"
                className="settings-input"
                value={draft.trigger.expr}
                onChange={(e) => setDraft({ ...draft, trigger: { kind: "cron", expr: e.target.value } })}
                placeholder="0 9 * * 1-5"
              />
            </div>
          )}
          {draft.trigger.kind === "at" && (
            <div className="settings-field">
              <label className="settings-label" htmlFor="auto-at">Date/time</label>
              <input
                id="auto-at"
                className="settings-input"
                value={draft.trigger.at}
                onChange={(e) => setDraft({ ...draft, trigger: { kind: "at", at: e.target.value } })}
                placeholder="2026-12-01T09:00"
              />
            </div>
          )}
          {draft.trigger.kind === "event" && (
            <div className="settings-field">
              <label className="settings-label" htmlFor="auto-event">Event name</label>
              <input
                id="auto-event"
                className="settings-input"
                value={draft.trigger.name}
                onChange={(e) => setDraft({ ...draft, trigger: { kind: "event", name: e.target.value } })}
                placeholder="mcp.tool.done"
              />
              <p className="settings-hint automation-wide">
                Built-in producers: <code>agent.done</code>, <code>agent.error</code>,{' '}
                <code>agent.step</code>, <code>agent.subtask</code>,{' '}
                <code>agent.tool.done</code>, <code>agent.tool.&lt;tool&gt;.&lt;status&gt;</code>,{' '}
                <code>mcp.tool.done</code>, <code>mcp.tool.error</code>,{' '}
                <code>mcp.&lt;tool&gt;.&lt;status&gt;</code>, <code>workspace.changed</code>. Other
                names can be fired with <code>automation_fire_event</code>.
              </p>
            </div>
          )}
          <div className="settings-field">
            <label className="settings-label" htmlFor="auto-action">Action</label>
            <select
              id="auto-action"
              className="settings-input"
              value={draft.action.kind}
              onChange={(e) => updateActionKind(e.target.value as ActionKind)}
            >
              <option value="prompt">Agent prompt</option>
              <option value="shell">Shell command</option>
            </select>
          </div>
          {draft.action.kind === "prompt" ? (
            <>
              <div className="settings-field automation-wide">
                <label className="settings-label" htmlFor="auto-prompt">Prompt</label>
                <textarea
                  id="auto-prompt"
                  className="settings-input"
                  rows={3}
                  value={draft.action.prompt}
                  onChange={(e) => patchPrompt({ prompt: e.target.value })}
                  placeholder="Review the latest changes and summarise risks"
                />
              </div>
              <div className="settings-field">
                <label className="settings-label" htmlFor="auto-workspace">Workspace (optional)</label>
                <input
                  id="auto-workspace"
                  className="settings-input"
                  value={draft.action.workspace ?? ""}
                  onChange={(e) => patchPrompt({ workspace: e.target.value || null })}
                  placeholder="Leave blank for the active workspace"
                />
              </div>
            </>
          ) : (
            <>
              <div className="settings-field automation-wide">
                <label className="settings-label" htmlFor="auto-command">Command</label>
                <textarea
                  id="auto-command"
                  className="settings-input"
                  rows={2}
                  value={draft.action.command}
                  onChange={(e) => patchShell({ command: e.target.value })}
                  placeholder="npm test"
                />
              </div>
              <div className="settings-field">
                <label className="settings-label" htmlFor="auto-cwd">Working directory (optional)</label>
                <input
                  id="auto-cwd"
                  className="settings-input"
                  value={draft.action.cwd ?? ""}
                  onChange={(e) => patchShell({ cwd: e.target.value || null })}
                />
              </div>
              <label className="settings-checkbox automation-wide">
                <input
                  type="checkbox"
                  checked={draft.action.approved}
                  onChange={(e) => patchShell({ approved: e.target.checked })}
                />
                I approve this command (required before it can be scheduled)
              </label>
            </>
          )}
          <label className="settings-checkbox">
            <input
              type="checkbox"
              checked={draft.enabled}
              onChange={(e) => setDraft({ ...draft, enabled: e.target.checked })}
            />
            Enabled
          </label>
        </div>
        <button
          type="button"
          className="settings-btn settings-btn-primary"
          disabled={busy}
          onClick={() => void save()}
        >
          {editing ? "Update automation" : "Create automation"}
        </button>
      </div>

      {message && (
        <p className={`automation-message${message.error ? " error" : ""}`}>{message.text}</p>
      )}

      <div className="automation-list">
        {sorted.length === 0 && <p className="settings-hint">No automations yet.</p>}
        {sorted.map((item) => (
          <div key={item.id} className={`automation-item${item.unread ? " unread" : ""}`}>
            <div className="automation-item-main">
              <div className="automation-item-title">
                <strong>{item.name}</strong>
                <span className={`automation-badge ${item.lastStatus}`}>{item.lastStatus}</span>
                {item.unread && <span className="automation-dot" title="Unread result" />}
              </div>
              <div className="automation-item-meta">
                {triggerLabel(item.trigger)} · {item.action.kind} · next {formatTime(item.nextRunAt)} ·
                last {formatTime(item.lastRunAt)} · {item.runCount} run(s)
              </div>
              {item.lastOutput && <pre className="automation-output">{item.lastOutput}</pre>}
            </div>
            <div className="automation-item-actions">
              <button
                type="button"
                className="settings-btn"
                onClick={() => void api.automationSetEnabled(item.id, !item.enabled).then(refresh).catch(fail)}
              >
                {item.enabled ? "Disable" : "Enable"}
              </button>
              <button
                type="button"
                className="settings-btn"
                onClick={() => void api.automationRunNow(item.id).then(refresh).catch(fail)}
              >
                Run now
              </button>
              <button
                type="button"
                className="settings-btn"
                onClick={() => {
                  setDraft(item);
                  setEditing(true);
                }}
              >
                Edit
              </button>
              {item.unread && (
                <button
                  type="button"
                  className="settings-btn"
                  onClick={() => void api.automationMarkRead(item.id).then(refresh).catch(fail)}
                >
                  Mark read
                </button>
              )}
              <button
                type="button"
                className="settings-btn settings-btn-danger"
                onClick={() => void api.automationDelete(item.id).then(refresh).catch(fail)}
              >
                Delete
              </button>
            </div>
          </div>
        ))}
      </div>

      <div className="automation-fire">
        <label className="settings-label" htmlFor="auto-fire">Fire an event</label>
        <div className="settings-input-row">
          <input
            id="auto-fire"
            className="settings-input"
            value={eventName}
            onChange={(e) => setEventName(e.target.value)}
            placeholder="build-finished"
          />
          <button
            type="button"
            className="settings-btn"
            onClick={() => void api.automationFireEvent(eventName).then((count) => {
              setMessage({ text: `${count} automation(s) triggered.` });
              void refresh();
            }).catch(fail)}
          >
            Fire
          </button>
          <button
            type="button"
            className="settings-btn"
            onClick={() => void api.automationMarkAllRead().then(refresh).catch(fail)}
          >
            Mark all read
          </button>
        </div>
      </div>

      {events.length > 0 && (
        <div className="automation-events">
          <h4>Recent events</h4>
          {events.map((event, i) => (
            <div key={`${event.at}-${event.id}-${i}`} className="automation-event">
              <span className={`automation-badge ${event.status}`}>{event.status}</span>
              <strong>{event.name}</strong>
              <span>{event.detail || formatTime(event.at)}</span>
              {event.output && <pre>{event.output}</pre>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default AutomationsPanel;
