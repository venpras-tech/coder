import { useCallback, useEffect, useState } from "react";
import { api, isTauriRuntime } from "../../lib/ipc";
import "./ReasoningSettingsPanel.css";

/** `auto` leaves the choice to the model's chat template. */
type ThinkingMode = "auto" | "on" | "off";
type RoleKey = "planner" | "editor" | "autocomplete";
type RoleThinking = Record<RoleKey, ThinkingMode>;

/** No family-specific defaults: the loaded model/template decides by default. */
const DEFAULTS: RoleThinking = {
  planner: "auto",
  editor: "auto",
  autocomplete: "auto",
};

const ROLES: Array<{ key: RoleKey; label: string; detail: string }> = [
  {
    key: "planner",
    label: "Planner (agent / chat)",
    detail: "Multi-step tool use. Reasoning helps it plan before calling tools.",
  },
  {
    key: "editor",
    label: "Editor (inline edits)",
    detail: "Ask/chat completions and local OpenAI-compatible requests.",
  },
  {
    key: "autocomplete",
    label: "Autocomplete",
    detail: "Ghost text while typing — reasoning here would add visible latency.",
  },
];

function fromValue(value: unknown, fallback: ThinkingMode): ThinkingMode {
  if (value === true) return "on";
  if (value === false) return "off";
  return fallback;
}

function toValue(mode: ThinkingMode): boolean | undefined {
  return mode === "auto" ? undefined : mode === "on";
}

function describeError(error: unknown): string {
  return String((error as { message?: string })?.message ?? error);
}

/**
 * Per-role reasoning modes for models whose own template exposes a switch.
 *
 * The value is stamped onto every inference request: local GGUFs replay the
 * thinking markers parsed from their own chat template at load time, and
 * remote OpenAI-compatible providers get `chat_template_kwargs`.
 */
export default function ReasoningSettingsPanel() {
  const [modes, setModes] = useState<RoleThinking>(DEFAULTS);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [isError, setIsError] = useState(false);

  const load = useCallback(async () => {
    if (!isTauriRuntime()) return;
    try {
      const settings = await api.settingsLoad();
      const stored = (settings.roleThinking ?? {}) as Record<string, unknown>;
      setModes({
        planner: fromValue(stored.planner, DEFAULTS.planner),
        editor: fromValue(stored.editor, DEFAULTS.editor),
        autocomplete: fromValue(stored.autocomplete, DEFAULTS.autocomplete),
      });
      setDirty(false);
    } catch (error) {
      setIsError(true);
      setMessage(`Could not load: ${describeError(error)}`);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const change = (role: RoleKey, mode: ThinkingMode) => {
    setModes((current) => ({ ...current, [role]: mode }));
    setDirty(true);
    setMessage("");
  };

  const save = async () => {
    setBusy(true);
    try {
      if (!isTauriRuntime()) {
        setMessage("Settings can only be saved in the desktop app.");
        setIsError(true);
        return;
      }
      const current = await api.settingsLoad();
      const roleThinking: Record<string, boolean> = {};
      for (const role of Object.keys(modes) as RoleKey[]) {
        const value = toValue(modes[role]);
        if (value !== undefined) roleThinking[role] = value;
      }
      await api.settingsSave({ ...current, roleThinking });
      setDirty(false);
      setIsError(false);
      setMessage("Saved. New generations will use these modes immediately.");
      await load();
    } catch (error) {
      setIsError(true);
      setMessage(`Save failed: ${describeError(error)}`);
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    setModes(DEFAULTS);
    setDirty(true);
    setMessage("Model defaults selected — click Save to apply.");
    setIsError(false);
  };

  return (
    <div className="settings-panel reasoning-panel">
      <h3 className="settings-panel-heading">Reasoning modes</h3>
      <p className="settings-hint">
        Models that expose a reasoning switch can think before answering. Prefer
        reasoning for the Planner when it helps plan tool calls, and turn it off
        for Editor and Autocomplete when inline suggestions need to stay fast.
        These are opt-in overrides: by default the loaded model decides. Local
        GGUF templates and providers that declare support receive the mode;
        other models ignore it.
      </p>

      <div className="reasoning-roles">
        {ROLES.map((role) => (
          <div className="reasoning-row" key={role.key}>
            <div className="reasoning-row-copy">
              <label className="settings-label" htmlFor={`thinking-${role.key}`}>
                {role.label}
              </label>
              <p className="settings-hint">{role.detail}</p>
            </div>
            <select
              id={`thinking-${role.key}`}
              className="settings-input"
              value={modes[role.key]}
              onChange={(event) =>
                change(role.key, event.target.value as ThinkingMode)
              }
            >
              <option value="on">On — think first</option>
              <option value="off">Off — answer directly</option>
              <option value="auto">Model default</option>
            </select>
          </div>
        ))}
      </div>

      <div className="settings-actions">
        <button
          type="button"
          className="settings-btn settings-btn-primary"
          disabled={busy || !dirty}
          onClick={() => void save()}
        >
          {busy ? "Saving…" : "Save modes"}
        </button>
        <button type="button" className="settings-btn" onClick={reset}>
          Use model defaults
        </button>
      </div>

      {message && (
        <p className={`reasoning-message${isError ? " is-error" : ""}`}>
          {message}
        </p>
      )}
      <p className="settings-hint">
        Stored in <code>settings.json</code> as <code>roleThinking</code>. Models
        without a detectable reasoning switch, and providers that do not declare
        support, ignore these overrides.
      </p>
    </div>
  );
}
