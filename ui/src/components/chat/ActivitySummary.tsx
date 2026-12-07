import { useMemo, useState } from "react";
import type { ChatSegment } from "../../lib/chatParse";
import {
  buildActivitySummary,
  type ActivityCategory,
} from "../../lib/activitySummary";
import type { RunTrace } from "../../lib/ipc";
import "./activitySummary.css";

const CATEGORY_ORDER: ActivityCategory[] = [
  "commands",
  "edits",
  "thoughts",
  "reads",
  "tools",
];

const CATEGORY_LABELS: Record<ActivityCategory, string> = {
  commands: "commands",
  edits: "edits",
  thoughts: "thoughts",
  reads: "reads",
  tools: "tools",
};

function ActivitySummary({
  segments,
  trace,
  streaming = false,
}: {
  segments: readonly ChatSegment[];
  trace?: RunTrace[];
  streaming?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const summary = useMemo(() => buildActivitySummary(segments), [segments]);
  if (summary.total === 0) return null;

  const shown = CATEGORY_ORDER.filter((cat) => summary.counts[cat] > 0);

  return (
    <div className={`activity-summary${open ? " is-open" : ""}`}>
      <button
        type="button"
        className="activity-summary-head"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        title="Expand turn activity details"
      >
        <span className="activity-summary-chevron" aria-hidden>
          {open ? "▾" : "▸"}
        </span>
        <span className="activity-summary-counts">
          {shown.map((cat, i) => (
            <span key={cat} className={`activity-count activity-count--${cat}`}>
              {i === 0 ? "+" : ""}
              {summary.counts[cat]} {CATEGORY_LABELS[cat]}
              {i < shown.length - 1 ? "," : ""}
            </span>
          ))}
        </span>
        {streaming && <span className="activity-summary-live">live</span>}
      </button>
      {open && (
        <div className="activity-summary-body">
          {CATEGORY_ORDER.map((cat) => {
            const items = summary.items.filter((item) => item.category === cat);
            if (items.length === 0) return null;
            return (
              <div key={cat} className="activity-group">
                <div className="activity-group-title">
                  {CATEGORY_LABELS[cat]} · {items.length}
                </div>
                {items.map((item, i) => (
                  <div key={`${cat}-${i}`} className="activity-row">
                    <span className="activity-row-name" title={item.name}>
                      {item.name}
                    </span>
                    {item.detail && (
                      <span className="activity-row-detail" title={item.detail}>
                        {item.detail}
                      </span>
                    )}
                    {item.status && (
                      <span className={`activity-row-status activity-status--${item.status}`}>
                        {item.status}
                      </span>
                    )}
                    {item.durationMs != null && (
                      <span className="activity-row-meta">
                        {(item.durationMs / 1000).toFixed(1)}s
                      </span>
                    )}
                  </div>
                ))}
              </div>
            );
          })}
          {trace && trace.length > 0 && (
            <div className="activity-group">
              <div className="activity-group-title">Steps · {trace.length}</div>
              {trace.map((t) => (
                <div key={`${t.stepIndex}-${t.timestampMs}`} className="activity-row">
                  <span className="activity-row-name" title={t.group || "step"}>
                    #{t.stepIndex} {t.group || "step"}
                  </span>
                  <span className={`activity-row-status activity-status--${t.outcome}`}>
                    {t.outcome}
                  </span>
                  <span className="activity-row-meta">
                    {(t.durationMs / 1000).toFixed(1)}s · {t.tokensIn + t.tokensOut} tok
                    {t.tools.length > 0 ? ` · ${t.tools.length} tool${t.tools.length !== 1 ? "s" : ""}` : ""}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default ActivitySummary;
