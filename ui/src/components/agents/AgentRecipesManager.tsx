import { useCallback, useEffect, useState } from "react";
import { listen } from "@tauri-apps/api/event";
import {
  api,
  type WorkerInfo,
  type WorkerInput,
  type WorkflowInfo,
  type WorkflowInput,
} from "../../lib/ipc";
import {
  compileGraph,
  parseGraph,
  starterGraph,
  validateGraph,
  type WorkflowGraph,
} from "../../lib/workflowGraph";
import WorkflowGraphEditor from "./WorkflowGraphEditor";
import "./WorkflowGraphEditor.css";
import "./AgentRecipesManager.css";

type Tab = "workflows" | "workers";

interface WorkflowDraft {
  name: string;
  description: string;
  systemPrompt: string;
  allowedTools: string;
  worker: string;
  mode: "directive" | "graph";
  graph: WorkflowGraph;
}

interface WorkerDraft {
  name: string;
  description: string;
  systemPrompt: string;
  allowedTools: string;
  modelOverride: string;
  maxSteps: string;
}

/** Always mint a fresh starter graph — node ids would otherwise be reused
 *  after a reset and collide with old connections. */
const newWorkflowDraft = (): WorkflowDraft => ({
  name: "",
  description: "",
  systemPrompt: "",
  allowedTools: "",
  worker: "",
  mode: "directive",
  graph: starterGraph(),
});

const emptyWorker: WorkerDraft = {
  name: "",
  description: "",
  systemPrompt: "",
  allowedTools: "",
  modelOverride: "",
  maxSteps: "6",
};

function splitTools(value: string): string[] {
  return value
    .split(/[\n,]/)
    .map((tool) => tool.trim())
    .filter(Boolean);
}

/** In-app authoring for `.ai/workflows/*.md` and `.ai/workers/*.md`. */
export default function AgentRecipesManager() {
  const [tab, setTab] = useState<Tab>("workflows");
  const [workflows, setWorkflows] = useState<WorkflowInfo[]>([]);
  const [workers, setWorkers] = useState<WorkerInfo[]>([]);
  const [workflowDraft, setWorkflowDraft] = useState<WorkflowDraft>(newWorkflowDraft());
  const [workerDraft, setWorkerDraft] = useState<WorkerDraft>(emptyWorker);
  const [editingWorkflow, setEditingWorkflow] = useState<string | null>(null);
  const [editingWorker, setEditingWorker] = useState<string | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  const refresh = useCallback(async () => {
    const [wfList, workerList] = await Promise.all([
      api.workflowsLoad().catch(() => [] as WorkflowInfo[]),
      api.workersLoad().catch(() => [] as WorkerInfo[]),
    ]);
    setWorkflows(wfList ?? []);
    setWorkers(workerList ?? []);
  }, []);

  useEffect(() => {
    void refresh();
    let disposed = false;
    const subscriptions: Array<Promise<() => void>> = [];
    for (const event of ["agent://workflows-changed", "agent://workers-changed"]) {
      subscriptions.push(
        listen(event, () => {
          if (!disposed) void refresh();
        }),
      );
    }
    const onLocalRefresh = () => void refresh();
    window.addEventListener("vencoder-recipes-refresh", onLocalRefresh);
    return () => {
      disposed = true;
      window.removeEventListener("vencoder-recipes-refresh", onLocalRefresh);
      for (const sub of subscriptions) void sub.then((unlisten) => unlisten());
    };
  }, [refresh]);

  const notifyChanged = () =>
    window.dispatchEvent(new CustomEvent("vencoder-recipes-refresh"));

  const editWorkflow = (workflow: WorkflowInfo) => {
    setTab("workflows");
    setEditingWorkflow(workflow.name);
    const graph = parseGraph(workflow.graph);
    setWorkflowDraft({
      name: workflow.name,
      description: workflow.description,
      systemPrompt: workflow.systemPrompt,
      allowedTools: workflow.allowedTools.join(", "),
      worker: workflow.worker ?? "",
      mode: graph ? "graph" : "directive",
      graph: graph ?? starterGraph(),
    });
    setError("");
  };

  const editWorker = (worker: WorkerInfo) => {
    setTab("workers");
    setEditingWorker(worker.name);
    setWorkerDraft({
      name: worker.name,
      description: worker.description,
      systemPrompt: worker.systemPrompt,
      allowedTools: worker.allowedTools.join(", "),
      modelOverride: worker.modelOverride ?? "",
      maxSteps: String(worker.maxSteps),
    });
    setError("");
  };

  const saveWorkflow = async () => {
    if (!workflowDraft.name.trim()) {
      setError("Give the workflow a name, e.g. release-prep.");
      return;
    }
    setSaving(true);
    setError("");
    try {
      const graphErrors = workflowDraft.mode === "graph" ? validateGraph(workflowDraft.graph) : [];
      if (graphErrors.length > 0) {
        setError(graphErrors.join(" "));
        return;
      }
      const input: WorkflowInput = {
        name: workflowDraft.name,
        description: workflowDraft.description,
        systemPrompt:
          workflowDraft.mode === "graph"
            ? compileGraph(workflowDraft.graph)
            : workflowDraft.systemPrompt,
        allowedTools: splitTools(workflowDraft.allowedTools),
        worker: workflowDraft.worker.trim() || null,
        graph: workflowDraft.mode === "graph" ? JSON.stringify(workflowDraft.graph) : null,
      };
      const saved = await api.workflowSave(input);
      if (editingWorkflow && editingWorkflow !== saved.name) {
        await api.workflowDelete(editingWorkflow);
      }
      setWorkflowDraft(newWorkflowDraft());
      setEditingWorkflow(null);
      setStatus(`Saved workflow /${saved.name}`);
      await refresh();
      notifyChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const saveWorker = async () => {
    if (!workerDraft.name.trim()) {
      setError("Give the worker a name, e.g. docs-scout.");
      return;
    }
    setSaving(true);
    setError("");
    try {
      const maxSteps = Number(workerDraft.maxSteps);
      const input: WorkerInput = {
        name: workerDraft.name,
        description: workerDraft.description,
        systemPrompt: workerDraft.systemPrompt,
        allowedTools: splitTools(workerDraft.allowedTools),
        modelOverride: workerDraft.modelOverride.trim() || null,
        maxSteps: Number.isFinite(maxSteps) ? maxSteps : null,
      };
      const saved = await api.workerSave(input);
      if (editingWorker && editingWorker !== saved.name) {
        await api.workerDelete(editingWorker);
      }
      setWorkerDraft(emptyWorker);
      setEditingWorker(null);
      setStatus(`Saved worker \`${saved.name}\``);
      await refresh();
      notifyChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const deleteWorkflow = async (name: string) => {
    setError("");
    try {
      await api.workflowDelete(name);
      if (editingWorkflow === name) {
        setWorkflowDraft(newWorkflowDraft());
        setEditingWorkflow(null);
      }
      setStatus(`Deleted workflow /${name}`);
      await refresh();
      notifyChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const deleteWorker = async (name: string) => {
    setError("");
    try {
      await api.workerDelete(name);
      if (editingWorker === name) {
        setWorkerDraft(emptyWorker);
        setEditingWorker(null);
      }
      setStatus(`Deleted worker \`${name}\``);
      await refresh();
      notifyChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <details className="recipes-panel">
      <summary aria-label="AI workflows and workers">
        AI workflows &amp; workers
        <span className="recipes-count">
          {workflows.length} workflows · {workers.filter((w) => !w.builtin).length} custom workers
        </span>
      </summary>
      <div className="recipes-body">
        <div className="recipes-tabs" role="tablist" aria-label="Recipe type">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "workflows"}
            className={tab === "workflows" ? "active" : ""}
            onClick={() => setTab("workflows")}
          >
            Workflows
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "workers"}
            className={tab === "workers" ? "active" : ""}
            onClick={() => setTab("workers")}
          >
            Workers
          </button>
        </div>

        {status && (
          <p className="recipes-status" role="status">
            {status}
          </p>
        )}
        {error && (
          <p className="recipes-error" role="alert">
            {error}
          </p>
        )}

        {tab === "workflows" ? (
          <>
            {workflowDraft.mode === "graph" && (
              <WorkflowGraphEditor
                graph={workflowDraft.graph}
                onChange={(graph) => setWorkflowDraft({ ...workflowDraft, graph })}
                directive={compileGraph(workflowDraft.graph)}
              />
            )}
            <div className="recipes-grid">
            <form
              className="recipes-form"
              aria-label="Workflow editor"
              onSubmit={(e) => {
                e.preventDefault();
                void saveWorkflow();
              }}
            >
              <h3>{editingWorkflow ? `Edit /${editingWorkflow}` : "New workflow"}</h3>
              <div className="recipes-mode-switch" role="group" aria-label="Workflow authoring mode">
                <button
                  type="button"
                  aria-pressed={workflowDraft.mode === "directive"}
                  className={workflowDraft.mode === "directive" ? "active" : ""}
                  onClick={() => setWorkflowDraft({ ...workflowDraft, mode: "directive" })}
                >
                  Directive
                </button>
                <button
                  type="button"
                  aria-pressed={workflowDraft.mode === "graph"}
                  className={workflowDraft.mode === "graph" ? "active" : ""}
                  onClick={() => setWorkflowDraft({ ...workflowDraft, mode: "graph" })}
                >
                  Visual graph
                </button>
              </div>
              <label>
                Name
                <input
                  aria-label="Workflow name"
                  value={workflowDraft.name}
                  onChange={(e) =>
                    setWorkflowDraft({ ...workflowDraft, name: e.target.value })
                  }
                  placeholder="release-prep"
                />
              </label>
              <label>
                Description
                <input
                  aria-label="Workflow description"
                  value={workflowDraft.description}
                  onChange={(e) =>
                    setWorkflowDraft({ ...workflowDraft, description: e.target.value })
                  }
                  placeholder="Bump version, test, and tag"
                />
              </label>
              <label>
                Allowed tools (comma separated, blank = all)
                <input
                  aria-label="Workflow allowed tools"
                  value={workflowDraft.allowedTools}
                  onChange={(e) =>
                    setWorkflowDraft({ ...workflowDraft, allowedTools: e.target.value })
                  }
                  placeholder="read_file_chars, write_file, run_tests"
                />
              </label>
              <label>
                Recommended worker
                <input
                  aria-label="Workflow worker"
                  value={workflowDraft.worker}
                  onChange={(e) =>
                    setWorkflowDraft({ ...workflowDraft, worker: e.target.value })
                  }
                  placeholder="review"
                />
              </label>
              {workflowDraft.mode === "directive" ? (
                <label>
                  Directive
                  <textarea
                    aria-label="Workflow directive"
                    rows={4}
                    value={workflowDraft.systemPrompt}
                    onChange={(e) =>
                      setWorkflowDraft({ ...workflowDraft, systemPrompt: e.target.value })
                    }
                    placeholder="Follow the release checklist and verify after each change."
                  />
                </label>
              ) : (
                <p className="recipes-hint">
                  The graph canvas above compiles into the workflow directive automatically.
                </p>
              )}
              <div className="recipes-actions">
                <button type="submit" disabled={saving} aria-label="Save workflow">
                  {saving ? "Saving…" : "Save workflow"}
                </button>
                {editingWorkflow && (
                  <button
                    type="button"
                    onClick={() => {
                      setWorkflowDraft(newWorkflowDraft());
                      setEditingWorkflow(null);
                    }}
                  >
                    Cancel
                  </button>
                )}
              </div>
            </form>
            <div className="recipes-list" aria-label="Workflows">
              {workflows.length === 0 && <p>No workflows yet. Create one to get started.</p>}
              {workflows.map((workflow) => (
                <article key={workflow.name} className="recipe-item">
                  <div>
                    <strong>/{workflow.name}</strong>
                    <span>{workflow.description || "No description"}</span>
                    <small>
                      {workflow.allowedTools.length
                        ? `Tools: ${workflow.allowedTools.join(", ")}`
                        : "Tools: all"}
                      {workflow.worker ? ` · Worker: ${workflow.worker}` : ""}
                      {parseGraph(workflow.graph)
                        ? ` · Graph: ${parseGraph(workflow.graph)!.nodes.length} nodes`
                        : ""}
                    </small>
                  </div>
                  <div className="recipe-item-actions">
                    <button type="button" onClick={() => editWorkflow(workflow)}>
                      Edit
                    </button>
                    <button type="button" onClick={() => void deleteWorkflow(workflow.name)}>
                      Delete
                    </button>
                  </div>
                </article>
              ))}
            </div>
            </div>
          </>
        ) : (
          <div className="recipes-grid">
            <form
              className="recipes-form"
              aria-label="Worker editor"
              onSubmit={(e) => {
                e.preventDefault();
                void saveWorker();
              }}
            >
              <h3>{editingWorker ? `Edit ${editingWorker}` : "New worker"}</h3>
              <label>
                Name
                <input
                  aria-label="Worker name"
                  value={workerDraft.name}
                  onChange={(e) => setWorkerDraft({ ...workerDraft, name: e.target.value })}
                  placeholder="docs-scout"
                />
              </label>
              <label>
                Description
                <input
                  aria-label="Worker description"
                  value={workerDraft.description}
                  onChange={(e) =>
                    setWorkerDraft({ ...workerDraft, description: e.target.value })
                  }
                  placeholder="Find docs and cite paths"
                />
              </label>
              <label>
                Allowed tools (comma separated, blank = all)
                <input
                  aria-label="Worker allowed tools"
                  value={workerDraft.allowedTools}
                  onChange={(e) =>
                    setWorkerDraft({ ...workerDraft, allowedTools: e.target.value })
                  }
                  placeholder="read_file_chars, glob_search_codebase"
                />
              </label>
              <label>
                Model override (optional)
                <input
                  aria-label="Worker model override"
                  value={workerDraft.modelOverride}
                  onChange={(e) =>
                    setWorkerDraft({ ...workerDraft, modelOverride: e.target.value })
                  }
                  placeholder="local-model"
                />
              </label>
              <label>
                Max steps
                <input
                  aria-label="Worker max steps"
                  type="number"
                  min={1}
                  max={32}
                  value={workerDraft.maxSteps}
                  onChange={(e) =>
                    setWorkerDraft({ ...workerDraft, maxSteps: e.target.value })
                  }
                />
              </label>
              <label>
                Brief
                <textarea
                  aria-label="Worker brief"
                  rows={4}
                  value={workerDraft.systemPrompt}
                  onChange={(e) =>
                    setWorkerDraft({ ...workerDraft, systemPrompt: e.target.value })
                  }
                  placeholder="Search docs, then report exact paths."
                />
              </label>
              <div className="recipes-actions">
                <button type="submit" disabled={saving} aria-label="Save worker">
                  {saving ? "Saving…" : "Save worker"}
                </button>
                {editingWorker && (
                  <button
                    type="button"
                    onClick={() => {
                      setWorkerDraft(emptyWorker);
                      setEditingWorker(null);
                    }}
                  >
                    Cancel
                  </button>
                )}
              </div>
            </form>
            <div className="recipes-list" aria-label="Workers">
              {workers.map((worker) => (
                <article key={worker.name} className="recipe-item">
                  <div>
                    <strong>
                      {worker.name}
                      {worker.builtin && <span className="recipe-badge">built-in</span>}
                    </strong>
                    <span>{worker.description || "No description"}</span>
                    <small>
                      {worker.allowedTools.length
                        ? `Tools: ${worker.allowedTools.join(", ")}`
                        : "Tools: all"}
                      {worker.modelOverride ? ` · Model: ${worker.modelOverride}` : ""} · Steps:{" "}
                      {worker.maxSteps}
                    </small>
                  </div>
                  {!worker.builtin && (
                    <div className="recipe-item-actions">
                      <button type="button" onClick={() => editWorker(worker)}>
                        Edit
                      </button>
                      <button type="button" onClick={() => void deleteWorker(worker.name)}>
                        Delete
                      </button>
                    </div>
                  )}
                </article>
              ))}
            </div>
          </div>
        )}
      </div>
    </details>
  );
}
