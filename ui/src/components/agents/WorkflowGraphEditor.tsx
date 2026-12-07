import { useRef, useState } from "react";
import {
  NODE_KINDS,
  addNode,
  connect,
  removeNode,
  type WorkflowGraph,
  type WorkflowNode,
  type WorkflowNodeKind,
  type WorkflowPort,
} from "../../lib/workflowGraph";

const NODE_WIDTH = 154;
const NODE_HEIGHT = 76;

interface Props {
  graph: WorkflowGraph;
  onChange: (graph: WorkflowGraph) => void;
  directive: string;
}

interface PendingConnection {
  from: string;
  port: WorkflowPort;
}

function portPoint(node: WorkflowNode, port: WorkflowPort): { x: number; y: number } {
  const ports = NODE_KINDS[node.kind].ports;
  if (port === "out") return { x: node.x + NODE_WIDTH, y: node.y + NODE_HEIGHT / 2 };
  const index = ports.indexOf(port);
  return {
    x: node.x + NODE_WIDTH,
    y: node.y + 20 + index * 26,
  };
}

function edgePath(
  graph: WorkflowGraph,
  fromId: string,
  toId: string,
  port: WorkflowPort,
): string | null {
  const from = graph.nodes.find((n) => n.id === fromId);
  const to = graph.nodes.find((n) => n.id === toId);
  if (!from || !to) return null;
  const a = portPoint(from, port);
  const b = { x: to.x, y: to.y + NODE_HEIGHT / 2 };
  const bend = Math.max(40, Math.abs(b.x - a.x) / 2);
  return `M ${a.x} ${a.y} C ${a.x + bend} ${a.y}, ${b.x - bend} ${b.y}, ${b.x} ${b.y}`;
}

function nodeSummary(node: WorkflowNode): string {
  switch (node.kind) {
    case "worker":
      return node.config.worker ? `worker: ${node.config.worker}` : "worker: (unset)";
    case "tool":
      return node.config.tool ? `tool: ${node.config.tool}` : "tool: (unset)";
    case "condition":
      return node.config.expression ? `if ${node.config.expression}` : "if (unset)";
    case "output":
      return node.config.format || "Report the result.";
    default:
      return node.config.instruction || NODE_KINDS[node.kind].description;
  }
}

/** Small dependency-free node canvas. Nodes are draggable by their header, and
 *  edges are made by clicking an output port then an input port. */
export default function WorkflowGraphEditor({ graph, onChange, directive }: Props) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pending, setPending] = useState<PendingConnection | null>(null);
  const dragRef = useRef<{
    id: string;
    startX: number;
    startY: number;
    x: number;
    y: number;
  } | null>(null);
  const selected = graph.nodes.find((n) => n.id === selectedId) ?? null;

  const updateNode = (id: string, patch: Partial<WorkflowNode>) => {
    onChange({
      ...graph,
      nodes: graph.nodes.map((n) => (n.id === id ? { ...n, ...patch } : n)),
    });
  };

  const updateConfig = (id: string, patch: Partial<WorkflowNode["config"]>) => {
    const node = graph.nodes.find((n) => n.id === id);
    if (!node) return;
    updateNode(id, { config: { ...node.config, ...patch } });
  };

  const onOutputClick = (node: WorkflowNode, port: WorkflowPort) => {
    setPending({ from: node.id, port });
    setSelectedId(node.id);
  };

  const onInputClick = (node: WorkflowNode) => {
    if (!pending) {
      setSelectedId(node.id);
      return;
    }
    onChange(connect(graph, pending.from, pending.port, node.id));
    setPending(null);
    setSelectedId(node.id);
  };

  return (
    <section className="wfg-editor" aria-label="Visual workflow graph">
      <div className="wfg-toolbar">
        <span className="wfg-toolbar-label">Add node:</span>
        {(Object.keys(NODE_KINDS) as WorkflowNodeKind[]).map((kind) => (
          <button
            key={kind}
            type="button"
            aria-label={`Add ${NODE_KINDS[kind].label} node`}
            onClick={() => {
              const node = addNode(
                graph,
                kind,
                80 + (graph.nodes.length % 4) * 40,
                180 + (graph.nodes.length % 3) * 24,
              );
              onChange(node);
              setSelectedId(node.nodes[node.nodes.length - 1].id);
            }}
          >
            + {NODE_KINDS[kind].label}
          </button>
        ))}
        {selected && (
          <button
            type="button"
            className="wfg-danger"
            aria-label="Delete selected node"
            onClick={() => {
              onChange(removeNode(graph, selected.id));
              setSelectedId(null);
            }}
          >
            Delete node
          </button>
        )}
        {pending && (
          <button
            type="button"
            aria-label="Cancel connection"
            onClick={() => setPending(null)}
          >
            Cancel connection
          </button>
        )}
      </div>

      <div className="wfg-canvas" aria-label="Workflow canvas">
        <svg className="wfg-edges" aria-hidden="true">
          {graph.edges.map((edge) => {
            const d = edgePath(graph, edge.from, edge.to, edge.port);
            if (!d) return null;
            return (
              <g key={edge.id}>
                <path className="wfg-edge" d={d} />
                <path
                  className="wfg-edge-hit"
                  d={d}
                  onClick={() => onChange({ ...graph, edges: graph.edges.filter((e) => e.id !== edge.id) })}
                />
              </g>
            );
          })}
        </svg>
        {graph.nodes.map((node) => (
          <div
            key={node.id}
            className={`wfg-node wfg-${node.kind}${selectedId === node.id ? " selected" : ""}`}
            style={{ left: node.x, top: node.y, width: NODE_WIDTH, height: NODE_HEIGHT }}
            onClick={() => setSelectedId(node.id)}
          >
            {node.kind !== "trigger" && (
              <button
                type="button"
                className="wfg-port wfg-input"
                aria-label={`Connect into ${node.title}`}
                title="Input — click after choosing an output"
                onClick={(e) => {
                  e.stopPropagation();
                  onInputClick(node);
                }}
              />
            )}
            <div
              className="wfg-node-header"
              onPointerDown={(e) => {
                e.currentTarget.setPointerCapture(e.pointerId);
                dragRef.current = {
                  id: node.id,
                  startX: e.clientX,
                  startY: e.clientY,
                  x: node.x,
                  y: node.y,
                };
              }}
              onPointerMove={(e) => {
                const drag = dragRef.current;
                if (!drag || drag.id !== node.id) return;
                onChange({
                  ...graph,
                  nodes: graph.nodes.map((n) =>
                    n.id === node.id
                      ? {
                          ...n,
                          x: Math.max(0, drag.x + e.clientX - drag.startX),
                          y: Math.max(0, drag.y + e.clientY - drag.startY),
                        }
                      : n,
                  ),
                });
              }}
              onPointerUp={() => {
                dragRef.current = null;
              }}
            >
              <span className="wfg-kind">{NODE_KINDS[node.kind].label}</span>
              <strong>{node.title}</strong>
            </div>
            <div className="wfg-node-body">{nodeSummary(node)}</div>
            {NODE_KINDS[node.kind].ports.map((port) => (
              <button
                key={port}
                type="button"
                className={`wfg-port wfg-output wfg-${port}`}
                aria-label={`Connect ${port} from ${node.title}`}
                title={`Output ${port} — click, then click a target node's input`}
                onClick={(e) => {
                  e.stopPropagation();
                  onOutputClick(node, port);
                }}
              />
            ))}
          </div>
        ))}
      </div>

      <div className="wfg-inspector">
        {selected ? (
          <>
            <div className="wfg-inspector-head">
              <strong>{NODE_KINDS[selected.kind].label} node</strong>
              <span>{NODE_KINDS[selected.kind].description}</span>
            </div>
            <label>
              Title
              <input
                aria-label="Node title"
                value={selected.title}
                onChange={(e) => updateNode(selected.id, { title: e.target.value })}
              />
            </label>
            {selected.kind === "worker" && (
              <label>
                Worker name
                <input
                  aria-label="Node worker"
                  value={selected.config.worker ?? ""}
                  onChange={(e) => updateConfig(selected.id, { worker: e.target.value })}
                  placeholder="review"
                />
              </label>
            )}
            {selected.kind === "tool" && (
              <label>
                Tool name
                <input
                  aria-label="Node tool"
                  value={selected.config.tool ?? ""}
                  onChange={(e) => updateConfig(selected.id, { tool: e.target.value })}
                  placeholder="run_tests"
                />
              </label>
            )}
            {selected.kind === "condition" && (
              <label>
                Condition
                <input
                  aria-label="Node condition"
                  value={selected.config.expression ?? ""}
                  onChange={(e) => updateConfig(selected.id, { expression: e.target.value })}
                  placeholder="all tests pass"
                />
              </label>
            )}
            <label>
              {selected.kind === "output" ? "Response format" : "Instruction"}
              <textarea
                aria-label="Node instruction"
                rows={3}
                value={
                  selected.kind === "output"
                    ? selected.config.format ?? ""
                    : selected.config.instruction ?? ""
                }
                onChange={(e) =>
                  updateConfig(
                    selected.id,
                    selected.kind === "output"
                      ? { format: e.target.value }
                      : { instruction: e.target.value },
                  )
                }
              />
            </label>
          </>
        ) : (
          <p className="wfg-hint">
            Click a node to edit it. Drag its header to move it; click an output dot then an input dot to connect nodes. Click a line to remove it.
          </p>
        )}
        <label>
          Generated directive (saved to the workflow Markdown)
          <textarea
            aria-label="Generated workflow directive"
            rows={5}
            readOnly
            value={directive}
          />
        </label>
      </div>
    </section>
  );
}
