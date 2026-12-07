/**
 * Authoring model for the n8n-style workflow canvas.
 *
 * The graph is stored as `.ai/workflows/<name>.graph.json`; the Markdown file
 * keeps a compiled directive so the existing agent runtime needs no changes.
 * Execution is sequential: follow `out` edges, with `yes`/`no` branches on a
 * condition node.
 */

export type WorkflowNodeKind =
  | "trigger"
  | "prompt"
  | "worker"
  | "tool"
  | "condition"
  | "output";

export type WorkflowPort = "out" | "yes" | "no";

export interface WorkflowNodeConfig {
  instruction?: string;
  worker?: string;
  tool?: string;
  expression?: string;
  format?: string;
}

export interface WorkflowNode {
  id: string;
  kind: WorkflowNodeKind;
  title: string;
  config: WorkflowNodeConfig;
  x: number;
  y: number;
}

export interface WorkflowEdge {
  id: string;
  from: string;
  to: string;
  port: WorkflowPort;
}

export interface WorkflowGraph {
  version: 1;
  nodes: WorkflowNode[];
  edges: WorkflowEdge[];
}

export const NODE_KINDS: Record<
  WorkflowNodeKind,
  { label: string; description: string; ports: WorkflowPort[] }
> = {
  trigger: {
    label: "Start",
    description: "Entry point. Receives the user's goal.",
    ports: ["out"],
  },
  prompt: {
    label: "Instruction",
    description: "Ask the model to perform one instruction.",
    ports: ["out"],
  },
  worker: {
    label: "Worker",
    description: "Delegate a focused step to a named worker.",
    ports: ["out"],
  },
  tool: {
    label: "Tool",
    description: "Call an allowed tool with the given arguments.",
    ports: ["out"],
  },
  condition: {
    label: "Condition",
    description: "Branch on a yes/no check.",
    ports: ["yes", "no"],
  },
  output: {
    label: "Output",
    description: "Final response format.",
    ports: [],
  },
};

let counter = 0;
function newId(prefix: string): string {
  counter += 1;
  return `${prefix}-${Date.now().toString(36)}-${counter.toString(36)}`;
}

export function starterGraph(): WorkflowGraph {
  const start: WorkflowNode = {
    id: "start",
    kind: "trigger",
    title: "Start",
    config: { instruction: "Use the user's goal as the input for this workflow." },
    x: 32,
    y: 72,
  };
  const output: WorkflowNode = {
    id: "output",
    kind: "output",
    title: "Report",
    config: { format: "Summarise what was done and any verification results." },
    x: 352,
    y: 72,
  };
  return {
    version: 1,
    nodes: [start, output],
    edges: [{ id: "start-to-output", from: start.id, to: output.id, port: "out" }],
  };
}

export function addNode(graph: WorkflowGraph, kind: WorkflowNodeKind, x = 160, y = 180): WorkflowGraph {
  const node: WorkflowNode = {
    id: newId(kind),
    kind,
    title: NODE_KINDS[kind].label,
    config: {},
    x,
    y,
  };
  return { ...graph, nodes: [...graph.nodes, node] };
}

export function connect(
  graph: WorkflowGraph,
  from: string,
  port: WorkflowPort,
  to: string,
): WorkflowGraph {
  if (from === to) return graph;
  if (!graph.nodes.some((n) => n.id === from) || !graph.nodes.some((n) => n.id === to)) {
    return graph;
  }
  if (!NODE_KINDS[graph.nodes.find((n) => n.id === from)!.kind].ports.includes(port)) {
    return graph;
  }
  // A port drives exactly one next node, just like n8n. Reconnecting replaces
  // the old edge instead of fanning out to two paths.
  const edges = graph.edges.filter((e) => !(e.from === from && e.port === port));
  return {
    ...graph,
    edges: [...edges, { id: newId("edge"), from, to, port }],
  };
}

export function removeNode(graph: WorkflowGraph, id: string): WorkflowGraph {
  return {
    ...graph,
    nodes: graph.nodes.filter((n) => n.id !== id),
    edges: graph.edges.filter((e) => e.from !== id && e.to !== id),
  };
}

export function validateGraph(graph: WorkflowGraph): string[] {
  const errors: string[] = [];
  if (graph.nodes.length === 0) return ["Add at least one node."];
  if (!graph.nodes.some((n) => n.kind === "trigger")) {
    errors.push("Add a Start node.");
  }
  if (!graph.nodes.some((n) => n.kind === "output")) {
    errors.push("Add an Output node.");
  }
  const ids = new Set(graph.nodes.map((n) => n.id));
  for (const edge of graph.edges) {
    if (!ids.has(edge.from) || !ids.has(edge.to)) {
      errors.push(`Connection ${edge.id} points at a missing node.`);
    }
  }
  for (const node of graph.nodes) {
    if (node.kind !== "trigger" && !graph.edges.some((e) => e.to === node.id)) {
      errors.push(`"${node.title}" is not connected from any node.`);
    }
    if (node.kind === "tool" && !node.config.tool?.trim()) {
      errors.push(`"${node.title}" needs a tool name.`);
    }
    if (node.kind === "worker" && !node.config.worker?.trim()) {
      errors.push(`"${node.title}" needs a worker name.`);
    }
    if (node.kind === "condition" && !node.config.expression?.trim()) {
      errors.push(`"${node.title}" needs a condition expression.`);
    }
    if (node.kind === "output" && !node.config.format?.trim()) {
      errors.push(`"${node.title}" needs a response format.`);
    }
  }
  return errors;
}

function describeNode(node: WorkflowNode, next: (port: WorkflowPort) => string): string {
  const instruction = node.config.instruction?.trim();
  switch (node.kind) {
    case "trigger":
      return `START — ${node.title}: ${instruction || "Use the user's goal."}`;
    case "prompt":
      return `INSTRUCTION — ${node.title}: ${instruction || "Describe what to do at this step."}`;
    case "worker":
      return `WORKER \`${node.config.worker?.trim() || "worker"}\` — ${node.title}: ${
        instruction || "Delegate this focused step."
      }`;
    case "tool":
      return `TOOL \`${node.config.tool?.trim() || "tool"}\` — ${node.title}: ${
        instruction || "Call this tool with the described arguments."
      }`;
    case "condition":
      return `CONDITION — ${node.title}: if ${node.config.expression?.trim() || "the check succeeds"}, follow YES to ${next(
        "yes",
      )}, otherwise NO to ${next("no")}.`;
    case "output":
      return `FINAL OUTPUT — ${node.title}: ${
        node.config.format?.trim() || instruction || "Report the result."
      }`;
  }
}

/** Compile the canvas into the directive pinned by the existing workflow runtime. */
export function compileGraph(graph: WorkflowGraph): string {
  const lines = [
    "Execute the following workflow graph. Follow the connections in order; do not skip a step.",
  ];
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const visited = new Set<string>();
  let step = 0;

  const targetLabel = (id: string): string => {
    const node = byId.get(id);
    return node ? `"${node.title}"` : "the end of the workflow";
  };

  const walk = (id: string, depth: number): void => {
    if (visited.has(id)) return;
    const node = byId.get(id);
    if (!node) return;
    visited.add(id);
    step += 1;
    const indent = "  ".repeat(depth);
    const next = (port: WorkflowPort): string => {
      const edge = graph.edges.find((e) => e.from === id && e.port === port);
      return edge ? targetLabel(edge.to) : "the end of the workflow";
    };
    lines.push(`${indent}${step}. ${describeNode(node, next)}`);
    const ports = NODE_KINDS[node.kind].ports;
    if (node.kind === "condition") {
      for (const port of ports) {
        const edge = graph.edges.find((e) => e.from === id && e.port === port);
        lines.push(`${indent}  ${port.toUpperCase()} path:`);
        if (edge) walk(edge.to, depth + 2);
        else lines.push(`${indent}    End of workflow.`);
      }
      return;
    }
    const edge = ports.includes("out")
      ? graph.edges.find((e) => e.from === id && e.port === "out")
      : undefined;
    if (edge) walk(edge.to, depth);
  };

  const start =
    graph.nodes.find((n) => n.kind === "trigger") ??
    graph.nodes.find(
      (n) => !graph.edges.some((e) => e.to === n.id),
    ) ??
    graph.nodes[0];
  walk(start.id, 0);

  // Nodes only reachable through a branch may not have been walked yet; append
  // them so every authored step is represented in the directive.
  for (const node of graph.nodes) {
    if (!visited.has(node.id)) walk(node.id, 0);
  }
  return lines.join("\n");
}

export function parseGraph(text: string | null | undefined): WorkflowGraph | null {
  if (!text) return null;
  try {
    const value = JSON.parse(text) as Partial<WorkflowGraph>;
    if (value.version !== 1 || !Array.isArray(value.nodes) || !Array.isArray(value.edges)) {
      return null;
    }
    return value as WorkflowGraph;
  } catch {
    return null;
  }
}
