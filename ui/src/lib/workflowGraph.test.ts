import { describe, expect, it } from "vitest";
import {
  addNode,
  compileGraph,
  connect,
  parseGraph,
  removeNode,
  starterGraph,
  validateGraph,
} from "./workflowGraph";

describe("workflow graph", () => {
  it("starts with a connected Start → Output graph", () => {
    const graph = starterGraph();
    expect(validateGraph(graph)).toEqual([]);
    expect(compileGraph(graph)).toContain("FINAL OUTPUT");
  });

  it("replaces an existing edge from the same port", () => {
    let graph = starterGraph();
    graph = addNode(graph, "worker", 160, 200);
    const worker = graph.nodes[graph.nodes.length - 1];
    graph = connect(graph, "start", "out", worker.id);
    expect(graph.edges.filter((e) => e.from === "start" && e.port === "out")).toHaveLength(1);
    expect(graph.edges[0].to).toBe(worker.id);
  });

  it("reports unwired and misconfigured nodes", () => {
    let graph = starterGraph();
    graph = addNode(graph, "tool", 160, 200);
    const tool = graph.nodes[graph.nodes.length - 1];
    const errors = validateGraph(graph);
    expect(errors).toContain(`"${tool.title}" is not connected from any node.`);
    expect(errors).toContain(`"${tool.title}" needs a tool name.`);
  });

  it("drops edges when a node is removed", () => {
    const graph = removeNode(starterGraph(), "output");
    expect(graph.nodes.some((n) => n.id === "output")).toBe(false);
    expect(graph.edges.some((e) => e.to === "output")).toBe(false);
  });

  it("compiles condition branches by name", () => {
    let graph = starterGraph();
    graph = addNode(graph, "condition", 160, 200);
    const condition = graph.nodes[graph.nodes.length - 1];
    condition.config.expression = "tests pass";
    graph = connect(graph, "start", "out", condition.id);
    graph = connect(graph, condition.id, "yes", "output");
    const directive = compileGraph(graph);
    expect(directive).toContain("CONDITION");
    expect(directive).toContain("YES to \"Report\"");
    expect(directive).toContain("NO path");
  });

  it("round-trips through JSON", () => {
    const graph = starterGraph();
    expect(parseGraph(JSON.stringify(graph))).toEqual(graph);
    expect(parseGraph("not json")).toBeNull();
  });
});
