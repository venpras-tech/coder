import React from "react";
import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import AgentStageIndicator from "./AgentStageIndicator";

describe("AgentStageIndicator", () => {
  it("shows elapsed time as hh:mm:ss", () => {
    const html = renderToString(
      <AgentStageIndicator
        stage={{
          stage: "thinking",
          label: "Thinking…",
          since: Date.now() - 538_000,
          steps: 0,
        }}
      />,
    );
    expect(html).toContain("Thinking…");
    expect(html).toContain("00:08:58");
  });
});
