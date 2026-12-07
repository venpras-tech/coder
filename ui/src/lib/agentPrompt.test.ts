import { describe, expect, it } from "vitest";
import { AGENT_SYSTEM_PROMPT } from "./agentPrompt";
import { COMPACT_AGENT_SYSTEM_PROMPT, buildSystemPrompt } from "./agentPrepare";

describe("agent system prompt", () => {
  it("lets the model answer questions in plain text", () => {
    expect(AGENT_SYSTEM_PROMPT).toMatch(/answer directly when no action is needed/i);
    expect(AGENT_SYSTEM_PROMPT).toMatch(/plain-text answer is a complete final response/i);
    expect(AGENT_SYSTEM_PROMPT).toMatch(/never invent tool output/i);
  });

  it("does not force execution for every turn", () => {
    expect(AGENT_SYSTEM_PROMPT).not.toMatch(/Immediately output tool calls/i);
    expect(AGENT_SYSTEM_PROMPT).not.toMatch(/not a conversational assistant/i);
    expect(AGENT_SYSTEM_PROMPT).not.toMatch(/MUST use your tools/i);
    expect(AGENT_SYSTEM_PROMPT).not.toMatch(/Do not output text outside/i);
  });

  it("still documents the tool call format and runtime tool catalog", () => {
    expect(AGENT_SYSTEM_PROMPT).toContain("<execute_tool>");
    expect(AGENT_SYSTEM_PROMPT).toContain('"tool_name"');
    expect(AGENT_SYSTEM_PROMPT).toMatch(/tool registry\/schemas injected at runtime/i);
  });

  it("describes tool choice without hardcoding user phrases", () => {
    expect(AGENT_SYSTEM_PROMPT).toContain("## Tool use");
    expect(AGENT_SYSTEM_PROMPT).toMatch(/web_search\/web_extract for current external facts/i);
    expect(AGENT_SYSTEM_PROMPT).not.toMatch(/APPSC|syllabus/i);
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toMatch(/Choose a tool from its described capability/i);
  });

  it("disambiguates files-only listing from directory listing in the compact prompt", () => {
    // The full prompt defers to the runtime catalog, so only the compact prompt
    // (used when no catalog is injected) spells the tools out.
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toMatch(/call list_files; it searches recursively by default/i);
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toMatch(/Use list_dir for immediate entries/i);
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toMatch(/Flow when action is needed: list_files/);
  });

  it("does not invite the unregistered read_file tool", () => {
    expect(AGENT_SYSTEM_PROMPT).toMatch(/never invent tool names/i);
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toMatch(/no read_file tool/i);
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toContain("read_file_range");
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toContain("read_file_chars");
  });

  it("keeps Ask mode read-only while allowing direct answers", () => {
    const prompt = buildSystemPrompt("ask", 7_000_000_000);
    expect(prompt).toMatch(/READ-ONLY/);
    expect(prompt).toMatch(/answer directly in plain text/i);
  });

  it("uses a conversational compact prompt for small models", () => {
    expect(COMPACT_AGENT_SYSTEM_PROMPT).toMatch(/Answer questions in plain text/i);
    expect(COMPACT_AGENT_SYSTEM_PROMPT).not.toMatch(/Implement what they ask using real tools only/i);
  });
});
