import { describe, expect, it, vi } from "vitest";
import { activateWorkspace, deactivateWorkspace } from "./workspaceLifecycle";
import type { IndexStatus } from "./ipc";

const status: IndexStatus = {
  indexedFiles: 3,
  totalChars: 120,
  workspace: "D:/ws",
  lastBuilt: "now",
};

function deps() {
  return {
    setWorkspace: vi.fn(async () => undefined),
    startWatcher: vi.fn(async () => undefined),
    stopWatcher: vi.fn(async () => undefined),
    rebuildIndex: vi.fn(async () => status),
    setSystemPrompt: vi.fn(async () => undefined),
    onIndexing: vi.fn(),
    onIndexStatus: vi.fn(),
    onError: vi.fn(),
  };
}

describe("workspace lifecycle", () => {
  it("opens the workspace, starts watching, and rebuilds the index in order", async () => {
    const d = deps();
    const result = await activateWorkspace("D:/ws", d);

    expect(result).toEqual(status);
    expect(d.setWorkspace).toHaveBeenCalledWith("D:/ws");
    expect(d.startWatcher).toHaveBeenCalledWith("D:/ws");
    expect(d.rebuildIndex).toHaveBeenCalledWith("D:/ws");
    expect(d.setSystemPrompt).not.toHaveBeenCalled();
    expect(d.onIndexing.mock.calls).toEqual([[true], [false]]);
    expect(d.onIndexStatus).toHaveBeenCalledWith(status);
    expect(d.onError).not.toHaveBeenCalled();
  });

  it("clears the watcher when the workspace is closed", async () => {
    const d = deps();
    await deactivateWorkspace(d);
    expect(d.stopWatcher).toHaveBeenCalledTimes(1);
    expect(d.setWorkspace).not.toHaveBeenCalled();
  });

  it("surfaces a failed rebuild and still clears the indexing flag", async () => {
    const d = deps();
    d.rebuildIndex.mockRejectedValueOnce(new Error("boom"));
    const result = await activateWorkspace("D:/ws", d);

    expect(result).toBeNull();
    expect(d.onError).toHaveBeenCalledWith(
      "Failed to rebuild the workspace index",
      expect.any(Error),
    );
    expect(d.onIndexing.mock.calls).toEqual([[true], [false]]);
  });
});
