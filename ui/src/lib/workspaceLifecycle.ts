import type { IndexStatus } from "./ipc";

export interface WorkspaceLifecycleDeps {
  setWorkspace: (path: string) => Promise<unknown>;
  startWatcher: (path: string) => Promise<unknown>;
  stopWatcher: () => Promise<unknown>;
  rebuildIndex: (path: string) => Promise<IndexStatus>;
  onIndexing?: (indexing: boolean) => void;
  onIndexStatus?: (status: IndexStatus) => void;
  onError?: (message: string, error: unknown) => void;
}

export async function activateWorkspace(
  path: string,
  deps: WorkspaceLifecycleDeps,
): Promise<IndexStatus | null> {
  const fail = (message: string, error: unknown) => deps.onError?.(message, error);
  deps.setWorkspace(path).catch((error) => fail("Failed to set the agent workspace", error));
  deps.startWatcher(path).catch((error) => fail("Failed to start the file watcher", error));
  deps.onIndexing?.(true);
  try {
    const status = await deps.rebuildIndex(path);
    deps.onIndexStatus?.(status);
    return status;
  } catch (error) {
    fail("Failed to rebuild the workspace index", error);
    return null;
  } finally {
    deps.onIndexing?.(false);
  }
}

export async function deactivateWorkspace(deps: WorkspaceLifecycleDeps): Promise<void> {
  try {
    await deps.stopWatcher();
  } catch (error) {
    deps.onError?.("Failed to stop the file watcher", error);
  }
}
