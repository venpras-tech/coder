export interface TabCloseResult {
  tabs: string[];
  activePath: string | null;
}

/** Return the same Set when nothing changes so React can bail out of a re-render. */
export function withDirtyPath(
  paths: Set<string>,
  path: string | null,
  dirty: boolean,
): Set<string> {
  if (!path || paths.has(path) === dirty) return paths;
  const next = new Set(paths);
  if (dirty) next.add(path);
  else next.delete(path);
  return next;
}

/**
 * Compute the tab list and active tab after closing one or more tabs.
 * Keeps the tab nearest the closed one active, like an editor tab strip.
 */
export function closeTabPaths(
  tabs: string[],
  activePath: string | null,
  closingPaths: string[],
): TabCloseResult {
  if (closingPaths.length === 0) return { tabs, activePath };
  const closing = new Set(closingPaths);
  const next = tabs.filter((p) => !closing.has(p));
  if (!activePath || !closing.has(activePath)) return { tabs: next, activePath };

  const idx = tabs.indexOf(activePath);
  const fallback = next[Math.min(idx, next.length - 1)] ?? next[next.length - 1] ?? null;
  return { tabs: next, activePath: fallback };
}
