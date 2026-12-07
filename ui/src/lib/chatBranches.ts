export interface TurnBranch {
  id: string;
  content: string;
  createdAt: number;
}

const store = new Map<string, TurnBranch[]>();
const branchIndex = new Map<string, number>();

function key(chatId: string, userTurnId: string) {
  return `${chatId}::${userTurnId}`;
}

export function saveBranch(chatId: string, userTurnId: string, assistantContent: string) {
  if (!chatId || !userTurnId || !assistantContent.trim()) return;
  const k = key(chatId, userTurnId);
  const list = store.get(k) ?? [];
  if (list.some((b) => b.content === assistantContent)) return;
  list.push({
    id: `br-${Date.now()}-${list.length}`,
    content: assistantContent,
    createdAt: Date.now(),
  });
  store.set(k, list.slice(-8));
  branchIndex.set(k, list.length - 1);
}

export function branchesFor(chatId: string, userTurnId: string): TurnBranch[] {
  return store.get(key(chatId, userTurnId)) ?? [];
}

export function branchCount(chatId: string, userTurnId: string): number {
  return branchesFor(chatId, userTurnId).length;
}

export function cycleBranchContent(
  chatId: string,
  userTurnId: string,
  currentContent: string,
): { content: string; index: number; total: number } | null {
  const k = key(chatId, userTurnId);
  const list = branchesFor(chatId, userTurnId);
  if (list.length === 0) return null;
  const all = [...list.map((b) => b.content), currentContent.trim()].filter(Boolean);
  const unique = [...new Set(all)];
  if (unique.length <= 1) return null;
  const prev = branchIndex.get(k) ?? unique.length - 1;
  const next = (prev + 1) % unique.length;
  branchIndex.set(k, next);
  return { content: unique[next]!, index: next, total: unique.length };
}
