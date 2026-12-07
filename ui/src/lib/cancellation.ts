/** Transcript footnote shown when the user presses Stop. Kept pure so the
 *  immediate `agent://aborted` event and the later cancelled `inference-done`
 *  cannot stack two notes on the same turn. */
const CANCELLED_NOTE = "*User cancelled.*";

export function appendCancelledNote(content: string | undefined | null): string {
  const text = content ?? "";
  if (text.includes(CANCELLED_NOTE)) return text;
  return text ? `${text}\n\n${CANCELLED_NOTE}` : CANCELLED_NOTE;
}

export function isCancelledDone(done: {
  stopReason?: string;
  outcome?: string;
}): boolean {
  return done.stopReason === "cancelled" || done.outcome === "interrupted";
}
