/**
 * Composer attachments are the chat equivalent of Cursor/OpenCode file chips:
 * a compact placeholder lives next to the draft while the actual bytes are
 * handed to the agent turn at send time.
 *
 * Clipboard files from WebView2/Chromium usually expose only `File` (no disk
 * path), so text files are inlined and images are carried as data URLs. When a
 * native drag/drop supplies a path, it is forwarded too so the backend can
 * index the file with RAG and read it from disk.
 */

export type ComposerAttachmentKind = "image" | "file";

export interface ComposerAttachment {
  id: string;
  kind: ComposerAttachmentKind;
  /** Display name, e.g. `screenshot.png` or `notes.md`. */
  name: string;
  size?: number;
  mime?: string;
  /** Available for native file drops; clipboard files normally omit it. */
  path?: string;
  /** Base64 data URL for image attachments. */
  dataUrl?: string;
  /** Inlined UTF-8 content for text file attachments. */
  content?: string;
  /** True when bytes were read but cannot be represented in the prompt. */
  unsupported?: boolean;
}

/** Keep the chip row compact and the request payload bounded. */
export const MAX_COMPOSER_ATTACHMENTS = 8;
const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const MAX_TEXT_BYTES = 2 * 1024 * 1024;

const IMAGE_TYPES = new Set([
  "image/png",
  "image/jpeg",
  "image/jpg",
  "image/gif",
  "image/webp",
  "image/bmp",
]);
const IMAGE_EXT = /\.(png|jpe?g|gif|webp|bmp)$/i;
const TEXT_EXT =
  /(\.(txt|md|mdx|json|jsonc|ya?ml|toml|ini|cfg|conf|csv|log|sql|css|scss|less|html?|xml|svg|js|mjs|cjs|jsx|ts|tsx|py|pyi|rs|go|java|kt|kts|c|cc|cpp|h|hh|hpp|cs|php|rb|sh|bash|zsh|ps1|bat|cmd|vue|svelte|gradle|env|editorconfig)$|^(Makefile|Dockerfile|gitignore|env|README|LICENSE)$)/i;

function newId(): string {
  const c = globalThis.crypto;
  if (c && typeof c.randomUUID === "function") return c.randomUUID();
  return `att-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function displayName(file: File, image: boolean): string {
  const name = file.name?.trim();
  if (name) return name;
  return image ? "screenshot.png" : "pasted-file.txt";
}

function nativePath(file: File): string | undefined {
  const p = (file as File & { path?: unknown }).path;
  return typeof p === "string" && p.trim() ? p : undefined;
}

function humanSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Only raster images are forwarded as vision attachments. SVG is treated as
 *  text (it is markup), and exotic image formats are rejected by most models. */
export function isImageAttachmentFile(file: Pick<File, "name" | "type">): boolean {
  const mime = (file.type || "").trim().toLowerCase();
  if (mime.startsWith("image/")) return IMAGE_TYPES.has(mime);
  return IMAGE_EXT.test(file.name || "");
}

export function canReadAsText(file: Pick<File, "name" | "type">): boolean {
  const mime = (file.type || "").trim().toLowerCase();
  if (mime === "text/plain" || mime.startsWith("text/")) return true;
  if (mime === "application/json" || mime === "application/xml") return true;
  return TEXT_EXT.test(file.name || "");
}

function readDataUrl(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("Could not read the image."));
    reader.readAsDataURL(file);
  });
}

/** Convert one clipboard/drop `File` into a compact attachment placeholder. */
export async function readComposerAttachment(file: File): Promise<ComposerAttachment> {
  const image = isImageAttachmentFile(file);
  const name = displayName(file, image);
  const path = nativePath(file);
  const base = {
    id: newId(),
    name,
    size: file.size,
    mime: file.type || undefined,
    path,
  };

  if (image) {
    if (file.size > MAX_IMAGE_BYTES) {
      throw new Error(`Image ${name} is ${humanSize(file.size)}; the limit is ${humanSize(MAX_IMAGE_BYTES)}.`);
    }
    const dataUrl = await readDataUrl(file);
    if (!dataUrl.startsWith("data:")) throw new Error(`Could not read image ${name}.`);
    return { ...base, kind: "image", dataUrl };
  }

  if (file.size > MAX_TEXT_BYTES) {
    throw new Error(`File ${name} is ${humanSize(file.size)}; the text limit is ${humanSize(MAX_TEXT_BYTES)}.`);
  }
  if (!canReadAsText(file)) {
    return { ...base, kind: "file", unsupported: true };
  }
  const content = await file.text();
  return { ...base, kind: "file", content };
}

export async function readComposerAttachments(files: File[]): Promise<ComposerAttachment[]> {
  const settled = await Promise.allSettled(files.map((file) => readComposerAttachment(file)));
  const attachments: ComposerAttachment[] = [];
  const errors: string[] = [];
  for (const result of settled) {
    if (result.status === "fulfilled") attachments.push(result.value);
    else errors.push(result.reason instanceof Error ? result.reason.message : String(result.reason));
  }
  if (errors.length > 0) throw new Error(errors.join(" "));
  return attachments;
}

function attachmentKey(a: ComposerAttachment): string {
  return a.path ? `path:${a.path}` : `${a.kind}:${a.name}:${a.size ?? ""}`;
}

/** Deduplicate repeated pastes and cap the row at `MAX_COMPOSER_ATTACHMENTS`. */
export function mergeAttachments(
  existing: ComposerAttachment[],
  incoming: ComposerAttachment[],
): ComposerAttachment[] {
  const next = existing.slice();
  const seen = new Set(existing.map(attachmentKey));
  for (const item of incoming) {
    if (next.length >= MAX_COMPOSER_ATTACHMENTS) break;
    const key = attachmentKey(item);
    if (seen.has(key)) continue;
    seen.add(key);
    next.push(item);
  }
  return next;
}

export function attachmentPlaceholder(a: ComposerAttachment): string {
  const kind = a.kind === "image" ? "Image" : "File";
  return `[${kind}: ${a.name}]`;
}

/** Put compact placeholders in the prompt text itself, the way OpenCode shows
 *  attachments in the input: the model sees the names, the chips show state. */
export function withAttachmentPlaceholders(
  text: string,
  attachments: ComposerAttachment[],
): string {
  const tokens = attachments.map(attachmentPlaceholder);
  if (tokens.length === 0) return text.trim();
  const body = text.trim();
  return body ? `${body}\n${tokens.join(" ")}` : tokens.join(" ");
}

export function attachmentOnlyPrompt(attachments: ComposerAttachment[]): string {
  const hasImage = attachments.some((a) => a.kind === "image");
  const hasFile = attachments.some((a) => a.kind === "file");
  if (hasImage && hasFile) return "Please review the attached files and images.";
  if (hasImage) return "Please review the attached image.";
  return "Please review the attached file.";
}
