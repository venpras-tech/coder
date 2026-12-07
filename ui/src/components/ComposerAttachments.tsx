import type { ComposerAttachment } from "../lib/composerAttachments";
import "./ComposerAttachments.css";

interface ComposerAttachmentsProps {
  attachments: ComposerAttachment[];
  error?: string | null;
  onRemove: (id: string) => void;
}

/** OpenCode/Cursor-style compact placeholders shown beside the draft. Each
 *  chip carries the same `[File: …]` / `[Image: …]` label that is appended to
 *  the prompt, so what the model sees matches what the user sees. */
export default function ComposerAttachments({
  attachments,
  error,
  onRemove,
}: ComposerAttachmentsProps) {
  if (attachments.length === 0 && !error) return null;

  return (
    <div className="composer-attachments" role="group" aria-label="Chat attachments">
      {attachments.map((attachment, index) => (
        <span
          key={attachment.id}
          className={`composer-attachment${attachment.unsupported ? " unsupported" : ""}`}
          title={
            attachment.unsupported
              ? `${attachment.name} — binary file, contents not included`
              : `${attachment.name}${attachment.path ? `\n${attachment.path}` : ""}`
          }
        >
          <span className="composer-attachment-index" aria-hidden="true">
            {index + 1}
          </span>
          {attachment.kind === "image" && attachment.dataUrl ? (
            <img className="composer-attachment-thumb" src={attachment.dataUrl} alt="" />
          ) : (
            <span className="composer-attachment-icon" aria-hidden="true">
              {attachment.kind === "image" ? "▧" : "⌗"}
            </span>
          )}
          <span className="composer-attachment-name">
            {attachment.kind === "image" ? "Image" : "File"}: {attachment.name}
          </span>
          <button
            type="button"
            className="composer-attachment-remove"
            onClick={() => onRemove(attachment.id)}
            aria-label={`Remove ${attachment.name}`}
            title="Remove attachment"
          >
            ×
          </button>
        </span>
      ))}
      {error && (
        <span className="composer-attachments-error" role="alert">
          {error}
        </span>
      )}
    </div>
  );
}
