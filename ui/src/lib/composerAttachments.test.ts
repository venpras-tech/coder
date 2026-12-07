import { describe, it, expect } from "vitest";
import {
  MAX_COMPOSER_ATTACHMENTS,
  attachmentOnlyPrompt,
  canReadAsText,
  isImageAttachmentFile,
  mergeAttachments,
  withAttachmentPlaceholders,
  type ComposerAttachment,
} from "./composerAttachments";
import { buildContext } from "./contextSections";
import { defaultContextState, type ContextState } from "../context/types";

function fileAttachment(name: string, content = "hello"): ComposerAttachment {
  return { id: name, kind: "file", name, content };
}

function imageAttachment(name: string): ComposerAttachment {
  return {
    id: name,
    kind: "image",
    name,
    dataUrl: `data:image/png;base64,${name}`,
  };
}

describe("withAttachmentPlaceholders", () => {
  it("adds compact tokens after the typed prompt", () => {
    expect(
      withAttachmentPlaceholders("Review this", [
        fileAttachment("notes.md"),
        imageAttachment("shot.png"),
      ]),
    ).toBe("Review this\n[File: notes.md] [Image: shot.png]");
  });

  it("uses only tokens when the draft is empty", () => {
    expect(withAttachmentPlaceholders("  ", [imageAttachment("shot.png")])).toBe(
      "[Image: shot.png]",
    );
  });

  it("leaves a plain prompt unchanged", () => {
    expect(withAttachmentPlaceholders("  hello  ", [])).toBe("hello");
  });
});

describe("attachmentOnlyPrompt", () => {
  it("describes mixed attachments", () => {
    expect(attachmentOnlyPrompt([fileAttachment("a.ts"), imageAttachment("b.png")])).toBe(
      "Please review the attached files and images.",
    );
  });

  it("describes a lone image", () => {
    expect(attachmentOnlyPrompt([imageAttachment("b.png")])).toBe(
      "Please review the attached image.",
    );
  });
});

describe("mergeAttachments", () => {
  it("deduplicates by name/size and caps the row", () => {
    const first = fileAttachment("a.ts");
    const duplicate = { ...fileAttachment("a.ts"), id: "other-id" };
    expect(mergeAttachments([first], [duplicate])).toEqual([first]);

    const many = Array.from({ length: MAX_COMPOSER_ATTACHMENTS + 3 }, (_, i) =>
      fileAttachment(`${i}.ts`),
    );
    expect(mergeAttachments([], many)).toHaveLength(MAX_COMPOSER_ATTACHMENTS);
  });

  it("deduplicates native paths", () => {
    const a: ComposerAttachment = { ...fileAttachment("a.ts"), path: "D:\\repo\\a.ts" };
    const b: ComposerAttachment = { ...fileAttachment("renamed.ts"), path: a.path };
    expect(mergeAttachments([a], [b])).toEqual([a]);
  });
});

describe("attachment file classification", () => {
  it("recognizes screenshot/image files", () => {
    expect(isImageAttachmentFile({ name: "Clipboard Image.png", type: "image/png" })).toBe(true);
    expect(isImageAttachmentFile({ name: "photo.webp", type: "" })).toBe(true);
    expect(isImageAttachmentFile({ name: "diagram.svg", type: "image/svg+xml" })).toBe(false);
  });

  it("recognizes common text files but not binaries", () => {
    expect(canReadAsText({ name: "main.tsx", type: "" })).toBe(true);
    expect(canReadAsText({ name: "README", type: "" })).toBe(true);
    expect(canReadAsText({ name: "archive.zip", type: "application/zip" })).toBe(false);
  });
});

describe("buildContext with composer attachments", () => {
  const base = {
    contextPaths: [],
    contextState: defaultContextState as ContextState,
    projectPath: "",
    activeFile: null,
  };

  it("inlines file text and forwards image data URLs", async () => {
    const result = await buildContext({
      ...base,
      attachments: [
        { ...fileAttachment("notes.md"), content: "seeded text" },
        imageAttachment("shot.png"),
      ],
    });
    expect(result.buffer).toContain("### Attached file: notes.md");
    expect(result.buffer).toContain("seeded text");
    expect(result.images).toEqual([
      { dataUrl: "data:image/png;base64,shot.png" },
    ]);
  });

  it("reports attachments whose bytes are not text", async () => {
    const result = await buildContext({
      ...base,
      attachments: [{ id: "bin", kind: "file", name: "data.bin", unsupported: true }],
    });
    expect(result.buffer).toBe("");
    expect(result.promptSections.join("\n")).toContain("data.bin");
    expect(result.promptSections.join("\n")).toContain("could not be read as text");
  });
});
