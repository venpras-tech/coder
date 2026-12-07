import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

function normalizeMathDelimiters(text: string): string {
  // Render LaTeX-ish delimiters as readable markdown when math plugins are unavailable.
  // Block math: $$ ... $$
  let out = text.replace(/\$\$([\s\S]+?)\$\$/g, (_m, expr: string) => {
    const trimmed = expr.trim();
    if (!trimmed) return _m;
    return `\n\`\`\`math\n${trimmed}\n\`\`\`\n`;
  });
  // Inline math: $x$ (avoid currency like $5 and $$ blocks already handled)
  out = out.replace(/(^|[^$\\])\$([^\n$]+?)\$(?!\$)/g, (m, pre: string, expr: string) => {
    const trimmed = expr.trim();
    // Heuristic: skip likely currency/price fragments.
    if (!trimmed || /^\d+(?:[.,]\d+)?$/.test(trimmed)) return m;
    return `${pre}\`${trimmed}\``;
  });
  return out;
}

function collapseRepeatedTail(text: string): string {
  // Some models degenerate and repeat the same sentence/paragraph many times.
  // Collapse obvious consecutive duplicates to keep the transcript readable.
  if (text.includes("```")) return text; // avoid mangling fenced code blocks
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const out: string[] = [];
  for (const line of lines) {
    const prev = out[out.length - 1];
    if (prev !== undefined && prev.trim() !== "" && prev.trim() === line.trim()) {
      // skip consecutive exact duplicate
      continue;
    }
    out.push(line);
  }
  // Also collapse repeated trailing paragraph blocks.
  const joined = out.join("\n").trimEnd();
  const parts = joined.split(/\n{2,}/);
  if (parts.length >= 3) {
    const last = parts[parts.length - 1].trim();
    let count = 0;
    for (let i = parts.length - 1; i >= 0; i--) {
      if (parts[i].trim() === last) count++;
      else break;
    }
    if (count >= 3 && last.length > 20) {
      const kept = parts.slice(0, parts.length - count + 1);
      return `${kept.join("\n\n")}\n\n*[Repeated text collapsed]*`;
    }
  }
  return joined;
}

/**
 * Renders Markdown with GFM support (tables, strikethrough, task lists).
 * Used in assistant chat turns so code blocks, headers, and lists render properly.
 */
export default function MarkdownRenderer({ content }: { content: string }) {
  const normalized = collapseRepeatedTail(normalizeMathDelimiters(content));
  return (
    <Markdown
      remarkPlugins={[remarkGfm]}
      components={{
        pre({ children }) {
          return (
            <pre className="overflow-x-auto rounded bg-zinc-100 p-2 text-[11.5px] leading-snug">
              {children}
            </pre>
          );
        },
        code({ className, children, ...props }) {
          const isBlock = className?.startsWith("language-");
          if (isBlock) {
            return (
              <code className={className} {...props}>
                {children}
              </code>
            );
          }
          return (
            <code
              className="rounded bg-zinc-100 px-1 py-0.5 text-[11.5px]"
              {...props}
            >
              {children}
            </code>
          );
        },
        table({ children }) {
          return (
            <div className="overflow-x-auto">
              <table className="border-collapse border border-zinc-300 text-[11.5px]">
                {children}
              </table>
            </div>
          );
        },
        th({ children }) {
          return (
            <th className="border border-zinc-300 bg-zinc-100 px-2 py-1 text-left font-semibold">
              {children}
            </th>
          );
        },
        td({ children }) {
          return (
            <td className="border border-zinc-300 px-2 py-1">{children}</td>
          );
        },
        ul({ children }) {
          return <ul className="list-disc pl-4">{children}</ul>;
        },
        ol({ children }) {
          return <ol className="list-decimal pl-4">{children}</ol>;
        },
        h1({ children }) {
          return <h1 className="mt-3 mb-1 text-lg font-bold">{children}</h1>;
        },
        h2({ children }) {
          return <h2 className="mt-2 mb-1 text-base font-bold">{children}</h2>;
        },
        h3({ children }) {
          return <h3 className="mt-2 mb-1 text-sm font-semibold">{children}</h3>;
        },
        blockquote({ children }) {
          return (
            <blockquote className="border-l-2 border-zinc-300 pl-2 text-zinc-500 italic">
              {children}
            </blockquote>
          );
        },
        a({ href, children }) {
          return (
            <a
              href={href}
              target="_blank"
              rel="noopener noreferrer"
              className="text-accent underline hover:text-accent/80"
            >
              {children}
            </a>
          );
        },
        hr() {
          return <hr className="my-2 border-zinc-200" />;
        },
      }}
    >
      {normalized}
    </Markdown>
  );
}
