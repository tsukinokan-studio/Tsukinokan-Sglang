import { useState } from "react";
import { Check, Copy } from "lucide-react";

export function CodeBlock({
  text,
  title,
  badge,
  copyLabel,
  copiedLabel,
  compact = false,
}: {
  text: string;
  title: string;
  badge?: string;
  copyLabel: string;
  copiedLabel: string;
  compact?: boolean;
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard failures in restricted preview contexts.
    }
  };

  return (
    <div className={compact ? "code-block code-block--compact" : "code-block"}>
      <div className="command-header">
        <div className="command-title-wrap">
          <span className="command-title">{title}</span>
          {badge && <span className="command-badge">{badge}</span>}
        </div>
        <button type="button" className="copy-btn" onClick={handleCopy}>
          {copied ? <Check size={13} /> : <Copy size={13} />}
          {copied ? copiedLabel : copyLabel}
        </button>
      </div>
      <pre className="command-box">
        <code>{text}</code>
      </pre>
    </div>
  );
}
