import React from "react";
import { ExtraProps } from "react-markdown";
import { CopyableContentWrapper } from "#/components/shared/buttons/copyable-content-wrapper";
import { cn } from "#/utils/utils";
import { MermaidDiagram } from "./mermaid-diagram";
import { ThemedSyntaxHighlighter } from "./themed-syntax-highlighter";

// See https://github.com/remarkjs/react-markdown?tab=readme-ov-file#use-custom-components-syntax-highlight

/**
 * Component to render code blocks in markdown.
 *
 * Named `Code` rather than lowercase like its sibling markdown components
 * because it calls a hook (`useColorTheme`), and `react-hooks/rules-of-hooks`
 * only treats capitalized functions as components. It is exported as `code`
 * so the `components` map in markdown-renderer reads like the others.
 */
function Code({
  children,
  className,
  isBlock = false,
}: React.ClassAttributes<HTMLElement> &
  React.HTMLAttributes<HTMLElement> &
  ExtraProps & { isBlock?: boolean }) {
  const match = /language-(\w+)/.exec(className || ""); // get the language
  const codeString = String(children).replace(/\n$/, "");

  if (!match) {
    const isMultiline = String(children).includes("\n");

    if (!isBlock && !isMultiline) {
      return (
        <code
          className={cn(
            className,
            "bg-surface-raised text-foreground border border-surface-raised rounded px-code-inline-x py-code-inline-y",
          )}
        >
          {children}
        </code>
      );
    }

    return (
      <CopyableContentWrapper text={codeString}>
        <pre className="bg-surface-raised text-foreground border border-surface-raised rounded p-code-block overflow-auto">
          <code className={className}>{codeString}</code>
        </pre>
      </CopyableContentWrapper>
    );
  }

  const highlighted = (
    <CopyableContentWrapper text={codeString}>
      <ThemedSyntaxHighlighter
        className="rounded-lg"
        language={match?.[1]}
        PreTag="div"
      >
        {codeString}
      </ThemedSyntaxHighlighter>
    </CopyableContentWrapper>
  );

  if (match[1] === "mermaid") {
    return <MermaidDiagram source={codeString} fallback={highlighted} />;
  }

  return highlighted;
}

export { Code as code };
