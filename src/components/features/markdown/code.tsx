import React, { useMemo } from "react";
import { ExtraProps } from "react-markdown";
import { CopyableContentWrapper } from "#/components/shared/buttons/copyable-content-wrapper";
import { useColorTheme } from "#/hooks/use-color-theme";
import { getSyntaxHighlighterTheme } from "#/themes/syntax-highlighter-themes";
import { cn } from "#/utils/utils";
import { MermaidDiagram } from "./mermaid-diagram";
import {
  SyntaxHighlighter,
  exceedsSyntaxHighlightBudget,
} from "./syntax-highlighter";

// See https://github.com/remarkjs/react-markdown?tab=readme-ov-file#use-custom-components-syntax-highlight

/**
 * Component to render code blocks in markdown.
 *
 * Named `Code` rather than lowercase like its sibling markdown components
 * because it calls a hook (`useColorTheme`), and `react-hooks/rules-of-hooks`
 * only treats capitalized functions as components. It is exported as `code`
 * so the `components` map in markdown-renderer reads like the others.
 */
function CodeComponent({
  children,
  className,
}: React.ClassAttributes<HTMLElement> &
  React.HTMLAttributes<HTMLElement> &
  ExtraProps) {
  const colorTheme = useColorTheme();
  const match = /language-(\w+)/.exec(className || ""); // get the language
  const language = match?.[1];
  const codeString = String(children).replace(/\n$/, "");

  const shouldHighlight = useMemo(
    () => Boolean(language) && !exceedsSyntaxHighlightBudget(codeString),
    [language, codeString],
  );

  const highlighted = useMemo(() => {
    if (!language) {
      return null;
    }
    if (!shouldHighlight) {
      return (
        <CopyableContentWrapper text={codeString}>
          <pre className="bg-surface-raised text-foreground border border-surface-raised rounded p-code-block overflow-auto">
            <code className={className}>{codeString}</code>
          </pre>
        </CopyableContentWrapper>
      );
    }
    return (
      <CopyableContentWrapper text={codeString}>
        <SyntaxHighlighter
          className="rounded-lg"
          style={getSyntaxHighlighterTheme(colorTheme)}
          language={language}
          PreTag="div"
        >
          {codeString}
        </SyntaxHighlighter>
      </CopyableContentWrapper>
    );
  }, [language, shouldHighlight, codeString, className, colorTheme]);

  if (!language) {
    const isMultiline = String(children).includes("\n");

    if (!isMultiline) {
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

  if (language === "mermaid") {
    return <MermaidDiagram source={codeString} fallback={highlighted} />;
  }

  return highlighted;
}

const Code = React.memo(CodeComponent);
Code.displayName = "Code";

export { Code as code };
