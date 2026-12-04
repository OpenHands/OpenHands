import React, { useMemo } from "react";
import {
  SyntaxHighlighter,
  exceedsSyntaxHighlightBudget,
} from "#/components/features/markdown/syntax-highlighter";
import { useColorTheme } from "#/hooks/use-color-theme";
import { getSyntaxHighlighterTheme } from "#/themes/syntax-highlighter-themes";
import { getPrismLanguageForFile } from "#/utils/file-language";

interface HighlightedSourceViewProps {
  path: string;
  text: string;
  mimeType?: string;
}

// Hoisted renderer-library style props so memoized renders never allocate
// fresh config objects for SyntaxHighlighter.
const HIGHLIGHTER_CUSTOM_STYLE: React.CSSProperties = {
  margin: 0,
  padding: "1rem",
  background: "transparent",
  fontSize: "0.75rem",
  lineHeight: "1.25rem",
  minHeight: "100%",
};

const HIGHLIGHTER_CODE_TAG_PROPS = {
  style: { background: "transparent", fontFamily: "inherit" },
} as const;

const HIGHLIGHTER_LINE_NUMBER_STYLE: React.CSSProperties = {
  color: "var(--oh-border)",
  minWidth: "2.5em",
  paddingRight: "1em",
  userSelect: "none",
};

/**
 * Renders the raw bytes of a workspace text file with Prism syntax
 * highlighting. Used both in:
 *   - Rich mode for actual source files (.ts, .py, .yaml, …) — there is
 *     no "rich" rendering of source code, so highlighted source IS the
 *     rich view.
 *   - Plain mode for source code AND for the source form of markdown /
 *     HTML files (so users can inspect the markup behind a rich preview).
 *
 * When we don't have a Prism grammar for the file — or when the file exceeds
 * the synchronous highlighting budget — we fall through to a plain `<pre>` so
 * the bytes still show without creating tens of thousands of token `<span>`
 * nodes. The wrapper styling matches the right-pane background so the
 * highlighted block reads as part of the surrounding chrome instead of a
 * floating card.
 */
function HighlightedSourceViewComponent({
  path,
  text,
  mimeType,
}: HighlightedSourceViewProps) {
  const colorTheme = useColorTheme();
  const language = getPrismLanguageForFile(path, mimeType);
  const shouldHighlight = useMemo(
    () => Boolean(language) && !exceedsSyntaxHighlightBudget(text),
    [language, text],
  );

  const highlightedContent = useMemo(() => {
    if (!shouldHighlight || !language) {
      return null;
    }
    return (
      <SyntaxHighlighter
        language={language}
        style={getSyntaxHighlighterTheme(colorTheme)}
        showLineNumbers
        wrapLongLines={false}
        // Override the theme's hard-coded background so the highlighter
        // blends with the right-pane chrome instead of painting a slab
        // of a slightly-different dark color.
        customStyle={HIGHLIGHTER_CUSTOM_STYLE}
        codeTagProps={HIGHLIGHTER_CODE_TAG_PROPS}
        lineNumberStyle={HIGHLIGHTER_LINE_NUMBER_STYLE}
      >
        {text}
      </SyntaxHighlighter>
    );
  }, [shouldHighlight, language, colorTheme, text]);

  if (!shouldHighlight || !language) {
    return (
      <pre
        data-testid="file-content-viewer-plain"
        className="h-full w-full overflow-auto whitespace-pre-wrap break-words bg-surface p-4 text-xs leading-5 text-contrast custom-scrollbar-always"
      >
        {text}
      </pre>
    );
  }

  return (
    <div
      data-testid="file-content-viewer-highlighted"
      data-language={language}
      className="h-full w-full overflow-auto bg-surface custom-scrollbar-always"
    >
      {highlightedContent}
    </div>
  );
}

export const HighlightedSourceView = React.memo(HighlightedSourceViewComponent);
HighlightedSourceView.displayName = "HighlightedSourceView";
