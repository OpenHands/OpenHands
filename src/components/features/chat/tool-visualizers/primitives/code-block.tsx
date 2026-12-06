import React, { useMemo } from "react";
import { useTranslation } from "react-i18next";
import {
  SyntaxHighlighter,
  exceedsSyntaxHighlightBudget,
} from "../../../markdown/syntax-highlighter";
import { CopyableContentWrapper } from "#/components/shared/buttons/copyable-content-wrapper";
import { MAX_CONTENT_LENGTH } from "#/components/conversation-events/chat/event-content-helpers/shared";
import { useColorTheme } from "#/hooks/use-color-theme";
import { I18nKey } from "#/i18n/declaration";
import { getSyntaxHighlighterTheme } from "#/themes/syntax-highlighter-themes";
import { useEventExpansionKey } from "#/components/features/chat/row-expansion-context";
import { usePersistentExpansion } from "#/stores/message-expansion-store";
import { cn } from "#/utils/utils";

interface CodeBlockProps {
  code: string;
  /** Prism language hint (e.g. "bash", "python"). */
  language?: string;
  /** Show a copy button on hover. Defaults to true. */
  copy?: boolean;
  /** Text shown when code is empty. */
  placeholder?: string;
  /** Let truncated content be expanded inline. Defaults to false. */
  expandable?: boolean;
  /** Wrap long lines instead of horizontal-only scrolling. Defaults to false. */
  wrapLongLines?: boolean;
  /**
   * Expansion-control key within the current event card. Distinct blocks in one
   * card must pass distinct keys, or their expand controls toggle together.
   * Only relevant when `expandable` is set.
   */
  expansionKey?: string;
}

const BASE_CUSTOM_STYLE: React.CSSProperties = {
  margin: 0,
  padding: "0.5rem 0.75rem",
  // The theme sets 13px inline; match the 12px step text instead.
  fontSize: "0.75rem",
  lineHeight: "1.125rem",
};

const WRAP_CUSTOM_STYLE: React.CSSProperties = {
  ...BASE_CUSTOM_STYLE,
  whiteSpace: "pre-wrap",
};

const BASE_CODE_TAG_PROPS = {
  style: {
    fontSize: "inherit",
    lineHeight: "inherit",
  },
} as const;

const WRAP_CODE_TAG_PROPS = {
  style: {
    fontSize: "inherit",
    lineHeight: "inherit",
    whiteSpace: "pre-wrap",
  },
} as const;

/**
 * Syntax-highlighted code block with an optional hover copy button. Long
 * content is truncated to the same limit the markdown path uses, optionally
 * with an inline expand control. The copy button always yields the full,
 * untruncated text.
 */
function CodeBlockComponent({
  code,
  language,
  copy = true,
  placeholder,
  expandable = false,
  wrapLongLines = false,
  expansionKey = "code-block",
}: CodeBlockProps) {
  const { t } = useTranslation("openhands");
  const colorTheme = useColorTheme();
  const key = useEventExpansionKey(expansionKey);
  const [isExpanded, toggleExpanded] = usePersistentExpansion(key, false);
  const isTruncated = code.length > MAX_CONTENT_LENGTH;
  const display =
    isTruncated && !(expandable && isExpanded)
      ? `${code.slice(0, MAX_CONTENT_LENGTH)}…`
      : code;
  const text = display.trim() || placeholder || "";
  const canCopy = copy && code.trim().length > 0;
  const toggleLabel = isExpanded
    ? t(I18nKey.BUTTON$COLLAPSE)
    : t(I18nKey.BUTTON$EXPAND);

  const block = useMemo(() => {
    if (exceedsSyntaxHighlightBudget(text)) {
      return (
        <pre
          data-testid="code-block-plain-fallback"
          className={cn(
            "m-0 overflow-auto rounded-lg bg-surface-raised px-3 py-2 text-xs leading-4.5 text-contrast",
            wrapLongLines && "whitespace-pre-wrap break-words",
          )}
        >
          <code>{text}</code>
        </pre>
      );
    }

    return (
      <SyntaxHighlighter
        className="rounded-lg text-xs"
        style={getSyntaxHighlighterTheme(colorTheme)}
        language={language}
        PreTag="div"
        wrapLongLines={wrapLongLines}
        customStyle={wrapLongLines ? WRAP_CUSTOM_STYLE : BASE_CUSTOM_STYLE}
        codeTagProps={wrapLongLines ? WRAP_CODE_TAG_PROPS : BASE_CODE_TAG_PROPS}
      >
        {text}
      </SyntaxHighlighter>
    );
  }, [text, colorTheme, language, wrapLongLines]);

  return (
    <div className="flex flex-col gap-1">
      {canCopy ? (
        <CopyableContentWrapper text={code}>{block}</CopyableContentWrapper>
      ) : (
        block
      )}
      {expandable && isTruncated && (
        <button
          type="button"
          onClick={() => toggleExpanded()}
          className="self-start text-xs text-muted transition-colors hover:text-contrast hover:underline"
        >
          {toggleLabel}
        </button>
      )}
    </div>
  );
}

export const CodeBlock = React.memo(CodeBlockComponent);
CodeBlock.displayName = "CodeBlock";
