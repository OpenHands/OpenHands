import { type KeyboardEvent, useRef } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

interface SpreadsheetSheetTabsProps {
  /** The sheets' names, in the file's order. */
  sheets: string[];
  active: number;
  onSelect: (index: number) => void;
}

/** The sheets of a spreadsheet as tabs; Left and Right move between them. */
export function SpreadsheetSheetTabs({
  sheets,
  active,
  onSelect,
}: SpreadsheetSheetTabsProps) {
  const { t } = useTranslation("openhands");
  const tabs = useRef<(HTMLButtonElement | null)[]>([]);

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = (active + step + sheets.length) % sheets.length;
    onSelect(next);
    tabs.current[next]?.focus();
  };

  return (
    <div
      role="tablist"
      aria-label={t(I18nKey.SPREADSHEET$SHEETS)}
      className="flex min-w-0 items-center gap-1 overflow-x-auto"
    >
      {sheets.map((name, index) => (
        <button
          // Sheet names are unique within a spreadsheet.
          key={name}
          ref={(element) => {
            tabs.current[index] = element;
          }}
          type="button"
          role="tab"
          aria-selected={index === active}
          tabIndex={index === active ? 0 : -1}
          onClick={() => onSelect(index)}
          onKeyDown={handleKeyDown}
          className={cn(
            "h-6 shrink-0 cursor-pointer rounded-md px-2 text-xs focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus",
            index === active
              ? "bg-tertiary font-semibold text-contrast"
              : "text-muted hover:bg-surface-raised hover:text-contrast",
          )}
        >
          {name}
        </button>
      ))}
    </div>
  );
}
