import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { SpreadsheetCell } from "#/spreadsheet/types";

interface SpreadsheetCellBarProps {
  /** The selected cell's name, such as "E3". */
  name: string;
  cell: SpreadsheetCell | undefined;
  isChanged: boolean;
}

/**
 * The selected cell in full: its name, its formula when it has one, and its
 * value. A status region, so screen readers hear each cell as it is selected.
 */
export function SpreadsheetCellBar({
  name,
  cell,
  isChanged,
}: SpreadsheetCellBarProps) {
  const { t } = useTranslation("openhands");

  return (
    <div
      role="status"
      aria-label={t(I18nKey.SPREADSHEET$SELECTED_CELL)}
      data-testid="spreadsheet-cell-bar"
      className="flex h-8 shrink-0 items-center gap-3 border-b border-border bg-surface px-3 text-xs"
    >
      <span
        className="w-12 shrink-0 font-semibold text-contrast"
        data-testid="spreadsheet-cell-name"
      >
        {name}
      </span>
      {cell?.formula ? (
        <code
          className="min-w-0 shrink truncate text-muted"
          data-testid="spreadsheet-cell-formula"
        >
          {`=${cell.formula}`}
        </code>
      ) : null}
      <span
        className="min-w-0 flex-1 truncate text-contrast"
        data-testid="spreadsheet-cell-value"
      >
        {cell?.text && !cell.unresolved ? (
          cell.text
        ) : (
          <span className="text-muted">
            {t(
              cell?.unresolved
                ? I18nKey.SPREADSHEET$NO_RESULT
                : I18nKey.SPREADSHEET$EMPTY_CELL,
            )}
          </span>
        )}
      </span>
      {isChanged ? (
        <span className="shrink-0 rounded-md bg-warning-soft px-1.5 py-0.5 text-warning-soft-foreground">
          {t(I18nKey.SPREADSHEET$CHANGED_CELL)}
        </span>
      ) : null}
    </div>
  );
}
