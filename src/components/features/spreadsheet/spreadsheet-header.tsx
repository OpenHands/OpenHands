import { Download } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";

// Counted: "1 cell changed…" / "5 cells changed…".
const CELLS_CHANGED_I18N_KEY = "SPREADSHEET$CELLS_CHANGED";

interface SpreadsheetHeaderProps {
  /** The open spreadsheet's path in the workspace. */
  path: string;
  /** Every spreadsheet in the workspace, in picker order. */
  paths: string[];
  onSelectPath: (path: string) => void;
  changedCount: number;
  onDownload: () => void;
  isDownloading: boolean;
}

/**
 * The open file's name (a picker when the workspace holds several
 * spreadsheets), how many cells the agent changed, and Download.
 */
export function SpreadsheetHeader({
  path,
  paths,
  onSelectPath,
  changedCount,
  onDownload,
  isDownloading,
}: SpreadsheetHeaderProps) {
  const { t } = useTranslation("openhands");

  return (
    <div className="flex h-10 shrink-0 items-center gap-3 border-b border-border bg-surface px-3 text-sm">
      {paths.length > 1 ? (
        <select
          aria-label={t(I18nKey.SPREADSHEET$CHOOSE_FILE)}
          data-testid="spreadsheet-file-picker"
          value={path}
          onChange={(event) => onSelectPath(event.target.value)}
          className="h-7 max-w-xs min-w-0 cursor-pointer truncate rounded-md border border-border-input bg-surface px-2 text-sm font-semibold text-contrast focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus"
        >
          {paths.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      ) : (
        <span
          className="min-w-0 truncate font-semibold text-contrast"
          title={path}
          data-testid="spreadsheet-file-name"
        >
          {path.split("/").pop()}
        </span>
      )}
      {changedCount > 0 ? (
        <span
          className="shrink-0 rounded-md bg-warning-soft px-1.5 py-0.5 text-xs text-warning-soft-foreground"
          data-testid="spreadsheet-changed-count"
        >
          {t(CELLS_CHANGED_I18N_KEY, { count: changedCount })}
        </span>
      ) : null}
      <button
        type="button"
        onClick={onDownload}
        disabled={isDownloading}
        data-testid="spreadsheet-download"
        className="ml-auto flex h-7 shrink-0 cursor-pointer items-center gap-1.5 rounded-md border border-border px-2 text-xs text-contrast hover:enabled:bg-surface-raised focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-focus disabled:cursor-default disabled:opacity-60"
      >
        <Download className="size-3.5" aria-hidden />
        {t(I18nKey.FILES$DOWNLOAD)}
      </button>
    </div>
  );
}
