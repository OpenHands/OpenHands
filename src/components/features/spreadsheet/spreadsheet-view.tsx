import { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cellKey, cellName } from "#/spreadsheet/cell-ref";
import type { ChangedCells, SpreadsheetWorkbook } from "#/spreadsheet/types";
import { SpreadsheetCellBar } from "./spreadsheet-cell-bar";
import { type CellPosition, SpreadsheetGrid } from "./spreadsheet-grid";
import { SpreadsheetHeader } from "./spreadsheet-header";
import { SpreadsheetSheetTabs } from "./spreadsheet-sheet-tabs";

const FIRST_CELL: CellPosition = { row: 0, column: 0 };

interface SpreadsheetViewProps {
  path: string;
  paths: string[];
  onSelectPath: (path: string) => void;
  workbook: SpreadsheetWorkbook;
  /** The cells the agent changed, per sheet name. */
  changed: ChangedCells;
  onDownload: () => void;
  isDownloading: boolean;
}

/**
 * One spreadsheet, view only: its header, the selected cell in full, the
 * grid, and its sheets. Give it a `key` per file so switching files starts
 * again from the first sheet and cell.
 */
export function SpreadsheetView({
  path,
  paths,
  onSelectPath,
  workbook,
  changed,
  onDownload,
  isDownloading,
}: SpreadsheetViewProps) {
  const { t } = useTranslation("openhands");
  // By name, so the open sheet survives a reload of the file.
  const [sheetName, setSheetName] = useState<string | null>(null);
  const [selected, setSelected] = useState(FIRST_CELL);

  const sheetIndex = Math.max(
    0,
    workbook.sheets.findIndex((candidate) => candidate.name === sheetName),
  );
  const sheet = workbook.sheets[sheetIndex];

  const changedInSheet = useMemo(
    () => new Set(sheet ? changed[sheet.name] : []),
    [changed, sheet],
  );
  const changedCount = Object.values(changed).reduce(
    (total, cells) => total + cells.length,
    0,
  );

  return (
    <div
      className="flex h-full min-h-0 flex-col bg-surface"
      data-testid="spreadsheet-view"
    >
      <SpreadsheetHeader
        path={path}
        paths={paths}
        onSelectPath={onSelectPath}
        changedCount={changedCount}
        onDownload={onDownload}
        isDownloading={isDownloading}
      />
      {sheet ? (
        <>
          <SpreadsheetCellBar
            name={cellName(selected.row, selected.column)}
            cell={sheet.cells[selected.row]?.[selected.column]}
            isChanged={changedInSheet.has(
              cellKey(selected.row, selected.column),
            )}
          />
          {/* The grid fills this box and scrolls inside it. */}
          <div className="relative min-h-0 flex-1">
            <SpreadsheetGrid
              // Each sheet starts scrolled to its first cell.
              key={sheet.name}
              sheet={sheet}
              changed={changedInSheet}
              changedLabel={t(I18nKey.SPREADSHEET$CHANGED_CELL)}
              selected={selected}
              onSelect={setSelected}
              label={sheet.name}
            />
          </div>
          {sheet.truncated ? (
            <p
              role="note"
              className="shrink-0 border-t border-border bg-warning-soft px-3 py-1 text-xs text-warning-soft-foreground"
            >
              {t(I18nKey.SPREADSHEET$TRUNCATED)}
            </p>
          ) : null}
          <div className="flex h-9 shrink-0 items-center justify-between gap-3 border-t border-border px-2">
            <SpreadsheetSheetTabs
              sheets={workbook.sheets.map((candidate) => candidate.name)}
              active={sheetIndex}
              onSelect={(index) => {
                setSheetName(workbook.sheets[index].name);
                setSelected(FIRST_CELL);
              }}
            />
            <span
              className="shrink-0 text-xs text-muted"
              data-testid="spreadsheet-size"
            >
              {t(I18nKey.SPREADSHEET$SIZE, {
                rows: sheet.rowCount,
                columns: sheet.columnCount,
              })}
            </span>
          </div>
        </>
      ) : null}
    </div>
  );
}
