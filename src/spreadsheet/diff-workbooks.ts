import { cellKey } from "./cell-ref";
import type {
  ChangedCells,
  SpreadsheetCell,
  SpreadsheetSheet,
  SpreadsheetWorkbook,
} from "./types";

function sameCell(
  before: SpreadsheetCell | undefined,
  after: SpreadsheetCell | undefined,
): boolean {
  if (before?.formula !== after?.formula) return false;
  // A formula that only lost or regained its stored result was not edited:
  // tools that rewrite a file without calculating drop every result.
  if (after?.formula && (before?.unresolved || after.unresolved)) return true;
  return before?.text === after?.text;
}

function changedInSheet(
  before: SpreadsheetSheet | undefined,
  after: SpreadsheetSheet,
): string[] {
  const changed: string[] = [];
  const rows = new Set([
    ...Object.keys(before?.cells ?? {}),
    ...Object.keys(after.cells),
  ]);
  for (const row of [...rows].map(Number).sort((a, b) => a - b)) {
    const columns = new Set([
      ...Object.keys(before?.cells[row] ?? {}),
      ...Object.keys(after.cells[row] ?? {}),
    ]);
    for (const column of [...columns].map(Number).sort((a, b) => a - b)) {
      if (!sameCell(before?.cells[row]?.[column], after.cells[row]?.[column]))
        changed.push(cellKey(row, column));
    }
  }
  return changed;
}

/**
 * The cells of `after` that differ from `before`: changed, new, or emptied.
 * With no earlier version there is nothing to compare, so nothing is reported.
 */
export function diffWorkbooks(
  before: SpreadsheetWorkbook | null,
  after: SpreadsheetWorkbook,
): ChangedCells {
  if (!before) return {};
  const earlier = new Map(before.sheets.map((sheet) => [sheet.name, sheet]));
  const changed: ChangedCells = {};
  for (const sheet of after.sheets) {
    const cells = changedInSheet(earlier.get(sheet.name), sheet);
    if (cells.length) changed[sheet.name] = cells;
  }
  return changed;
}
