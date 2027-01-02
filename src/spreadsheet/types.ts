/** One cell as the spreadsheet panel shows it. */
export interface SpreadsheetCell {
  /** The value, formatted the way the file defines (currency, date, …). */
  text: string;
  /** The cell's formula without the leading "=", when it has one. */
  formula?: string;
  /** Numbers, dates and booleans: shown right-aligned, as spreadsheets do. */
  numeric?: true;
  /**
   * The file stores no result for this formula, so `text` is the formula
   * itself. Files rewritten by a tool that does not calculate look like this.
   */
  unresolved?: true;
}

export interface SpreadsheetSheet {
  name: string;
  /** Rows and columns of the used range, after any cut at the limits below. */
  rowCount: number;
  columnCount: number;
  /**
   * `cells[row][column]`, both zero-based. Empty cells are absent, so a wide
   * or long sheet costs only what it holds.
   */
  cells: Record<number, Record<number, SpreadsheetCell>>;
  /** The file has more rows or columns than the panel reads. */
  truncated: boolean;
}

export interface SpreadsheetWorkbook {
  sheets: SpreadsheetSheet[];
}

/**
 * Cells that differ between two versions of a file: for each sheet name, the
 * changed cells as `"row:column"`, zero-based. Sheets without changes are
 * absent.
 */
export type ChangedCells = Record<string, string[]>;

/** The largest spreadsheet the panel opens. */
export const MAX_SPREADSHEET_BYTES = 25 * 1024 * 1024;

/** What the panel reads of one sheet; the rest is cut and reported. */
export const MAX_SHEET_ROWS = 100_000;
export const MAX_SHEET_COLUMNS = 500;
