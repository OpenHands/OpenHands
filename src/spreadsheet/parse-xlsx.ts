import ExcelJS from "exceljs";
import { format as formatValue } from "numfmt";
import {
  MAX_SHEET_COLUMNS,
  MAX_SHEET_ROWS,
  type SpreadsheetCell,
  type SpreadsheetSheet,
  type SpreadsheetWorkbook,
} from "./types";

const GENERAL_FORMAT = "General";

function formatted(value: number | Date | boolean, pattern: string): string {
  try {
    // ExcelJS hands dates over as the UTC instant of the stored serial, so the
    // reader's time zone must not shift them.
    return formatValue(pattern, value, { ignoreTimezone: true });
  } catch {
    // A pattern numfmt cannot read: show the plain value instead of failing
    // the whole file.
    return value instanceof Date ? value.toISOString() : String(value);
  }
}

function toCell(cell: ExcelJS.Cell): SpreadsheetCell | null {
  const formula = cell.formula || undefined;
  // For a formula, what the file stored as its result is what gets shown.
  const value = formula ? cell.result : cell.value;
  const pattern = cell.numFmt || GENERAL_FORMAT;

  let text: string;
  let numeric = false;
  if (formula && (value === null || value === undefined)) {
    // Better the formula than an empty cell where a total should be.
    return { text: `=${formula}`, formula, unresolved: true };
  }
  if (value === null || value === undefined) {
    text = "";
  } else if (
    typeof value === "number" ||
    typeof value === "boolean" ||
    value instanceof Date
  ) {
    text = formatted(value, pattern);
    numeric = true;
  } else if (typeof value === "string") {
    text = value;
  } else if ("error" in value) {
    text = String(value.error);
  } else {
    // Rich text and links: ExcelJS flattens both to their plain text.
    text = cell.text;
  }

  if (!text && !formula) return null;
  return {
    text,
    ...(formula ? { formula } : {}),
    ...(numeric ? { numeric: true as const } : {}),
  };
}

function toSheet(worksheet: ExcelJS.Worksheet): SpreadsheetSheet {
  const cells: SpreadsheetSheet["cells"] = {};
  let rowCount = 0;
  let columnCount = 0;
  let truncated = false;

  worksheet.eachRow({ includeEmpty: false }, (row, rowNumber) => {
    if (rowNumber > MAX_SHEET_ROWS) {
      truncated = true;
      return;
    }
    row.eachCell({ includeEmpty: false }, (cell, columnNumber) => {
      if (columnNumber > MAX_SHEET_COLUMNS) {
        truncated = true;
        return;
      }
      const parsed = toCell(cell);
      if (!parsed) return;
      (cells[rowNumber - 1] ??= {})[columnNumber - 1] = parsed;
      rowCount = Math.max(rowCount, rowNumber);
      columnCount = Math.max(columnCount, columnNumber);
    });
  });

  return { name: worksheet.name, rowCount, columnCount, cells, truncated };
}

export async function parseXlsx(
  bytes: ArrayBuffer,
): Promise<SpreadsheetWorkbook> {
  const workbook = new ExcelJS.Workbook();
  await workbook.xlsx.load(bytes);
  return {
    sheets: workbook.worksheets
      .filter((worksheet) => worksheet.state === "visible")
      .map(toSheet),
  };
}
