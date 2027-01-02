import Papa from "papaparse";
import {
  MAX_SHEET_COLUMNS,
  MAX_SHEET_ROWS,
  type SpreadsheetSheet,
  type SpreadsheetWorkbook,
} from "./types";

/** "7950", "-12.5", "1,204.10", "8%": right-aligned like a number. */
const NUMBER_LIKE = /^-?\d[\d,]*(\.\d+)?%?$/;

export function parseCsv(
  bytes: ArrayBuffer,
  sheetName: string,
): SpreadsheetWorkbook {
  const { data } = Papa.parse<string[]>(new TextDecoder().decode(bytes), {
    skipEmptyLines: false,
  });

  const cells: SpreadsheetSheet["cells"] = {};
  let rowCount = 0;
  let columnCount = 0;
  let truncated = data.length > MAX_SHEET_ROWS;

  data.slice(0, MAX_SHEET_ROWS).forEach((row, rowIndex) => {
    if (row.length > MAX_SHEET_COLUMNS) truncated = true;
    row.slice(0, MAX_SHEET_COLUMNS).forEach((text, columnIndex) => {
      if (text === "") return;
      (cells[rowIndex] ??= {})[columnIndex] = NUMBER_LIKE.test(text.trim())
        ? { text, numeric: true }
        : { text };
      rowCount = Math.max(rowCount, rowIndex + 1);
      columnCount = Math.max(columnCount, columnIndex + 1);
    });
  });

  return {
    sheets: [{ name: sheetName, rowCount, columnCount, cells, truncated }],
  };
}
