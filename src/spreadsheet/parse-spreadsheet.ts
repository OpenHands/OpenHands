import { parseCsv } from "./parse-csv";
import { parseXlsx } from "./parse-xlsx";
import { spreadsheetExtension } from "./spreadsheet-path";
import type { SpreadsheetWorkbook } from "./types";

/** Read a spreadsheet file's bytes into what the panel shows. */
export async function parseSpreadsheet(
  path: string,
  bytes: ArrayBuffer,
): Promise<SpreadsheetWorkbook> {
  const extension = spreadsheetExtension(path);
  if (extension === "xlsx") return parseXlsx(bytes);
  if (extension === "csv") {
    const fileName = path.split("/").pop() ?? path;
    return parseCsv(bytes, fileName.slice(0, -".csv".length));
  }
  throw new Error(`Not a spreadsheet: ${path}`);
}
