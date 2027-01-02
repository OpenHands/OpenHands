/**
 * Kept apart from the parsers on purpose: the rest of the app asks these
 * questions without loading the spreadsheet libraries.
 */

export function spreadsheetExtension(path: string): string {
  const name = path.split("/").pop() ?? path;
  const dot = name.lastIndexOf(".");
  return dot === -1 ? "" : name.slice(dot + 1).toLowerCase();
}

/** Whether the spreadsheet panel can open the file at `path`. */
export function isSpreadsheetPath(path: string): boolean {
  const extension = spreadsheetExtension(path);
  return extension === "xlsx" || extension === "csv";
}
