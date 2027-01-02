import { diffWorkbooks } from "./diff-workbooks";
import { parseSpreadsheet } from "./parse-spreadsheet";
import type { ChangedCells, SpreadsheetWorkbook } from "./types";

export interface ParseRequest {
  id: number;
  /** Identifies the file across reads, so versions of it can be compared. */
  key: string;
  path: string;
  bytes: ArrayBuffer;
}

export type ParseResponse =
  | { id: number; workbook: SpreadsheetWorkbook; changed: ChangedCells }
  | { id: number; error: string };

// The version of each file as last read here, to tell what changed since.
const lastRead = new Map<string, SpreadsheetWorkbook>();

// Only what this file uses of the worker's global scope. Pulling in the
// "webworker" type library instead would change the page's own global types.
interface WorkerScope {
  onmessage: ((event: MessageEvent<ParseRequest>) => void) | null;
  postMessage(response: ParseResponse): void;
}

const scope = globalThis as unknown as WorkerScope;

scope.onmessage = async (event: MessageEvent<ParseRequest>) => {
  const { id, key, path, bytes } = event.data;
  let response: ParseResponse;
  try {
    const workbook = await parseSpreadsheet(path, bytes);
    response = {
      id,
      workbook,
      changed: diffWorkbooks(lastRead.get(key) ?? null, workbook),
    };
    lastRead.set(key, workbook);
  } catch (error) {
    response = {
      id,
      error: error instanceof Error ? error.message : String(error),
    };
  }
  scope.postMessage(response);
};
