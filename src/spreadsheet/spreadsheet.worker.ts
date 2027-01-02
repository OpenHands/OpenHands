import { parseSpreadsheet } from "./parse-spreadsheet";
import { createVersionStore } from "./spreadsheet-versions";
import type { ChangedCells, SpreadsheetWorkbook } from "./types";

export interface ParseRequest {
  id: number;
  /** Identifies the file across reads, so versions of it can be compared. */
  key: string;
  path: string;
  bytes: ArrayBuffer;
  /** The version of this file the page is showing, if it shows one. */
  since: number | null;
}

export type ParseResponse =
  | {
      id: number;
      workbook: SpreadsheetWorkbook;
      changed: ChangedCells;
      version: number;
    }
  | { id: number; error: string };

const versions = createVersionStore();

// Only what this file uses of the worker's global scope. Pulling in the
// "webworker" type library instead would change the page's own global types.
interface WorkerScope {
  onmessage: ((event: MessageEvent<ParseRequest>) => void) | null;
  postMessage(response: ParseResponse): void;
}

const scope = globalThis as unknown as WorkerScope;

scope.onmessage = async (event: MessageEvent<ParseRequest>) => {
  const { id, key, path, bytes, since } = event.data;
  let response: ParseResponse;
  try {
    const workbook = await parseSpreadsheet(path, bytes);
    response = { id, workbook, ...versions.read(key, since, workbook) };
  } catch (error) {
    response = {
      id,
      error: error instanceof Error ? error.message : String(error),
    };
  }
  scope.postMessage(response);
};
