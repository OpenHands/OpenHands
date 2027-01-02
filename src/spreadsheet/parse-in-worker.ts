import type { ParseRequest, ParseResponse } from "./spreadsheet.worker";
import type { ChangedCells, SpreadsheetWorkbook } from "./types";

export interface ParsedSpreadsheet {
  workbook: SpreadsheetWorkbook;
  /** Cells that differ from the version that was being shown. */
  changed: ChangedCells;
  /** Names this read, to ask later what changed since it. */
  version: number;
}

interface Pending {
  resolve: (parsed: ParsedSpreadsheet) => void;
  reject: (error: Error) => void;
}

let worker: Worker | null = null;
let nextId = 0;
const pending = new Map<number, Pending>();

function failAll(error: Error) {
  for (const { reject } of pending.values()) reject(error);
  pending.clear();
}

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./spreadsheet.worker.ts", import.meta.url), {
    type: "module",
  });
  worker.onmessage = (event: MessageEvent<ParseResponse>) => {
    const request = pending.get(event.data.id);
    if (!request) return;
    pending.delete(event.data.id);
    if ("error" in event.data) request.reject(new Error(event.data.error));
    else request.resolve(event.data);
  };
  worker.onerror = (event) => {
    // The worker is gone: start a fresh one for the next file.
    worker = null;
    failAll(new Error(event.message || "Could not read the spreadsheet."));
  };
  return worker;
}

/**
 * Read a spreadsheet file off the main thread, so a large file does not
 * freeze the page. `key` identifies the file across calls, and `since` is the
 * version of it being shown (from an earlier result), or null: the result
 * reports the cells that changed since that version.
 */
export function parseInWorker(
  key: string,
  path: string,
  bytes: ArrayBuffer,
  since: number | null,
): Promise<ParsedSpreadsheet> {
  return new Promise((resolve, reject) => {
    nextId += 1;
    pending.set(nextId, { resolve, reject });
    const request: ParseRequest = { id: nextId, key, path, bytes, since };
    getWorker().postMessage(request, [bytes]);
  });
}
