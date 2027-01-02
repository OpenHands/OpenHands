import { downloadWorkspaceFile } from "#/api/workspace-file-download.api";
import { parseInWorker, type ParsedSpreadsheet } from "./parse-in-worker";
import { MAX_SPREADSHEET_BYTES } from "./types";

/** The file is bigger than the panel opens. */
export class SpreadsheetTooLargeError extends Error {
  constructor() {
    super("Spreadsheet is larger than the panel can open.");
    this.name = "SpreadsheetTooLargeError";
  }
}

export interface SpreadsheetSource {
  conversationId: string;
  conversationUrl: string | null;
  sessionApiKey: string | null;
  /** Absolute path of the directory the workspace listing is relative to. */
  root: string;
  /** The file's path as the workspace listing gives it. */
  path: string;
}

/** The absolute path, in the sandbox, of a file from the workspace listing. */
export function absoluteWorkspacePath(root: string, path: string): string {
  return path.startsWith("/") ? path : `${root.replace(/\/+$/, "")}/${path}`;
}

/**
 * Fetch a spreadsheet from the conversation's sandbox and read it. Reading
 * happens in a web worker, which also reports the cells that changed since it
 * last read the same file.
 */
export async function loadSpreadsheet(
  source: SpreadsheetSource,
): Promise<ParsedSpreadsheet> {
  const file = await downloadWorkspaceFile({
    conversationId: source.conversationId,
    conversationUrl: source.conversationUrl,
    sessionApiKey: source.sessionApiKey,
    path: absoluteWorkspacePath(source.root, source.path),
  });
  if (file.size > MAX_SPREADSHEET_BYTES) throw new SpreadsheetTooLargeError();

  return parseInWorker(
    `${source.conversationId}:${source.path}`,
    source.path,
    await file.arrayBuffer(),
  );
}
