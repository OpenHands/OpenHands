const STORAGE_KEY = "openhands-spreadsheet-selection";

/** Spreadsheets in the order the picker lists them: by path, ignoring case. */
export function sortSpreadsheetPaths(paths: string[]): string[] {
  return [...paths].sort((a, b) => {
    const left = a.toLowerCase();
    const right = b.toLowerCase();
    if (left === right) return 0;
    return left < right ? -1 : 1;
  });
}

/**
 * Which spreadsheet the panel shows. A spreadsheet that just appeared in the
 * workspace (the user added it, or the agent created it) takes over;
 * otherwise the open one stays, and with none open the first by name does.
 *
 * `previousPaths` is the listing seen before this one, or null for the first
 * listing, when nothing can be told apart as new.
 */
export function pickSpreadsheet({
  paths,
  previousPaths,
  current,
}: {
  paths: string[];
  previousPaths: string[] | null;
  current: string | null;
}): string | null {
  if (paths.length === 0) return null;
  const sorted = sortSpreadsheetPaths(paths);

  if (previousPaths) {
    const known = new Set(previousPaths);
    const appeared = sorted.filter((path) => !known.has(path));
    if (appeared.length > 0) return appeared[appeared.length - 1];
  }

  return current && paths.includes(current) ? current : sorted[0];
}

function readSelections(): Record<string, string> {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}");
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

/** The spreadsheet last open in a conversation, in this browser. */
export function getRememberedSpreadsheet(
  conversationId: string,
): string | null {
  const path = readSelections()[conversationId];
  return typeof path === "string" ? path : null;
}

export function rememberSpreadsheet(
  conversationId: string,
  path: string,
): void {
  try {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({ ...readSelections(), [conversationId]: path }),
    );
  } catch {
    // Storage is full or blocked: the panel still works, without the memory.
  }
}
