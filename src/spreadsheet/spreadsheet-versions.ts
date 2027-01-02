import { diffWorkbooks } from "./diff-workbooks";
import type { ChangedCells, SpreadsheetWorkbook } from "./types";

export interface VersionedRead {
  /** Names this read; pass it back as `since` once it is what is shown. */
  version: number;
  /** Cells that differ from the version named by `since`. */
  changed: ChangedCells;
}

/**
 * Remembers the versions of each file that were read, so a new read can be
 * compared with the one the caller is showing.
 *
 * The caller names that version itself. Comparing with "whatever was read
 * last" would lose changes: while the agent works, a read is often thrown
 * away because a newer refresh superseded it, and the refresh that is kept
 * would then be compared with the very content it carries.
 */
export function createVersionStore() {
  let lastVersion = 0;
  const kept = new Map<string, Map<number, SpreadsheetWorkbook>>();

  return {
    read(
      key: string,
      since: number | null,
      workbook: SpreadsheetWorkbook,
    ): VersionedRead {
      const shown = since === null ? undefined : kept.get(key)?.get(since);
      lastVersion += 1;

      // Only the shown version and this one can be asked about again.
      const versions = new Map<number, SpreadsheetWorkbook>();
      if (shown && since !== null) versions.set(since, shown);
      versions.set(lastVersion, workbook);
      kept.set(key, versions);

      return {
        version: lastVersion,
        changed: diffWorkbooks(shown ?? null, workbook),
      };
    },
  };
}
