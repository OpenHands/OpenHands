import { useCallback, useEffect, useState } from "react";
import {
  getRememberedSpreadsheet,
  pickSpreadsheet,
  rememberSpreadsheet,
} from "#/spreadsheet/pick-spreadsheet";

interface Selection {
  conversationId: string | null;
  /** The listing the selection was last worked out from. */
  paths: string[] | null;
  selected: string | null;
}

/**
 * Which of a conversation's spreadsheets the panel shows. A spreadsheet that
 * newly appears takes over, the user's own choice holds until then, and the
 * choice is remembered per conversation in this browser.
 *
 * `paths` is the current listing of spreadsheets (keep its identity stable
 * between listings), or null while it is not known yet.
 */
export function useSpreadsheetSelection(
  conversationId: string | null,
  paths: string[] | null,
): [string | null, (path: string) => void] {
  const [selection, setSelection] = useState<Selection>({
    conversationId: null,
    paths: null,
    selected: null,
  });

  // Worked out while rendering, from what the previous render saw, so the
  // panel never draws one frame with a stale file.
  if (
    conversationId &&
    paths &&
    (selection.conversationId !== conversationId || selection.paths !== paths)
  ) {
    const sameConversation = selection.conversationId === conversationId;
    setSelection({
      conversationId,
      paths,
      selected: pickSpreadsheet({
        paths,
        previousPaths: sameConversation ? selection.paths : null,
        current: sameConversation
          ? selection.selected
          : getRememberedSpreadsheet(conversationId),
      }),
    });
  }

  const { selected } = selection;
  useEffect(() => {
    if (conversationId && selected)
      rememberSpreadsheet(conversationId, selected);
  }, [conversationId, selected]);

  const select = useCallback(
    (path: string) =>
      setSelection((current) => ({ ...current, selected: path })),
    [],
  );

  return [selected, select];
}
