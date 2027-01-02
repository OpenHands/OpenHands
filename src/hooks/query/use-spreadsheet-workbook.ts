import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useRuntimeIsReady } from "#/hooks/use-runtime-is-ready";
import { loadSpreadsheet } from "#/spreadsheet/load-spreadsheet";
import type { ParsedSpreadsheet } from "#/spreadsheet/parse-in-worker";
import { getGitPath } from "#/utils/get-git-path";

/**
 * Spreadsheet queries live under the workspace listing's key on purpose.
 * Everything that invalidates `["workspace-files"]` (the agent editing a
 * file, the agent running a shell command, the Files tab's Refresh) then
 * reloads the open spreadsheet too. A shell command matters most: a script
 * is how the agent usually rewrites a spreadsheet.
 */
const SPREADSHEET_QUERY_KEY = ["workspace-files", "spreadsheet"] as const;

export interface SpreadsheetWorkspace {
  conversationId: string;
  /** The conversation's sandbox address and key; null on a local backend. */
  conversationUrl: string | null;
  sessionApiKey: string | null;
  /** Absolute path of the directory the workspace listing is relative to. */
  root: string;
}

/**
 * Where the active conversation's workspace is, for reading its files
 * straight from the sandbox. Null until the conversation is known.
 */
export function useSpreadsheetWorkspace(): SpreadsheetWorkspace | null {
  const { data: conversation } = useActiveConversation();
  if (!conversation?.id) return null;

  // The root the Files tab lists from, so a listed path joins onto it.
  const gitPath = getGitPath(
    conversation.selected_repository,
    conversation.workspace?.working_dir?.trim(),
  );
  return {
    conversationId: conversation.id,
    conversationUrl: conversation.conversation_url ?? null,
    sessionApiKey: conversation.session_api_key ?? null,
    root: gitPath.startsWith("/") ? gitPath : `/${gitPath}`,
  };
}

/**
 * The spreadsheet at `path` (as the workspace listing gives it), read into
 * what the panel shows, with the cells the agent last changed.
 */
export function useSpreadsheetWorkbook(path: string | null) {
  const queryClient = useQueryClient();
  const workspace = useSpreadsheetWorkspace();
  const runtimeIsReady = useRuntimeIsReady();

  return useQuery<ParsedSpreadsheet>({
    queryKey: [...SPREADSHEET_QUERY_KEY, workspace, path],
    queryFn: ({ queryKey }) =>
      loadSpreadsheet(
        { ...workspace!, path: path! },
        // What is shown now is what the cache holds: a read that was thrown
        // away never got there.
        queryClient.getQueryData<ParsedSpreadsheet>(queryKey) ?? null,
      ),
    enabled: runtimeIsReady && !!workspace && !!path,
    retry: false,
    staleTime: 1000 * 5,
    // Long enough for the changed-cell marks to survive a look at another tab.
    gcTime: 1000 * 60 * 10,
    meta: { disableToast: true },
  });
}
