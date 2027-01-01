import { CancelledError, useQuery } from "@tanstack/react-query";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import {
  getActiveBackend,
  isNoBackend,
} from "#/api/backend-registry/active-store";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { isAutomationsRoute } from "#/manifests/automation-interface";
import { CONVERSATION_QUERY_KEYS } from "./query-keys";
import { useIsAuthed } from "./use-is-authed";

/**
 * Discovers pinned conversations sitting beyond the first paginated sidebar
 * page (`UPDATED_AT_DESC`). Only runs when page 1 reports a `next_page_id`,
 * scanning from that cursor so small workspaces incur zero extra requests and
 * existing main-list pagination stays page-by-page.
 */
export const usePinnedConversations = (
  firstNextPageId: string | null | undefined,
  enabled: boolean = true,
) => {
  const { data: userIsAuthenticated } = useIsAuthed();
  const active = useActiveBackend();
  const { currentPath } = useNavigation();
  const hasBackend = !isNoBackend(active.backend);
  const hasConversationScope =
    active.backend.kind !== "cloud" || !!active.orgId;
  const cursor = firstNextPageId ?? null;

  // eslint-disable-next-line query/exhaustive-deps -- The key holds the backend's id, not the Backend object and its API key; queryFn reads that backend.
  return useQuery({
    queryKey: CONVERSATION_QUERY_KEYS.pinned(
      active.backend.id,
      active.orgId,
      cursor,
    ),
    queryFn: async ({
      client,
      queryKey,
      signal,
    }): Promise<AppConversation[]> => {
      if (!cursor) {
        return [];
      }
      const scope = { backend: active.backend, orgId: active.orgId };
      const expectedScope = {
        backendId: active.backend.id,
        orgId: active.orgId,
      };
      const isCurrentScope = () => {
        const current = getActiveBackend();
        return (
          current.backend.id === expectedScope.backendId &&
          current.orgId === expectedScope.orgId
        );
      };
      if (!isCurrentScope()) {
        void client.cancelQueries({ queryKey, exact: true });
        throw new CancelledError({ revert: true });
      }

      const items =
        await AgentServerConversationService.searchPinnedConversations(cursor, {
          signal,
          expectedScope,
          scope,
        });

      if (!isCurrentScope()) {
        void client.cancelQueries({ queryKey, exact: true });
        throw new CancelledError({ revert: true });
      }
      return items;
    },
    // Avoid flickering the Pinned section when page 1's cursor shifts within
    // the same (backend, org), while never carrying data across switches.
    placeholderData: (previousData, previousQuery) =>
      previousQuery?.queryKey[4] === active.backend.id &&
      previousQuery?.queryKey[5] === active.orgId
        ? previousData
        : undefined,
    enabled:
      enabled &&
      !!userIsAuthenticated &&
      hasBackend &&
      hasConversationScope &&
      !!cursor,
    refetchInterval: isAutomationsRoute(currentPath) ? false : 30_000,
    refetchIntervalInBackground: false,
    meta: { backendId: active.backend.id },
  });
};
