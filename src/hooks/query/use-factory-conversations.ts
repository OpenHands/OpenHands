import { useEffect, useMemo } from "react";
import { useInfiniteQuery } from "@tanstack/react-query";
import { AUTOMATION_ID_TAG_KEY } from "#/api/agent-server-adapter";
import { isNoBackend } from "#/api/backend-registry/active-store";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type {
  AppConversation,
  AppConversationPage,
} from "#/api/conversation-service/agent-server-conversation-service.types";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { isAutomationsRoute } from "#/manifests/automation-interface";
import { isDraftAutomation } from "#/utils/automation-state";
import { parseDateAsUTC } from "#/utils/format-time-delta";
import { uniqueById } from "#/utils/unique-by-id";
import {
  CONVERSATION_QUERY_KEYS,
  DEFAULT_CONVERSATION_PAGE_SIZE,
  type FactoryConversationsFilter,
} from "./query-keys";
import { useAutomations } from "./use-automations";
import { useIsAuthed } from "./use-is-authed";

export type { FactoryConversationsFilter };

export interface UseFactoryConversationsOptions {
  /** Pre-loaded non-draft automation ids belonging to the factory (avoids duplicate paging when the caller already loaded them). */
  automationIds?: readonly string[];
  /** Loading state corresponding to caller-supplied `automationIds`. */
  isAutomationsLoading?: boolean;
}

function updatedAtMs(conversation: AppConversation): number {
  const raw = conversation.updated_at || conversation.created_at;
  if (!raw) return 0;
  const parsed = parseDateAsUTC(raw).getTime();
  return Number.isFinite(parsed) ? parsed : 0;
}

/**
 * Conversations belonging to a factory, ordered most recently updated first.
 *
 * The query stores `InfiniteData<AppConversationPage>` under the
 * `["user", "conversations", "factory", ...]` prefix so mutations that patch or
 * invalidate `["user", "conversations"]` (stop, start, retitle, tags, delete,
 * archive) update this card immediately without a reload.
 *
 * Until the dedicated factory conversations endpoint ships, this hook reads the
 * viewer's paginated conversation list and matches each conversation's
 * `automationid` tag against the factory's automation ids.
 */
export function useFactoryConversations(
  factoryId: string,
  filter: FactoryConversationsFilter | null = null,
  options?: UseFactoryConversationsOptions,
) {
  const { data: userIsAuthenticated } = useIsAuthed();
  const active = useActiveBackend();
  const { currentPath } = useNavigation();
  const hasBackend = !isNoBackend(active.backend);
  const hasConversationScope =
    active.backend.kind !== "cloud" || !!active.orgId;
  const enabled =
    Boolean(factoryId) &&
    !!userIsAuthenticated &&
    hasBackend &&
    hasConversationScope;

  const hasCallerAutomations = options?.automationIds !== undefined;
  const automationsQuery = useAutomations({
    factoryId,
    enabled: enabled && !hasCallerAutomations,
  });

  const { hasNextPage, isFetchingNextPage, isError, fetchNextPage } =
    automationsQuery;
  useEffect(() => {
    if (
      !hasCallerAutomations &&
      enabled &&
      hasNextPage &&
      !isFetchingNextPage &&
      !isError
    ) {
      void fetchNextPage();
    }
  }, [
    hasCallerAutomations,
    enabled,
    hasNextPage,
    isFetchingNextPage,
    isError,
    fetchNextPage,
  ]);

  const automationIdSet = useMemo(() => {
    if (options?.automationIds !== undefined) {
      return new Set(options.automationIds);
    }
    return new Set(
      (automationsQuery.data?.automations ?? [])
        .filter((automation) => !isDraftAutomation(automation))
        .map((automation) => automation.id),
    );
  }, [options?.automationIds, automationsQuery.data?.automations]);

  // eslint-disable-next-line query/exhaustive-deps -- The key holds the backend's id, not the Backend object and its API key; queryFn reads that backend.
  const query = useInfiniteQuery({
    queryKey: CONVERSATION_QUERY_KEYS.factory(
      factoryId,
      filter,
      active.backend.id,
      active.orgId,
    ),
    queryFn: ({ pageParam }) =>
      AgentServerConversationService.searchConversations(
        DEFAULT_CONVERSATION_PAGE_SIZE,
        pageParam,
        {
          backend: active.backend,
          orgId: active.orgId,
        },
      ),
    enabled,
    getNextPageParam: (lastPage: AppConversationPage) => lastPage.next_page_id,
    initialPageParam: undefined as string | undefined,
    // Keep polling on /factories/* routes; pause remains scoped to /automations*.
    refetchInterval: isAutomationsRoute(currentPath) ? false : 30_000,
    refetchIntervalInBackground: false,
    meta: { backendId: active.backend.id },
  });

  const conversations = useMemo(() => {
    if (!query.data || automationIdSet.size === 0) return [];
    const items = uniqueById(query.data.pages.flatMap((page) => page.items));
    return items
      .filter((conversation) => {
        const automationId =
          conversation.tags?.[AUTOMATION_ID_TAG_KEY]?.trim() ?? "";
        return Boolean(automationId && automationIdSet.has(automationId));
      })
      .sort((a, b) => updatedAtMs(b) - updatedAtMs(a));
  }, [query.data, automationIdSet]);

  const isAutomationsLoading = hasCallerAutomations
    ? Boolean(options?.isAutomationsLoading)
    : enabled &&
      (automationsQuery.isPending ||
        automationsQuery.isPlaceholderData ||
        automationsQuery.hasNextPage);

  return {
    conversations,
    isLoading: query.isLoading || isAutomationsLoading,
    isError: query.isError,
    error: query.error,
    refetch: query.refetch,
  };
}
