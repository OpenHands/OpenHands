import { useMemo } from "react";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import {
  ARCHIVED_CONVERSATION_TAG_KEY,
  hasConversationTagFlag,
} from "#/utils/conversation-tag-flags";
import { uniqueById } from "#/utils/unique-by-id";
import { usePaginatedConversations } from "./use-paginated-conversations";

/**
 * Factory-scoped conversations matched by `automationid` tag over
 * already-loaded pages, excluding explicitly archived runs.
 */
export function useFactoryConversations(automationIds: readonly string[]) {
  const query = usePaginatedConversations();

  const conversations = useMemo<AppConversation[]>(() => {
    const idSet = new Set(automationIds);
    if (idSet.size === 0 || !query.data?.pages) return [];

    const unique = uniqueById(query.data.pages.flatMap((page) => page.items));

    const matched = unique.filter((conversation) => {
      const automationId = conversation.tags?.automationid;
      return (
        Boolean(automationId && idSet.has(automationId)) &&
        !hasConversationTagFlag(
          conversation.tags,
          ARCHIVED_CONVERSATION_TAG_KEY,
        )
      );
    });

    matched.sort(
      (a, b) =>
        new Date(b.updated_at).getTime() - new Date(a.updated_at).getTime(),
    );
    return matched;
  }, [automationIds, query.data?.pages]);

  return {
    conversations,
    totalCount: conversations.length,
    isLoading: query.isLoading,
    isError: query.isError,
    dataUpdatedAt: query.dataUpdatedAt,
  };
}
