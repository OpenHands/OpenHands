import { useMemo } from "react";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { usePaginatedConversations } from "./use-paginated-conversations";

export function useFactoryConversations(automationIds: readonly string[]) {
  const query = usePaginatedConversations();

  const conversations = useMemo<AppConversation[]>(() => {
    const idSet = new Set(automationIds);
    if (idSet.size === 0 || !query.data?.pages) return [];

    const matched: AppConversation[] = [];
    for (const page of query.data.pages) {
      for (const conversation of page.items) {
        const automationId = conversation.tags?.automationid;
        if (automationId && idSet.has(automationId)) {
          matched.push(conversation);
        }
      }
    }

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
  };
}
