import { assertActiveEnvironment } from "#/utils/assert-active-environment";
import {
  useMutation,
  useQueryClient,
  type InfiniteData,
  type Query,
  type QueryKey,
} from "@tanstack/react-query";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type {
  AppConversation,
  AppConversationPage,
} from "#/api/conversation-service/agent-server-conversation-service.types";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { CONVERSATION_QUERY_KEYS } from "../query/query-keys";

function isScopedConversationListQuery(
  queryKey: QueryKey,
  backendId: string,
  orgId: string | null,
): boolean {
  return (
    queryKey[0] === "user" &&
    queryKey[1] === "conversations" &&
    queryKey.length >= 4 &&
    queryKey[queryKey.length - 2] === backendId &&
    queryKey[queryKey.length - 1] === orgId
  );
}

export const useUpdateConversation = () => {
  const queryClient = useQueryClient();
  const { backend, orgId } = useActiveBackend();
  const matchesScopedList = (query: Query) =>
    isScopedConversationListQuery(query.queryKey, backend.id, orgId);
  const detailKey = (id: string) =>
    CONVERSATION_QUERY_KEYS.detail(id, backend.id, orgId);

  return useMutation({
    mutationFn: (variables: { conversationId: string; newTitle: string }) => {
      assertActiveEnvironment({ backend, orgId });
      return AgentServerConversationService.updateConversationTitle(
        variables.conversationId,
        variables.newTitle,
      );
    },
    onMutate: async ({ conversationId, newTitle }) => {
      await Promise.all([
        queryClient.cancelQueries({ predicate: matchesScopedList }),
        queryClient.cancelQueries({
          queryKey: detailKey(conversationId),
          exact: true,
        }),
      ]);
      const previousLists = queryClient.getQueriesData<
        InfiniteData<AppConversationPage>
      >({
        predicate: matchesScopedList,
      });
      const previousDetail = queryClient.getQueryData<AppConversation>(
        detailKey(conversationId),
      );
      const rename = (conversation: AppConversation) =>
        conversation.id === conversationId
          ? {
              ...conversation,
              title: newTitle,
              title_generation: null,
              updated_at: new Date().toISOString(),
            }
          : conversation;
      queryClient.setQueriesData<InfiniteData<AppConversationPage>>(
        { predicate: matchesScopedList },
        (old) =>
          old && Array.isArray(old.pages)
            ? {
                ...old,
                pages: old.pages.map((page) => ({
                  ...page,
                  items: page.items.map(rename),
                })),
              }
            : old,
      );
      queryClient.setQueryData<AppConversation>(
        detailKey(conversationId),
        (old) => (old ? rename(old) : old),
      );
      return { previousLists, previousDetail };
    },
    onError: (_error, variables, context) => {
      context?.previousLists.forEach(([queryKey, data]) => {
        queryClient.setQueryData(queryKey, data);
      });
      if (context?.previousDetail)
        queryClient.setQueryData(
          detailKey(variables.conversationId),
          context.previousDetail,
        );
    },
    onSettled: (_data, _error, variables) => {
      void queryClient.invalidateQueries({ predicate: matchesScopedList });
      void queryClient.invalidateQueries({
        queryKey: detailKey(variables.conversationId),
        exact: true,
      });
    },
  });
};
