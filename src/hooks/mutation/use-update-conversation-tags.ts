import {
  useMutation,
  useQueryClient,
  type Query,
  type QueryKey,
} from "@tanstack/react-query";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type {
  AppConversation,
  AppConversationPage,
} from "#/api/conversation-service/agent-server-conversation-service.types";
import type { ResolvedActiveBackend } from "#/api/backend-registry/types";
import { assertActiveEnvironment } from "#/utils/assert-active-environment";

export interface UpdateConversationTagsVariables {
  conversationId: string;
  /** The tag map the editor was opened with. */
  currentTags: Record<string, string> | null | undefined;
  /** The complete map the editor confirmed. */
  tags: Record<string, string>;
  /** The backend and organization the editor was opened in. */
  scope: ResolvedActiveBackend;
}

/**
 * Conversation queries end with their `(backendId, orgId)` scope:
 * `["user", "conversation", id, backendId, orgId]` and
 * `["user", "conversations", ..., backendId, orgId]`.
 */
function isScopedConversationQuery(
  queryKey: QueryKey,
  conversationId: string,
  scope: ResolvedActiveBackend,
): boolean {
  if (queryKey[0] !== "user" || queryKey.length < 4) return false;
  const [backendId, orgId] = queryKey.slice(-2);
  if (backendId !== scope.backend.id || orgId !== scope.orgId) return false;
  return (
    queryKey[1] === "conversations" ||
    (queryKey[1] === "conversation" && queryKey[2] === conversationId)
  );
}

function withSavedTags(
  old: unknown,
  conversationId: string,
  tags: Record<string, string> | null | undefined,
): unknown {
  const apply = (conversation: AppConversation) =>
    conversation?.id === conversationId
      ? { ...conversation, tags: tags ?? null }
      : conversation;
  if (Array.isArray(old)) return old.map(apply);
  if (old && typeof old === "object") {
    const pages = (old as { pages?: unknown }).pages;
    if (Array.isArray(pages)) {
      return {
        ...old,
        pages: (pages as AppConversationPage[]).map((page) => ({
          ...page,
          items: page.items.map(apply),
        })),
      };
    }
    if ((old as AppConversation).id === conversationId) {
      return apply(old as AppConversation);
    }
  }
  return old;
}

/**
 * Saves the tag editor's result. The write and every cache it touches are
 * pinned to the backend and organization the editor was opened in: a save
 * after a switch fails instead of writing elsewhere, and nothing changes in
 * the cache until the server accepts the save, so a rejected save leaves the
 * editor's draft as the only copy of the user's edits.
 */
export const useUpdateConversationTags = () => {
  const queryClient = useQueryClient();

  return useMutation({
    // The tag editor shows a failed save inline, next to the draft it keeps.
    meta: { disableToast: true },
    // Offline, the default "online" mode pauses the save and replays it on
    // reconnect, leaving the editor locked meanwhile. Send it now so it fails
    // into the editor's error state, and never retry it behind the user.
    networkMode: "always",
    retry: false,
    mutationFn: ({
      conversationId,
      currentTags,
      tags,
      scope,
    }: UpdateConversationTagsVariables) => {
      assertActiveEnvironment(scope);
      return AgentServerConversationService.saveConversationTagEdits(
        conversationId,
        currentTags,
        tags,
        scope,
      );
    },
    onSuccess: (conversation, { conversationId, scope }) => {
      // Without a tag map in the response, the refetch below fills it in.
      if (conversation.tags === undefined) return;
      queryClient.setQueriesData<unknown>(
        {
          predicate: (query: Query) =>
            isScopedConversationQuery(query.queryKey, conversationId, scope),
        },
        (old: unknown) => withSavedTags(old, conversationId, conversation.tags),
      );
    },
    // Not returned: the save would otherwise wait for this refetch, which
    // pauses while offline.
    onSettled: (_data, _error, { conversationId, scope }) => {
      void queryClient.invalidateQueries({
        predicate: (query: Query) =>
          isScopedConversationQuery(query.queryKey, conversationId, scope),
      });
    },
  });
};
