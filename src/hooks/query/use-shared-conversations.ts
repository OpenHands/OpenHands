import { useInfiniteQuery, type InfiniteData } from "@tanstack/react-query";
import {
  searchCloudSharedConversations,
  type ListedSharedConversation,
  type SharedConversationPage,
} from "#/api/cloud/shared-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { uniqueById } from "#/utils/unique-by-id";
import {
  CONVERSATION_QUERY_KEYS,
  DEFAULT_CONVERSATION_PAGE_SIZE,
} from "./query-keys";

/**
 * A listed row in the shape the conversation list helpers take. The listing
 * returns no trigger or status, and a viewer has no runtime to reach for a
 * conversation someone else shared, so those are null.
 */
const toAppConversation = (
  shared: ListedSharedConversation,
): AppConversation => ({
  id: shared.id,
  created_by_user_id: shared.created_by_user_id,
  selected_repository: shared.selected_repository,
  selected_branch: shared.selected_branch,
  git_provider: shared.git_provider as AppConversation["git_provider"],
  title: shared.title,
  trigger: null,
  pr_number: shared.pr_number,
  tags: shared.tags,
  llm_model: shared.llm_model,
  metrics: shared.metrics as AppConversation["metrics"],
  created_at: shared.created_at,
  updated_at: shared.updated_at,
  execution_status: null,
  conversation_url: null,
  session_api_key: null,
  sandbox_id: null,
  sub_conversation_ids: shared.sub_conversation_ids,
  parent_conversation_id: shared.parent_conversation_id,
});

// A row can come back on a later page when the list shifts between loads.
const selectConversations = (data: InfiniteData<SharedConversationPage>) =>
  uniqueById(data.pages.flatMap((page) => page.items)).map(toAppConversation);

/**
 * The conversations shared with the active cloud org, each one once. The key
 * sits under `["user", "conversations"]`, so the mutations that change a
 * conversation, including the share toggle, refresh this list too.
 */
export const useSharedConversations = () => {
  const { backend, orgId } = useActiveBackend();

  return useInfiniteQuery({
    queryKey: CONVERSATION_QUERY_KEYS.shared(backend.id, orgId),
    queryFn: ({ pageParam }) =>
      searchCloudSharedConversations({
        limit: DEFAULT_CONVERSATION_PAGE_SIZE,
        pageId: pageParam,
      }),
    getNextPageParam: (lastPage: SharedConversationPage) =>
      lastPage.next_page_id,
    initialPageParam: undefined as string | undefined,
    select: selectConversations,
  });
};
