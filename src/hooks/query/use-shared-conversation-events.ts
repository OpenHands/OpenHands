import { useInfiniteQuery, type InfiniteData } from "@tanstack/react-query";
import { SharedClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import {
  searchCloudSharedEvents,
  type SharedEventPage,
} from "#/api/cloud/shared-conversation-service.api";

export const useSharedConversationEvents = (
  conversationId?: string,
  /** Refetch on this interval, for a conversation that is still changing. */
  refetchInterval?: number,
) =>
  // `refetchInterval` decides how the pages are asked for, not what they hold,
  // so it is not part of the key.
  // eslint-disable-next-line query/exhaustive-deps
  useInfiniteQuery({
    queryKey: ["shared-conversation-events", conversationId],
    queryFn: ({ pageParam, client, queryKey }): Promise<SharedEventPage> => {
      if (!conversationId) {
        throw new Error("Conversation ID is required");
      }
      if (refetchInterval) {
        // A refetch asks for every loaded page again. Events are only ever
        // added at the end, so a page that has a next page is complete: while
        // polling, the newest page is the only one worth asking for.
        const loaded =
          client.getQueryData<
            InfiniteData<SharedEventPage, string | undefined>
          >(queryKey);
        const page = loaded?.pages[loaded.pageParams.indexOf(pageParam)];
        if (page?.next_page_id) return Promise.resolve(page);
      }
      const request = { conversationId, limit: 100, pageId: pageParam };
      if (getActiveBackend().backend.kind === "cloud") {
        return searchCloudSharedEvents(request);
      }
      return new SharedClient(getAgentServerClientOptions()).searchSharedEvents(
        request,
      ) as Promise<SharedEventPage>;
    },
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (lastPage) => lastPage.next_page_id ?? undefined,
    enabled: !!conversationId,
    refetchInterval,
    retry: false, // Don't retry for shared conversations
    // The shared page renders its own not-found state.
    meta: { disableToast: true },
  });
