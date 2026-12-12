import {
  useInfiniteQuery,
  useMutation,
  useQuery,
  useQueryClient,
} from "@tanstack/react-query";

import {
  InboxService,
  type InboxGroup,
} from "#/api/inbox-service/inbox-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useIsExperimentalFeatureEnabled } from "./use-experimental-features";

/** The experimental feature that turns the inbox on, per backend. */
export const INBOX_FEATURE_KEY = "inbox";

/** Rows per page of one group. */
export const INBOX_PAGE_SIZE = 20;

/** Conversations change state on their own, so the inbox is polled. */
const INBOX_REFRESH_MS = 10_000;

/**
 * Every inbox query sits under ["inbox", backend, revision], so a resolve or
 * a reopen refreshes the counts and every group at once.
 */
export const inboxQueryRoot = (backend: {
  id: string;
  connectionRevision?: number;
}) => ["inbox", backend.id, backend.connectionRevision ?? 0] as const;

/**
 * Whether the active backend has the inbox on (Settings › Experimental). The
 * sidebar groups every conversation by what it needs from the user while it
 * is, and keeps its ordinary list while it is not.
 */
export function useInboxEnabled(): boolean {
  const { backend } = useActiveBackend();
  const enabled = useIsExperimentalFeatureEnabled(INBOX_FEATURE_KEY);
  return backend.kind === "local" && enabled;
}

/** How many conversations each group holds. */
export function useInboxCounts() {
  const { backend } = useActiveBackend();
  const enabled = useInboxEnabled();
  return useQuery({
    queryKey: [...inboxQueryRoot(backend), "counts"],
    queryFn: async () => (await InboxService.getInbox()).counts,
    enabled,
    refetchInterval: INBOX_REFRESH_MS,
    refetchIntervalInBackground: false,
    meta: { disableToast: true },
  });
}

/** One group's conversations, a page at a time; fetched only while `open`. */
export function useInboxGroup(group: InboxGroup, open: boolean) {
  const { backend } = useActiveBackend();
  const enabled = useInboxEnabled();
  return useInfiniteQuery({
    queryKey: [...inboxQueryRoot(backend), "group", group],
    queryFn: ({ pageParam }) =>
      InboxService.getInbox({
        group,
        pageId: pageParam,
        limit: INBOX_PAGE_SIZE,
      }),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_page_id,
    enabled: enabled && open,
    refetchInterval: INBOX_REFRESH_MS,
    refetchIntervalInBackground: false,
    meta: { disableToast: true },
  });
}

/** Resolve or reopen a conversation for the user, then refresh the inbox. */
export function useSetInboxResolved() {
  const { backend } = useActiveBackend();
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: ({
      conversationId,
      resolved,
    }: {
      conversationId: string;
      resolved: boolean;
    }) =>
      resolved
        ? InboxService.resolveConversation(conversationId)
        : InboxService.reopenConversation(conversationId),
    onSettled: () =>
      queryClient.invalidateQueries({ queryKey: inboxQueryRoot(backend) }),
  });
}
