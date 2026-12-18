import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import {
  getAllHandsAuditLog,
  sendAllHandsHeartbeat,
  type AllHandsAuditPage,
} from "#/api/cloud/all-hands-service.api";
import { isTransientRequestError } from "#/utils/transient-error-retry";

/** The cloud backend drops a viewer 45 seconds after their last heartbeat. */
export const ALL_HANDS_HEARTBEAT_INTERVAL_MS = 15_000;

export const allHandsStateQueryKey = (conversationId?: string) => [
  "all-hands",
  conversationId,
];

/**
 * The All Hands state of a conversation that an automation running as a
 * service account started: who is viewing it, the follow-ups members sent and
 * whether the caller may send one.
 *
 * Each fetch is also the caller's heartbeat, so it repeats while the
 * conversation is open, and keeps repeating after a failure that can pass,
 * such as a server or network error. It stays without data, and stops
 * repeating, once the answer is final: the backend answers 404 for any other
 * conversation, and a backend older than All Hands Mode has no such route.
 * Cloud backends only.
 */
export const useAllHandsState = (conversationId?: string) =>
  useQuery({
    queryKey: allHandsStateQueryKey(conversationId),
    queryFn: () => sendAllHandsHeartbeat(conversationId!),
    enabled: !!conversationId,
    refetchInterval: (query) =>
      query.state.status === "error" &&
      !isTransientRequestError(query.state.error)
        ? false
        : ALL_HANDS_HEARTBEAT_INTERVAL_MS,
    retry: false,
    meta: { disableToast: true },
  });

/** The conversation's audit log, oldest first. Owners and Admins only. */
export const useAllHandsAuditLog = (
  conversationId: string | undefined,
  { enabled }: { enabled: boolean },
) =>
  useInfiniteQuery({
    queryKey: ["all-hands-audit", conversationId],
    queryFn: ({ pageParam }): Promise<AllHandsAuditPage> =>
      getAllHandsAuditLog(conversationId!, pageParam),
    initialPageParam: undefined as string | undefined,
    getNextPageParam: (lastPage) => lastPage.next_page_id ?? undefined,
    enabled: enabled && !!conversationId,
    retry: false,
  });
