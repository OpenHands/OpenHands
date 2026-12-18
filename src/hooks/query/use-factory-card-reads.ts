import { useEffect, useMemo } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  readFactoryCards,
  streamFactoryCards,
} from "#/api/factory-cards/factory-cards.api";
import { isSampleCardId } from "#/api/factory-cards/fixtures";
import { useActiveBackend } from "#/contexts/active-backend-context";
import type {
  MetricCardRead,
  MetricCardReadRequest,
} from "#/types/factory-cards";

export const FACTORY_CARD_READS_QUERY_KEY = ["factory-card-reads"] as const;
const STREAM_RECONNECT_DELAY_MS = 1000;

/** One read for every card on the page, so every card agrees on "now". */
export function useFactoryCardReads(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
) {
  const active = useActiveBackend();
  const queryClient = useQueryClient();
  const queryKey = useMemo(
    () =>
      [
        ...FACTORY_CARD_READS_QUERY_KEY,
        factoryId,
        requests,
        active.backend.id,
        active.orgId,
      ] as const,
    [active.backend.id, active.orgId, factoryId, requests],
  );
  const query = useQuery({
    queryKey,
    queryFn: () => readFactoryCards(factoryId, requests),
    // Keep the numbers on screen while a changed list loads, but not another factory's.
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === factoryId ? previous : undefined,
    enabled: requests.length > 0,
    staleTime: 60 * 1000,
    retry: false,
    refetchOnWindowFocus: false,
    meta: { disableToast: true },
  });

  useEffect(() => {
    const live = requests.filter(({ cardId }) => !isSampleCardId(cardId));
    if (live.length === 0 || !query.isSuccess) return undefined;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | undefined;

    const start = () => {
      controller = new AbortController();
      void streamFactoryCards(factoryId, live, {
        signal: controller.signal,
        onCard: (card) => {
          queryClient.setQueryData<MetricCardRead[]>(queryKey, (current) => {
            const reads = current ?? [];
            const index = reads.findIndex(
              (read) => read.cardId === card.cardId,
            );
            if (index === -1) return [...reads, card];
            const next = [...reads];
            next[index] = card;
            return next;
          });
        },
      })
        .catch(() => undefined)
        .finally(() => {
          if (!cancelled) {
            timer = setTimeout(start, STREAM_RECONNECT_DELAY_MS);
          }
        });
    };

    start();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      controller?.abort();
    };
  }, [factoryId, query.isSuccess, queryClient, queryKey, requests]);

  const byId = new Map<string, MetricCardRead>(
    (query.data ?? []).map((read) => [read.cardId, read]),
  );
  return { reads: byId, isLoading: query.isLoading, isError: query.isError };
}
