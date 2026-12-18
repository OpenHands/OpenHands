import { useQuery } from "@tanstack/react-query";
import { readFactoryCards } from "#/api/factory-cards/factory-cards.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import type {
  MetricCardRead,
  MetricCardReadRequest,
} from "#/types/factory-cards";

export const FACTORY_CARD_READS_QUERY_KEY = ["factory-card-reads"] as const;

/** One read for every card on the page, so every card agrees on "now". */
export function useFactoryCardReads(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
) {
  const active = useActiveBackend();
  const query = useQuery({
    queryKey: [
      ...FACTORY_CARD_READS_QUERY_KEY,
      factoryId,
      requests,
      active.backend.id,
      active.orgId,
    ],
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

  const byId = new Map<string, MetricCardRead>(
    (query.data ?? []).map((read) => [read.cardId, read]),
  );
  return { reads: byId, isLoading: query.isLoading, isError: query.isError };
}
