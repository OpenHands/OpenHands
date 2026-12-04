import { useQuery } from "@tanstack/react-query";
import MarketplacesService from "#/api/marketplaces-service";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { MARKETPLACES_QUERY_KEYS } from "./query-keys";

/**
 * The marketplaces the local agent-server knows: the OpenHands extensions
 * default, operator entries, and the ones the user added. A Cloud backend has
 * no such list yet, and an older agent-server answers 404; the Marketplace
 * then says it is unavailable.
 */
export function useMarketplaces() {
  const { backend, orgId } = useActiveBackend();
  return useQuery({
    queryKey: MARKETPLACES_QUERY_KEYS.list(backend.id, orgId),
    queryFn: () => MarketplacesService.list(),
    enabled: backend.kind === "local",
    retry: false,
    meta: { disableToast: true },
  });
}

/**
 * Every marketplace's entries and errors, fetched together. Not kept fresh
 * across pages: install state changes when something is installed or removed
 * on its own page.
 */
export function useMarketplaceCatalog(enabled: boolean) {
  const { backend, orgId } = useActiveBackend();
  return useQuery({
    queryKey: MARKETPLACES_QUERY_KEYS.catalog(backend.id, orgId),
    queryFn: () => MarketplacesService.getCatalog(),
    enabled: enabled && backend.kind === "local",
    retry: false,
    meta: { disableToast: true },
  });
}
