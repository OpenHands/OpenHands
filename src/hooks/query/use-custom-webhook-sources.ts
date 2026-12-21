import { useQuery } from "@tanstack/react-query";
import AutomationService from "#/api/automation-service/automation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { AUTOMATION_WEBHOOK_QUERY_KEYS } from "./query-keys";

/** The service's largest page of custom webhook sources. */
const SOURCE_PAGE_SIZE = 100;

/**
 * The organization's registered custom webhook sources, for checking how each
 * was registered. Undefined while unknown, including when the caller may not
 * list them, so a consumer falls back to the source names it was given.
 */
export function useCustomWebhookSources({ enabled }: { enabled: boolean }) {
  const { backend, orgId } = useActiveBackend();
  return useQuery({
    queryKey: AUTOMATION_WEBHOOK_QUERY_KEYS.sources(
      backend.id,
      orgId,
      backend.connectionRevision ?? 0,
    ),
    queryFn: async () => {
      const page = await AutomationService.listCustomWebhooks({
        limit: SOURCE_PAGE_SIZE,
        offset: 0,
      });
      // A partial list cannot prove a source is missing.
      return page.total > page.webhooks.length ? null : page.webhooks;
    },
    enabled,
    retry: false,
    staleTime: 1000 * 60,
    meta: { disableToast: true },
  });
}
