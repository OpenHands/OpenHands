import { useQuery } from "@tanstack/react-query";
import { getCloudOrganizations } from "#/api/cloud/organization-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCloudIntegrationsConfig } from "./use-cloud-integrations-config";

/**
 * Whether the active cloud org has All Hands Mode on: a Super Admin turned
 * the beta on for the instance, and an Org Admin turned it on for the org on
 * Settings > Organization. Both are off by default, so this is `false` on a
 * local backend, while either answer loads, if either fails to load, and on
 * an app-server that predates the setting. It only decides what the UI
 * offers: the server checks both on every follow-up.
 */
export function useAllHandsModeEnabled(): boolean {
  const { backend, orgId } = useActiveBackend();
  const { data: config } = useCloudIntegrationsConfig();
  const isInstanceEnabled = config?.isAllHandsModeEnabled === true;

  // eslint-disable-next-line @tanstack/query/exhaustive-deps
  const { data } = useQuery({
    queryKey: [
      "all-hands-mode-enabled",
      backend.id,
      orgId,
      backend.connectionRevision ?? 0,
    ],
    queryFn: () => getCloudOrganizations(backend),
    // Skip the org list where the answer would be discarded.
    enabled: backend.kind === "cloud" && !!orgId && isInstanceEnabled,
    staleTime: 1000 * 60 * 5,
    retry: false,
    meta: { disableToast: true },
  });

  if (!isInstanceEnabled) return false;
  const org = data?.items.find((item) => item.id === orgId);
  return org?.enable_all_hands_mode === true;
}
