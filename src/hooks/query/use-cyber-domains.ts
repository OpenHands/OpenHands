import { useQuery } from "@tanstack/react-query";
import { listCyberDomains } from "#/api/cloud/cyber-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { getActiveFlavor } from "#/flavors/registry";

export const CYBER_DOMAINS_QUERY_KEY = "cyber-domains";

/**
 * The organization's domains, as the Cloud backend knows them. Idle outside
 * the Cyber flavor, so no other page makes this request.
 */
export function useCyberDomains() {
  const { backend, orgId } = useActiveBackend();

  return useQuery({
    queryKey: [
      CYBER_DOMAINS_QUERY_KEY,
      backend.id,
      backend.connectionRevision ?? 0,
      orgId,
    ],
    queryFn: listCyberDomains,
    enabled: getActiveFlavor()?.id === "cyber" && backend.kind === "cloud",
    meta: { disableToast: true },
  });
}
