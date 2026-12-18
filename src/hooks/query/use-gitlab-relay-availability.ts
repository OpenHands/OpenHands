import { useQuery } from "@tanstack/react-query";
import { getCloudGitLabRelayAvailability } from "#/api/cloud/gitlab-relay-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { GITLAB_RELAY_QUERY_KEYS } from "./query-keys";

/**
 * Probe whether the active cloud backend + org offers the Enterprise GitLab
 * relay. Keyed by backend id + org id so switching either re-keys the cache.
 *
 * Fails closed: older deployments answer 404 (or any other error) and the
 * opt-in stays hidden. No retries and no global error toast — absence of the
 * route is an expected state, not a failure.
 */
export function useGitLabRelayAvailability({ enabled }: { enabled: boolean }) {
  const { backend, orgId } = useActiveBackend();
  const isCloud = backend.kind === "cloud";

  const query = useQuery({
    queryKey: GITLAB_RELAY_QUERY_KEYS.availability(backend.id, orgId),
    queryFn: getCloudGitLabRelayAvailability,
    enabled: enabled && isCloud,
    retry: false,
    staleTime: 1000 * 60,
    meta: { disableToast: true },
  });

  const isAvailable =
    enabled && isCloud && !query.isError && query.data?.available === true;

  return {
    isAvailable,
    /** The probe has not answered yet for an eligible selection. */
    isPending: enabled && isCloud && query.isPending,
    gitProviderId: isAvailable ? (query.data?.git_provider_id ?? null) : null,
    refetch: query.refetch,
  };
}
