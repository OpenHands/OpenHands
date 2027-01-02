import { useQuery } from "@tanstack/react-query";
import { listCloudFlavors } from "#/api/cloud/flavors-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { getActiveFlavor } from "#/flavors/registry";

/**
 * The ids of the flavors the signed-in user may open, as the Cloud backend
 * decides for the organization they are working in.
 *
 * Idle unless this page was opened under a flavor's mount, so the build's own
 * path never makes this request.
 */
export function useEnabledFlavors() {
  const { backend, orgId } = useActiveBackend();

  return useQuery({
    queryKey: [
      "enabled-flavors",
      backend.id,
      backend.connectionRevision ?? 0,
      orgId,
    ],
    queryFn: listCloudFlavors,
    enabled: getActiveFlavor() !== null && backend.kind === "cloud",
    staleTime: 5 * 60_000,
    retry: false,
    meta: { disableToast: true },
  });
}
