import type { BackendKind } from "#/api/backend-registry/types";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCanManageOrgProfiles } from "./use-can-manage-org-profiles";

// Read-only profile lists can resolve connection names even for members who
// cannot edit them. Only the local and org-scoped routes support this lookup.
export function supportsProviderConnections(
  kind: BackendKind,
  orgId?: string | null,
) {
  return kind === "local" || (kind === "cloud" && !!orgId);
}

export function useProviderConnectionAvailability() {
  const { backend, orgId } = useActiveBackend();
  const canManageProfiles = useCanManageOrgProfiles();
  return {
    canManageProfiles,
    canManageConnections:
      canManageProfiles && supportsProviderConnections(backend.kind, orgId),
  };
}
