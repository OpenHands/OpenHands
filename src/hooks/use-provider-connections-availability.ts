import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCanManageOrgProfiles } from "./use-can-manage-org-profiles";

export function useSupportsProviderConnections() {
  const { backend, orgId } = useActiveBackend();
  return backend.kind === "local" || (backend.kind === "cloud" && !!orgId);
}

export function useCanManageProviderConnections() {
  const supported = useSupportsProviderConnections();
  const canManage = useCanManageOrgProfiles();
  return supported && canManage;
}
