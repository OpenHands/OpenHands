import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCloudIntegrationsConfig } from "#/hooks/query/use-cloud-integrations-config";

/** Preserve local defaults while Cloud rolls out unified agent profiles by flag. */
export function useAgentProfileAvailability(): boolean {
  const { backend } = useActiveBackend();
  const { data: config } = useCloudIntegrationsConfig();
  if (backend.kind !== "cloud") return true;
  if (config?.deploymentMode === "self_hosted") {
    return config.isAgentProfilesEnabled === true;
  }
  return config?.isUnifiedAgentProfilesEnabled === true;
}
