import { useQuery } from "@tanstack/react-query";
import { fetchCloudAgentProfileLaunchOptions } from "#/api/cloud/agent-profiles-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  AGENT_PROFILE_LAUNCH_OPTIONS_QUERY_KEYS,
  AGENT_PROFILES_RETRY_OPTIONS,
  CONFIG_CACHE_OPTIONS,
} from "#/hooks/query/query-keys";

interface UseAgentProfileLaunchOptionsOptions {
  enabled?: boolean;
}

export function useAgentProfileLaunchOptions(
  options: UseAgentProfileLaunchOptionsOptions = {},
) {
  const { backend, orgId } = useActiveBackend();
  return useQuery({
    queryKey: AGENT_PROFILE_LAUNCH_OPTIONS_QUERY_KEYS.byBackend(
      backend.id,
      orgId,
    ),
    queryFn: fetchCloudAgentProfileLaunchOptions,
    enabled: backend.kind === "cloud" && (options.enabled ?? true),
    ...CONFIG_CACHE_OPTIONS,
    ...AGENT_PROFILES_RETRY_OPTIONS,
    meta: { disableToast: true },
  });
}
