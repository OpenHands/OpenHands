import { useQueries } from "@tanstack/react-query";
import AgentProfilesService, {
  type AgentProfile,
} from "#/api/agent-profiles-service/agent-profiles-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import {
  AGENT_PROFILES_QUERY_KEYS,
  AGENT_PROFILES_RETRY_OPTIONS,
  CONFIG_CACHE_OPTIONS,
} from "#/hooks/query/query-keys";

export type AgentItemKind = "llm" | "mcp" | "secret" | "router";

function picksItem(
  profile: AgentProfile,
  kind: AgentItemKind,
  name: string,
): boolean {
  if (kind === "mcp") return profile.mcp_server_refs?.includes(name) ?? false;
  if (kind === "secret") return profile.secret_refs?.includes(name) ?? false;
  if (profile.agent_kind !== "openhands") return false;
  if (kind === "router")
    return (
      profile.enable_classify_and_switch_llm_tool === true &&
      profile.meta_profile_ref === name
    );
  const available = profile.available_llm_profile_refs;
  return (
    profile.llm_profile_ref === name ||
    (Array.isArray(available) && available.includes(name))
  );
}

/**
 * Names of the saved agents that pick an item by name. Reads each agent's own
 * record, since the profile list leaves out secrets and routers.
 */
export function useAgentsUsing(kind: AgentItemKind, name: string): string[] {
  const { backend, orgId } = useActiveBackend();
  const { data } = useAgentProfiles();
  const details = useQueries({
    queries: (data?.profiles ?? []).map((profile) => ({
      queryKey: AGENT_PROFILES_QUERY_KEYS.detail(
        backend.id,
        orgId,
        profile.name,
      ),
      queryFn: () => AgentProfilesService.getProfile(profile.name),
      ...CONFIG_CACHE_OPTIONS,
      ...AGENT_PROFILES_RETRY_OPTIONS,
      meta: { disableToast: true },
    })),
  });

  return details.flatMap(({ data: detail }) =>
    detail && picksItem(detail.profile, kind, name)
      ? [detail.profile.name]
      : [],
  );
}
