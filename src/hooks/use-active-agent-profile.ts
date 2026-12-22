import type { AgentKind } from "@openhands/typescript-client";
import {
  launchableAgentProfiles,
  type ScopedAgentProfileSummary,
} from "#/api/agent-profiles-service/agent-profile-scope";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
import { useSettings } from "#/hooks/query/use-settings";
import { useActiveBackend } from "#/contexts/active-backend-context";

/**
 * The agent profile the user has activated — the authoritative "current agent"
 * now that Settings → Agent IS the profile library (#1571). `activate` is
 * pointer-only and never writes `settings.agent_settings`, so the active
 * profile — not the global agent settings — is the source of truth for what
 * kind of agent (OpenHands vs ACP) is in effect.
 *
 * Cached profile data survives a failed refetch; `isError` is set only when a
 * failed fetch left nothing to decide from, and `agentKind` is then
 * `undefined`. Without an active profile `agentKind` comes from the global
 * agent settings only while the list loads, and on Cloud, which can launch
 * without one. A local server always keeps a profile active.
 *
 * On Cloud the active profile may be the organization's. With Agent Profiles
 * off, launches ignore it, so it is not resolved.
 */
export function useActiveAgentProfile(): {
  activeProfile: ScopedAgentProfileSummary | null;
  agentKind: AgentKind | undefined;
  isLoading: boolean;
  isError: boolean;
} {
  const { data, isLoading, isError: queryError } = useAgentProfiles();
  const { data: settings } = useSettings();
  const { backend } = useActiveBackend();
  const agentProfilesAvailable = useAgentProfileAvailability();
  const activeId = data?.active_agent_profile_id ?? null;
  const candidates: ScopedAgentProfileSummary[] = agentProfilesAvailable
    ? launchableAgentProfiles(data)
    : (data?.profiles ?? []);
  const activeProfile =
    candidates.find((p) => p.id != null && p.id === activeId) ?? null;
  const isError = queryError && !data;
  const settingsKind = settings?.agent_settings?.agent_kind;
  let agentKind: AgentKind | undefined;
  if (activeProfile) agentKind = activeProfile.agent_kind;
  else if (
    !isError &&
    (isLoading || backend.kind === "cloud") &&
    (settingsKind === "acp" || settingsKind === "openhands")
  )
    agentKind = settingsKind;
  return { activeProfile, agentKind, isLoading, isError };
}

export function useActiveAgentKind(): AgentKind | undefined {
  return useActiveAgentProfile().agentKind;
}
