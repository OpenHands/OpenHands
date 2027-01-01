import type { AgentKind } from "@openhands/typescript-client";
import type { AgentProfileSummary } from "#/api/agent-profiles-service/agent-profiles-service.api";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useSettings } from "#/hooks/query/use-settings";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useModelStore } from "#/stores/model-store";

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
 */
export function useActiveAgentProfile(): {
  activeProfile: AgentProfileSummary | null;
  agentKind: AgentKind | undefined;
  isLoading: boolean;
  isError: boolean;
} {
  const { data, isLoading, isError: queryError } = useAgentProfiles();
  const { data: settings } = useSettings();
  const { backend } = useActiveBackend();
  const { conversationId } = useOptionalConversationId();
  const homeAgentProfileId = useModelStore((s) => s.homeAgentProfileId);
  const storedActiveId = data?.active_agent_profile_id ?? null;
  const heldHomeProfileId =
    !conversationId &&
    backend.kind === "local" &&
    homeAgentProfileId &&
    data?.profiles?.some((p) => p.id === homeAgentProfileId)
      ? homeAgentProfileId
      : null;
  const activeId = heldHomeProfileId ?? storedActiveId;
  const activeProfile =
    data?.profiles?.find((p) => p.id != null && p.id === activeId) ?? null;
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
