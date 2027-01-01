import AgentProfilesService, {
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME,
  type AgentProfile,
} from "#/api/agent-profiles-service/agent-profiles-service.api";
import { agentProfileSupportsSkills } from "#/api/agent-profiles-service/profile-field-support";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import { enabledMcpServerRefs } from "#/hooks/mutation/sync-agent-profiles";
import type { Settings, SettingsValue } from "#/types/settings";
import { parseCommand } from "#/utils/acp-command";
import {
  defaultSkillEnablement,
  toProfileSkillFields,
} from "#/utils/skill-enablement";
import type { AgentEditorTarget } from "./agent-editor-url";
import { readLlmSelection, type AgentLlmSelection } from "./agent-llm-refs";
import { newProfileSeed } from "./new-profile-seed";

export interface LoadedAgent {
  /** The saved agent being edited; null for a new one. */
  profile: AgentProfile | null;
  /** The settings a new agent copies from `default`. */
  seed: AgentProfile | null;
  /** What the form opens on. */
  override: Record<string, SettingsValue>;
  llm: AgentLlmSelection;
  /** The stored default LLM profile, when it no longer exists. */
  missingLlmRef: string | null;
}

export interface AgentLoadContext {
  isLocal: boolean;
  settings: Settings | undefined;
  /** Undefined when the list could not be read, so nothing counts as gone. */
  llmProfiles: ProfileInfo[] | undefined;
  activeLlmRef: string;
}

/**
 * Build the `agent_settings`-shaped seed the agent form opens on for a stored
 * profile. The stored ACP command is a shell string; the form expects tokens.
 */
function toAgentSettingsOverride(
  profile: AgentProfile,
): Record<string, SettingsValue> {
  const secretRefs = profile.secret_refs ?? null;
  if (profile.agent_kind === "acp") {
    return {
      agent_kind: "acp",
      mcp_server_refs: profile.mcp_server_refs ?? null,
      secret_refs: secretRefs,
      acp_server: profile.acp_server,
      acp_command: profile.acp_command ? parseCommand(profile.acp_command) : [],
      acp_args: profile.acp_args ?? [],
      acp_model: profile.acp_model ?? "",
      acp_effort: profile.acp_effort ?? "",
    };
  }
  return {
    agent_kind: "openhands",
    mcp_server_refs: profile.mcp_server_refs ?? null,
    enable_classify_and_switch_llm_tool:
      profile.enable_classify_and_switch_llm_tool ?? false,
    meta_profile_ref: profile.meta_profile_ref ?? null,
    tools: (profile.tools as SettingsValue) ?? null,
    tool_concurrency_limit: profile.tool_concurrency_limit,
    secret_refs: secretRefs,
    public_skills: profile.public_skills ?? null,
    disabled_skills: profile.disabled_skills ?? [],
    persona: profile.persona ?? null,
    system_message_suffix: profile.system_message_suffix ?? null,
    condenser: (profile.condenser as SettingsValue) ?? null,
    verification: (profile.verification as unknown as SettingsValue) ?? null,
  };
}

async function loadNewAgent(context: AgentLoadContext): Promise<LoadedAgent> {
  let seed: AgentProfile | null = null;
  if (context.isLocal) {
    try {
      const { profile } = await AgentProfilesService.getProfile(
        WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME,
      );
      seed = newProfileSeed(profile);
    } catch {
      // Without a readable `default`, the editor starts from its own values.
    }
  }
  return {
    profile: null,
    seed,
    // A new profile copies an OpenHands `default`, skills included.
    override: {
      ...(seed
        ? toAgentSettingsOverride(seed)
        : agentProfileSupportsSkills()
          ? toProfileSkillFields(defaultSkillEnablement(context.settings ?? {}))
          : {}),
      agent_kind: "openhands",
    },
    llm: readLlmSelection(
      seed,
      context.llmProfiles?.[0]?.name ?? "",
      context.llmProfiles,
    ),
    missingLlmRef: null,
  };
}

async function loadSavedAgent(
  name: string,
  context: AgentLoadContext,
): Promise<LoadedAgent> {
  // Fetch with encrypted secret exposure so any `skills[].mcp_tools` values
  // arrive as Fernet tokens rather than masks — the save round-trips the
  // stored profile, and posting back a mask would persist it literally (the
  // local save only decrypts tokens).
  const { profile } = await AgentProfilesService.getProfile(name, "encrypted");
  const isSharedDefault =
    context.isLocal && profile.name === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME;
  const override = toAgentSettingsOverride(profile);
  const storedRef =
    profile.agent_kind === "openhands" ? profile.llm_profile_ref : "";
  const isMissing =
    !!storedRef &&
    !isSharedDefault &&
    context.llmProfiles !== undefined &&
    !context.llmProfiles.some((llm) => llm.name === storedRef);
  // `default` runs on the active LLM profile. Any other agent keeps its own,
  // unless that one is gone and another can take its place.
  const defaultRef =
    isSharedDefault || isMissing
      ? context.activeLlmRef || storedRef
      : storedRef;
  return {
    profile,
    seed: null,
    override:
      isSharedDefault && profile.agent_kind === "openhands"
        ? {
            ...override,
            mcp_server_refs: enabledMcpServerRefs(context.settings),
            secret_refs: null,
          }
        : override,
    llm: readLlmSelection(
      profile,
      defaultRef || (profile.agent_kind === "acp" ? context.activeLlmRef : ""),
      context.llmProfiles,
    ),
    missingLlmRef: isMissing ? storedRef : null,
  };
}

export function loadAgent(
  target: AgentEditorTarget,
  context: AgentLoadContext,
): Promise<LoadedAgent> {
  return target.mode === "edit"
    ? loadSavedAgent(target.name, context)
    : loadNewAgent(context);
}
