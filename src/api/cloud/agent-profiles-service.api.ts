import type {
  AgentProfile,
  AgentProfileSaveInput,
  AgentProfileListResponse,
  AgentProfileDetailResponse,
  AgentProfileMutationResponse,
  ActivateAgentProfileResponse,
} from "@openhands/typescript-client";
import { getActiveBackend } from "../backend-registry/active-store";
import type { Backend } from "../backend-registry/types";
import { callCloudProxy } from "./proxy";

/**
 * Cloud transport for the Agent Profiles surface. Agent Canvas owns personal
 * Agent Profiles in cloud mode, while launch resources may be inherited from
 * the organization. Name-keyed profile CRUD therefore pins scope=personal.
 */

const BASE = "/api/agent-profiles";
const PERSONAL_SCOPE = "scope=personal";

type ScopedSummary = AgentProfileListResponse["profiles"][number] & {
  scope?: "personal" | "org";
};

export interface LaunchOptionBase {
  id: string;
  name: string;
  scope: "personal" | "org";
  editable: boolean;
}

export interface LaunchLlmProfileOption extends LaunchOptionBase {
  model?: string | null;
  base_url?: string | null;
  api_key_set?: boolean;
  provider_connection_id?: string | null;
  provider_connection_broken?: boolean;
}

export interface LaunchMcpServerOption extends LaunchOptionBase {
  type?: string | null;
  description?: string | null;
  managed_by?: string | null;
  connected?: boolean | null;
}

export interface LaunchSecretOption extends LaunchOptionBase {
  description?: string | null;
}

export interface LaunchSkillOption {
  id: string;
  name: string;
  description?: string | null;
  source: string;
  scope: "instance" | "org" | "personal";
}

// Cloud App-API extension to the pinned SDK's native profile shape.
export interface CloudProfileSkillFields {
  /** Omitted/null inherits Cloud defaults; an array is the exact allowlist. */
  skill_refs?: string[] | null;
}

export type CloudAgentProfileDetailResponse = Omit<
  AgentProfileDetailResponse,
  "profile"
> & {
  profile:
    | (Extract<AgentProfile, { agent_kind: "openhands" }> &
        CloudProfileSkillFields)
    | Extract<AgentProfile, { agent_kind: "acp" }>;
};

export type CloudAgentProfileSaveInput =
  | (Extract<AgentProfileSaveInput, { agent_kind: "openhands" }> &
      CloudProfileSkillFields)
  | Extract<AgentProfileSaveInput, { agent_kind: "acp" }>;

export interface AgentProfileLaunchOptionsResponse {
  llm_profiles: LaunchLlmProfileOption[];
  mcp_servers: LaunchMcpServerOption[];
  secrets: LaunchSecretOption[];
  skills?: LaunchSkillOption[];
  capabilities: {
    agent_profile_scope: "personal";
    can_select_skills?: boolean;
    can_reference_org_llm_profiles: boolean;
    can_reference_org_mcp_servers: boolean;
    can_reference_org_secrets: boolean;
    can_create_personal_llm_profiles: boolean;
    can_create_personal_mcp_servers: boolean;
    can_create_personal_secrets: boolean;
  };
}

function activeCloudBackend(): Backend {
  const active = getActiveBackend().backend;
  if (active.kind !== "cloud") {
    throw new Error("Cloud agent-profile call requires a cloud backend.");
  }
  return active;
}

export async function listCloudAgentProfiles(): Promise<AgentProfileListResponse> {
  const response = await callCloudProxy<AgentProfileListResponse>({
    backend: activeCloudBackend(),
    method: "GET",
    path: BASE,
  });
  const personalProfiles = (response.profiles as ScopedSummary[]).filter(
    (profile) => profile.scope !== "org",
  );
  // An org profile can be active without belonging to the editable list.
  return { ...response, profiles: personalProfiles };
}

export async function getCloudAgentProfile(
  name: string,
): Promise<CloudAgentProfileDetailResponse> {
  return callCloudProxy<CloudAgentProfileDetailResponse>({
    backend: activeCloudBackend(),
    method: "GET",
    path: `${BASE}/${encodeURIComponent(name)}?${PERSONAL_SCOPE}`,
  });
}

export async function saveCloudAgentProfile(
  name: string,
  profile: CloudAgentProfileSaveInput,
): Promise<AgentProfileMutationResponse> {
  return callCloudProxy<AgentProfileMutationResponse>({
    backend: activeCloudBackend(),
    method: "POST",
    path: `${BASE}/${encodeURIComponent(name)}?${PERSONAL_SCOPE}`,
    body: profile,
  });
}

export async function deleteCloudAgentProfile(
  name: string,
): Promise<AgentProfileMutationResponse> {
  return callCloudProxy<AgentProfileMutationResponse>({
    backend: activeCloudBackend(),
    method: "DELETE",
    path: `${BASE}/${encodeURIComponent(name)}?${PERSONAL_SCOPE}`,
  });
}

export async function renameCloudAgentProfile(
  name: string,
  newName: string,
): Promise<AgentProfileMutationResponse> {
  return callCloudProxy<AgentProfileMutationResponse>({
    backend: activeCloudBackend(),
    method: "POST",
    path: `${BASE}/${encodeURIComponent(name)}/rename?${PERSONAL_SCOPE}`,
    body: { new_name: newName },
  });
}

export async function activateCloudAgentProfile(
  profileId: string,
): Promise<ActivateAgentProfileResponse> {
  return callCloudProxy<ActivateAgentProfileResponse>({
    backend: activeCloudBackend(),
    method: "POST",
    path: `${BASE}/${encodeURIComponent(profileId)}/activate`,
    body: {},
  });
}

export async function fetchCloudAgentProfileLaunchOptions(): Promise<AgentProfileLaunchOptionsResponse> {
  return callCloudProxy<AgentProfileLaunchOptionsResponse>({
    backend: activeCloudBackend(),
    method: "GET",
    path: `${BASE}/launch-options`,
  });
}
