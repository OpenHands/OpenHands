import type {
  AgentProfileListResponse as SdkAgentProfileListResponse,
  AgentProfileSummary,
} from "@openhands/typescript-client";

/** Cloud reports who owns a profile; a local server omits `scope`. */
export type ScopedAgentProfileSummary = AgentProfileSummary & {
  scope?: "personal" | "org";
};

/**
 * `profiles` holds only the profiles the user edits by name. On Cloud,
 * `launchable_profiles` adds the organization's, which can be activated and
 * launched by id but never read or written through the name-keyed calls: those
 * are pinned to personal scope and would hit a personal profile of that name.
 */
export type AgentProfileListResponse = SdkAgentProfileListResponse & {
  launchable_profiles?: ScopedAgentProfileSummary[];
};

export const isOrgAgentProfile = (
  profile: ScopedAgentProfileSummary | null | undefined,
): boolean => profile?.scope === "org";

/** Every profile a conversation can launch from, whoever owns it. */
export const launchableAgentProfiles = (
  list: AgentProfileListResponse | null | undefined,
): ScopedAgentProfileSummary[] =>
  list?.launchable_profiles ?? list?.profiles ?? [];
