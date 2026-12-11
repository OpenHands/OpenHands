import { useCallback } from "react";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useExperimentalFeatures } from "#/hooks/query/use-experimental-features";
import { PROJECTS_FEATURE_KEY } from "#/hooks/query/use-projects";

/**
 * Agent profiles the Agent Server makes for a project's coordinator and its
 * workers (SDK `project_profiles.PROJECT_PROFILE_NAMES`; the server finds them
 * by these names too). A normal conversation started from one gets neither
 * the role's prompt nor the project tools, which only a project launch adds.
 */
export const PROJECT_AGENT_PROFILE_NAMES: ReadonlySet<string> = new Set([
  "project-coordinator",
  "project-worker",
]);

/**
 * The LLM profile of Projects' auto-resolve judge (SDK
 * `RESOLUTION_JUDGE_PROFILE_NAME`). It is made as a copy of a conversation's
 * LLM, so it often runs the same model as the conversation; it is a normal
 * profile otherwise.
 */
export const PROJECT_JUDGE_LLM_PROFILE_NAME = "resolution_judge";

/**
 * Whether Projects may be on for the active backend: on, or not known yet.
 * A reserved name counts as reserved until the switches load, so nothing
 * offers it during the wait. Always false where Projects can't run.
 */
function useProjectsMayBeOn(): boolean {
  const { backend } = useActiveBackend();
  const { data } = useExperimentalFeatures();
  if (backend.kind !== "local") return false;
  if (!data) return true;
  return data.some(
    (feature) => feature.key === PROJECTS_FEATURE_KEY && feature.enabled,
  );
}

/** Whether an agent profile's name is one Projects keeps for itself. */
export const isProjectAgentProfileName = (name: string) =>
  PROJECT_AGENT_PROFILE_NAMES.has(name);

/**
 * Whether an agent profile is reserved for Projects, so nothing offers it for
 * a normal conversation. It stays editable in Settings. Always false while
 * Projects is off, so the app is unchanged for everyone else.
 */
export function useIsProjectAgentProfile(): (profile: {
  name: string;
}) => boolean {
  const projectsMayBeOn = useProjectsMayBeOn();
  return useCallback(
    (profile) => projectsMayBeOn && isProjectAgentProfileName(profile.name),
    [projectsMayBeOn],
  );
}

/**
 * Whether an LLM profile is the judge's, which a conversation is never named
 * after just because they share a model. Always false while Projects is off.
 */
export function useIsJudgeLlmProfile(): (profile: { name: string }) => boolean {
  const projectsMayBeOn = useProjectsMayBeOn();
  return useCallback(
    (profile) =>
      projectsMayBeOn && profile.name === PROJECT_JUDGE_LLM_PROFILE_NAME,
    [projectsMayBeOn],
  );
}
