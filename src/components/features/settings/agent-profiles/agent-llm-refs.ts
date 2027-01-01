import type { AgentProfile } from "#/api/agent-profiles-service/agent-profiles-service.api";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";

export type AvailableLlmProfileRefs = string[] | "all";

export interface AgentLlmSelection {
  defaultRef: string;
  available: AvailableLlmProfileRefs;
}

export function orderedLlmProfileRefs(
  refs: Iterable<string>,
  llmProfiles: ProfileInfo[],
): string[] {
  const selected = new Set(Array.from(refs).filter(Boolean));
  return [
    ...llmProfiles
      .map((profile) => profile.name)
      .filter((name) => selected.delete(name)),
    ...selected,
  ];
}

/** The LLM profiles an agent may use, always with its default among them. */
export function withDefaultRef(
  { defaultRef, available }: AgentLlmSelection,
  llmProfiles: ProfileInfo[],
): AvailableLlmProfileRefs {
  return available === "all"
    ? "all"
    : orderedLlmProfileRefs([...available, defaultRef], llmProfiles);
}

/**
 * Read an agent's stored LLM choice. `defaultRef` overrides the stored default,
 * for a new agent or one whose own default is gone. References to deleted LLM
 * profiles are dropped, but only once `llmProfiles` is known.
 */
export function readLlmSelection(
  profile: AgentProfile | null,
  defaultRef: string,
  llmProfiles: ProfileInfo[] | undefined,
): AgentLlmSelection {
  const stored =
    profile?.agent_kind === "openhands"
      ? profile.available_llm_profile_refs
      : null;
  if (stored === "all") return { defaultRef, available: "all" };
  const live = (stored ?? []).filter(
    (ref) => !llmProfiles || llmProfiles.some(({ name }) => name === ref),
  );
  return {
    defaultRef,
    available: orderedLlmProfileRefs([...live, defaultRef], llmProfiles ?? []),
  };
}

export function sameLlmSelection(
  a: AgentLlmSelection,
  b: AgentLlmSelection,
): boolean {
  if (a.defaultRef !== b.defaultRef) return false;
  if (a.available === "all" || b.available === "all")
    return a.available === b.available;
  const other = new Set(b.available);
  return (
    a.available.length === other.size &&
    a.available.every((ref) => other.has(ref))
  );
}
