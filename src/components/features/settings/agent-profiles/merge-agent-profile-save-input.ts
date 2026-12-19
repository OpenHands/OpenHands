import { DEFAULT_ENABLED_SKILL_NAMES } from "@openhands/extensions/skills";
import type {
  AgentProfile,
  AgentProfileSaveInput,
} from "#/api/agent-profiles-service/agent-profiles-service.api";

/** Fields both agent kinds store and no form here edits. */
const SHARED_UNEDITED_FIELDS = [
  "integration_refs",
  "sandbox",
  "sandbox_grouping_strategy",
] as const;

/**
 * Merge the minimal editor's fields over the stored profile so an edit-save
 * doesn't wipe the fields the editor doesn't model (condenser, verification,
 * mcp_server_refs, the skill lists, ACP session mode/timeout,
 * …) — `POST /api/agent-profiles/{name}` is a
 * whole-profile overwrite, and unset fields fall back to server-side defaults.
 *
 * Kind-aware: when the editor switched `agent_kind`, the stored variant's
 * fields must NOT be carried over — the server's `extra="forbid"` profile
 * union rejects a payload mixing openhands and acp fields — so a kind switch
 * stays a clean variant replacement built from the edited fields, plus the
 * stored {@link SHARED_UNEDITED_FIELDS} that belong to both variants. A new
 * OpenHands variant selects the recommended catalog skills, not the server's
 * default of all of them (OpenHands#16302).
 *
 * Identity (`id` / `name` / `revision`) is stripped from the merge: the path
 * name is authoritative on save, and the server preserves the namesake's id
 * and bumps the revision itself (`save_profile_preserving_identity`).
 */
export function mergeAgentProfileSaveInput(
  stored: AgentProfile | null,
  edited: AgentProfileSaveInput,
): AgentProfileSaveInput {
  if (stored?.agent_kind === edited.agent_kind) {
    const { id, name, revision, ...preserved } = stored;
    return { ...preserved, ...edited } as AgentProfileSaveInput;
  }
  const shared = Object.fromEntries(
    SHARED_UNEDITED_FIELDS.flatMap((field) =>
      stored?.[field] === undefined ? [] : [[field, stored[field]]],
    ),
  );
  if (edited.agent_kind === "openhands" && !("public_skills" in edited)) {
    return {
      ...shared,
      ...edited,
      public_skills: [...DEFAULT_ENABLED_SKILL_NAMES],
    } as AgentProfileSaveInput;
  }
  return { ...shared, ...edited } as AgentProfileSaveInput;
}
