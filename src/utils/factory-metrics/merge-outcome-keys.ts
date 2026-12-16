import type {
  OutcomeKeyDefinition,
  OutcomeValueType,
} from "#/types/factory-metrics";

/** What one member automation plugin declares under `automation.outcomes`. */
export interface MemberOutcomeDeclaration {
  /** The member's `id` in the factory spec, used only to name it in errors. */
  member_id: string;
  stream_name?: string;
  keys: Record<string, DeclaredOutcomeKey>;
}

/** A key as a plugin author writes it: `kind` and `reporting` may be omitted. */
export type DeclaredOutcomeKey = Pick<OutcomeKeyDefinition, "type"> &
  Partial<Omit<OutcomeKeyDefinition, "type" | "contract">> & {
    columns?: unknown[];
  };

export interface OutcomeKeyConflict {
  key: string;
  /** Every member that declares the key, with the definition it declares. */
  declared_by: { member_id: string; definition: OutcomeKeyDefinition }[];
}

export interface MergedOutcomeKeys {
  keys: Record<string, OutcomeKeyDefinition>;
  /** Keys each stream declares. A card's `stream_name` is checked against it. */
  streams: Record<string, string[]>;
  conflicts: OutcomeKeyConflict[];
}

/** Defaults of contract 1 (OpenHands/automation#901). */
export function normalizeOutcomeKey(
  key: DeclaredOutcomeKey,
): OutcomeKeyDefinition {
  return {
    type: key.type as OutcomeValueType,
    contract: 1,
    kind: key.kind ?? "flow",
    reporting: key.reporting ?? "events",
    grain: key.grain ?? null,
    shape: key.shape ?? null,
  };
}

function sameMeaning(a: OutcomeKeyDefinition, b: OutcomeKeyDefinition) {
  return (
    a.type === b.type &&
    a.kind === b.kind &&
    a.reporting === b.reporting &&
    a.grain === b.grain &&
    a.shape === b.shape
  );
}

/**
 * The factory's key registry at install: the union of what its members
 * declare. Two members may share a key only if they mean the same thing by it.
 */
export function mergeOutcomeKeys(
  members: MemberOutcomeDeclaration[],
): MergedOutcomeKeys {
  const declared = new Map<
    string,
    { member_id: string; definition: OutcomeKeyDefinition }[]
  >();
  const streams: Record<string, string[]> = {};
  for (const member of members) {
    for (const [key, raw] of Object.entries(member.keys)) {
      const entries = declared.get(key) ?? [];
      entries.push({
        member_id: member.member_id,
        definition: normalizeOutcomeKey(raw),
      });
      declared.set(key, entries);
      if (member.stream_name) {
        const streamKeys = streams[member.stream_name] ?? [];
        if (!streamKeys.includes(key)) streamKeys.push(key);
        streams[member.stream_name] = streamKeys;
      }
    }
  }
  const keys: Record<string, OutcomeKeyDefinition> = {};
  const conflicts: OutcomeKeyConflict[] = [];
  for (const [key, entries] of declared) {
    const [first] = entries;
    if (entries.every((e) => sameMeaning(e.definition, first.definition))) {
      keys[key] = first.definition;
    } else {
      conflicts.push({ key, declared_by: entries });
    }
  }
  return { keys, streams, conflicts };
}
