import type { SettingsSchema } from "#/types/settings";

/**
 * Ordered fallback LLM profile names stored in a profile's
 * `fallback_strategy.fallback_llms` config.
 *
 * Missing or malformed entries are ignored. Names that no longer exist in the
 * profile store are preserved so opening and saving a profile does not silently
 * drop a dangling chain — the editor surfaces them as missing instead.
 */
export function getFallbackProfileNames(
  config: Record<string, unknown> | null | undefined,
): string[] {
  if (!config) return [];
  const strategy = config.fallback_strategy;
  if (
    typeof strategy !== "object" ||
    strategy === null ||
    Array.isArray(strategy)
  ) {
    return [];
  }
  const rawNames = (strategy as Record<string, unknown>).fallback_llms;
  if (!Array.isArray(rawNames)) return [];

  const seen = new Set<string>();
  const names: string[] = [];
  for (const rawName of rawNames) {
    if (typeof rawName !== "string" || rawName.length === 0) continue;
    if (seen.has(rawName)) continue;
    seen.add(rawName);
    names.push(rawName);
  }
  return names;
}

export function dedupeProfileNames(names: readonly string[]): string[] {
  const seen = new Set<string>();
  const result: string[] = [];
  for (const name of names) {
    if (!name || seen.has(name)) continue;
    seen.add(name);
    result.push(name);
  }
  return result;
}

export function sameProfileNameList(
  left: readonly string[],
  right: readonly string[],
): boolean {
  return (
    left.length === right.length &&
    left.every((name, index) => name === right[index])
  );
}

/**
 * Return the LLM config with its ordered fallback profile chain updated.
 *
 * An empty chain removes `fallback_strategy` entirely so the saved profile has
 * no empty fallback object. Other strategy keys (for example a legacy pinned
 * `profile_store_dir`) are preserved when the chain is non-empty.
 */
export function applyFallbackProfileNames(
  config: Record<string, unknown>,
  names: readonly string[],
): Record<string, unknown> {
  const next = { ...config };
  const rawStrategy = config.fallback_strategy;
  const existingStrategy =
    typeof rawStrategy === "object" &&
    rawStrategy !== null &&
    !Array.isArray(rawStrategy)
      ? (rawStrategy as Record<string, unknown>)
      : {};
  const fallbackLlms = dedupeProfileNames(names);

  if (fallbackLlms.length === 0) {
    delete next.fallback_strategy;
    return next;
  }

  next.fallback_strategy = {
    ...existingStrategy,
    fallback_llms: fallbackLlms,
  };
  return next;
}

/**
 * The SDK publishes `LLM.fallback_strategy` as a settings field once the
 * fallback-chain backend contract is available. Older agent servers omit it,
 * so the profile editor uses the schema as its capability gate instead of
 * guessing from a server version.
 */
export function schemaSupportsFallbackStrategy(
  schema: SettingsSchema | null | undefined,
): boolean {
  if (!schema || !Array.isArray(schema.sections)) return false;
  return schema.sections.some((section) =>
    section.fields.some((field) => field.key === "llm.fallback_strategy"),
  );
}
