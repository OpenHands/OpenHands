import type { SettingsSchema } from "#/types/settings";

export type FallbackProfileMode = "retry_primary" | "sticky_session";

/**
 * Return the fallback persistence policy stored in a profile's
 * `fallback_strategy.mode`.
 */
export function getFallbackProfileMode(
  config: Record<string, unknown> | null | undefined,
): FallbackProfileMode {
  if (!config) return "retry_primary";
  const strategy = config.fallback_strategy;
  if (
    typeof strategy !== "object" ||
    strategy === null ||
    Array.isArray(strategy)
  ) {
    return "retry_primary";
  }
  return (strategy as Record<string, unknown>).mode === "sticky_session"
    ? "sticky_session"
    : "retry_primary";
}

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
  mode?: FallbackProfileMode,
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

  const effectiveMode =
    mode ??
    (existingStrategy.mode === "sticky_session"
      ? "sticky_session"
      : "retry_primary");
  const strategy: Record<string, unknown> = {
    ...existingStrategy,
    fallback_llms: fallbackLlms,
  };
  if (effectiveMode === "sticky_session") {
    strategy.mode = "sticky_session";
  } else {
    delete strategy.mode;
  }
  next.fallback_strategy = strategy;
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
