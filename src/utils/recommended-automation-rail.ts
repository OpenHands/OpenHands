import type { RecommendedAutomation } from "@openhands/extensions/automations";
import { DISCOVERABLE_AUTOMATION_TEMPLATES } from "#/manifests/manifest-sources";
import { getFeaturedAutomationIds } from "#/manifests/automation-interface";
import { splitBySuggestion } from "#/utils/automation-catalog";
import type { Automation } from "#/types/automation";

export function getAutomationsByPopularity(
  catalog: RecommendedAutomation[],
): RecommendedAutomation[] {
  return catalog
    .map((automation, index) => ({ automation, index }))
    .sort((a, b) => {
      const byPopularity =
        (b.automation.popularityRank ?? 0) - (a.automation.popularityRank ?? 0);
      return byPopularity || a.index - b.index;
    })
    .map(({ automation }) => automation);
}

/**
 * Slug used to match a catalog entry against an installed automation name.
 * Catalog ids are already kebab-case; installed names are human titles.
 */
export function normalizeAutomationKey(value: string): string {
  return value
    .trim()
    .toLowerCase()
    .replace(/&/g, "and")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function catalogMatchKeys(entry: RecommendedAutomation): string[] {
  return [
    entry.id,
    entry.name,
    entry.name ? `${entry.name} Agent` : undefined,
    entry.skill,
  ]
    .filter((value): value is string => Boolean(value))
    .map(normalizeAutomationKey);
}

export function isCatalogAutomationAdded(
  entry: RecommendedAutomation,
  installed: readonly Pick<Automation, "name">[],
): boolean {
  const installedKeys = new Set(
    installed.map((automation) => normalizeAutomationKey(automation.name)),
  );
  return catalogMatchKeys(entry).some((key) => installedKeys.has(key));
}

function isProvenAutomation(entry: RecommendedAutomation): boolean {
  return getFeaturedAutomationIds().includes(entry.id);
}

/**
 * Catalog cards set up only through a conversation: they publish no setup
 * form, so their setup page hands the skill's command to an agent.
 */
export function isConversationLaunchAutomation(
  entry: RecommendedAutomation,
): boolean {
  return entry.setup === undefined;
}

export interface RecommendedRailGroups {
  suggested: RecommendedAutomation[];
  conversation: RecommendedAutomation[];
}

/**
 * Home / dashboard rail: the suggested automations (the ones using an
 * integration the instance reports, then the remaining proven workflows), then
 * other useful automations that open in a new conversation. Already-created
 * automations are dropped from both groups, as are the entries the active
 * backend's deployment hides (`hiddenAutomationIds`). Entries the instance does
 * not appear to support (`unlikelyAutomations`) come last.
 */
export function getRecommendedRailGroups(
  installed: readonly Pick<Automation, "name">[],
  hiddenAutomationIds?: ReadonlySet<string>,
  unlikelyAutomations?: ReadonlyMap<string, readonly string[]>,
  suggestedAutomations?: ReadonlyMap<string, readonly string[]>,
): RecommendedRailGroups {
  // Every catalog entry is offerable: one that declares no integration needs
  // nothing connected, and one that names an integration this host cannot
  // resolve stays visible so the drift is actionable rather than hidden.
  const available = getAutomationsByPopularity(
    DISCOVERABLE_AUTOMATION_TEMPLATES,
  ).filter(
    (entry) =>
      !hiddenAutomationIds?.has(entry.id) &&
      !isCatalogAutomationAdded(entry, installed),
  );
  const { suggested, more } = splitBySuggestion(available, isProvenAutomation, {
    suggested: suggestedAutomations,
    unlikely: unlikelyAutomations,
  });

  return {
    suggested,
    conversation: more.filter(
      (entry) =>
        isProvenAutomation(entry) || isConversationLaunchAutomation(entry),
    ),
  };
}

export function flattenRecommendedRailGroups(
  groups: RecommendedRailGroups,
): RecommendedAutomation[] {
  return [...groups.suggested, ...groups.conversation];
}
