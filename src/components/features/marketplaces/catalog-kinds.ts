import { extensionManagementPath } from "#/components/features/skills/extensions-navigation";
import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
import { I18nKey } from "#/i18n/declaration";
import { automationTemplatesPath } from "#/manifests/automation-interface";
import type {
  CatalogEntry,
  CatalogKind,
  MarketplaceCardEntry,
} from "#/types/marketplaces";

/** Tab label per catalog kind. */
export const CATALOG_KIND_LABEL_KEYS: Record<CatalogKind, I18nKey> = {
  mcp: I18nKey.MARKETPLACES$KIND_MCP,
  skill: I18nKey.MARKETPLACES$KIND_SKILL,
  plugin: I18nKey.MARKETPLACES$KIND_PLUGIN,
  app: I18nKey.MARKETPLACES$KIND_APP,
  automation: I18nKey.MARKETPLACES$KIND_AUTOMATION,
};

/** What one entry of a kind is called on its card. */
export const CATALOG_KIND_SINGULAR_KEYS: Record<CatalogKind, I18nKey> = {
  mcp: I18nKey.MARKETPLACES$KIND_MCP_ONE,
  skill: I18nKey.MARKETPLACES$KIND_SKILL_ONE,
  plugin: I18nKey.MARKETPLACES$KIND_PLUGIN_ONE,
  app: I18nKey.MARKETPLACES$KIND_APP_ONE,
  automation: I18nKey.MARKETPLACES$KIND_AUTOMATION_ONE,
};

/** Where each kind is managed once it is installed or set up. */
export const CATALOG_KIND_PAGES: Record<CatalogKind, string> = {
  mcp: "/mcp",
  skill: "/skills",
  plugin: "/plugins",
  app: "/apps",
  automation: automationTemplatesPath(),
};

/**
 * Where an entry is set up or managed: the page that manages its kind, opened
 * on the entry where that page can filter. A template opens on the Templates
 * page, whose launcher asks where it runs and what it needs before its setup.
 */
export function catalogEntryPath(
  entry: Pick<CatalogEntry, "kind" | "name" | "title">,
  unifiedAgentProfilesAvailable: boolean,
): string {
  const page = extensionManagementPath(
    CATALOG_KIND_PAGES[entry.kind],
    unifiedAgentProfilesAvailable,
  );
  if (page !== CATALOG_KIND_PAGES[entry.kind]) return page;
  switch (entry.kind) {
    case "skill":
      return `${page}?${new URLSearchParams({
        [SKILL_FILTER_QUERY_PARAM]: entry.name,
      })}`;
    case "automation":
      return `${page}?${new URLSearchParams({ q: entry.title })}`;
    default:
      return page;
  }
}

/** A card's action: set up a template, install what is not installed, manage the rest. */
export function catalogActionLabelKey(
  entry: Pick<MarketplaceCardEntry, "kind" | "installed">,
): I18nKey {
  if (entry.kind === "automation") return I18nKey.MARKETPLACES$ACTION_SET_UP;
  if (entry.installed === false) return I18nKey.MARKETPLACES$ACTION_INSTALL;
  return I18nKey.MARKETPLACES$ACTION_MANAGE;
}
