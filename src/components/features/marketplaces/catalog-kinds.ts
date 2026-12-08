import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
import { I18nKey } from "#/i18n/declaration";
import {
  automationSetupPath,
  automationTemplatesPath,
} from "#/manifests/automation-interface";
import { SETUP_REGISTRY } from "#/manifests/manifest-sources";
import type {
  CatalogEntry,
  CatalogKind,
  MarketplaceCardEntry,
  MarketplaceScope,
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

export const MARKETPLACE_SCOPE_LABEL_KEYS: Record<MarketplaceScope, I18nKey> = {
  instance: I18nKey.MARKETPLACES$SCOPE_INSTANCE,
  personal: I18nKey.MARKETPLACES$SCOPE_PERSONAL,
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
 * Where an entry is set up or managed: its kind's page, opened on the entry
 * where that page can filter, or a template's own setup form when it ships one.
 */
export function catalogEntryPath(
  entry: Pick<CatalogEntry, "kind" | "name" | "title">,
): string {
  switch (entry.kind) {
    case "skill":
      return `${CATALOG_KIND_PAGES.skill}?${new URLSearchParams({
        [SKILL_FILTER_QUERY_PARAM]: entry.name,
      })}`;
    case "automation":
      return SETUP_REGISTRY.findById(entry.name)
        ? automationSetupPath(entry.name)
        : `${CATALOG_KIND_PAGES.automation}?${new URLSearchParams({
            q: entry.title,
          })}`;
    default:
      return CATALOG_KIND_PAGES[entry.kind];
  }
}

/**
 * A card's action: set up a template, install what is not installed (or
 * replace a copy installed from another source), and manage the rest.
 */
export function catalogActionLabelKey(
  entry: Pick<MarketplaceCardEntry, "kind" | "installed" | "install_state">,
): I18nKey {
  if (entry.kind === "automation") return I18nKey.MARKETPLACES$ACTION_SET_UP;
  if (entry.installed !== false) return I18nKey.MARKETPLACES$ACTION_MANAGE;
  return entry.install_state === "other_source"
    ? I18nKey.MARKETPLACES$ACTION_REPLACE
    : I18nKey.MARKETPLACES$ACTION_INSTALL;
}
