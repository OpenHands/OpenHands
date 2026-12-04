import { I18nKey } from "#/i18n/declaration";
import type { CatalogKind, MarketplaceScope } from "#/types/marketplaces";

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
  automation: "/automations/templates",
};
