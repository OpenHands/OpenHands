import type { MarketplaceInstallState } from "@openhands/typescript-client";

/**
 * The Customize marketplace catalog.
 *
 * A marketplace is a repository laid out like `OpenHands/extensions`. Its
 * catalog lists every kind of Customize resource it ships, so one page can
 * browse all of them. The entry shape is the agent-server's
 * `GET /api/marketplaces/catalog` entry.
 */

// Virtual source for user discoveries, separate from managed repositories.
export const LOCAL_MARKETPLACE = "@local";

export type CatalogKind = "mcp" | "skill" | "plugin" | "app" | "automation";

/** The order the kind tabs list them in. */
export const CATALOG_KINDS: readonly CatalogKind[] = [
  "mcp",
  "skill",
  "plugin",
  "app",
  "automation",
];

export function isCatalogKind(kind: string): kind is CatalogKind {
  return (CATALOG_KINDS as readonly string[]).includes(kind);
}

export interface CatalogInstallSource {
  source: string;
  ref: string | null;
  repo_path: string | null;
}

export interface CatalogEntry {
  /** `${kind}:${name}@${marketplace}` */
  id: string;
  kind: CatalogKind;
  name: string;
  marketplace: string;
  /** What the card shows; `name` stays the identifier. */
  title: string;
  description: string | null;
  tags: string[];
  version: string | null;
  /** Installing or loading it brings content that runs on the host. */
  runs_code: boolean;
  /** Skills, plugins and Apps: where to install them from. */
  install_source: CatalogInstallSource | null;
  /** Automation templates: integration ids they need connected. */
  requires: string[];
  /**
   * MCP servers, Apps and templates: their catalog JSON, unchanged. A
   * marketplace someone added can put anything here, so read it through a
   * type guard such as `isIntegrationCatalogEntry`.
   */
  manifest: unknown;
  /**
   * Whether it is installed on this server. `other_source`: something of the
   * same kind and name was installed from another repository. Null for
   * automation templates, which the automation service sets up.
   */
  install_state: MarketplaceInstallState | null;
  /** Source of the installed copy when `install_state` is `other_source`. */
  installed_from: string | null;
}

/** An entry as the page shows it: `installed` is null for kinds with no install. */
export interface MarketplaceCardEntry extends CatalogEntry {
  installed: boolean | null;
}

/** Agent-server `/api/marketplaces` shapes, from the published client. */
export type {
  AddMarketplaceRequest,
  CombinedMarketplaceCatalog,
  InstallMarketplaceEntryRequest,
  MarketplaceCatalogError as CatalogError,
  MarketplaceInstallKind,
  MarketplaceScope,
  MarketplaceSource,
  UpdateMarketplaceRequest,
} from "@openhands/typescript-client";
