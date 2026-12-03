/**
 * The Customize marketplace catalog.
 *
 * A marketplace is a repository laid out like `OpenHands/extensions`. Its
 * catalog lists every kind of Customize resource it ships, so one page can
 * browse all of them. The entry shape is the agent-server's
 * `GET /api/marketplaces/catalog` entry, so the default catalog built from the
 * bundled package and a server-side catalog render the same way.
 */

export type CatalogKind = "mcp" | "skill" | "plugin" | "app" | "automation";

/** The order the kind tabs list them in. */
export const CATALOG_KINDS: readonly CatalogKind[] = [
  "mcp",
  "skill",
  "plugin",
  "app",
  "automation",
];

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
}

/** An entry as the page shows it: `installed` is null for kinds with no install. */
export interface MarketplaceCardEntry extends CatalogEntry {
  installed: boolean | null;
}
