import { SKILLS_CATALOG } from "@openhands/extensions/skills";
import {
  INTEGRATION_CATALOG,
  type IntegrationCatalogEntry,
} from "@openhands/extensions/integrations";
import { AUTOMATION_CATALOG } from "@openhands/extensions/automations";
import { APPS_CATALOG } from "@openhands/extensions/apps";
import openhandsMarketplace from "@openhands/extensions/marketplaces/openhands-extensions.json";
import {
  getRequiredBuiltInIntegrations,
  getRequiredIntegrationIds,
} from "#/utils/automation-catalog";
import { getMcpMarketplaceCatalog } from "#/utils/mcp-marketplace-utils";
import type {
  CatalogEntry,
  CatalogInstallSource,
  MarketplaceSource,
} from "#/types/marketplaces";

export const DEFAULT_MARKETPLACE_NAME = "openhands-extensions";
const DEFAULT_MARKETPLACE_SOURCE = "github:OpenHands/extensions";

/** The source record of the catalog bundled with Canvas. */
export const DEFAULT_MARKETPLACE: MarketplaceSource = {
  name: DEFAULT_MARKETPLACE_NAME,
  source: DEFAULT_MARKETPLACE_SOURCE,
  ref: "main",
  repo_path: null,
  scope: "instance",
  trusted: true,
  auto_load: false,
  token_secret: null,
  is_default: true,
  resolved_ref: null,
  last_refreshed_at: null,
  error_count: 0,
};

// Survives card spreads but cannot arrive in server JSON.
const bundledKey = Symbol("bundledMarketplaceEntry");
export function bundledEntryKey(entry: CatalogEntry) {
  const key = (entry as CatalogEntry & { [bundledKey]?: string })[bundledKey];
  return key === `${entry.kind}:${entry.name}` ? key : undefined;
}

type DraftEntry = Omit<CatalogEntry, "id" | "marketplace" | "tags"> & {
  tags: Array<string | undefined>;
};

function fromRepository(folder: string): CatalogInstallSource {
  return {
    source: DEFAULT_MARKETPLACE_SOURCE,
    ref: null,
    repo_path: folder.replace(/^\.\//, ""),
  };
}

function hasStdioOption(integration: IntegrationCatalogEntry): boolean {
  return (integration.connectionOptions ?? []).some(
    (option) => option.transport?.kind === "stdio",
  );
}

function finish(draft: DraftEntry): CatalogEntry & { [bundledKey]: string } {
  const tags = draft.tags
    .filter((tag): tag is string => typeof tag === "string" && tag.length > 0)
    .map((tag) => tag.toLowerCase());
  return {
    ...draft,
    [bundledKey]: `${draft.kind}:${draft.name}`,
    id: `${draft.kind}:${draft.name}@${DEFAULT_MARKETPLACE_NAME}`,
    marketplace: DEFAULT_MARKETPLACE_NAME,
    tags: Array.from(new Set(tags)),
  };
}

const base = {
  version: null,
  install_source: null,
  requires: [],
  manifest: null,
  // The bundled catalog does not know what is installed; the page asks the
  // sources each kind's own page reads.
  install_state: null,
  installed_from: null,
} satisfies Partial<DraftEntry>;

/**
 * The OpenHands extensions marketplace, read from the `@openhands/extensions`
 * package Canvas ships, in the shape of an agent-server catalog entry. It works
 * offline and on every backend.
 */
export function buildDefaultMarketplaceCatalog(): CatalogEntry[] {
  const mcp = getMcpMarketplaceCatalog(INTEGRATION_CATALOG).map((integration) =>
    finish({
      ...base,
      kind: "mcp",
      name: integration.id,
      title: integration.name,
      description: integration.description,
      tags: [
        ...(integration.categories ?? []),
        ...(integration.keywords ?? []),
      ],
      runs_code: hasStdioOption(integration),
      manifest: integration,
    }),
  );

  const skills = SKILLS_CATALOG.map((skill) =>
    finish({
      ...base,
      kind: "skill",
      name: skill.name,
      title: skill.name,
      description: skill.description,
      tags: [skill.category],
      runs_code: false,
      install_source: fromRepository(`skills/${skill.name}`),
    }),
  );

  const plugins = openhandsMarketplace.plugins
    .filter((plugin) => String(plugin.source).startsWith("./plugins/"))
    .map((plugin) =>
      finish({
        ...base,
        kind: "plugin",
        name: plugin.name,
        title: plugin.name,
        description: plugin.description ?? null,
        tags: [plugin.category, ...(plugin.keywords ?? [])],
        runs_code: true,
        install_source: fromRepository(String(plugin.source)),
      }),
    );

  const apps = APPS_CATALOG.map((app) =>
    finish({
      ...base,
      kind: "app",
      name: app.id,
      title: app.name,
      description: app.description,
      tags: app.beta ? ["beta"] : [],
      runs_code: true,
      install_source: fromRepository(app.source),
      manifest: app,
    }),
  );

  const automations = AUTOMATION_CATALOG.map((automation) =>
    finish({
      ...base,
      kind: "automation",
      name: automation.id,
      title: automation.name,
      description: automation.description,
      tags: [automation.category],
      version: automation.version ?? null,
      // Templates ship bundle files that the automation service runs.
      runs_code: true,
      // What it cannot run without: an integration marked optional is set up
      // during setup, if at all, and a built-in one is the instance's own.
      requires: [
        ...getRequiredIntegrationIds(automation),
        ...getRequiredBuiltInIntegrations(automation),
      ],
      manifest: automation,
    }),
  );

  return [...mcp, ...skills, ...plugins, ...apps, ...automations];
}
