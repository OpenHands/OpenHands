import { SKILLS_CATALOG } from "@openhands/extensions/skills";
import {
  INTEGRATION_CATALOG,
  type IntegrationCatalogEntry,
} from "@openhands/extensions/integrations";
import { AUTOMATION_CATALOG } from "@openhands/extensions/automations";
import { APPS_CATALOG } from "@openhands/extensions/apps";
import openhandsMarketplace from "@openhands/extensions/marketplaces/openhands-extensions.json";
import { getMcpMarketplaceCatalog } from "#/utils/mcp-marketplace-utils";
import type {
  CatalogEntry,
  CatalogInstallSource,
  CatalogKind,
} from "#/types/marketplaces";

export const DEFAULT_MARKETPLACE_NAME = "openhands-extensions";
const DEFAULT_MARKETPLACE_SOURCE = "github:OpenHands/extensions";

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

function finish(draft: DraftEntry): CatalogEntry {
  const tags = draft.tags
    .filter((tag): tag is string => typeof tag === "string" && tag.length > 0)
    .map((tag) => tag.toLowerCase());
  return {
    ...draft,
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
      manifest: integration as unknown as Record<string, unknown>,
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
      manifest: app as unknown as Record<string, unknown>,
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
      requires: Object.keys(automation.requires.integrations),
      manifest: automation as unknown as Record<string, unknown>,
    }),
  );

  return [...mcp, ...skills, ...plugins, ...apps, ...automations];
}

export function countByKind(
  entries: CatalogEntry[],
): Record<CatalogKind, number> {
  const counts: Record<CatalogKind, number> = {
    mcp: 0,
    skill: 0,
    plugin: 0,
    app: 0,
    automation: 0,
  };
  for (const entry of entries) counts[entry.kind] += 1;
  return counts;
}
