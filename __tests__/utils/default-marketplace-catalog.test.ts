import { describe, expect, it } from "vitest";
import { APPS_CATALOG } from "@openhands/extensions/apps";
import { AUTOMATION_CATALOG } from "@openhands/extensions/automations";
import { INTEGRATION_CATALOG } from "@openhands/extensions/integrations";
import { SKILLS_CATALOG } from "@openhands/extensions/skills";
import { countByKind } from "#/components/features/marketplaces/marketplace-filter";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import { getMcpMarketplaceCatalog } from "#/utils/mcp-marketplace-utils";
import openhandsMarketplace from "@openhands/extensions/marketplaces/openhands-extensions.json";

describe("buildDefaultMarketplaceCatalog", () => {
  const catalog = buildDefaultMarketplaceCatalog();
  const byId = new Map(catalog.map((entry) => [entry.id, entry]));

  it("lists every kind the bundled package ships, once each", () => {
    const counts = countByKind(catalog);

    expect(counts.mcp).toBe(
      getMcpMarketplaceCatalog(INTEGRATION_CATALOG).length,
    );
    expect(counts.skill).toBe(SKILLS_CATALOG.length);
    expect(counts.app).toBe(APPS_CATALOG.length);
    expect(counts.automation).toBe(AUTOMATION_CATALOG.length);
    expect(counts.plugin).toBeGreaterThan(0);
    expect(byId.size).toBe(catalog.length);
  });

  it("uses the agent-server entry shape", () => {
    const whiteboard = byId.get("app:whiteboard@openhands-extensions");
    expect(whiteboard).toMatchObject({
      kind: "app",
      name: "whiteboard",
      marketplace: "openhands-extensions",
      runs_code: true,
      install_source: {
        source: "github:OpenHands/extensions",
        ref: null,
        repo_path: "apps/whiteboard",
      },
    });

    const github = byId.get("mcp:github@openhands-extensions");
    expect(github?.title).toBe("GitHub");
    expect(github?.manifest).toMatchObject({ id: "github" });
    expect(github?.runs_code).toBe(false);
  });

  it("marks entries that run code like the agent-server catalog does", () => {
    const pluginsRunCode = catalog
      .filter((entry) => entry.kind === "plugin")
      .every((entry) => entry.runs_code);
    const templatesRunCode = catalog
      .filter((entry) => entry.kind === "automation")
      .every((entry) => entry.runs_code);
    const skillsRunCode = catalog
      .filter((entry) => entry.kind === "skill")
      .some((entry) => entry.runs_code);

    expect(pluginsRunCode && templatesRunCode).toBe(true);
    expect(skillsRunCode).toBe(false);
  });

  it("keeps tags lower-case and unique", () => {
    for (const entry of catalog) {
      expect(entry.tags).toEqual(
        Array.from(new Set(entry.tags.map((tag) => tag.toLowerCase()))),
      );
    }
  });

  it("marks an MCP server that runs locally over stdio as running code", () => {
    expect(byId.get("mcp:fetch@openhands-extensions")?.runs_code).toBe(true);
    expect(byId.get("mcp:linear@openhands-extensions")?.runs_code).toBe(false);
  });

  it("lists only the plugins kept in the repository's plugins folder", () => {
    const plugins = catalog.filter((entry) => entry.kind === "plugin");
    const skillFolders = openhandsMarketplace.plugins.filter(
      (plugin) => !String(plugin.source).startsWith("./plugins/"),
    );

    expect(skillFolders.length).toBeGreaterThan(0);
    expect(
      plugins.every((entry) =>
        entry.install_source?.repo_path?.startsWith("plugins/"),
      ),
    ).toBe(true);
    expect(plugins.map((entry) => entry.name)).not.toContain(
      skillFolders[0].name,
    );
  });

  it.each([
    ["github-pr-reviewer", ["github"]],
    // GitHub is optional for it, so it is not something it needs.
    ["custom-automation", []],
    // Built-in integrations count, though it declares no other.
    [
      "jira-data-center-issue-to-bitbucket-data-center-pr",
      ["jira_dc", "bitbucket_data_center"],
    ],
  ])("says what the %s template cannot run without", (id, requires) => {
    expect(byId.get(`automation:${id}@openhands-extensions`)?.requires).toEqual(
      requires,
    );
  });

  it("tags beta Apps", () => {
    for (const app of APPS_CATALOG) {
      expect(byId.get(`app:${app.id}@openhands-extensions`)?.tags).toEqual(
        app.beta ? ["beta"] : [],
      );
    }
  });
});
