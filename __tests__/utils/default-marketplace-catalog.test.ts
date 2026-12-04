import { describe, expect, it } from "vitest";
import { APPS_CATALOG } from "@openhands/extensions/apps";
import { AUTOMATION_CATALOG } from "@openhands/extensions/automations";
import { INTEGRATION_CATALOG } from "@openhands/extensions/integrations";
import { SKILLS_CATALOG } from "@openhands/extensions/skills";
import { countByKind } from "#/components/features/marketplaces/marketplace-filter";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import { getMcpMarketplaceCatalog } from "#/utils/mcp-marketplace-utils";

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
});
