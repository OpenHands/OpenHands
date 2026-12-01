import { describe, expect, it } from "vitest";
import {
  buildFacetGroups,
  countActiveFacets,
  EMPTY_MARKETPLACE_FILTER,
  filterEntries,
  toggleFacet,
} from "#/components/features/marketplaces/marketplace-filter";
import type { MarketplaceCardEntry } from "#/types/marketplaces";

function entry(
  overrides: Partial<MarketplaceCardEntry> &
    Pick<MarketplaceCardEntry, "kind" | "name">,
): MarketplaceCardEntry {
  return {
    id: `${overrides.kind}:${overrides.name}@openhands-extensions`,
    marketplace: "openhands-extensions",
    title: overrides.name,
    description: null,
    tags: [],
    version: null,
    runs_code: false,
    install_source: null,
    requires: [],
    manifest: null,
    installed: null,
    ...overrides,
  };
}

const ENTRIES = [
  entry({ kind: "mcp", name: "github", title: "GitHub", installed: true }),
  entry({ kind: "mcp", name: "local-db", runs_code: true, installed: false }),
  entry({ kind: "skill", name: "lint", tags: ["code", "review"] }),
  entry({
    kind: "plugin",
    name: "pr-review",
    runs_code: true,
    installed: false,
  }),
  entry({
    kind: "automation",
    name: "triage",
    runs_code: true,
    tags: ["code"],
  }),
];

describe("marketplace filter", () => {
  it("narrows by kind tab and by query over title and tags", () => {
    expect(
      filterEntries(ENTRIES, "mcp", EMPTY_MARKETPLACE_FILTER),
    ).toHaveLength(2);
    const query = { ...EMPTY_MARKETPLACE_FILTER, query: "GitHub" };
    expect(filterEntries(ENTRIES, "all", query).map((e) => e.name)).toEqual([
      "github",
    ]);
    const tagQuery = { ...EMPTY_MARKETPLACE_FILTER, query: "review" };
    expect(filterEntries(ENTRIES, "all", tagQuery).map((e) => e.name)).toEqual([
      "lint",
      "pr-review",
    ]);
  });

  it("matches status only for kinds that are installed", () => {
    const installed = toggleFacet(
      EMPTY_MARKETPLACE_FILTER,
      "status",
      "installed",
    );
    const notInstalled = toggleFacet(
      EMPTY_MARKETPLACE_FILTER,
      "status",
      "not_installed",
    );

    expect(filterEntries(ENTRIES, "all", installed).map((e) => e.name)).toEqual(
      ["github"],
    );
    expect(
      filterEntries(ENTRIES, "all", notInstalled).map((e) => e.name),
    ).toEqual(["local-db", "pr-review"]);
  });

  it("ORs within a group and ANDs across groups", () => {
    let filter = toggleFacet(EMPTY_MARKETPLACE_FILTER, "content", "runs_code");
    filter = toggleFacet(filter, "tag", "code");

    expect(filterEntries(ENTRIES, "all", filter).map((e) => e.name)).toEqual([
      "triage",
    ]);
    expect(countActiveFacets(filter)).toBe(2);
    expect(countActiveFacets(toggleFacet(filter, "tag", "code"))).toBe(1);
  });

  it("counts facet rows over the tab and query, ignoring the facets", () => {
    const filter = toggleFacet(EMPTY_MARKETPLACE_FILTER, "status", "installed");
    const [status, content, tags] = buildFacetGroups(ENTRIES, "all", filter);

    expect(status.rows.map((r) => [r.value, r.count, r.checked])).toEqual([
      ["installed", 1, true],
      ["not_installed", 2, false],
    ]);
    expect(content.rows.map((r) => [r.value, r.count])).toEqual([
      ["runs_code", 3],
      ["no_code", 2],
    ]);
    expect(tags.rows.map((r) => [r.label, r.count])).toEqual([
      ["code", 2],
      ["review", 1],
    ]);
  });
});
