import { describe, expect, it } from "vitest";
import {
  buildFacetGroups,
  countActiveFacets,
  EMPTY_MARKETPLACE_FILTER,
  filterEntries,
  toggleFacet,
  type KindTab,
  type MarketplaceFacetGroupId,
  type MarketplaceFilterState,
} from "#/components/features/marketplaces/marketplace-filter";
import type { MarketplaceCardEntry } from "#/types/marketplaces";

function entry(
  overrides: Partial<MarketplaceCardEntry> &
    Pick<MarketplaceCardEntry, "kind" | "name">,
): MarketplaceCardEntry {
  return {
    id: `${overrides.kind}:${overrides.name}@m`,
    marketplace: "m",
    title: overrides.name,
    description: null,
    tags: [],
    version: null,
    runs_code: false,
    install_source: null,
    requires: [],
    manifest: null,
    install_state: null,
    installed_from: null,
    installed: null,
    ...overrides,
  };
}

const ENTRIES = [
  entry({ kind: "mcp", name: "github", title: "GitHub", installed: true }),
  entry({ kind: "mcp", name: "local-db", runs_code: true, installed: false }),
  entry({
    kind: "skill",
    name: "lint",
    description: "Checks Style",
    tags: ["code", "review"],
  }),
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

function filter(
  overrides: Partial<Record<"query", string>> &
    Partial<Record<MarketplaceFacetGroupId, string[]>> = {},
): MarketplaceFilterState {
  let state: MarketplaceFilterState = {
    ...EMPTY_MARKETPLACE_FILTER,
    query: overrides.query ?? "",
  };
  for (const group of ["status", "content", "tag"] as const) {
    for (const value of overrides[group] ?? []) {
      state = toggleFacet(state, group, value);
    }
  }
  return state;
}

const names = (tab: KindTab, state: MarketplaceFilterState) =>
  filterEntries(ENTRIES, tab, state).map((e) => e.name);

describe("filterEntries", () => {
  it.each<[KindTab, string[]]>([
    ["all", ["github", "local-db", "lint", "pr-review", "triage"]],
    ["mcp", ["github", "local-db"]],
    ["skill", ["lint"]],
    ["app", []],
  ])("tab %s", (tab, expected) => {
    expect(names(tab, EMPTY_MARKETPLACE_FILTER)).toEqual(expected);
  });

  it.each<[string, string[]]>([
    ["GitHub", ["github"]],
    ["github", ["github"]],
    ["style", ["lint"]],
    ["review", ["lint", "pr-review"]],
    ["   ", ["github", "local-db", "lint", "pr-review", "triage"]],
    ["no such thing", []],
  ])(
    "query %j matches name, title, description and tags",
    (query, expected) => {
      expect(names("all", filter({ query }))).toEqual(expected);
    },
  );

  it.each<[string[], string[]]>([
    [["installed"], ["github"]],
    [["not_installed"], ["local-db", "pr-review"]],
    [
      ["installed", "not_installed"],
      ["github", "local-db", "pr-review"],
    ],
  ])(
    "status %j never matches skills and templates, which have none",
    (status, expected) => {
      expect(names("all", filter({ status }))).toEqual(expected);
    },
  );

  it.each<[Partial<Record<MarketplaceFacetGroupId, string[]>>, string[]]>([
    [{ content: ["runs_code"] }, ["local-db", "pr-review", "triage"]],
    [{ content: ["no_code"] }, ["github", "lint"]],
    [
      { content: ["runs_code", "no_code"] },
      ["github", "local-db", "lint", "pr-review", "triage"],
    ],
    [{ tag: ["code"] }, ["lint", "triage"]],
    [{ tag: ["code", "review"] }, ["lint", "triage"]],
    [{ content: ["runs_code"], tag: ["code"] }, ["triage"]],
    [{ status: ["installed"], tag: ["code"] }, []],
    [{ tag: ["unknown"] }, []],
  ])("facets %j: OR within a group, AND across groups", (facets, expected) => {
    expect(names("all", filter(facets))).toEqual(expected);
  });

  it("applies the tab, the query and the facets together", () => {
    expect(
      names("mcp", filter({ query: "git", content: ["no_code"] })),
    ).toEqual(["github"]);
    expect(names("skill", filter({ content: ["runs_code"] }))).toEqual([]);
  });
});

describe("toggleFacet and countActiveFacets", () => {
  it.each<[MarketplaceFacetGroupId, string]>([
    ["status", "installed"],
    ["content", "runs_code"],
    ["tag", "code"],
  ])("toggles %s %s on and off without touching the input", (group, value) => {
    const on = toggleFacet(EMPTY_MARKETPLACE_FILTER, group, value);
    const off = toggleFacet(on, group, value);

    expect(countActiveFacets(on)).toBe(1);
    expect(countActiveFacets(off)).toBe(0);
    expect(countActiveFacets(EMPTY_MARKETPLACE_FILTER)).toBe(0);
  });

  it("ignores a status or content value it does not know", () => {
    expect(toggleFacet(EMPTY_MARKETPLACE_FILTER, "status", "x")).toBe(
      EMPTY_MARKETPLACE_FILTER,
    );
    expect(toggleFacet(EMPTY_MARKETPLACE_FILTER, "content", "x")).toBe(
      EMPTY_MARKETPLACE_FILTER,
    );
  });

  it("ignores a group it does not know", () => {
    const state = filter({ tag: ["code"] });

    expect(toggleFacet(state, "other" as MarketplaceFacetGroupId, "x")).toBe(
      state,
    );
  });
});

describe("buildFacetGroups", () => {
  it("counts each group under the other groups' selections, not its own", () => {
    const [status, content, tags] = buildFacetGroups(
      ENTRIES,
      "all",
      filter({ status: ["installed"] }),
    );

    // Status ignores its own selection, so its other row stays clickable.
    expect(status.rows.map((r) => [r.value, r.count, r.checked])).toEqual([
      ["installed", 1, true],
      ["not_installed", 2, false],
    ]);
    // Only github is installed: it runs no code and has no tags.
    expect(content.rows.map((r) => [r.value, r.count, r.disabled])).toEqual([
      ["runs_code", 0, true],
      ["no_code", 1, false],
    ]);
    // Tag rows stay listed from the tab and search, so the group does not
    // vanish when another group narrows the list to untagged entries.
    expect(tags.rows.map((r) => [r.label, r.count, r.disabled])).toEqual([
      ["code", 0, true],
      ["review", 0, true],
    ]);
  });

  it("applies the tab and query to every count", () => {
    const [status, content] = buildFacetGroups(
      ENTRIES,
      "mcp",
      filter({ query: "local", content: ["runs_code"] }),
    );

    expect(status.rows.map((r) => r.count)).toEqual([0, 1]);
    expect(content.rows.map((r) => [r.value, r.count, r.checked])).toEqual([
      ["runs_code", 1, true],
      ["no_code", 0, false],
    ]);
  });

  it("counts tags under the content selection", () => {
    const [, , tags] = buildFacetGroups(
      ENTRIES,
      "all",
      filter({ content: ["runs_code"], tag: ["review"] }),
    );

    // triage runs code and is tagged code; lint (code, review) runs none.
    expect(tags.rows.map((r) => [r.label, r.count, r.checked])).toEqual([
      ["code", 1, false],
      ["review", 0, true],
    ]);
  });

  it("has no tag group when nothing in scope has tags", () => {
    const groups = buildFacetGroups(ENTRIES, "mcp", EMPTY_MARKETPLACE_FILTER);

    expect(groups.map((g) => g.id)).toEqual(["status", "content"]);
  });

  it("omits the status facet on tabs where entries have no install status", () => {
    const groups = buildFacetGroups(
      ENTRIES,
      "automation",
      EMPTY_MARKETPLACE_FILTER,
    );

    expect(groups.map((g) => g.id)).toEqual(["content", "tag"]);
  });

  it("shows the twelve most used tags and keeps a selected rarer one", () => {
    const many = Array.from({ length: 14 }, (_, i) =>
      entry({
        kind: "skill",
        name: `s${i}`,
        tags: [`tag-${String(i).padStart(2, "0")}`, "common"],
      }),
    );

    const unselected = buildFacetGroups(
      many,
      "all",
      EMPTY_MARKETPLACE_FILTER,
    ).find((g) => g.id === "tag")!;
    const selected = buildFacetGroups(
      many,
      "all",
      filter({ tag: ["tag-13"] }),
    ).find((g) => g.id === "tag")!;

    expect(unselected.rows).toHaveLength(12);
    expect(unselected.rows[0]).toMatchObject({ label: "common", count: 14 });
    expect(unselected.rows.map((r) => r.label)).not.toContain("tag-13");
    expect(selected.rows).toHaveLength(13);
    expect(selected.rows.at(-1)).toMatchObject({
      label: "tag-13",
      count: 1,
      checked: true,
    });
  });
});
