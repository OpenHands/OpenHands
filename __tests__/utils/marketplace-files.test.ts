import { describe, expect, it } from "vitest";
import {
  catalogPreview,
  entryFileQuery,
  formatByteSize,
} from "#/components/features/marketplaces/marketplace-entry-metadata";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import type { CatalogEntry, MarketplaceSource } from "#/types/marketplaces";

const PACKAGE_DIR = "/srv/canvas/node_modules/@openhands/extensions";
const packageSource: MarketplaceSource = {
  name: "openhands-extensions",
  source: PACKAGE_DIR,
  ref: null,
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

/** The entry as an agent-server serving `PACKAGE_DIR` returns it. */
function asServed(entry: CatalogEntry): CatalogEntry {
  const served = structuredClone(entry);
  if (served.install_source) {
    served.install_source = {
      source: `${PACKAGE_DIR}/${served.install_source.repo_path}`,
      ref: null,
      repo_path: null,
    };
  }
  return served;
}

describe("Marketplace file previews", () => {
  const whiteboard = buildDefaultMarketplaceCatalog().find(
    (entry) => entry.kind === "app" && entry.name === "whiteboard",
  )!;

  it("shows the shipped manifest, README and source, not the generated bundle contents", async () => {
    const files = await entryFileQuery({ ...whiteboard }).queryFn!();
    expect(files[0].path).toBe("canvas-extension.json");
    expect(JSON.parse(files[0].content!)).toMatchObject({
      name: "whiteboard",
      entrypoint: "extension.js",
    });
    expect(files.map((file) => file.path)).toEqual(
      expect.arrayContaining(["README.md", "package.json", "src/extension.js"]),
    );
    const board = files.find((file) => file.path === "src/board.jsx")!;
    expect(board.content).toContain("Excalidraw");
    expect(board.sizeBytes).toBe(
      new TextEncoder().encode(board.content!).length,
    );
    expect(board.repoPath).toBe("apps/whiteboard/src/board.jsx");
    expect(files.find((file) => file.path === "extension.js")).toMatchObject({
      content: null,
      built: true,
    });
  });

  it.each([
    ["plugin", "city-weather", ".plugin/plugin.json", "commands/now.md"],
    ["skill", "github", "SKILL.md", "references/windows.md"],
    ["mcp", "github", "github.json", "github.json"],
    ["automation", "news-digest", "manifest.json", "main.py"],
  ])("loads packaged %s files", async (kind, name, primary, resource) => {
    const entry = buildDefaultMarketplaceCatalog().find(
      (e) => e.kind === kind && e.name === name,
    )!;
    const files = await entryFileQuery(entry).queryFn!();
    expect(files[0].path).toBe(primary);
    expect(files.find((f) => f.path === resource)?.content).toBeTruthy();
    if (kind === "mcp") expect(files).toHaveLength(1);
    if (kind === "automation")
      expect(files[1].repoPath).toBe("skills/news-digest/scripts/main.py");
  });

  it("resolves every server entry served from the installed package", () => {
    for (const entry of buildDefaultMarketplaceCatalog()) {
      expect(
        entryFileQuery(asServed(entry), packageSource).queryFn,
        entry.id,
      ).toBeDefined();
    }
  });

  it.each<[string, Partial<MarketplaceSource>, Partial<CatalogEntry>]>([
    ["a source someone added", { is_default: false }, {}],
    ["another marketplace's record", { name: "other" }, {}],
    ["a Git revision", { source: "github:OpenHands/extensions" }, {}],
    ["a look-alike folder", { source: `${PACKAGE_DIR}-fork` }, {}],
    [
      "an entry installed from elsewhere",
      {},
      {
        install_source: {
          source: "github:someone/whiteboard",
          ref: null,
          repo_path: null,
        },
      },
    ],
  ])("does not show packaged files for %s", (_case, source, entry) => {
    expect(
      entryFileQuery(
        { ...asServed(whiteboard), ...entry },
        { ...packageSource, ...source },
      ).queryFn,
    ).toBeUndefined();
  });

  it("never resolves server data by name alone, even for identical entries", () => {
    for (const entry of buildDefaultMarketplaceCatalog()) {
      expect(entryFileQuery(entry).queryFn, entry.id).toBeDefined();
      const server = structuredClone(entry);
      expect(entryFileQuery(server).queryFn).toBeUndefined();
      expect(catalogPreview(server)).toMatchObject({
        synthetic: true,
        githubUrl: null,
      });
    }
  });
  it("excludes raw server manifests, local paths and oversized metadata", () => {
    const entry = {
      ...whiteboard,
      manifest: { token: "private" },
      install_source: { source: "/Users/private", repo_path: null, ref: null },
    };
    expect(catalogPreview(entry).content).not.toContain("private");
    expect(
      catalogPreview({ ...entry, description: "x".repeat(65536) }).content,
    ).toBeNull();
  });
});

describe("file preview size", () => {
  it.each([
    [0, "0 KB"],
    [123, "<1 KB"],
    [1400, "1 KB"],
    [1536, "2 KB"],
    [1024 ** 2, "1 MB"],
    [1.6 * 1024 ** 2, "2 MB"],
  ] as const)("formats %i bytes without decimals", (bytes, expected) => {
    expect(formatByteSize(bytes)).toBe(expected);
  });
});
