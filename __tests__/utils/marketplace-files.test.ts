import { describe, expect, it } from "vitest";
import {
  catalogPreview,
  entryFileLoader,
} from "#/components/features/marketplaces/marketplace-entry-metadata";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";

describe("Marketplace file previews", () => {
  const whiteboard = buildDefaultMarketplaceCatalog().find(
    (entry) => entry.kind === "app" && entry.name === "whiteboard",
  )!;

  it("shows the shipped manifest, README and source, not the generated bundle contents", async () => {
    const files = await entryFileLoader({ ...whiteboard })!();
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
    const files = await entryFileLoader(entry)!();
    expect(files[0].path).toBe(primary);
    expect(files.find((f) => f.path === resource)?.content).toBeTruthy();
    if (kind === "mcp") expect(files).toHaveLength(1);
    if (kind === "automation")
      expect(files[1].repoPath).toBe("skills/news-digest/scripts/main.py");
  });
  it("never resolves server data by name, even for identical entries", () => {
    for (const entry of buildDefaultMarketplaceCatalog()) {
      expect(entryFileLoader(entry), entry.id).toBeDefined();
      const server = structuredClone(entry);
      expect(entryFileLoader(server)).toBeUndefined();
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
