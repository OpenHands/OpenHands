import type { InstalledCanvasExtensionInfo } from "#/types/canvas-extension";
import type { MarketplaceCardEntry } from "#/types/marketplaces";

/** Add local Apps that have no catalog listing. Disabled Apps are still installed. */
export function appendInstalledApps(
  entries: MarketplaceCardEntry[],
  apps: readonly InstalledCanvasExtensionInfo[] | undefined,
): MarketplaceCardEntry[] {
  if (!apps?.length) return entries;

  const catalogNames = new Set(
    entries.filter((entry) => entry.kind === "app").map((entry) => entry.name),
  );
  const installedEntries = apps
    .filter((app) => !catalogNames.has(app.name))
    .map<MarketplaceCardEntry>((app) => ({
      id: `installed-app:${app.name}`,
      kind: "app",
      name: app.name,
      marketplace: "",
      title: app.manifest?.display_name || app.name,
      description: app.description || app.manifest?.description || null,
      tags: [],
      version: app.version,
      runs_code: true,
      install_source: app.source
        ? {
            source: app.source,
            ref: app.requested_ref ?? null,
            repo_path: app.repo_path ?? null,
          }
        : null,
      requires: [],
      manifest: app.manifest ?? null,
      install_state: "installed",
      installed_from: null,
      installed: true,
    }));

  return [...entries, ...installedEntries];
}
