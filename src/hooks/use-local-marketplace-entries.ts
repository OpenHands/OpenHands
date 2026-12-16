import { useMemo } from "react";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  LOCAL_MARKETPLACE,
  type MarketplaceCardEntry,
  type CatalogKind,
} from "#/types/marketplaces";
import { useCanvasExtensions } from "./query/use-canvas-extensions";
import { useLocalPlugins } from "./query/use-local-plugins";
import { useSkillCatalog } from "./query/use-skill-catalog";

function localEntry(
  kind: "skill" | "app" | "plugin",
  item: { name: string; description?: string | null; version?: string },
  title = item.name,
): MarketplaceCardEntry {
  return {
    id: `${kind}:${item.name}@${LOCAL_MARKETPLACE}`,
    marketplace: LOCAL_MARKETPLACE,
    kind,
    name: item.name,
    title,
    description: item.description ?? null,
    version: item.version ?? null,
    tags: [],
    requires: [],
    runs_code: kind !== "skill",
    install_source: null,
    manifest: null,
    installed: true,
    install_state: "installed",
    installed_from: null,
  };
}

/** Local discoveries are already available and have no repository to install from. */
export function useLocalMarketplaceEntries(kind?: CatalogKind | null) {
  const { backend } = useActiveBackend();
  const enabled = backend.kind === "local";
  const skills = useSkillCatalog({
    enabled: enabled && (!kind || kind === "skill"),
  });
  const plugins = useLocalPlugins({
    enabled: enabled && (!kind || kind === "plugin"),
  });
  const apps = useCanvasExtensions({
    enabled: enabled && (!kind || kind === "app"),
  });
  const entries = useMemo(() => {
    if (!enabled) return [];
    return [
      ...(skills.data ?? [])
        .filter((skill) => skill.origin === "user")
        .map((skill) => localEntry("skill", skill)),
      ...(plugins.data ?? []).map((plugin) => localEntry("plugin", plugin)),
      ...(apps.data ?? []).map((app) =>
        localEntry("app", app, app.manifest?.display_name || app.name),
      ),
    ];
  }, [enabled, skills.data, plugins.data, apps.data]);

  const queries = { skill: skills, plugin: plugins, app: apps };
  return {
    entries,
    isLoading: Object.values(queries).some((query) => query.isLoading),
    query:
      kind === "skill" || kind === "plugin" || kind === "app"
        ? queries[kind]
        : null,
  };
}

export function useMarketplaceEntriesWithLocal(
  catalog: MarketplaceCardEntry[],
) {
  const { entries: localEntries, isLoading: loadingLocal } =
    useLocalMarketplaceEntries();
  const entries = useMemo(() => {
    if (!localEntries.length) return catalog;
    const installed = new Set(
      catalog
        .filter((item) => item.installed)
        .map((item) => `${item.kind}:${item.name}`),
    );
    return [
      ...catalog,
      ...localEntries.filter(
        (item) => !installed.has(`${item.kind}:${item.name}`),
      ),
    ];
  }, [catalog, localEntries]);

  return { entries, loadingLocal };
}
