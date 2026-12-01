import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { CatalogEntryCard } from "#/components/features/marketplaces/catalog-entry-card";
import { MarketplaceCatalogToolbar } from "#/components/features/marketplaces/marketplace-catalog-toolbar";
import { MarketplaceFacetRail } from "#/components/features/marketplaces/marketplace-facet-rail";
import {
  buildFacetGroups,
  countActiveFacets,
  EMPTY_MARKETPLACE_FILTER,
  filterEntries,
  toggleFacet,
  type KindTab,
  type MarketplaceFilterState,
} from "#/components/features/marketplaces/marketplace-filter";
import { MarketplaceKindTabs } from "#/components/features/marketplaces/marketplace-kind-tabs";
import { InstallServerModal } from "#/components/features/mcp-page";
import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
import {
  ExtensionsCompactNavigation,
  ExtensionsNavigation,
} from "#/components/features/skills/extensions-navigation";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { useCanvasExtensionsSupported } from "#/hooks/query/use-canvas-extensions";
import { usePluginsMarketplace } from "#/hooks/query/use-plugins-marketplace";
import { useInstallPlugin } from "#/hooks/mutation/use-install-plugin";
import { useInstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { useMarketplaceInstallState } from "#/hooks/use-marketplace-install-state";
import { I18nKey } from "#/i18n/declaration";
import {
  buildDefaultMarketplaceCatalog,
  countByKind,
} from "#/utils/default-marketplace-catalog";
import { cn } from "#/utils/utils";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import {
  extensionModuleCardGridClassName,
  extensionModuleCardGridContainerClassName,
  extensionModuleEmptyStateClassName,
} from "#/utils/extension-module-card-classes";
import type { CatalogKind, MarketplaceCardEntry } from "#/types/marketplaces";

/** Where each kind is managed once it is installed or set up. */
const KIND_PAGES: Record<CatalogKind, string> = {
  mcp: "/mcp",
  skill: "/skills",
  plugin: "/plugins",
  app: "/apps",
  automation: "/automations/templates",
};

function actionLabelKey(entry: MarketplaceCardEntry): I18nKey {
  if (entry.kind === "automation") return I18nKey.MARKETPLACES$ACTION_SET_UP;
  if (entry.installed === false) return I18nKey.MARKETPLACES$ACTION_INSTALL;
  return I18nKey.MARKETPLACES$ACTION_MANAGE;
}

/**
 * Customize's one place to browse everything the OpenHands extensions
 * marketplace ships. Each kind keeps its own install and management flow: an
 * MCP server opens the MCP install form here, plugins and Apps install in one
 * click, and skills and templates open their pages on that entry.
 */
export default function MarketplaceScreen() {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { backend } = useActiveBackend();
  const { isSupported: appsSupported } = useCanvasExtensionsSupported();
  const { isInstalled, mcpServers } = useMarketplaceInstallState();
  const { data: pluginCatalog } = usePluginsMarketplace();
  const installPlugin = useInstallPlugin();
  const installApp = useInstallCanvasExtension();

  const [tab, setTab] = React.useState<KindTab>("all");
  const [filter, setFilter] = React.useState<MarketplaceFilterState>(
    EMPTY_MARKETPLACE_FILTER,
  );
  const [mcpEntry, setMcpEntry] =
    React.useState<IntegrationCatalogEntry | null>(null);
  const [busyId, setBusyId] = React.useState<string | null>(null);

  // Plugins and Apps are installed on the agent-server, which a Cloud backend
  // offers for Apps only when its instance serves them.
  const hiddenKinds = React.useMemo(() => {
    const hidden = new Set<CatalogKind>();
    if (backend.kind === "cloud") {
      hidden.add("plugin");
      if (!appsSupported) hidden.add("app");
    }
    return hidden;
  }, [backend.kind, appsSupported]);

  const catalog = React.useMemo(
    () =>
      buildDefaultMarketplaceCatalog().filter(
        (entry) => !hiddenKinds.has(entry.kind),
      ),
    [hiddenKinds],
  );
  const entries = React.useMemo<MarketplaceCardEntry[]>(
    () => catalog.map((entry) => ({ ...entry, installed: isInstalled(entry) })),
    [catalog, isInstalled],
  );
  const counts = React.useMemo(() => countByKind(entries), [entries]);
  const groups = React.useMemo(
    () => buildFacetGroups(entries, tab, filter),
    [entries, tab, filter],
  );
  const visible = React.useMemo(
    () => filterEntries(entries, tab, filter),
    [entries, tab, filter],
  );
  const activeFacets = countActiveFacets(filter);

  const settle = { onSettled: () => setBusyId(null) };

  const handleAction = (entry: MarketplaceCardEntry) => {
    if (entry.kind === "skill") {
      const query = new URLSearchParams({
        [SKILL_FILTER_QUERY_PARAM]: entry.name,
      });
      navigate(`${KIND_PAGES.skill}?${query}`);
      return;
    }
    if (entry.kind === "automation") {
      navigate(
        `${KIND_PAGES.automation}?${new URLSearchParams({ q: entry.title })}`,
      );
      return;
    }
    if (entry.installed !== false) {
      navigate(KIND_PAGES[entry.kind]);
      return;
    }
    if (entry.kind === "mcp") {
      setMcpEntry(entry.manifest as unknown as IntegrationCatalogEntry);
      return;
    }
    if (entry.kind === "plugin") {
      // The agent-server's catalog has the coordinates it can install from.
      const served = pluginCatalog?.find(
        (plugin) => plugin.name === entry.name,
      );
      const source = served ?? entry.install_source;
      if (source) {
        setBusyId(entry.id);
        installPlugin.mutate(
          {
            source: source.source,
            ref: source.ref,
            repo_path: source.repo_path,
          },
          settle,
        );
      }
      return;
    }
    if (entry.kind === "app" && entry.install_source) {
      setBusyId(entry.id);
      installApp.mutate(entry.install_source, settle);
    }
  };

  return (
    <div
      data-testid="marketplace-screen"
      className="flex h-full gap-4 lg:gap-10 lg:pl-10"
    >
      <ExtensionsNavigation />
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-275 flex-col gap-6">
          <ExtensionsCompactNavigation />
          <div className="min-w-0 space-y-1">
            <h2 className="text-xl font-semibold leading-6 text-foreground">
              {t(I18nKey.MARKETPLACES$TITLE)}
            </h2>
            <p className="max-w-2xl text-sm text-tertiary-light">
              {t(I18nKey.MARKETPLACES$PAGE_DESCRIPTION)}
            </p>
          </div>

          <MarketplaceKindTabs active={tab} counts={counts} onChange={setTab} />

          <MarketplaceCatalogToolbar
            search={filter.query}
            onSearchChange={(query) =>
              setFilter((current) => ({ ...current, query }))
            }
          />

          <div className="flex min-w-0 gap-6">
            <MarketplaceFacetRail
              groups={groups}
              onToggle={(groupId, value) =>
                setFilter((current) => toggleFacet(current, groupId, value))
              }
              className="hidden w-60 shrink-0 self-start md:flex"
            />

            <section className="flex min-w-0 flex-1 flex-col gap-3">
              <div className="flex items-center justify-between gap-3 text-xs text-tertiary-light">
                <span data-testid="marketplace-result-summary">
                  {t(I18nKey.MARKETPLACES$RESULT_COUNT, {
                    count: visible.length,
                  })}
                </span>
                {activeFacets > 0 ? (
                  <button
                    type="button"
                    data-testid="marketplace-clear-filters"
                    onClick={() =>
                      setFilter((current) => ({
                        ...EMPTY_MARKETPLACE_FILTER,
                        query: current.query,
                      }))
                    }
                    className="cursor-pointer underline hover:text-contrast"
                  >
                    {t(I18nKey.SETTINGS$SKILLS_CLEAR_FILTERS)}
                  </button>
                ) : null}
              </div>

              {visible.length === 0 ? (
                <div
                  data-testid="marketplace-no-match"
                  className={extensionModuleEmptyStateClassName}
                >
                  <p className="text-sm text-tertiary-light">
                    {t(I18nKey.MARKETPLACES$NO_MATCH)}
                  </p>
                </div>
              ) : (
                <div className={extensionModuleCardGridContainerClassName}>
                  <div className={extensionModuleCardGridClassName}>
                    {visible.map((entry) => (
                      <CatalogEntryCard
                        key={entry.id}
                        entry={entry}
                        actionLabel={t(actionLabelKey(entry))}
                        isBusy={busyId === entry.id}
                        onAction={() => handleAction(entry)}
                      />
                    ))}
                  </div>
                </div>
              )}
            </section>
          </div>
        </div>
      </main>

      {mcpEntry && (
        <InstallServerModal
          entry={mcpEntry}
          existingServers={mcpServers}
          onClose={() => setMcpEntry(null)}
        />
      )}
    </div>
  );
}
