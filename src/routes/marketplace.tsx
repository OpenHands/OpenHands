import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { CatalogEntryCard } from "#/components/features/marketplaces/catalog-entry-card";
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
import { MarketplaceKindTabs } from "#/components/features/marketplaces/marketplace-kind-tabs";
import { InstallServerModal } from "#/components/features/mcp-page";
import { SkillFacetRail } from "#/components/features/skills/skill-facet-rail";
import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
import { SkillFiltersModal } from "#/components/features/skills/skill-filters-modal";
import { SkillsToolbar } from "#/components/features/skills/skills-toolbar";
import {
  ExtensionsCompactNavigation,
  ExtensionsNavigation,
} from "#/components/features/skills/extensions-navigation";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { useCanvasExtensionsSupported } from "#/hooks/query/use-canvas-extensions";
import { useNativeGitIntegrations } from "#/hooks/query/use-native-git-integrations";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { usePluginsMarketplace } from "#/hooks/query/use-plugins-marketplace";
import { useInstallPlugin } from "#/hooks/mutation/use-install-plugin";
import { useInstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { useMarketplaceInstallState } from "#/hooks/use-marketplace-install-state";
import { I18nKey } from "#/i18n/declaration";
import {
  buildDefaultMarketplaceCatalog,
  countByKind,
} from "#/utils/default-marketplace-catalog";
import { getAutomationAvailability } from "#/utils/automation-catalog";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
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
  const canManageApps = useCanManageCanvasApps();
  const { url: orgMcpSettingsUrl } = useCloudMcpSettingsUrl();
  const { deploymentMode, builtInIntegrations } = useNativeGitIntegrations();
  const { isInstalled, mcpServers, isReady } = useMarketplaceInstallState();
  const { data: pluginCatalog } = usePluginsMarketplace();
  const installPlugin = useInstallPlugin();
  const installApp = useInstallCanvasExtension();

  const [tab, setTab] = React.useState<KindTab>("all");
  const [filter, setFilter] = React.useState<MarketplaceFilterState>(
    EMPTY_MARKETPLACE_FILTER,
  );
  const [mcpEntry, setMcpEntry] =
    React.useState<IntegrationCatalogEntry | null>(null);
  const [busyIds, setBusyIds] = React.useState<ReadonlySet<string>>(new Set());
  const [isFiltersModalOpen, setIsFiltersModalOpen] = React.useState(false);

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

  // Templates the Templates page never offers on this backend.
  const hiddenTemplates = React.useMemo(
    () =>
      getAutomationAvailability({ deploymentMode, builtInIntegrations }).hidden,
    [deploymentMode, builtInIntegrations],
  );

  const catalog = React.useMemo(
    () =>
      buildDefaultMarketplaceCatalog().filter(
        (entry) =>
          !hiddenKinds.has(entry.kind) &&
          !(entry.kind === "automation" && hiddenTemplates.has(entry.name)),
      ),
    [hiddenKinds, hiddenTemplates],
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
  const toggleFilter = (groupId: MarketplaceFacetGroupId, value: string) =>
    setFilter((current) => toggleFacet(current, groupId, value));
  const clearFacets = () =>
    setFilter((current) => ({
      ...EMPTY_MARKETPLACE_FILTER,
      query: current.query,
    }));

  const track = (id: string) => {
    setBusyIds((ids) => new Set(ids).add(id));
    return {
      onSettled: () =>
        setBusyIds((ids) => {
          const next = new Set(ids);
          next.delete(id);
          return next;
        }),
    };
  };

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
    // Installed, or managed elsewhere: an organization's MCP servers live in
    // its settings, and only App managers install Apps on Cloud.
    if (
      entry.installed !== false ||
      (entry.kind === "mcp" && orgMcpSettingsUrl) ||
      (entry.kind === "app" && !canManageApps)
    ) {
      navigate(KIND_PAGES[entry.kind]);
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest))
        setMcpEntry(entry.manifest);
      return;
    }
    if (entry.kind === "plugin") {
      // The agent-server's catalog has the coordinates it can install from.
      const served = pluginCatalog?.find(
        (plugin) => plugin.name === entry.name,
      );
      const source = served ?? entry.install_source;
      if (source) {
        installPlugin.mutate(
          {
            source: source.source,
            ref: source.ref,
            repo_path: source.repo_path,
          },
          track(entry.id),
        );
      }
      return;
    }
    if (entry.kind === "app" && entry.install_source) {
      installApp.mutate(entry.install_source, track(entry.id));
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

          <SkillsToolbar
            search={filter.query}
            onSearchChange={(query) =>
              setFilter((current) => ({ ...current, query }))
            }
            activeFilterCount={activeFacets}
            onOpenFilters={() => setIsFiltersModalOpen(true)}
            placeholderKey={I18nKey.MARKETPLACES$SEARCH_PLACEHOLDER}
          />

          <div className="flex min-w-0 gap-6">
            <SkillFacetRail
              groups={groups}
              onToggle={toggleFilter}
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
                    onClick={clearFacets}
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
                        isBusy={
                          busyIds.has(entry.id) ||
                          (entry.installed !== null && !isReady)
                        }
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

      {isFiltersModalOpen && (
        <SkillFiltersModal
          groups={groups}
          activeCount={activeFacets}
          onToggle={toggleFilter}
          onClearAll={clearFacets}
          onClose={() => setIsFiltersModalOpen(false)}
        />
      )}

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
