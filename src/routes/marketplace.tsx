import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { AddMarketplaceModal } from "#/components/features/marketplaces/add-marketplace-modal";
import { CatalogEntryCard } from "#/components/features/marketplaces/catalog-entry-card";
import { CatalogErrors } from "#/components/features/marketplaces/catalog-errors";
import { MarketplaceEntryPanel } from "#/components/features/marketplaces/marketplace-entry-panel";
import {
  buildFacetGroups,
  countActiveFacets,
  countByKind,
  EMPTY_MARKETPLACE_FILTER,
  filterEntries,
  toggleFacet,
  type KindTab,
  type MarketplaceFacetGroupId,
  type MarketplaceFilterState,
} from "#/components/features/marketplaces/marketplace-filter";
import { MarketplaceKindTabs } from "#/components/features/marketplaces/marketplace-kind-tabs";
import {
  ALL_MARKETPLACES,
  MarketplacePickerBar,
} from "#/components/features/marketplaces/marketplace-picker-bar";
import { InstallServerModal } from "#/components/features/mcp-page";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SkillFacetRail } from "#/components/features/skills/skill-facet-rail";
import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
import { SkillFiltersModal } from "#/components/features/skills/skill-filters-modal";
import { SkillsToolbar } from "#/components/features/skills/skills-toolbar";
import {
  ExtensionsCompactNavigation,
  ExtensionsNavigation,
} from "#/components/features/skills/extensions-navigation";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { useCanvasExtensionsSupported } from "#/hooks/query/use-canvas-extensions";
import {
  useMarketplaceCatalog,
  useMarketplaces,
} from "#/hooks/query/use-marketplaces";
import { useNativeGitIntegrations } from "#/hooks/query/use-native-git-integrations";
import { useSettings } from "#/hooks/query/use-settings";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import {
  useInstallMarketplaceEntry,
  useRefreshMarketplace,
  useRemoveMarketplace,
  useUpdateMarketplace,
} from "#/hooks/mutation/use-manage-marketplaces";
import { I18nKey } from "#/i18n/declaration";
import { automationSetupPath } from "#/manifests/automation-interface";
import { SETUP_REGISTRY } from "#/manifests/manifest-sources";
import { getAutomationAvailability } from "#/utils/automation-catalog";
import { parseMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import {
  getMcpMarketplaceCatalog,
  isIntegrationCatalogEntry,
} from "#/utils/mcp-marketplace-utils";
import { cn } from "#/utils/utils";
import { isSdkHttpStatusError } from "#/api/agent-server-compatibility";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import {
  extensionModuleCardGridClassName,
  extensionModuleCardGridContainerClassName,
  extensionModuleEmptyStateClassName,
} from "#/utils/extension-module-card-classes";
import type {
  CatalogEntry,
  CatalogKind,
  MarketplaceCardEntry,
} from "#/types/marketplaces";

/** Where each kind is managed once it is installed or set up. */
const KIND_PAGES: Record<CatalogKind, string> = {
  mcp: "/mcp",
  skill: "/skills",
  plugin: "/plugins",
  app: "/apps",
  automation: "/automations/templates",
};

/** The MCP servers the MCP page offers, as it filters the integrations. */
function installableEntries(entries: CatalogEntry[]): CatalogEntry[] {
  return entries.filter(
    (entry) =>
      entry.kind !== "mcp" ||
      (isIntegrationCatalogEntry(entry.manifest) &&
        getMcpMarketplaceCatalog([entry.manifest]).length > 0),
  );
}

function toCardEntry(entry: CatalogEntry): MarketplaceCardEntry {
  return {
    ...entry,
    installed:
      entry.install_state === null ? null : entry.install_state === "installed",
  };
}

interface McpTarget {
  entry: IntegrationCatalogEntry;
  marketplace: string;
  name: string;
}

/**
 * The one place to browse and install what marketplaces ship: the OpenHands
 * extensions catalog and the repositories the user added.
 *
 * Every entry, whatever its kind or marketplace, has the same card and opens
 * the same details panel. Its action goes through the agent-server's
 * marketplace install, which refuses code from an untrusted marketplace; an
 * MCP server first collects its credentials, and a template opens its setup
 * in the automation service.
 */
export default function MarketplaceScreen() {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { backend } = useActiveBackend();
  const { isSupported: appsSupported } = useCanvasExtensionsSupported();
  const canManageApps = useCanManageCanvasApps();
  const { url: orgMcpSettingsUrl } = useCloudMcpSettingsUrl();
  const { deploymentMode, builtInIntegrations } = useNativeGitIntegrations();
  const { data: settings } = useSettings();
  const installEntry = useInstallMarketplaceEntry();
  const updateMarketplace = useUpdateMarketplace();
  const refreshMarketplace = useRefreshMarketplace();
  const removeMarketplace = useRemoveMarketplace();

  const marketplacesQuery = useMarketplaces();
  const available = marketplacesQuery.data !== undefined;
  const catalogQuery = useMarketplaceCatalog(available);
  const marketplaces = React.useMemo(
    () => marketplacesQuery.data ?? [],
    [marketplacesQuery.data],
  );

  const [selectedName, setSelectedName] = React.useState(ALL_MARKETPLACES);
  const [tab, setTab] = React.useState<KindTab>("all");
  const [filter, setFilter] = React.useState<MarketplaceFilterState>(
    EMPTY_MARKETPLACE_FILTER,
  );
  const [panelId, setPanelId] = React.useState<string | null>(null);
  const [mcpTarget, setMcpTarget] = React.useState<McpTarget | null>(null);
  const [showAddModal, setShowAddModal] = React.useState(false);
  const [confirmRemove, setConfirmRemove] = React.useState(false);
  const [confirmTrust, setConfirmTrust] = React.useState(false);
  const [isFiltersModalOpen, setIsFiltersModalOpen] = React.useState(false);

  const selected = marketplaces.find((m) => m.name === selectedName) ?? null;
  const trusted = React.useMemo(
    () => new Set(marketplaces.filter((m) => m.trusted).map((m) => m.name)),
    [marketplaces],
  );
  const withToken = React.useMemo(
    () =>
      new Set(marketplaces.filter((m) => m.token_secret).map((m) => m.name)),
    [marketplaces],
  );
  const defaults = React.useMemo(
    () => new Set(marketplaces.filter((m) => m.is_default).map((m) => m.name)),
    [marketplaces],
  );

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

  const entries = React.useMemo<MarketplaceCardEntry[]>(
    () =>
      installableEntries(catalogQuery.data?.entries ?? [])
        .filter(
          (entry) =>
            !hiddenKinds.has(entry.kind) &&
            !(entry.kind === "automation" && hiddenTemplates.has(entry.name)) &&
            (selected === null || entry.marketplace === selected.name),
        )
        .map(toCardEntry),
    [catalogQuery.data, hiddenKinds, hiddenTemplates, selected],
  );
  const errors = (catalogQuery.data?.errors ?? []).filter(
    (error) => selected === null || error.marketplace === selected.name,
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
  const panelEntry = entries.find((entry) => entry.id === panelId) ?? null;
  const isInstalling = (entry: MarketplaceCardEntry) =>
    installEntry.isPending &&
    installEntry.variables?.marketplace === entry.marketplace &&
    installEntry.variables.name === entry.name &&
    installEntry.variables.kind === entry.kind;
  const toggleFilter = (groupId: MarketplaceFacetGroupId, value: string) =>
    setFilter((current) => toggleFacet(current, groupId, value));
  const clearFacets = () =>
    setFilter((current) => ({
      ...EMPTY_MARKETPLACE_FILTER,
      query: current.query,
    }));

  // Installed, or managed outside this page: an organization's MCP servers
  // live in its settings, and only App managers install Apps on Cloud.
  const managedElsewhere = (entry: MarketplaceCardEntry) =>
    entry.installed === true ||
    (entry.kind === "mcp" && !!orgMcpSettingsUrl) ||
    (entry.kind === "app" && !canManageApps);

  const blockedReason = (entry: MarketplaceCardEntry): string | undefined => {
    if (managedElsewhere(entry)) return undefined;
    if (entry.kind === "automation") {
      return defaults.has(entry.marketplace)
        ? undefined
        : t(I18nKey.MARKETPLACES$TEMPLATE_FROM_ADDED_REPO);
    }
    // The agent-server refuses these for now (install records keep the URL).
    if (entry.kind !== "mcp" && withToken.has(entry.marketplace)) {
      return t(I18nKey.MARKETPLACES$TOKEN_INSTALL_UNSUPPORTED);
    }
    if (entry.runs_code && !trusted.has(entry.marketplace)) {
      return t(I18nKey.MARKETPLACES$TRUST_REQUIRED);
    }
    return undefined;
  };

  const actionLabel = (entry: MarketplaceCardEntry): string => {
    if (entry.kind === "automation") {
      return t(I18nKey.MARKETPLACES$ACTION_SET_UP);
    }
    if (managedElsewhere(entry)) return t(I18nKey.MARKETPLACES$ACTION_MANAGE);
    if (entry.install_state === "other_source") {
      return t(I18nKey.MARKETPLACES$ACTION_REPLACE);
    }
    return t(I18nKey.MARKETPLACES$ACTION_INSTALL);
  };

  const runAction = (entry: MarketplaceCardEntry) => {
    if (entry.kind === "automation") {
      // Templates are set up in the automation service, from their own form
      // when they ship one, otherwise from the Templates page.
      navigate(
        SETUP_REGISTRY.findById(entry.name)
          ? automationSetupPath(entry.name)
          : `${KIND_PAGES.automation}?${new URLSearchParams({ q: entry.title })}`,
      );
      return;
    }
    if (managedElsewhere(entry)) {
      navigate(
        entry.kind === "skill"
          ? `${KIND_PAGES.skill}?${new URLSearchParams({ [SKILL_FILTER_QUERY_PARAM]: entry.name })}`
          : KIND_PAGES[entry.kind],
      );
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest)) {
        setPanelId(null);
        setMcpTarget({
          entry: entry.manifest,
          marketplace: entry.marketplace,
          name: entry.name,
        });
      }
      return;
    }
    installEntry.mutate(
      {
        marketplace: entry.marketplace,
        kind: entry.kind,
        name: entry.name,
        force: entry.install_state === "other_source",
      },
      { onSuccess: () => setPanelId(null) },
    );
  };

  const selectMarketplace = (name: string) => {
    setSelectedName(name);
    setTab("all");
    setFilter(EMPTY_MARKETPLACE_FILTER);
  };

  const mcpServers = React.useMemo(
    () =>
      flattenMcpConfig(
        settings?.mcp_config ??
          parseMcpConfig(settings?.agent_settings?.mcp_config),
      ),
    [settings],
  );

  return (
    <div
      data-testid="marketplace-screen"
      className="flex h-full gap-4 lg:gap-10 lg:pl-10"
    >
      <ExtensionsNavigation />
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-275 flex-col gap-6">
          <ExtensionsCompactNavigation />
          <div className="flex min-w-0 items-start justify-between gap-4">
            <div className="min-w-0 space-y-1">
              <h2 className="text-xl font-semibold leading-6 text-foreground">
                {t(I18nKey.MARKETPLACES$TITLE)}
              </h2>
              <p className="max-w-2xl text-sm text-tertiary-light">
                {t(I18nKey.MARKETPLACES$PAGE_DESCRIPTION)}
              </p>
            </div>
            {available ? (
              <BrandButton
                type="button"
                variant="secondary"
                testId="marketplace-add-button"
                className="flex-shrink-0 whitespace-nowrap"
                onClick={() => setShowAddModal(true)}
              >
                {t(I18nKey.MARKETPLACES$ADD_BUTTON)}
              </BrandButton>
            ) : null}
          </div>

          {marketplacesQuery.isError || backend.kind !== "local" ? (
            <div
              data-testid="marketplace-unavailable"
              className={extensionModuleEmptyStateClassName}
            >
              <p className="text-sm text-tertiary-light">
                {t(
                  backend.kind === "local" &&
                    isSdkHttpStatusError(marketplacesQuery.error, 404)
                    ? I18nKey.MARKETPLACES$NEEDS_NEWER_SERVER
                    : I18nKey.MARKETPLACES$UNAVAILABLE,
                )}
              </p>
            </div>
          ) : null}

          {available ? (
            <>
              <MarketplacePickerBar
                marketplaces={marketplaces}
                selected={selected}
                isBusy={
                  updateMarketplace.isPending ||
                  refreshMarketplace.isPending ||
                  removeMarketplace.isPending
                }
                onSelect={selectMarketplace}
                onToggleTrusted={() => {
                  if (!selected) return;
                  if (selected.trusted) {
                    updateMarketplace.mutate({
                      name: selected.name,
                      request: { trusted: false },
                    });
                  } else {
                    setConfirmTrust(true);
                  }
                }}
                onRefresh={() =>
                  selected && refreshMarketplace.mutate(selected.name)
                }
                onRemove={() => setConfirmRemove(true)}
              />

              <CatalogErrors errors={errors} />

              <MarketplaceKindTabs
                active={tab}
                counts={counts}
                onChange={setTab}
              />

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

                  {catalogQuery.isError ? (
                    <div
                      data-testid="marketplace-catalog-load-error"
                      className={extensionModuleEmptyStateClassName}
                    >
                      <p className="text-sm text-tertiary-light">
                        {catalogQuery.error instanceof Error
                          ? catalogQuery.error.message
                          : t(I18nKey.ERROR$GENERIC)}
                      </p>
                      <BrandButton
                        type="button"
                        variant="secondary"
                        className="mt-3"
                        onClick={() => catalogQuery.refetch()}
                      >
                        {t(I18nKey.BUTTON$REFRESH)}
                      </BrandButton>
                    </div>
                  ) : null}

                  {catalogQuery.isLoading ? (
                    <div
                      data-testid="marketplace-loading"
                      className="h-24 animate-pulse rounded-2xl bg-tertiary"
                    />
                  ) : null}

                  {catalogQuery.isSuccess && visible.length === 0 ? (
                    <div
                      data-testid="marketplace-no-match"
                      className={extensionModuleEmptyStateClassName}
                    >
                      <p className="text-sm text-tertiary-light">
                        {t(I18nKey.MARKETPLACES$NO_MATCH)}
                      </p>
                    </div>
                  ) : null}

                  {visible.length > 0 ? (
                    <div className={extensionModuleCardGridContainerClassName}>
                      <div className={extensionModuleCardGridClassName}>
                        {visible.map((entry) => (
                          <CatalogEntryCard
                            key={entry.id}
                            entry={entry}
                            actionLabel={actionLabel(entry)}
                            isBusy={isInstalling(entry)}
                            blockedReason={blockedReason(entry)}
                            onAction={() => setPanelId(entry.id)}
                          />
                        ))}
                      </div>
                    </div>
                  ) : null}
                </section>
              </div>
            </>
          ) : null}
        </div>
      </main>

      {panelEntry && (
        <MarketplaceEntryPanel
          entry={panelEntry}
          actionLabel={actionLabel(panelEntry)}
          blockedReason={blockedReason(panelEntry)}
          isBusy={isInstalling(panelEntry)}
          onAction={() => runAction(panelEntry)}
          onClose={() => setPanelId(null)}
        />
      )}

      {isFiltersModalOpen && (
        <SkillFiltersModal
          groups={groups}
          activeCount={activeFacets}
          onToggle={toggleFilter}
          onClearAll={clearFacets}
          onClose={() => setIsFiltersModalOpen(false)}
        />
      )}

      {mcpTarget && (
        <InstallServerModal
          entry={mcpTarget.entry}
          existingServers={mcpServers}
          marketplaceTarget={{
            marketplace: mcpTarget.marketplace,
            name: mcpTarget.name,
          }}
          onClose={() => setMcpTarget(null)}
        />
      )}

      {showAddModal && (
        <AddMarketplaceModal
          onClose={() => setShowAddModal(false)}
          onAdded={(marketplace) => selectMarketplace(marketplace.name)}
        />
      )}

      {confirmTrust && selected && (
        <ConfirmationModal
          text={t(I18nKey.MARKETPLACES$TRUST_CONFIRM, { name: selected.name })}
          confirmText={t(I18nKey.MARKETPLACES$TRUSTED_LABEL)}
          isConfirming={updateMarketplace.isPending}
          onCancel={() => setConfirmTrust(false)}
          onConfirm={() =>
            updateMarketplace.mutate(
              { name: selected.name, request: { trusted: true } },
              { onSettled: () => setConfirmTrust(false) },
            )
          }
        />
      )}

      {confirmRemove && selected && (
        <ConfirmationModal
          text={t(I18nKey.MARKETPLACES$REMOVE_CONFIRM, { name: selected.name })}
          confirmText={t(I18nKey.MARKETPLACES$REMOVE)}
          isConfirming={removeMarketplace.isPending}
          onCancel={() => setConfirmRemove(false)}
          onConfirm={() =>
            removeMarketplace.mutate(selected.name, {
              onSuccess: () => selectMarketplace(ALL_MARKETPLACES),
              onSettled: () => setConfirmRemove(false),
            })
          }
        />
      )}
    </div>
  );
}
