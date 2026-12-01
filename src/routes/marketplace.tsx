import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { AddMarketplaceModal } from "#/components/features/marketplaces/add-marketplace-modal";
import { CatalogEntryCard } from "#/components/features/marketplaces/catalog-entry-card";
import { CatalogErrors } from "#/components/features/marketplaces/catalog-errors";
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
import {
  ALL_MARKETPLACES,
  MarketplacePickerBar,
} from "#/components/features/marketplaces/marketplace-picker-bar";
import { InstallServerModal } from "#/components/features/mcp-page";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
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
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { usePluginsMarketplace } from "#/hooks/query/use-plugins-marketplace";
import { useInstallPlugin } from "#/hooks/mutation/use-install-plugin";
import { useInstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import {
  useInstallMarketplaceEntry,
  useRefreshMarketplace,
  useRemoveMarketplace,
  useUpdateMarketplace,
} from "#/hooks/mutation/use-manage-marketplaces";
import { useMarketplaceInstallState } from "#/hooks/use-marketplace-install-state";
import { I18nKey } from "#/i18n/declaration";
import {
  buildDefaultMarketplaceCatalog,
  countByKind,
  DEFAULT_MARKETPLACE_NAME,
} from "#/utils/default-marketplace-catalog";
import { getAutomationAvailability } from "#/utils/automation-catalog";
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

/**
 * Customize's one place to browse everything the marketplaces ship: the
 * OpenHands extensions catalog and the repositories the user added.
 *
 * Entries of the default marketplace keep each kind's own flow (the MCP
 * install form here, one-click plugin and App installs, the Skills and
 * Templates pages). Skills, plugins and Apps from an added marketplace are
 * installed by the agent-server, which refuses code from an untrusted one.
 * Without `/api/marketplaces` (a Cloud backend or an older agent-server) the
 * page shows the catalog bundled with Canvas.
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
  const installEntry = useInstallMarketplaceEntry();
  const updateMarketplace = useUpdateMarketplace();
  const refreshMarketplace = useRefreshMarketplace();
  const removeMarketplace = useRemoveMarketplace();

  const marketplacesQuery = useMarketplaces();
  const serverCatalog = marketplacesQuery.data !== undefined;
  const catalogQuery = useMarketplaceCatalog(serverCatalog);
  const marketplaces = React.useMemo(
    () => marketplacesQuery.data ?? [],
    [marketplacesQuery.data],
  );

  const [selectedName, setSelectedName] = React.useState(ALL_MARKETPLACES);
  const [tab, setTab] = React.useState<KindTab>("all");
  const [filter, setFilter] = React.useState<MarketplaceFilterState>(
    EMPTY_MARKETPLACE_FILTER,
  );
  const [mcpEntry, setMcpEntry] =
    React.useState<IntegrationCatalogEntry | null>(null);
  const [busyIds, setBusyIds] = React.useState<ReadonlySet<string>>(new Set());
  const [showAddModal, setShowAddModal] = React.useState(false);
  const [confirmRemove, setConfirmRemove] = React.useState(false);
  const [confirmTrust, setConfirmTrust] = React.useState(false);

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
  const isDefault = (entry: CatalogEntry) =>
    entry.marketplace === DEFAULT_MARKETPLACE_NAME ||
    marketplaces.some((m) => m.is_default && m.name === entry.marketplace);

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

  const catalog = React.useMemo(() => {
    let source: CatalogEntry[] = [];
    if (!serverCatalog) source = buildDefaultMarketplaceCatalog();
    else if (catalogQuery.data)
      source = installableEntries(catalogQuery.data.entries);
    return source.filter(
      (entry) =>
        !hiddenKinds.has(entry.kind) &&
        !(entry.kind === "automation" && hiddenTemplates.has(entry.name)) &&
        (selected === null || entry.marketplace === selected.name),
    );
  }, [
    serverCatalog,
    catalogQuery.data,
    hiddenKinds,
    hiddenTemplates,
    selected,
  ]);
  const errors = (catalogQuery.data?.errors ?? []).filter(
    (error) => selected === null || error.marketplace === selected.name,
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

  const blockedReason = (entry: MarketplaceCardEntry): string | undefined => {
    if (isDefault(entry) || entry.installed === true) return undefined;
    if (entry.kind === "automation") {
      return t(I18nKey.MARKETPLACES$TEMPLATE_FROM_ADDED_REPO);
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

  const actionLabelKey = (entry: MarketplaceCardEntry): I18nKey => {
    if (entry.kind === "automation") return I18nKey.MARKETPLACES$ACTION_SET_UP;
    if (entry.installed === false) return I18nKey.MARKETPLACES$ACTION_INSTALL;
    return I18nKey.MARKETPLACES$ACTION_MANAGE;
  };

  const handleDefaultAction = (entry: MarketplaceCardEntry) => {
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

  const handleAction = (entry: MarketplaceCardEntry) => {
    // Installed, or managed elsewhere: an organization's MCP servers live in
    // its settings, and only App managers install Apps on Cloud.
    if (
      entry.installed === true ||
      (entry.kind === "mcp" && orgMcpSettingsUrl) ||
      (entry.kind === "app" && !canManageApps)
    ) {
      navigate(KIND_PAGES[entry.kind]);
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest)) {
        setMcpEntry(entry.manifest);
      }
      return;
    }
    if (isDefault(entry)) {
      handleDefaultAction(entry);
      return;
    }
    if (
      entry.kind === "skill" ||
      entry.kind === "plugin" ||
      entry.kind === "app"
    ) {
      installEntry.mutate(
        { marketplace: entry.marketplace, kind: entry.kind, name: entry.name },
        track(entry.id),
      );
    }
  };

  const selectMarketplace = (name: string) => {
    setSelectedName(name);
    setTab("all");
    setFilter(EMPTY_MARKETPLACE_FILTER);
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
          <div className="flex min-w-0 items-start justify-between gap-4">
            <div className="min-w-0 space-y-1">
              <h2 className="text-xl font-semibold leading-6 text-foreground">
                {t(I18nKey.MARKETPLACES$TITLE)}
              </h2>
              <p className="max-w-2xl text-sm text-tertiary-light">
                {t(I18nKey.MARKETPLACES$PAGE_DESCRIPTION)}
              </p>
            </div>
            {serverCatalog ? (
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

          {backend.kind === "local" &&
          isSdkHttpStatusError(marketplacesQuery.error, 404) ? (
            <p
              data-testid="marketplace-needs-newer-server"
              className="text-xs text-tertiary-light"
            >
              {t(I18nKey.MARKETPLACES$ADD_NEEDS_NEWER_SERVER)}
            </p>
          ) : null}

          {serverCatalog ? (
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
          ) : null}

          <CatalogErrors errors={errors} />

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

              {serverCatalog && catalogQuery.isError ? (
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

              {serverCatalog && catalogQuery.isLoading ? (
                <div
                  data-testid="marketplace-loading"
                  className="h-24 animate-pulse rounded-2xl bg-tertiary"
                />
              ) : null}

              {!(
                serverCatalog &&
                (catalogQuery.isLoading || catalogQuery.isError)
              ) && visible.length === 0 ? (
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
                        actionLabel={t(actionLabelKey(entry))}
                        isBusy={
                          busyIds.has(entry.id) ||
                          (entry.installed !== null && !isReady)
                        }
                        blockedReason={blockedReason(entry)}
                        onAction={() => handleAction(entry)}
                      />
                    ))}
                  </div>
                </div>
              ) : null}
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
