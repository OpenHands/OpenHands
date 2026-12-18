import { useMarketplaceInstall } from "#/components/features/marketplaces/use-marketplace-install";
import { useMarketplaceEntriesWithLocal } from "#/hooks/use-local-marketplace-entries";
import React from "react";
import { useTranslation } from "react-i18next";
import { Plus } from "lucide-react";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { InstallServerModal } from "#/components/features/mcp-page";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useNavigation } from "#/context/navigation-context";
import { useMarketplaceCatalog } from "#/hooks/query/use-marketplaces";
import { useSettings } from "#/hooks/query/use-settings";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import {
  useRefreshMarketplace,
  useRemoveMarketplace,
  useUpdateMarketplace,
} from "#/hooks/mutation/use-manage-marketplaces";
import { I18nKey } from "#/i18n/declaration";
import { getSettingsMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import {
  getMcpMarketplaceCatalog,
  isIntegrationCatalogEntry,
} from "#/utils/mcp-marketplace-utils";
import { statusToneBadgeClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";
import type {
  CatalogEntry,
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { AddMarketplaceModal } from "./add-marketplace-modal";
import { CatalogErrors, LoadError } from "./catalog-errors";
import { catalogEntryPath, isLegacyCustomAutomation } from "./catalog-kinds";
import { LOCAL_SOURCE, ManageSourcesModal } from "./manage-sources-modal";
import {
  MarketplaceCatalogView,
  MarketplaceHeader,
} from "./marketplace-catalog-view";
import { parseMarketplaceSearchParams } from "./marketplace-url-state";
import { useHiddenMarketplaceSources } from "./use-hidden-marketplace-sources";

function visibleEntries(
  entries: CatalogEntry[],
  defaults: ReadonlySet<string>,
): CatalogEntry[] {
  return entries.filter((entry) => {
    if (isLegacyCustomAutomation(entry, defaults.has(entry.marketplace)))
      return false;
    // Apply the same integration availability rules as the MCP page.
    return (
      entry.kind !== "mcp" ||
      (isIntegrationCatalogEntry(entry.manifest) &&
        getMcpMarketplaceCatalog([entry.manifest]).length > 0)
    );
  });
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

interface ServerMarketplaceProps {
  marketplaces: MarketplaceSource[];
}

/**
 * The marketplaces a local agent-server serves: the OpenHands extensions
 * catalog and the repositories the user added.
 *
 * Every action goes through the agent-server's marketplace install, which
 * refuses code from an untrusted marketplace; an MCP server first collects
 * its credentials, and a template opens its setup in the automation service.
 */
export function ServerMarketplace({ marketplaces }: ServerMarketplaceProps) {
  const { t } = useTranslation("openhands");
  const { navigate, currentSearch } = useNavigation();
  const unifiedAgentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const { data: settings } = useSettings();
  const catalogQuery = useMarketplaceCatalog();
  const { install, isBusy, confirmation } = useMarketplaceInstall();
  const updateMarketplace = useUpdateMarketplace();
  const refreshMarketplace = useRefreshMarketplace();
  const removeMarketplace = useRemoveMarketplace();

  const {
    hiddenSources,
    hideSource,
    showSource,
    toggleSourceVisibility,
    showAllSources,
  } = useHiddenMarketplaceSources();

  const [selectedSources, setSelectedSources] = React.useState<Set<string>>(
    () =>
      parseMarketplaceSearchParams(
        currentSearch ??
          (typeof window !== "undefined" ? window.location.search : ""),
      ).selectedSources,
  );
  const [mcpTarget, setMcpTarget] = React.useState<McpTarget | null>(null);
  const [showAddModal, setShowAddModal] = React.useState(false);
  const [showManageSources, setShowManageSources] = React.useState(false);
  const [confirmRemoveSource, setConfirmRemoveSource] =
    React.useState<MarketplaceSource | null>(null);
  const [confirmTrustSource, setConfirmTrustSource] =
    React.useState<MarketplaceSource | null>(null);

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

  const cards = React.useMemo<MarketplaceCardEntry[]>(
    () =>
      visibleEntries(catalogQuery.data?.entries ?? [], defaults).map(
        toCardEntry,
      ),
    [catalogQuery.data, defaults],
  );

  const allEntries = useMarketplaceEntriesWithLocal(cards);
  const sources = React.useMemo(
    () => [LOCAL_SOURCE, ...marketplaces],
    [marketplaces],
  );

  const errors = React.useMemo(() => {
    const rawErrors = catalogQuery.data?.errors ?? [];
    return rawErrors.filter((error) => {
      if (hiddenSources.has(error.marketplace)) return false;
      if (selectedSources.size > 0 && !selectedSources.has(error.marketplace)) {
        return false;
      }
      return true;
    });
  }, [catalogQuery.data, hiddenSources, selectedSources]);

  const hiddenCount = React.useMemo(
    () => sources.filter((m) => hiddenSources.has(m.name)).length,
    [sources, hiddenSources],
  );

  const mcpServers = React.useMemo(
    () => flattenMcpConfig(getSettingsMcpConfig(settings)),
    [settings],
  );

  const isSourceMutationBusy =
    updateMarketplace.isPending ||
    refreshMarketplace.isPending ||
    removeMarketplace.isPending;

  const blockedReason = (entry: MarketplaceCardEntry): string | undefined => {
    if (entry.installed === true) return undefined;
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

  const runAction = (entry: MarketplaceCardEntry) => {
    // Templates are set up in the automation service. The catalog opens
    // installed entries' pages itself, so only installs reach this.
    if (entry.kind === "automation") {
      navigate(catalogEntryPath(entry, unifiedAgentProfilesAvailable));
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest)) {
        setMcpTarget({
          entry: entry.manifest,
          marketplace: entry.marketplace,
          name: entry.name,
        });
      }
      return;
    }
    install(entry);
  };

  const handleToggleTrusted = (source: MarketplaceSource) => {
    if (source.trusted) {
      updateMarketplace.mutate({
        name: source.name,
        request: { trusted: false },
      });
    } else {
      setConfirmTrustSource(source);
    }
  };

  const handleToggleVisibility = (name: string) => {
    const willHide = !hiddenSources.has(name);
    toggleSourceVisibility(name);
    if (willHide && selectedSources.has(name)) {
      setSelectedSources((current) => {
        const next = new Set(current);
        next.delete(name);
        return next;
      });
    }
  };

  return (
    <>
      <MarketplaceHeader
        subtitle={t(I18nKey.MARKETPLACES$HEADER_SUBTITLE_SOURCES, {
          count: sources.length,
        })}
        action={
          <div className="flex shrink-0 items-center gap-2">
            <BrandButton
              type="button"
              variant="secondary"
              testId="marketplace-manage-sources-button"
              onClick={() => setShowManageSources(true)}
            >
              <span>{t(I18nKey.MARKETPLACES$SOURCES_BUTTON)}</span>
              <span className="rounded bg-surface-raised px-1.5 py-0.5 font-mono text-2xs text-tertiary-light">
                {sources.length}
              </span>
              {hiddenCount > 0 ? (
                <span
                  className={cn(
                    "rounded px-1.5 py-0.5 text-2xs",
                    statusToneBadgeClassName.warning,
                  )}
                >
                  {t(I18nKey.MARKETPLACES$HIDDEN_COUNT_BADGE, {
                    count: hiddenCount,
                  })}
                </span>
              ) : null}
            </BrandButton>
            <BrandButton
              type="button"
              variant="primary"
              testId="marketplace-add-button"
              className="flex-shrink-0 whitespace-nowrap"
              startContent={<Plus className="size-3.5" aria-hidden />}
              onClick={() => setShowAddModal(true)}
            >
              {t(I18nKey.MARKETPLACES$ADD_SHORT)}
            </BrandButton>
          </div>
        }
      />

      <CatalogErrors errors={errors} />

      {catalogQuery.isError ? (
        <LoadError
          testId="marketplace-catalog-load-error"
          error={catalogQuery.error}
          onRetry={() => catalogQuery.refetch()}
        />
      ) : null}

      {catalogQuery.isLoading ? (
        <div
          data-testid="marketplace-catalog-loading"
          className="h-24 animate-pulse rounded-2xl bg-tertiary"
        />
      ) : null}

      {catalogQuery.isSuccess ? (
        <MarketplaceCatalogView
          entries={allEntries}
          sources={marketplaces}
          hiddenSources={hiddenSources}
          selectedSources={selectedSources}
          onSelectedSourcesChange={setSelectedSources}
          onHideSource={hideSource}
          actionFor={(entry) => ({
            isBusy: isBusy(entry.id),
            blockedReason: blockedReason(entry),
            onAction: () => runAction(entry),
          })}
        />
      ) : null}

      {confirmation}
      {mcpTarget ? (
        <InstallServerModal
          allowNaming
          entry={mcpTarget.entry}
          existingServers={mcpServers}
          marketplaceTarget={{
            marketplace: mcpTarget.marketplace,
            name: mcpTarget.name,
          }}
          onClose={() => setMcpTarget(null)}
        />
      ) : null}

      {showManageSources ? (
        <ManageSourcesModal
          sources={sources}
          entries={allEntries}
          hiddenSources={hiddenSources}
          isBusy={isSourceMutationBusy}
          onClose={() => setShowManageSources(false)}
          onOpenAdd={() => {
            setShowManageSources(false);
            setShowAddModal(true);
          }}
          onBrowseSource={(name) => {
            showSource(name);
            setSelectedSources(new Set([name]));
          }}
          onToggleVisibility={handleToggleVisibility}
          onShowAllSources={showAllSources}
          onToggleTrusted={handleToggleTrusted}
          onRefreshSource={(name) => refreshMarketplace.mutate(name)}
          onRemoveSource={(source) => setConfirmRemoveSource(source)}
        />
      ) : null}

      {showAddModal ? (
        <AddMarketplaceModal
          onClose={() => setShowAddModal(false)}
          onAdded={(marketplace) => {
            showSource(marketplace.name);
            setSelectedSources(new Set([marketplace.name]));
          }}
        />
      ) : null}

      {confirmTrustSource ? (
        <ConfirmationModal
          text={t(I18nKey.MARKETPLACES$TRUST_CONFIRM, {
            name: confirmTrustSource.name,
          })}
          confirmText={t(I18nKey.MARKETPLACES$TRUSTED_LABEL)}
          isConfirming={updateMarketplace.isPending}
          onCancel={() => setConfirmTrustSource(null)}
          onConfirm={() =>
            updateMarketplace.mutate(
              { name: confirmTrustSource.name, request: { trusted: true } },
              { onSettled: () => setConfirmTrustSource(null) },
            )
          }
        />
      ) : null}

      {confirmRemoveSource ? (
        <ConfirmationModal
          text={t(I18nKey.MARKETPLACES$REMOVE_CONFIRM, {
            name: confirmRemoveSource.name,
          })}
          confirmText={t(I18nKey.MARKETPLACES$REMOVE)}
          isConfirming={removeMarketplace.isPending}
          onCancel={() => setConfirmRemoveSource(null)}
          onConfirm={() =>
            removeMarketplace.mutate(confirmRemoveSource.name, {
              onSuccess: () => {
                setSelectedSources((current) => {
                  const next = new Set(current);
                  next.delete(confirmRemoveSource.name);
                  return next;
                });
              },
              onSettled: () => setConfirmRemoveSource(null),
            })
          }
        />
      ) : null}
    </>
  );
}
