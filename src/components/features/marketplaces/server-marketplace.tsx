import { useMarketplaceEntriesWithLocal } from "#/hooks/use-local-marketplace-entries";
import React from "react";
import { useTranslation } from "react-i18next";
import { Plus } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useNavigation } from "#/context/navigation-context";
import { useMarketplaceCatalog } from "#/hooks/query/use-marketplaces";
import {
  useRefreshMarketplace,
  useRemoveMarketplace,
  useUpdateMarketplace,
} from "#/hooks/mutation/use-manage-marketplaces";
import { I18nKey } from "#/i18n/declaration";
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
import { isLegacyCustomAutomation, toCardEntry } from "./catalog-kinds";
import { LOCAL_SOURCE, ManageSourcesModal } from "./manage-sources-modal";
import {
  MarketplaceCatalogView,
  MarketplaceHeader,
} from "./marketplace-catalog-view";
import { MarketplaceLoading } from "./marketplace-page";
import { parseMarketplaceSearchParams } from "./marketplace-url-state";
import { useHiddenMarketplaceSources } from "./use-hidden-marketplace-sources";
import { useServerEntryActions } from "./use-marketplace-entry-actions";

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

interface ServerMarketplaceProps {
  marketplaces: MarketplaceSource[];
}

/**
 * The marketplaces a local agent-server serves: the OpenHands extensions
 * catalog and the repositories the user added.
 * Entry actions come from useServerEntryActions.
 */
export function ServerMarketplace({ marketplaces }: ServerMarketplaceProps) {
  const { t } = useTranslation("openhands");
  const { currentSearch } = useNavigation();
  const catalogQuery = useMarketplaceCatalog();
  const { actionFor, modals } = useServerEntryActions(marketplaces);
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
  const [showAddModal, setShowAddModal] = React.useState(false);
  const [showManageSources, setShowManageSources] = React.useState(false);
  const [confirmRemoveSource, setConfirmRemoveSource] =
    React.useState<MarketplaceSource | null>(null);
  const [confirmTrustSource, setConfirmTrustSource] =
    React.useState<MarketplaceSource | null>(null);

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

  const isSourceMutationBusy =
    updateMarketplace.isPending ||
    refreshMarketplace.isPending ||
    removeMarketplace.isPending;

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
        <MarketplaceLoading testId="marketplace-catalog-loading" />
      ) : null}

      {catalogQuery.isSuccess ? (
        <MarketplaceCatalogView
          entries={allEntries}
          sources={marketplaces}
          hiddenSources={hiddenSources}
          selectedSources={selectedSources}
          onSelectedSourcesChange={setSelectedSources}
          onHideSource={hideSource}
          actionFor={actionFor}
        />
      ) : null}

      {modals}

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
