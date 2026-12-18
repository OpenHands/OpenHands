import { useLocalMarketplaceEntries } from "#/hooks/use-local-marketplace-entries";
import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React from "react";
import { useParams } from "react-router";
import { useTranslation } from "react-i18next";
import { useBundledCatalog } from "#/components/features/marketplaces/bundled-marketplace";
import { LoadError } from "#/components/features/marketplaces/catalog-errors";
import {
  catalogActionLabelKey,
  isLegacyCustomAutomation,
  catalogEntryPath,
  toCardEntry,
} from "#/components/features/marketplaces/catalog-kinds";
import { MarketplaceItemPage } from "#/components/features/marketplaces/marketplace-item-page";
import {
  MarketplaceBackendSwitch,
  MarketplaceLoading,
  MarketplacePageShell,
} from "#/components/features/marketplaces/marketplace-page";
import { parseCatalogKindSlug } from "#/components/features/marketplaces/marketplace-url-state";
import {
  useBundledEntryActions,
  useServerEntryActions,
} from "#/components/features/marketplaces/use-marketplace-entry-actions";
import { BrandButton } from "#/components/features/settings/brand-button";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useMarketplaceCatalog } from "#/hooks/query/use-marketplaces";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import { I18nKey } from "#/i18n/declaration";
import { DEFAULT_MARKETPLACE } from "#/utils/default-marketplace-catalog";
import { extensionModuleEmptyStateClassName } from "#/utils/extension-module-card-classes";
import type {
  CatalogKind,
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";

function ItemLoading() {
  return (
    <MarketplaceLoading testId="marketplace-item-loading" className="h-48" />
  );
}

interface ItemNotFoundProps {
  onBack: () => void;
}

function ItemNotFound({ onBack }: ItemNotFoundProps) {
  const { t } = useTranslation("openhands");
  return (
    <div
      data-testid="marketplace-item-not-found"
      className={extensionModuleEmptyStateClassName}
    >
      <p className="text-sm font-medium text-foreground">
        {t(I18nKey.MARKETPLACES$ITEM_NOT_FOUND)}
      </p>
      <BrandButton
        type="button"
        variant="secondary"
        className="mt-4"
        onClick={onBack}
      >
        {t(I18nKey.MARKETPLACES$BACK_TO_MARKETPLACE)}
      </BrandButton>
    </div>
  );
}

interface MarketplaceItemContentProps {
  sourceParam: string;
  kindParam: CatalogKind | null;
  nameParam: string;
}

function ServerMarketplaceItem({
  marketplaces,
  sourceParam,
  kindParam,
  nameParam,
}: MarketplaceItemContentProps & { marketplaces: MarketplaceSource[] }) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const catalogQuery = useMarketplaceCatalog();
  const { actionFor, modals, mcpServers } = useServerEntryActions(
    marketplaces,
    { mcpOnly: true },
  );

  if (catalogQuery.isLoading) {
    return <ItemLoading />;
  }
  if (catalogQuery.isError) {
    return (
      <LoadError
        testId="marketplace-item-load-error"
        error={catalogQuery.error}
        onRetry={() => catalogQuery.refetch()}
      />
    );
  }

  const rawEntry = (catalogQuery.data?.entries ?? []).find(
    (item) =>
      item.marketplace === sourceParam &&
      item.kind === kindParam &&
      item.name === nameParam,
  );
  const sourceRecord = marketplaces.find((m) => m.name === sourceParam) ?? null;
  if (
    !rawEntry ||
    isLegacyCustomAutomation(rawEntry, !!sourceRecord?.is_default)
  ) {
    return <ItemNotFound onBack={() => navigate("/marketplace")} />;
  }

  const entry = toCardEntry(rawEntry);
  // The item page offers another installation of an installed MCP server, so
  // its action is checked as a new install.
  const action = actionFor(
    entry.kind === "mcp" ? { ...entry, installed: false } : entry,
  );

  return (
    <>
      <MarketplaceItemPage
        servers={mcpServers}
        entry={entry}
        sourceRecord={sourceRecord}
        actionLabel={t(catalogActionLabelKey(entry))}
        isBusy={action.isBusy}
        blockedReason={action.blockedReason}
        onAction={action.onAction}
      />
      {modals}
    </>
  );
}

function BundledMarketplaceItem({
  sourceParam,
  kindParam,
  nameParam,
}: MarketplaceItemContentProps) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { actionFor, modals, mcpServers, isInstalled } = useBundledEntryActions(
    { mcpOnly: true },
  );

  // Only what the bundled catalog offers on this backend has a page.
  const rawEntry = useBundledCatalog().find(
    (item) =>
      item.marketplace === sourceParam &&
      item.kind === kindParam &&
      item.name === nameParam,
  );

  if (!rawEntry) {
    return <ItemNotFound onBack={() => navigate("/marketplace")} />;
  }

  const entry: MarketplaceCardEntry = {
    ...rawEntry,
    installed: isInstalled(rawEntry),
  };
  const action = actionFor(entry);

  return (
    <>
      <MarketplaceItemPage
        servers={mcpServers}
        entry={entry}
        sourceRecord={DEFAULT_MARKETPLACE}
        actionLabel={t(catalogActionLabelKey(entry))}
        isBusy={action.isBusy}
        onAction={action.onAction}
      />
      {modals}
    </>
  );
}

function LocalMarketplaceItem({
  kindParam,
  nameParam,
}: Pick<MarketplaceItemContentProps, "kindParam" | "nameParam">) {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const profiles = useUnifiedAgentProfilesAvailability();
  const { entries, query, isLoading } = useLocalMarketplaceEntries(kindParam);
  if (isLoading) {
    return <ItemLoading />;
  }
  if (query?.isError) {
    return (
      <LoadError
        testId="marketplace-item-load-error"
        error={query.error}
        onRetry={() => query.refetch()}
      />
    );
  }
  const entry = entries.find(
    (item) => item.kind === kindParam && item.name === nameParam,
  );
  if (!entry) return <ItemNotFound onBack={() => navigate("/marketplace")} />;
  const path = catalogEntryPath(entry, profiles);
  return (
    <MarketplaceItemPage
      entry={entry}
      actionLabel={t(catalogActionLabelKey(entry))}
      isBusy={false}
      onAction={() => navigate(path)}
    />
  );
}

function MarketplaceItemLoader({
  sourceParam,
  kindParam,
  nameParam,
}: MarketplaceItemContentProps) {
  const { backend } = useActiveBackend();

  if (backend.kind === "local" && sourceParam === LOCAL_MARKETPLACE) {
    return <LocalMarketplaceItem kindParam={kindParam} nameParam={nameParam} />;
  }
  return (
    <MarketplaceBackendSwitch
      renderServer={(marketplaces) => (
        <ServerMarketplaceItem
          marketplaces={marketplaces}
          sourceParam={sourceParam}
          kindParam={kindParam}
          nameParam={nameParam}
        />
      )}
      renderBundled={() => (
        <BundledMarketplaceItem
          sourceParam={sourceParam}
          kindParam={kindParam}
          nameParam={nameParam}
        />
      )}
      loading={<ItemLoading />}
    />
  );
}

export default function MarketplaceItemScreen() {
  const params = useParams<{ source: string; kind: string; name: string }>();
  const sourceParam = params.source ? decodeURIComponent(params.source) : "";
  const kindParam = parseCatalogKindSlug(params.kind);
  const nameParam = params.name ? decodeURIComponent(params.name) : "";

  return (
    <MarketplacePageShell testId="marketplace-item-screen">
      <MarketplaceItemLoader
        sourceParam={sourceParam}
        kindParam={kindParam}
        nameParam={nameParam}
      />
    </MarketplacePageShell>
  );
}
