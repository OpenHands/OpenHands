import { useLocalMarketplaceEntries } from "#/hooks/use-local-marketplace-entries";
import { LOCAL_MARKETPLACE } from "#/types/marketplaces";
import React from "react";
import { Navigate, useParams } from "react-router";
import { useTranslation } from "react-i18next";
import { HttpError } from "@openhands/typescript-client";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { InstallServerModal } from "#/components/features/mcp-page";
import { LoadError } from "#/components/features/marketplaces/catalog-errors";
import {
  catalogActionLabelKey,
  catalogEntryPath,
} from "#/components/features/marketplaces/catalog-kinds";
import { MarketplaceItemPage } from "#/components/features/marketplaces/marketplace-item-page";
import { parseCatalogKindSlug } from "#/components/features/marketplaces/marketplace-url-state";
import { BrandButton } from "#/components/features/settings/brand-button";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useInstallPlugin } from "#/hooks/mutation/use-install-plugin";
import { useInstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { useInstallMarketplaceEntry } from "#/hooks/mutation/use-manage-marketplaces";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import {
  useMarketplaceCatalog,
  useMarketplaces,
} from "#/hooks/query/use-marketplaces";
import { usePluginsMarketplaceCatalog } from "#/hooks/query/use-plugins-marketplace";
import { useSettings } from "#/hooks/query/use-settings";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import { useBusyIds } from "#/hooks/use-busy-ids";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { useMarketplaceInstallState } from "#/hooks/use-marketplace-install-state";
import { I18nKey } from "#/i18n/declaration";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import { extensionModuleEmptyStateClassName } from "#/utils/extension-module-card-classes";
import { getSettingsMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import { cn } from "#/utils/utils";
import type {
  CatalogEntry,
  CatalogKind,
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";

function toServerCardEntry(entry: CatalogEntry): MarketplaceCardEntry {
  return {
    ...entry,
    installed:
      entry.install_state === null ? null : entry.install_state === "installed",
  };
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
  const unifiedAgentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const { data: settings } = useSettings();
  const catalogQuery = useMarketplaceCatalog();
  const installEntry = useInstallMarketplaceEntry();
  const { isBusy, run } = useBusyIds();
  const [mcpTarget, setMcpTarget] = React.useState<{
    entry: IntegrationCatalogEntry;
    marketplace: string;
    name: string;
  } | null>(null);

  const mcpServers = React.useMemo(
    () => flattenMcpConfig(getSettingsMcpConfig(settings)),
    [settings],
  );

  if (catalogQuery.isLoading) {
    return (
      <div
        data-testid="marketplace-item-loading"
        className="h-48 animate-pulse rounded-2xl bg-tertiary"
      />
    );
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
  if (!rawEntry) {
    return <ItemNotFound onBack={() => navigate("/marketplace")} />;
  }

  const entry = toServerCardEntry(rawEntry);
  const sourceRecord =
    marketplaces.find((m) => m.name === entry.marketplace) ?? null;

  let blockedReason: string | undefined;
  if (entry.installed !== true) {
    if (entry.kind === "automation" && !sourceRecord?.is_default) {
      blockedReason = t(I18nKey.MARKETPLACES$TEMPLATE_FROM_ADDED_REPO);
    } else if (entry.kind !== "mcp" && sourceRecord?.token_secret) {
      blockedReason = t(I18nKey.MARKETPLACES$TOKEN_INSTALL_UNSUPPORTED);
    } else if (entry.runs_code && !sourceRecord?.trusted) {
      blockedReason = t(I18nKey.MARKETPLACES$TRUST_REQUIRED);
    }
  }

  const managePagePath = catalogEntryPath(entry, unifiedAgentProfilesAvailable);

  const handleAction = () => {
    if (entry.kind === "automation" || entry.installed === true) {
      navigate(managePagePath);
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
    const { kind } = entry;
    run(entry.id, () =>
      installEntry.mutateAsync({
        marketplace: entry.marketplace,
        kind,
        name: entry.name,
        force: entry.install_state === "other_source",
      }),
    );
  };

  return (
    <>
      <MarketplaceItemPage
        servers={mcpServers}
        entry={entry}
        sourceRecord={sourceRecord}
        actionLabel={t(catalogActionLabelKey(entry))}
        isBusy={isBusy(entry.id)}
        blockedReason={blockedReason}
        onAction={handleAction}
        managePagePath={managePagePath}
      />
      {mcpTarget ? (
        <InstallServerModal
          entry={mcpTarget.entry}
          existingServers={mcpServers}
          marketplaceTarget={{
            marketplace: mcpTarget.marketplace,
            name: mcpTarget.name,
          }}
          onClose={() => setMcpTarget(null)}
        />
      ) : null}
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
  const canManageApps = useCanManageCanvasApps();
  const { url: orgMcpSettingsUrl } = useCloudMcpSettingsUrl();
  const { isInstalled, mcpServers, isReady } = useMarketplaceInstallState();
  const unifiedAgentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const { data: pluginCatalog } = usePluginsMarketplaceCatalog();
  const installPlugin = useInstallPlugin();
  const installApp = useInstallCanvasExtension();
  const { isBusy, run } = useBusyIds();
  const [mcpEntry, setMcpEntry] =
    React.useState<IntegrationCatalogEntry | null>(null);

  const rawEntry = React.useMemo(
    () =>
      buildDefaultMarketplaceCatalog().find(
        (item) =>
          item.marketplace === sourceParam &&
          item.kind === kindParam &&
          item.name === nameParam,
      ) ?? null,
    [sourceParam, kindParam, nameParam],
  );

  if (!rawEntry) {
    return <ItemNotFound onBack={() => navigate("/marketplace")} />;
  }

  const entry: MarketplaceCardEntry = {
    ...rawEntry,
    installed: isInstalled(rawEntry),
  };
  const managePagePath = catalogEntryPath(entry, unifiedAgentProfilesAvailable);

  const handleAction = () => {
    if (
      entry.installed !== false ||
      (entry.kind === "mcp" && orgMcpSettingsUrl) ||
      (entry.kind === "app" && !canManageApps)
    ) {
      navigate(managePagePath);
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest)) {
        setMcpEntry(entry.manifest);
      }
      return;
    }
    if (entry.kind === "plugin") {
      const served = pluginCatalog?.plugins.find(
        (plugin) => plugin.name === entry.name,
      );
      const source = served ?? entry.install_source;
      if (source) {
        run(entry.id, () =>
          installPlugin.mutateAsync({
            source: source.source,
            ref: source.ref,
            repo_path: source.repo_path,
          }),
        );
      }
      return;
    }
    if (entry.kind === "app" && entry.install_source) {
      const installSource = entry.install_source;
      run(entry.id, () => installApp.mutateAsync(installSource));
    }
  };

  return (
    <>
      <MarketplaceItemPage
        servers={mcpServers}
        entry={entry}
        actionLabel={t(catalogActionLabelKey(entry))}
        isBusy={
          isBusy(entry.id) ||
          (entry.installed !== null && !isReady) ||
          (entry.kind === "plugin" && !pluginCatalog)
        }
        onAction={handleAction}
        managePagePath={managePagePath}
      />
      {mcpEntry ? (
        <InstallServerModal
          entry={mcpEntry}
          existingServers={mcpServers}
          onClose={() => setMcpEntry(null)}
        />
      ) : null}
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
    return (
      <div
        data-testid="marketplace-item-loading"
        className="h-48 animate-pulse rounded-2xl bg-tertiary"
      />
    );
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
      managePagePath={path}
    />
  );
}

function MarketplaceItemLoader({
  sourceParam,
  kindParam,
  nameParam,
}: MarketplaceItemContentProps) {
  const { backend } = useActiveBackend();
  const marketplacesQuery = useMarketplaces();

  if (backend.kind === "local" && sourceParam === LOCAL_MARKETPLACE) {
    return <LocalMarketplaceItem kindParam={kindParam} nameParam={nameParam} />;
  }

  if (marketplacesQuery.data) {
    return (
      <ServerMarketplaceItem
        marketplaces={marketplacesQuery.data}
        sourceParam={sourceParam}
        kindParam={kindParam}
        nameParam={nameParam}
      />
    );
  }
  if (backend.kind === "local" && marketplacesQuery.isLoading) {
    return (
      <div
        data-testid="marketplace-item-loading"
        className="h-48 animate-pulse rounded-2xl bg-tertiary"
      />
    );
  }
  const { error } = marketplacesQuery;
  if (error && !(error instanceof HttpError && error.status === 404)) {
    return (
      <LoadError
        testId="marketplace-sources-load-error"
        error={error}
        onRetry={() => marketplacesQuery.refetch()}
      />
    );
  }
  return (
    <BundledMarketplaceItem
      sourceParam={sourceParam}
      kindParam={kindParam}
      nameParam={nameParam}
    />
  );
}

export default function MarketplaceItemScreen() {
  const marketplace = useMarketplaceEnabled();
  const params = useParams<{ source: string; kind: string; name: string }>();

  if (!marketplace.isLoading && !marketplace.isEnabled) {
    return <Navigate to="/mcp" replace />;
  }

  const sourceParam = params.source ? decodeURIComponent(params.source) : "";
  const kindParam = parseCatalogKindSlug(params.kind);
  const nameParam = params.name ? decodeURIComponent(params.name) : "";

  return (
    <div data-testid="marketplace-item-screen" className="flex h-full lg:pl-10">
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-275 flex-col gap-6">
          {marketplace.isEnabled ? (
            <MarketplaceItemLoader
              sourceParam={sourceParam}
              kindParam={kindParam}
              nameParam={nameParam}
            />
          ) : null}
        </div>
      </main>
    </div>
  );
}
