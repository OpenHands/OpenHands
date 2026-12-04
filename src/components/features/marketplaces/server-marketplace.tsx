import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { InstallServerModal } from "#/components/features/mcp-page";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SKILL_FILTER_QUERY_PARAM } from "#/components/features/skills/skill-filter";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useNavigation } from "#/context/navigation-context";
import { useMarketplaceCatalog } from "#/hooks/query/use-marketplaces";
import { useSettings } from "#/hooks/query/use-settings";
import {
  useInstallMarketplaceEntry,
  useRefreshMarketplace,
  useRemoveMarketplace,
  useUpdateMarketplace,
} from "#/hooks/mutation/use-manage-marketplaces";
import { I18nKey } from "#/i18n/declaration";
import { automationSetupPath } from "#/manifests/automation-interface";
import { SETUP_REGISTRY } from "#/manifests/manifest-sources";
import { parseMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import {
  getMcpMarketplaceCatalog,
  isIntegrationCatalogEntry,
} from "#/utils/mcp-marketplace-utils";
import { extensionModuleEmptyStateClassName } from "#/utils/extension-module-card-classes";
import type {
  CatalogEntry,
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import { AddMarketplaceModal } from "./add-marketplace-modal";
import { CatalogErrors } from "./catalog-errors";
import { CATALOG_KIND_PAGES } from "./catalog-kinds";
import {
  MarketplaceCatalogView,
  MarketplaceHeader,
} from "./marketplace-catalog-view";
import {
  ALL_MARKETPLACES,
  MarketplacePickerBar,
} from "./marketplace-picker-bar";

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
  const { navigate } = useNavigation();
  const { data: settings } = useSettings();
  const catalogQuery = useMarketplaceCatalog();
  const installEntry = useInstallMarketplaceEntry();
  const updateMarketplace = useUpdateMarketplace();
  const refreshMarketplace = useRefreshMarketplace();
  const removeMarketplace = useRemoveMarketplace();

  const [selectedName, setSelectedName] = React.useState(ALL_MARKETPLACES);
  const [mcpTarget, setMcpTarget] = React.useState<McpTarget | null>(null);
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
  const defaults = React.useMemo(
    () => new Set(marketplaces.filter((m) => m.is_default).map((m) => m.name)),
    [marketplaces],
  );

  const entries = React.useMemo<MarketplaceCardEntry[]>(
    () =>
      installableEntries(catalogQuery.data?.entries ?? [])
        .filter(
          (entry) => selected === null || entry.marketplace === selected.name,
        )
        .map(toCardEntry),
    [catalogQuery.data, selected],
  );
  const errors = (catalogQuery.data?.errors ?? []).filter(
    (error) => selected === null || error.marketplace === selected.name,
  );
  const mcpServers = React.useMemo(
    () =>
      flattenMcpConfig(
        settings?.mcp_config ??
          parseMcpConfig(settings?.agent_settings?.mcp_config),
      ),
    [settings],
  );

  const isInstalling = (entry: MarketplaceCardEntry) =>
    installEntry.isPending &&
    installEntry.variables?.marketplace === entry.marketplace &&
    installEntry.variables.name === entry.name &&
    installEntry.variables.kind === entry.kind;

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

  const actionLabel = (entry: MarketplaceCardEntry): string => {
    if (entry.kind === "automation") {
      return t(I18nKey.MARKETPLACES$ACTION_SET_UP);
    }
    if (entry.installed === true) return t(I18nKey.MARKETPLACES$ACTION_MANAGE);
    if (entry.install_state === "other_source") {
      return t(I18nKey.MARKETPLACES$ACTION_REPLACE);
    }
    return t(I18nKey.MARKETPLACES$ACTION_INSTALL);
  };

  const runAction = (entry: MarketplaceCardEntry, closePanel: () => void) => {
    if (entry.kind === "automation") {
      // Templates are set up in the automation service, from their own form
      // when they ship one, otherwise from the Templates page.
      navigate(
        SETUP_REGISTRY.findById(entry.name)
          ? automationSetupPath(entry.name)
          : `${CATALOG_KIND_PAGES.automation}?${new URLSearchParams({ q: entry.title })}`,
      );
      return;
    }
    if (entry.installed === true) {
      navigate(
        entry.kind === "skill"
          ? `${CATALOG_KIND_PAGES.skill}?${new URLSearchParams({ [SKILL_FILTER_QUERY_PARAM]: entry.name })}`
          : CATALOG_KIND_PAGES[entry.kind],
      );
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest)) {
        closePanel();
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
      { onSuccess: closePanel },
    );
  };

  return (
    <>
      <MarketplaceHeader
        action={
          <BrandButton
            type="button"
            variant="secondary"
            testId="marketplace-add-button"
            className="flex-shrink-0 whitespace-nowrap"
            onClick={() => setShowAddModal(true)}
          >
            {t(I18nKey.MARKETPLACES$ADD_BUTTON)}
          </BrandButton>
        }
      />

      <MarketplacePickerBar
        marketplaces={marketplaces}
        selected={selected}
        isBusy={
          updateMarketplace.isPending ||
          refreshMarketplace.isPending ||
          removeMarketplace.isPending
        }
        onSelect={setSelectedName}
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
        onRefresh={() => selected && refreshMarketplace.mutate(selected.name)}
        onRemove={() => setConfirmRemove(true)}
      />

      <CatalogErrors errors={errors} />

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

      {catalogQuery.isSuccess ? (
        // A new marketplace starts on the All tab with no filters.
        <MarketplaceCatalogView
          key={selectedName}
          entries={entries}
          actionFor={(entry) => ({
            label: actionLabel(entry),
            isBusy: isInstalling(entry),
            blockedReason: blockedReason(entry),
            onAction: (closePanel) => runAction(entry, closePanel),
          })}
        />
      ) : null}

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
          onAdded={(marketplace) => setSelectedName(marketplace.name)}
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
              onSuccess: () => setSelectedName(ALL_MARKETPLACES),
              onSettled: () => setConfirmRemove(false),
            })
          }
        />
      )}
    </>
  );
}
