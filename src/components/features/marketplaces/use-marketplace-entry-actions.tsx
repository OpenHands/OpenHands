import React from "react";
import { useTranslation } from "react-i18next";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { InstallServerModal } from "#/components/features/mcp-page";
import { useNavigation } from "#/context/navigation-context";
import { useInstallPlugin } from "#/hooks/mutation/use-install-plugin";
import { useInstallCanvasExtension } from "#/hooks/mutation/use-manage-canvas-extensions";
import { usePluginsMarketplaceCatalog } from "#/hooks/query/use-plugins-marketplace";
import { useSettings } from "#/hooks/query/use-settings";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import { useBusyIds } from "#/hooks/use-busy-ids";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import { useCloudMcpSettingsUrl } from "#/hooks/use-cloud-mcp-settings-url";
import { useMarketplaceInstallState } from "#/hooks/use-marketplace-install-state";
import { I18nKey } from "#/i18n/declaration";
import type {
  CatalogEntry,
  MarketplaceCardEntry,
  MarketplaceSource,
} from "#/types/marketplaces";
import type { MCPServerConfig } from "#/types/mcp-server";
import { getSettingsMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import { isIntegrationCatalogEntry } from "#/utils/mcp-marketplace-utils";
import { catalogEntryPath } from "./catalog-kinds";
import { useMarketplaceInstall } from "./use-marketplace-install";

/** What an entry's action says and does; the catalog's source decides. */
export interface CatalogEntryAction {
  isBusy: boolean;
  /** Why it cannot be installed here; the action is disabled. */
  blockedReason?: string;
  onAction: () => void;
}

interface MarketplaceEntryActions {
  actionFor: (entry: MarketplaceCardEntry) => CatalogEntryAction;
  /** The install forms and confirmations the actions open. */
  modals: React.ReactNode;
  /** MCP servers already installed, by settings key. */
  mcpServers: MCPServerConfig[];
}

interface EntryActionOptions {
  /** Install an MCP server only from its catalog entry (the item page). */
  mcpOnly?: boolean;
}

interface McpTarget {
  entry: IntegrationCatalogEntry;
  marketplace: string;
  name: string;
}

/**
 * Actions for the marketplaces a local agent-server serves. Every install
 * goes through the agent-server's marketplace install, which refuses code
 * from an untrusted marketplace; an MCP server first collects its
 * credentials, and a template opens its setup in the automation service.
 */
export function useServerEntryActions(
  marketplaces: readonly MarketplaceSource[],
  { mcpOnly = false }: EntryActionOptions = {},
): MarketplaceEntryActions {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const unifiedAgentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  const { data: settings } = useSettings();
  const { install, isBusy, confirmation } = useMarketplaceInstall();
  const [mcpTarget, setMcpTarget] = React.useState<McpTarget | null>(null);

  const mcpServers = React.useMemo(
    () => flattenMcpConfig(getSettingsMcpConfig(settings)),
    [settings],
  );
  const sourcesByName = React.useMemo(
    () => new Map(marketplaces.map((source) => [source.name, source])),
    [marketplaces],
  );

  const blockedReason = (entry: MarketplaceCardEntry): string | undefined => {
    if (entry.installed === true) return undefined;
    const source = sourcesByName.get(entry.marketplace);
    if (entry.kind === "automation") {
      return source?.is_default
        ? undefined
        : t(I18nKey.MARKETPLACES$TEMPLATE_FROM_ADDED_REPO);
    }
    // The agent-server refuses these for now (install records keep the URL).
    if (entry.kind !== "mcp" && source?.token_secret) {
      return t(I18nKey.MARKETPLACES$TOKEN_INSTALL_UNSUPPORTED);
    }
    if (entry.runs_code && !source?.trusted) {
      return t(I18nKey.MARKETPLACES$TRUST_REQUIRED);
    }
    return undefined;
  };

  const runAction = (entry: MarketplaceCardEntry) => {
    // Templates are set up in the automation service.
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

  return {
    mcpServers,
    actionFor: (entry) => ({
      isBusy: isBusy(entry.id),
      blockedReason: blockedReason(entry),
      onAction: () => runAction(entry),
    }),
    modals: (
      <>
        {confirmation}
        {mcpTarget ? (
          <InstallServerModal
            allowNaming
            mcpOnly={mcpOnly}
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
    ),
  };
}

/**
 * Actions for the OpenHands extensions catalog bundled with Canvas. Each kind
 * keeps its own install and management flow: an MCP server opens the MCP
 * install form, plugins and Apps install in one click, and templates open
 * their page. An organization's MCP servers live in its settings, and only
 * App managers install Apps on Cloud.
 */
export function useBundledEntryActions({
  mcpOnly = false,
}: EntryActionOptions = {}): MarketplaceEntryActions & {
  /** Whether an entry is installed; null for kinds with no install. */
  isInstalled: (entry: CatalogEntry) => boolean | null;
} {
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

  const runAction = (entry: MarketplaceCardEntry) => {
    if (
      entry.kind === "automation" ||
      (entry.kind === "mcp" && orgMcpSettingsUrl) ||
      (entry.kind === "app" && !canManageApps)
    ) {
      navigate(catalogEntryPath(entry, unifiedAgentProfilesAvailable));
      return;
    }
    if (entry.kind === "mcp") {
      if (isIntegrationCatalogEntry(entry.manifest)) {
        setMcpEntry(entry.manifest);
      }
      return;
    }
    if (entry.kind === "plugin") {
      // The agent-server's catalog has the coordinates it can install from.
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

  return {
    mcpServers,
    isInstalled,
    actionFor: (entry) => ({
      isBusy:
        isBusy(entry.id) ||
        (entry.installed !== null && !isReady) ||
        // Until the agent-server says whether its catalog is turned off.
        (entry.kind === "plugin" && !pluginCatalog),
      onAction: () => runAction(entry),
    }),
    modals: mcpEntry ? (
      <InstallServerModal
        allowNaming
        mcpOnly={mcpOnly}
        entry={mcpEntry}
        existingServers={mcpServers}
        onClose={() => setMcpEntry(null)}
      />
    ) : null,
  };
}
