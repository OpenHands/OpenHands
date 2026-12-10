import React from "react";
import { useSettings } from "#/hooks/query/use-settings";
import { usePlugins } from "#/hooks/query/use-plugins";
import { useCanvasExtensions } from "#/hooks/query/use-canvas-extensions";
import { getSettingsMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import {
  findInstalledEntryMatch,
  isIntegrationCatalogEntry,
} from "#/utils/mcp-marketplace-utils";
import type { MCPServerConfig } from "#/types/mcp-server";
import type { InstalledCanvasExtensionInfo } from "#/types/canvas-extension";
import type { CatalogEntry } from "#/types/marketplaces";

interface MarketplaceInstallState {
  /** null for kinds that are not installed (skills, templates). */
  isInstalled: (entry: CatalogEntry) => boolean | null;
  /** The configured MCP servers, which the MCP install form needs. */
  mcpServers: MCPServerConfig[];
  installedApps: InstalledCanvasExtensionInfo[] | undefined;
  /** False until the sources above have answered; actions wait for it. */
  isReady: boolean;
}

/**
 * What is already installed, read from the same sources the MCP, Plugins and
 * Apps pages use, so the Marketplace shows the state those pages manage.
 */
export function useMarketplaceInstallState(): MarketplaceInstallState {
  const settingsQuery = useSettings();
  const pluginsQuery = usePlugins();
  const appsQuery = useCanvasExtensions();
  const settings = settingsQuery.data;
  const plugins = pluginsQuery.data;
  const apps = appsQuery.data;

  const mcpServers = React.useMemo(
    () => flattenMcpConfig(getSettingsMcpConfig(settings)),
    [settings],
  );

  const isInstalled = React.useCallback(
    (entry: CatalogEntry): boolean | null => {
      switch (entry.kind) {
        case "mcp":
          return (
            isIntegrationCatalogEntry(entry.manifest) &&
            findInstalledEntryMatch(entry.manifest, mcpServers) !== null
          );
        case "plugin":
          return (plugins ?? []).some((plugin) => plugin.name === entry.name);
        case "app":
          return (apps ?? []).some((app) => app.name === entry.name);
        default:
          return null;
      }
    },
    [mcpServers, plugins, apps],
  );

  const isReady = ![settingsQuery, pluginsQuery, appsQuery].some(
    (query) => query.isLoading,
  );

  return { isInstalled, mcpServers, installedApps: apps, isReady };
}
