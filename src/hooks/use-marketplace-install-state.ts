import React from "react";
import type { IntegrationCatalogEntry } from "@openhands/extensions/integrations";
import { useSettings } from "#/hooks/query/use-settings";
import { usePlugins } from "#/hooks/query/use-plugins";
import { useCanvasExtensions } from "#/hooks/query/use-canvas-extensions";
import { parseMcpConfig } from "#/utils/mcp-config";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import { findInstalledEntryMatch } from "#/utils/mcp-marketplace-utils";
import type { MCPServerConfig } from "#/types/mcp-server";
import type { CatalogEntry } from "#/types/marketplaces";

export interface MarketplaceInstallState {
  /** null for kinds that are not installed (skills, templates). */
  isInstalled: (entry: CatalogEntry) => boolean | null;
  /** The configured MCP servers, which the MCP install form needs. */
  mcpServers: MCPServerConfig[];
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
    () =>
      flattenMcpConfig(
        settings?.mcp_config ??
          parseMcpConfig(settings?.agent_settings?.mcp_config),
      ),
    [settings],
  );

  const isInstalled = React.useCallback(
    (entry: CatalogEntry): boolean | null => {
      switch (entry.kind) {
        case "mcp":
          return entry.manifest
            ? findInstalledEntryMatch(
                entry.manifest as unknown as IntegrationCatalogEntry,
                mcpServers,
              ) !== null
            : false;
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

  return { isInstalled, mcpServers, isReady };
}
