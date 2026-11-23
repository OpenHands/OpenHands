import { useMemo } from "react";
import {
  INTEGRATION_CATALOG as MCP_MARKETPLACE,
  type IntegrationCatalogEntry as MarketplaceEntry,
} from "@openhands/extensions/integrations";
import {
  findInstalledEntryMatch,
  getMarketplaceEntryById,
  getMcpMarketplaceCatalog,
} from "#/utils/mcp-marketplace-utils";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import { parseMcpConfig } from "#/utils/mcp-config";
import type { MCPServerConfig } from "#/types/mcp-server";
import type {
  SetupEntry,
  SetupIntegrationRequirement,
} from "#/manifests/types";
import { useSettings } from "./use-settings";
import { useNativeGitIntegrations } from "./use-native-git-integrations";

export interface MissingSetupIntegration {
  id: string;
  requirement: SetupIntegrationRequirement;
  /** The catalog entry, when the id resolves to one. */
  entry: MarketplaceEntry | null;
}

export interface SetupIntegrationStatus extends MissingSetupIntegration {
  /** Connected natively, or through an installed and enabled MCP server. */
  isConnected: boolean;
  /** The active cloud instance offers this integration natively. */
  hasNativeOption: boolean;
}

export interface SetupPrerequisitesResult {
  /** Every integration the manifest names, in manifest order. */
  integrations: SetupIntegrationStatus[];
  /** The enabled MCP servers, for an install started from setup. */
  installedServers: MCPServerConfig[];
  /** Unconnected integrations the manifest declares as required. */
  blockingIntegrations: MissingSetupIntegration[];
  /** Unconnected integrations the manifest is willing to proceed without. */
  warningIntegrations: MissingSetupIntegration[];
  isBlocked: boolean;
  isLoading: boolean;
}

/**
 * Stage 3 — which of the accounts this manifest needs are already connected.
 *
 * A requirement is blocking unless it opts out with `required: false`, which is
 * the manifest's way of saying the integration can be connected later, during
 * setup itself.
 */
export function useSetupPrerequisites(
  entry: SetupEntry,
): SetupPrerequisitesResult {
  const integrations = entry.requires.integrations;
  const { data: settings, isLoading } = useSettings();
  const { getNativeIntegration, isLoading: isNativeIntegrationsLoading } =
    useNativeGitIntegrations();

  // Cloud settings carry the config at the top level; a disabled server is
  // withheld from the agent, so it does not satisfy a requirement.
  const installedServers = useMemo(
    () =>
      flattenMcpConfig(
        settings?.mcp_config ??
          parseMcpConfig(settings?.agent_settings?.mcp_config),
      ).filter((server) => server.enabled !== false),
    [settings?.agent_settings?.mcp_config, settings?.mcp_config],
  );

  const statuses = useMemo<SetupIntegrationStatus[]>(() => {
    const catalog = getMcpMarketplaceCatalog(MCP_MARKETPLACE);
    return Object.entries(integrations).map(([id, requirement]) => {
      const catalogEntry = getMarketplaceEntryById(id, catalog) ?? null;
      const native = getNativeIntegration(id);
      return {
        id,
        requirement,
        entry: catalogEntry,
        hasNativeOption: native !== null,
        isConnected:
          native?.isConnected === true ||
          (!!catalogEntry &&
            !!findInstalledEntryMatch(catalogEntry, installedServers)),
      };
    });
  }, [getNativeIntegration, integrations, installedServers]);
  const missingIntegrations = statuses.filter(
    ({ isConnected }) => !isConnected,
  );

  const blockingIntegrations = missingIntegrations.filter(
    ({ requirement }) => requirement.required !== false,
  );
  const warningIntegrations = missingIntegrations.filter(
    ({ requirement }) => requirement.required === false,
  );

  return {
    integrations: statuses,
    installedServers,
    blockingIntegrations,
    warningIntegrations,
    isBlocked: blockingIntegrations.length > 0,
    isLoading: isLoading || isNativeIntegrationsLoading,
  };
}
