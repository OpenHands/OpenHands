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
import { getSelfAuthenticatedIntegrationIds } from "#/utils/automation-catalog";
import { parseMcpConfig } from "#/utils/mcp-config";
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

export interface SetupPrerequisitesResult {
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
 * setup itself. One the entry's own form authenticates (a GitHub worker's
 * token secret) is not a prerequisite at all.
 */
export function useSetupPrerequisites(
  entry: SetupEntry,
): SetupPrerequisitesResult {
  const integrations = entry.requires.integrations;
  const { data: settings, isLoading } = useSettings();
  const { getNativeIntegration, isLoading: isNativeIntegrationsLoading } =
    useNativeGitIntegrations();

  const installedServers = useMemo(
    () =>
      flattenMcpConfig(parseMcpConfig(settings?.agent_settings?.mcp_config)),
    [settings?.agent_settings?.mcp_config],
  );

  const missingIntegrations = useMemo<MissingSetupIntegration[]>(() => {
    const catalog = getMcpMarketplaceCatalog(MCP_MARKETPLACE);
    const selfAuthenticated = getSelfAuthenticatedIntegrationIds(entry);
    return Object.entries(integrations)
      .filter(([id]) => !selfAuthenticated.includes(id))
      .map(([id, requirement]) => ({
        id,
        requirement,
        entry: getMarketplaceEntryById(id, catalog) ?? null,
      }))
      .filter(
        ({ id, entry: catalogEntry }) =>
          !getNativeIntegration(id)?.isConnected &&
          (!catalogEntry ||
            !findInstalledEntryMatch(catalogEntry, installedServers)),
      );
  }, [entry, getNativeIntegration, integrations, installedServers]);

  const blockingIntegrations = missingIntegrations.filter(
    ({ requirement }) => requirement.required !== false,
  );
  const warningIntegrations = missingIntegrations.filter(
    ({ requirement }) => requirement.required === false,
  );

  return {
    blockingIntegrations,
    warningIntegrations,
    isBlocked: blockingIntegrations.length > 0,
    isLoading: isLoading || isNativeIntegrationsLoading,
  };
}
