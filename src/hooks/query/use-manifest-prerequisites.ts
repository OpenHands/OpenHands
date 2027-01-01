import { useMemo } from "react";
import {
  INTEGRATION_CATALOG as MCP_MARKETPLACE,
  type IntegrationCatalogEntry as MarketplaceEntry,
} from "@openhands/extensions/integrations";
import {
  findInstalledEntryMatch,
  getIntegrationCredentialSecretNames,
  getMarketplaceEntryById,
  getMcpMarketplaceCatalog,
} from "#/utils/mcp-marketplace-utils";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import { parseMcpConfig } from "#/utils/mcp-config";
import type { MCPServerConfig } from "#/types/mcp-server";
import type {
  SetupEntry,
  SetupFormValues,
  SetupIntegrationRequirement,
} from "#/manifests/types";
import { useSettings } from "./use-settings";
import { useSearchSecrets } from "./use-get-secrets";
import { useUserProviders } from "#/hooks/use-user-providers";
import { fieldText } from "#/manifests/manifest-local-validation";
import type { Provider } from "#/types/settings";
import {
  findTokenSecretField,
  getRepositoryProviderConnections,
} from "#/utils/automation-template-setup";
import { useNativeGitIntegrations } from "./use-native-git-integrations";

export interface MissingSetupIntegration {
  id: string;
  requirement: SetupIntegrationRequirement;
  /** The catalog entry, when the id resolves to one. */
  entry: MarketplaceEntry | null;
}

export interface SetupIntegrationStatus extends MissingSetupIntegration {
  /**
   * Connected natively or with the connected account; otherwise through the
   * token secret the script reads, or an installed and enabled MCP server.
   */
  isConnected: boolean;
  isTokenSecretUnknown?: boolean;
  /** The active cloud instance offers this integration natively. */
  hasNativeOption: boolean;
  /**
   * Set when the manifest does not name this connection and it is listed
   * because a repository field picks from this provider: that field's label.
   */
  derivedFromField?: string;
  /** The form field naming the secret the automation reads the token from. */
  tokenSecretField?: string;
  /** The secret the automation reads this integration's token from, if any. */
  tokenSecret?: string;
  tokenSecretDefault?: string;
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
  /** The current answers; a token secret's name can be one of them. */
  values?: SetupFormValues,
): SetupPrerequisitesResult {
  const integrations = entry.requires.integrations;
  const { data: settings, isLoading } = useSettings();
  const { getNativeIntegration, isLoading: isNativeIntegrationsLoading } =
    useNativeGitIntegrations();
  const { providers: connectedProviders } = useUserProviders();
  // The rows: every integration the manifest names, then any repository
  // provider it names nowhere, which its repository field shows is needed.
  // Each row reads a token secret when the form has a field defaulting to the
  // secret that integration's connection saves its token as.
  const rows = useMemo(() => {
    const catalog = getMcpMarketplaceCatalog(MCP_MARKETPLACE);
    const named = Object.entries(integrations).map(([id, requirement]) => ({
      id,
      requirement,
      entry: getMarketplaceEntryById(id, catalog) ?? null,
      derivedFromField: undefined as string | undefined,
    }));
    const derived = getRepositoryProviderConnections(entry.setup, [
      ...Object.keys(integrations),
      ...(entry.requires.builtInIntegrations ?? []),
    ]).map(({ id, fieldLabel }) => {
      const catalogEntry = getMarketplaceEntryById(id, catalog) ?? null;
      return {
        id,
        // One this page cannot connect (no catalog entry) is listed without
        // blocking, since nothing here could unblock it.
        requirement: {
          message: "",
          ...(catalogEntry ? {} : { required: false as const }),
        },
        entry: catalogEntry,
        derivedFromField: fieldLabel as string | undefined,
      };
    });
    return [...named, ...derived].map((row) => ({
      ...row,
      tokenSecretField: row.entry
        ? findTokenSecretField(
            entry.setup,
            getIntegrationCredentialSecretNames(row.entry),
          )
        : null,
    }));
  }, [entry, integrations]);
  const readsTokenSecret = rows.some(
    ({ tokenSecretField }) => tokenSecretField !== null,
  );
  const {
    data: secrets,
    isLoading: isSecretsLoading,
    isError: isSecretsError,
  } = useSearchSecrets({
    enabled: readsTokenSecret,
    distinguishFetchFailure: true,
  });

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

  // The connected account always counts. A script that reads a token secret
  // needs that secret, since an MCP server alone gives it no token; anything
  // else counts as connected through its installed MCP server.
  const allStatuses = useMemo<SetupIntegrationStatus[]>(
    () =>
      rows.map(
        ({
          id,
          requirement,
          entry: catalogEntry,
          derivedFromField,
          tokenSecretField,
        }) => {
          const native = getNativeIntegration(id);
          const tokenSecret = tokenSecretField
            ? fieldText(values?.[tokenSecretField.name]).trim() ||
              tokenSecretField.defaultName
            : "";
          const isAccountConnected =
            native?.isConnected === true ||
            connectedProviders.includes(id as Provider);
          const isConnected =
            isAccountConnected ||
            (tokenSecret
              ? secrets.some((secret) => secret.name === tokenSecret)
              : !!catalogEntry &&
                !!findInstalledEntryMatch(catalogEntry, installedServers));
          return {
            id,
            requirement,
            entry: catalogEntry,
            hasNativeOption: native !== null,
            isConnected,
            ...(tokenSecret && isSecretsError && !isConnected
              ? { isTokenSecretUnknown: true }
              : {}),
            ...(derivedFromField ? { derivedFromField } : {}),
            ...(tokenSecretField
              ? {
                  tokenSecretField: tokenSecretField.name,
                  tokenSecret,
                  tokenSecretDefault: tokenSecretField.defaultName,
                }
              : {}),
          };
        },
      ),
    [
      connectedProviders,
      getNativeIntegration,
      installedServers,
      isSecretsError,
      rows,
      secrets,
      values,
    ],
  );

  const missingIntegrations = allStatuses.filter(
    ({ isConnected, isTokenSecretUnknown }) =>
      !isConnected && !isTokenSecretUnknown,
  );

  const blockingIntegrations = missingIntegrations.filter(
    ({ requirement }) => requirement.required !== false,
  );
  const warningIntegrations = missingIntegrations.filter(
    ({ requirement }) => requirement.required === false,
  );

  return {
    integrations: allStatuses,
    installedServers,
    blockingIntegrations,
    warningIntegrations,
    isBlocked: blockingIntegrations.length > 0,
    isLoading:
      isLoading ||
      isNativeIntegrationsLoading ||
      (readsTokenSecret && isSecretsLoading),
  };
}
