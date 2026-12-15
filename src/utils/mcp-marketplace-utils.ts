import { MCPServerConfig } from "#/types/mcp-server";
import type {
  MCPAuthenticationConfig,
  MCPOAuthClientAuthMethod,
} from "#/types/mcp-auth";
import type {
  IntegrationAuthConfig,
  IntegrationCatalogEntry as MarketplaceEntry,
  IntegrationConnectionOption,
  IntegrationOAuthConfig,
  IntegrationTransport,
} from "@openhands/extensions/integrations";

export type { MarketplaceEntry };

type McpIntegrationAuthConfig = IntegrationAuthConfig & {
  credentialSecretName?: string;
  saveCredentialAsSecretByDefault?: boolean;
};

export type McpMarketplaceConnectionOption = Omit<
  IntegrationConnectionOption,
  "auth" | "provider" | "transport"
> & {
  provider: "mcp";
  transport: IntegrationTransport;
  auth: McpIntegrationAuthConfig;
};

export function getMcpConnectionOptions(
  entry: MarketplaceEntry,
): McpMarketplaceConnectionOption[] {
  return entry.connectionOptions.filter(
    (option): option is McpMarketplaceConnectionOption =>
      option.provider === "mcp" && !!option.transport,
  );
}

export function getDefaultMcpConnectionOption(
  entry: MarketplaceEntry,
): McpMarketplaceConnectionOption | undefined {
  return getMcpConnectionOptions(entry)[0];
}

function isLocallyInstallableMcpOption(
  option: McpMarketplaceConnectionOption,
): boolean {
  if (option.auth.strategy !== "oauth2") return true;

  const oauth = option.auth.oauth;
  if (!oauth) return false;

  // Both backends only run OAuth flows initiated by the MCP server itself
  // through fastmcp. Provider OAuth endpoints in the catalog describe a hosted
  // integration-auth flow, so prefer the entry's other options for these
  // entries; `getDiscoveryOAuthOption` is the fallback when there are none.
  return (
    !oauth.authorizationUrl &&
    !oauth.tokenUrl &&
    !oauth.registrationUrl &&
    !oauth.additionalAuthorizationParams &&
    !oauth.additionalTokenParams
  );
}

/**
 * Connects a remote OAuth option through the MCP server's own OAuth
 * discovery and dynamic client registration. The catalog's provider
 * endpoints, scopes and client authentication belong to the hosted flow and
 * are dropped. A server without dynamic registration reports that from the
 * authorization attempt instead of leaving Install without an action.
 */
function getDiscoveryOAuthOption(
  option: McpMarketplaceConnectionOption,
): McpMarketplaceConnectionOption | undefined {
  if (option.auth.strategy !== "oauth2" || option.transport.kind === "stdio") {
    return undefined;
  }
  return { ...option, auth: { strategy: "oauth2" } };
}

/**
 * The options the install dialog can offer, in catalog order. The first one
 * is the entry's preferred option and the dialog's default.
 */
export function getInstallableMcpConnectionOptions(
  entry: MarketplaceEntry,
): McpMarketplaceConnectionOption[] {
  const options = getMcpConnectionOptions(entry);
  const installable = options.filter(isLocallyInstallableMcpOption);
  if (installable.length > 0) return installable;
  // @spec MCP-006 — Library installs never dead-end
  const fallback = options.map(getDiscoveryOAuthOption).find(Boolean);
  return fallback ? [fallback] : [];
}

export function getInstallableMcpConnectionOption(
  entry: MarketplaceEntry,
): McpMarketplaceConnectionOption | undefined {
  return getInstallableMcpConnectionOptions(entry)[0];
}

export function getDefaultMcpTransport(
  entry: MarketplaceEntry,
): IntegrationTransport | undefined {
  return getDefaultMcpConnectionOption(entry)?.transport;
}

function toMcpOAuthClientAuthMethod(
  value: IntegrationOAuthConfig["clientAuthentication"] | undefined,
): MCPOAuthClientAuthMethod | undefined {
  switch (value) {
    case "none":
      return "none";
    case "body":
      return "client_secret_post";
    case "basic":
      return "client_secret_basic";
    default:
      return undefined;
  }
}

export function getMcpOAuthAuthenticationConfig(
  option: McpMarketplaceConnectionOption,
): MCPAuthenticationConfig | undefined {
  if (option.auth.strategy !== "oauth2") return undefined;
  const authentication: MCPAuthenticationConfig = { type: "oauth" };
  const clientAuthMethod = toMcpOAuthClientAuthMethod(
    option.auth.oauth?.clientAuthentication,
  );
  if (clientAuthMethod) {
    authentication.client_auth_method = clientAuthMethod;
  }
  if (option.auth.oauth?.scopes?.length) {
    authentication.scopes = option.auth.oauth.scopes;
  }
  return Object.keys(authentication).length > 1 ? authentication : undefined;
}

/**
 * The secret names an integration's connection options save its token as,
 * which a script that reads the token directly is expected to default to.
 */
export function getIntegrationCredentialSecretNames(
  entry: MarketplaceEntry,
): string[] {
  const names = entry.connectionOptions.flatMap((option) => {
    const credentialSecretName = (
      option.auth as McpIntegrationAuthConfig | undefined
    )?.credentialSecretName;
    return credentialSecretName ? [credentialSecretName] : [];
  });
  return [...new Set(names)];
}

/** A plain JSON object: not null and not an array. */
export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFieldList(value: unknown): boolean {
  return (
    value === undefined ||
    (Array.isArray(value) &&
      value.every((field) => isObject(field) && typeof field.key === "string"))
  );
}

/** The transport fields the install form reads before it renders. */
function isTransport(value: unknown): boolean {
  if (!isObject(value)) return false;
  if (value.kind === "stdio") {
    return (
      typeof value.command === "string" &&
      Array.isArray(value.args) &&
      value.args.every((arg) => typeof arg === "string") &&
      isFieldList(value.envFields) &&
      isFieldList(value.argFields)
    );
  }
  if (value.kind === "shttp" || value.kind === "sse") {
    return typeof value.url === "string" && isFieldList(value.headerFields);
  }
  return false;
}

/**
 * Whether catalog JSON has the shape the MCP install code reads. Entries of a
 * marketplace someone added are not checked anywhere else.
 */
export function isIntegrationCatalogEntry(
  value: unknown,
): value is MarketplaceEntry {
  return (
    isObject(value) &&
    typeof value.id === "string" &&
    typeof value.name === "string" &&
    Array.isArray(value.connectionOptions) &&
    value.connectionOptions.every(
      (option) =>
        isObject(option) &&
        typeof option.provider === "string" &&
        (option.transport === undefined || isTransport(option.transport)) &&
        (option.auth === undefined || isObject(option.auth)) &&
        // The MCP install form reads every MCP option's `auth.strategy`.
        (option.provider !== "mcp" ||
          (isObject(option.auth) && typeof option.auth.strategy === "string")),
    )
  );
}

export function getMcpMarketplaceCatalog(
  catalog: MarketplaceEntry[],
): MarketplaceEntry[] {
  return catalog.filter(isMcpInstallableEntry);
}

/**
 * Whether this backend can install/configure the entry as an MCP server.
 * Entries whose only connection options use another provider or transport
 * (e.g. Jira's HTTP/OpenAPI option) exist in the catalog but cannot go
 * through the local MCP install flow.
 */
export function isMcpInstallableEntry(entry: MarketplaceEntry): boolean {
  return !!getDefaultMcpConnectionOption(entry);
}

const tryUrl = (raw: string): URL | null => {
  try {
    return new URL(raw);
  } catch {
    return null;
  }
};

/**
 * Loose URL match that ignores query strings, trailing slashes, and
 * default ports. We want clicking "Linear" to flag the entry as
 * installed even if the user pasted the URL with extra trailing slash
 * or a different port-equivalent variant.
 *
 * Defensive against runtime data that doesn't match the static type:
 * if either input is not a string (e.g. parsed from an older settings
 * blob), we fall through the URL parsing path and the safe trim
 * fallback below, never calling `.replace` on undefined.
 */
export function urlsMatch(a: unknown, b: unknown): boolean {
  const aStr = typeof a === "string" ? a : "";
  const bStr = typeof b === "string" ? b : "";
  if (!aStr || !bStr) return false;
  const left = tryUrl(aStr);
  const right = tryUrl(bStr);
  if (!left || !right) {
    return aStr.replace(/\/+$/, "") === bStr.replace(/\/+$/, "");
  }
  return (
    left.protocol === right.protocol &&
    left.host === right.host &&
    left.pathname.replace(/\/+$/, "") === right.pathname.replace(/\/+$/, "")
  );
}

/**
 * Decide whether a marketplace template is already represented by one
 * of the installed MCP servers. Used to render an "Installed" badge on
 * the marketplace tile. Returns the first matching server, or null.
 */
export function findInstalledMatch(
  transport: IntegrationTransport,
  servers: MCPServerConfig[],
): MCPServerConfig | null {
  return (
    servers.find((server) => transportMatchesServer(transport, server)) ?? null
  );
}

export function findInstalledEntryMatch(
  entry: MarketplaceEntry,
  servers: MCPServerConfig[],
): MCPServerConfig | null {
  for (const option of getMcpConnectionOptions(entry)) {
    const match = findInstalledMatch(option.transport, servers);
    if (match) return match;
  }
  return null;
}

function transportMatchesServer(
  transport: IntegrationTransport,
  server: MCPServerConfig,
): boolean {
  if (transport.kind === "shttp") {
    const tplUrl = transport.url;
    return (
      server.type === "shttp" && !!server.url && urlsMatch(server.url, tplUrl)
    );
  }

  if (transport.kind === "sse") {
    const tplUrl = transport.url;
    return (
      server.type === "sse" && !!server.url && urlsMatch(server.url, tplUrl)
    );
  }

  // stdio: match on what the server runs, not its settings key. A repeated
  // library install is stored under a suffixed key (`time_1`) and users can
  // rename a copy, but both keep the catalog command and leading args;
  // `argFields` tokens (paths, `--repository <path>`) are appended after them.
  const serverArgs = server.args ?? [];
  return (
    server.type === "stdio" &&
    server.command === transport.command &&
    transport.args.length <= serverArgs.length &&
    transport.args.every((arg, index) => serverArgs[index] === arg)
  );
}

function normalize(query: string): string {
  return query.trim().toLowerCase();
}

/**
 * Case-insensitive substring match against the catalog entry's
 * user-visible identity (name, description, id, keywords). Empty
 * queries always match.
 */
export function getMarketplaceEntriesByPopularity(
  catalog: MarketplaceEntry[],
): MarketplaceEntry[] {
  return catalog
    .map((entry, index) => ({ entry, index }))
    .sort((a, b) => {
      const byPopularity =
        (b.entry.popularityRank ?? 0) - (a.entry.popularityRank ?? 0);
      return byPopularity || a.index - b.index;
    })
    .map(({ entry }) => entry);
}

export function getMarketplaceEntryById(
  id: string,
  catalog: MarketplaceEntry[],
): MarketplaceEntry | undefined {
  return catalog.find((entry) => entry.id === id);
}

export function marketplaceEntryMatchesQuery(
  entry: MarketplaceEntry,
  rawQuery: string,
): boolean {
  const q = normalize(rawQuery);
  if (!q) return true;
  const haystack = [
    entry.name,
    entry.description,
    entry.id,
    ...(entry.keywords ?? []),
  ]
    .join(" ")
    .toLowerCase();
  return haystack.includes(q);
}

/**
 * Search match for an installed (already-configured) server. We
 * search the server's own identifying fields and — if it's a catalog
 * entry — its catalog name/keywords too, so typing "Slack" matches
 * the installed Slack tile even though the persisted server is just
 * `{ type: "stdio", name: "slack", ... }`.
 */
export function installedServerMatchesQuery(
  server: MCPServerConfig,
  catalogEntry: MarketplaceEntry | undefined,
  rawQuery: string,
): boolean {
  const q = normalize(rawQuery);
  if (!q) return true;
  const haystack = [
    server.type,
    "name" in server ? server.name : undefined,
    "command" in server ? server.command : undefined,
    "args" in server ? server.args?.join(" ") : undefined,
    "url" in server ? server.url : undefined,
    catalogEntry?.name,
    catalogEntry?.description,
    catalogEntry?.id,
    ...(catalogEntry?.keywords ?? []),
  ]
    .filter(Boolean)
    .join(" ")
    .toLowerCase();
  return haystack.includes(q);
}

/**
 * Look up the catalog entry that best matches an installed server.
 * Mirrors the lookup used in `installed-server-card.tsx` for
 * rendering the friendly icon.
 */
export function findCatalogEntryForServer(
  server: MCPServerConfig,
  catalog: MarketplaceEntry[],
): MarketplaceEntry | undefined {
  return catalog.find((entry) => {
    // Check every MCP option rather than only the default. Some unified
    // integration entries default to OAuth-hosted MCP while still exposing
    // an API/stdio option; existing installed servers should match either.
    return getMcpConnectionOptions(entry).some((option) =>
      transportMatchesServer(option.transport, server),
    );
  });
}
