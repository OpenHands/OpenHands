import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import type { ProviderConnection } from "#/api/provider-connections-service/provider-connections-service.api";
import { extractModelAndProvider } from "./extract-model-and-provider";
import { isOpenHandsProviderModel } from "./format-model-name";
import {
  isProviderDefaultBaseUrl,
  isLocalEndpointBaseUrl,
} from "./llm-base-url";
import { mapProvider } from "./map-provider";

/**
 * Where a composer LLM-profile choice gets its model from:
 * - `hosted`  — a named hosted provider (from the connection or model prefix),
 * - `local`   — a local / self-hosted endpoint (`base_url` on the machine, a
 *               private host, or a `custom` provider),
 * - `unknown` — nothing in the profile configuration identifies a source.
 */
export type LlmProfileSourceKind = "hosted" | "local" | "unknown";

export interface LlmProfileSource {
  /** Profile name this source describes. */
  profileName: string;
  /** Model id exactly as the profile lists it. */
  model: string | null;
  kind: LlmProfileSourceKind;
  /** Provider id from the profile/connection config, e.g. `"anthropic"`. */
  provider: string | null;
  /** Human label for {@link provider}, e.g. `"Anthropic"` (via `mapProvider`). */
  providerLabel: string | null;
  /** Linked provider-connection id, when the profile has one. */
  connectionId: string | null;
  /** Linked connection's display name — the name Settings groups rows under. */
  connectionName: string | null;
  /** The linked connection no longer exists. */
  connectionBroken: boolean;
  /** The profile has no usable credential (and is not server-credentialed). */
  apiKeyMissing: boolean;
  /**
   * Whether the connection name has to be shown to tell this profile apart from
   * another listed profile exposing the same model (see
   * {@link findAmbiguousModels}).
   */
  showConnectionName: boolean;
  /**
   * The profile the conversation runs is no longer offered on this backend
   * (deleted, or its linked connection went away).
   */
  missing: boolean;
}

/** A profile the conversation runs that the backend no longer offers. */
export interface MissingProfileSource {
  name: string;
  model: string | null;
}

const CUSTOM_PROVIDER = "custom";

export type ProviderConnectionsById = Record<string, ProviderConnection>;

/** Index provider connections by id (the map every profile lookup uses). */
export function indexProviderConnections(
  connections: ProviderConnection[] | undefined,
): ProviderConnectionsById {
  return Object.fromEntries((connections ?? []).map((c) => [c.id, c]));
}

/**
 * Model ids exposed by two or more profiles through *different* named provider
 * connections — the only case where a composer row needs its connection name to
 * be distinguishable. Models reachable through zero or one named connection are
 * left out, so a list without duplicates renders unchanged.
 */
export function findAmbiguousModels(
  profiles: ProfileInfo[],
  connectionsById: ProviderConnectionsById,
): Set<string> {
  const namesByModel = new Map<string, Set<string>>();

  for (const profile of profiles) {
    const connectionId = profile.provider_connection_id ?? null;
    const connectionName = connectionId
      ? (connectionsById[connectionId]?.display_name ?? null)
      : null;
    if (!profile.model || !connectionName) continue;
    const names = namesByModel.get(profile.model) ?? new Set<string>();
    names.add(connectionName);
    namesByModel.set(profile.model, names);
  }

  const ambiguous = new Set<string>();
  for (const [model, names] of namesByModel) {
    if (names.size >= 2) ambiguous.add(model);
  }
  return ambiguous;
}

interface BuildLlmProfileSourceOptions {
  connectionsById: ProviderConnectionsById;
  /** Whether the connection list loaded (a linked id missing then = broken). */
  connectionsLoaded: boolean;
  /** Model ids that need their connection name to be distinguishable. */
  ambiguousModels: Set<string>;
  missing?: boolean;
}

/**
 * Derive the provider/source of one LLM profile from its configuration: the
 * linked provider connection when it has one (that is where the credential and
 * any `base_url` live), otherwise the profile's own `base_url` and the provider
 * prefix of its model. Mirrors how Settings identifies the same profile, so the
 * composer and Settings never disagree about a profile's source.
 */
export function buildLlmProfileSource(
  profile: ProfileInfo,
  {
    connectionsById,
    connectionsLoaded,
    ambiguousModels,
    missing = false,
  }: BuildLlmProfileSourceOptions,
): LlmProfileSource {
  const connectionId = profile.provider_connection_id ?? null;
  const connection = connectionId
    ? (connectionsById[connectionId] ?? null)
    : null;
  const baseUrl = connection?.base_url ?? profile.base_url ?? null;
  const modelProvider = profile.model
    ? extractModelAndProvider(profile.model).provider || null
    : null;
  const provider = connection?.provider?.trim() || modelProvider;

  // Settings treats a `custom` provider / any `base_url` that is not a known
  // provider default as a user-supplied endpoint; a private or bare hostname is
  // definitively served on the user's own machine or network.
  const customBaseUrl =
    Boolean(baseUrl) &&
    !isProviderDefaultBaseUrl(profile.model ?? "", baseUrl as string);
  const isLocal =
    isLocalEndpointBaseUrl(baseUrl) ||
    provider === CUSTOM_PROVIDER ||
    // Nothing names a hosted provider, yet the profile carries a (non-default)
    // base URL: that endpoint is the user's own, not a hosted provider's.
    (!provider && customBaseUrl);

  const providerLabel = isLocal
    ? null
    : provider
      ? mapProvider(provider)
      : null;

  const connectionBroken =
    profile.provider_connection_broken === true ||
    (connectionsLoaded && Boolean(connectionId) && connection === null);

  // A linked profile takes its credential from the connection; a server-minted
  // OpenHands route has no user key at all, so neither is a missing key.
  const apiKeyMissing =
    !isOpenHandsProviderModel(profile.model) &&
    (connection
      ? connection.api_key_set === false
      : profile.api_key_set === false);

  return {
    profileName: profile.name,
    model: profile.model ?? null,
    kind: isLocal ? "local" : providerLabel ? "hosted" : "unknown",
    provider,
    providerLabel,
    connectionId,
    connectionName: connection?.display_name ?? null,
    connectionBroken,
    apiKeyMissing,
    showConnectionName: Boolean(
      connection?.display_name &&
      profile.model &&
      ambiguousModels.has(profile.model),
    ),
    missing,
  };
}

/**
 * Index of the composer's profile choices by profile name. A missing active
 * profile is added as an `unknown`/`missing` entry so the picker can still name
 * it instead of substituting another choice's source.
 */
export function buildLlmProfileSources(
  profiles: ProfileInfo[],
  connections: ProviderConnection[] | undefined,
  missingProfile?: MissingProfileSource | null,
  connectionsLoaded = true,
): Record<string, LlmProfileSource> {
  const connectionsById = indexProviderConnections(connections);
  const ambiguousModels = findAmbiguousModels(profiles, connectionsById);
  const sources: Record<string, LlmProfileSource> = {};

  for (const profile of profiles) {
    sources[profile.name] = buildLlmProfileSource(profile, {
      connectionsById,
      connectionsLoaded,
      ambiguousModels,
      // `profiles` may carry a placeholder built from the run's model when the
      // backend no longer lists the stamped profile. Marking it here keeps the
      // picker from offering that vanished profile as a selectable choice.
      missing: missingProfile?.name === profile.name,
    });
  }

  if (missingProfile && !sources[missingProfile.name]) {
    sources[missingProfile.name] = {
      profileName: missingProfile.name,
      model: missingProfile.model ?? null,
      kind: "unknown",
      provider: null,
      providerLabel: null,
      connectionId: null,
      connectionName: null,
      connectionBroken: false,
      apiKeyMissing: false,
      showConnectionName: false,
      missing: true,
    };
  }

  return sources;
}
