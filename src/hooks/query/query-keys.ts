/**
 * Centralized query keys and cache configuration for TanStack Query.
 * Using constants ensures type safety and prevents typos.
 */

import { SettingsScope } from "#/types/settings";

export const QUERY_KEYS = {
  /** Web client configuration from the server */
  WEB_CLIENT_CONFIG: ["web-client-config"] as const,
  /** Same-origin OpenHands app cookie authentication status */
  MAIN_APP_COOKIE_AUTH: ["main-app-cookie-auth"] as const,
  MEMBER_SIGN_IN: ["member-sign-in"] as const,
} as const;

export const CONVERSATION_CONFIGURATION_QUERY_KEYS = {
  modelRouterAll: ["conversation-configuration-model-router"] as const,
  llmSessionRuntimeAll: ["conversation-llm-session-runtime"] as const,
  llmSessionRuntime: (conversationId: string, runtimeUrl: string | null) =>
    [
      ...CONVERSATION_CONFIGURATION_QUERY_KEYS.llmSessionRuntimeAll,
      conversationId,
      runtimeUrl,
    ] as const,
  cloudCapability: (backendId: string, revision?: number) =>
    [
      "conversation-configuration-cloud-capability",
      backendId,
      revision,
    ] as const,
  runtimeCapability: (
    backendId: string,
    revision: number | undefined,
    runtimeUrl: string | null,
  ) =>
    [
      "conversation-configuration-runtime-capability",
      backendId,
      revision,
      runtimeUrl,
    ] as const,
  llmProfiles: (
    backendId: string,
    revision: number | undefined,
    conversationId: string,
    runtimeUrl: string | null,
  ) =>
    [
      "conversation-configuration-llm-profiles",
      backendId,
      revision,
      conversationId,
      runtimeUrl,
    ] as const,
  modelRouter: (
    backendId: string,
    revision: number | undefined,
    conversationId: string,
    runtimeUrl: string | null,
  ) =>
    [
      ...CONVERSATION_CONFIGURATION_QUERY_KEYS.modelRouterAll,
      backendId,
      revision,
      conversationId,
      runtimeUrl,
    ] as const,
} as const;

export const SETTINGS_QUERY_KEYS = {
  all: ["settings"] as const,
  byScope: (scope: SettingsScope) => ["settings", scope] as const,
  personal: () => ["settings", "personal"] as const,
} as const;

export const LLM_PROFILES_QUERY_KEYS = {
  all: ["llm-profiles"] as const,
  // Nested under `all` so profile mutations invalidate cached details too.
  detail: (backendId: string, orgId: string | null | undefined, name: string) =>
    ["llm-profiles", backendId, orgId ?? null, "detail", name] as const,
} as const;

export const AGENT_PROFILE_LAUNCH_OPTIONS_QUERY_KEYS = {
  all: ["agent-profile-launch-options"] as const,
  byBackend: (backendId: string, orgId: string | null | undefined) =>
    ["agent-profile-launch-options", backendId, orgId] as const,
} as const;

export const META_PROFILES_QUERY_KEYS = {
  all: ["meta-profiles"] as const,
} as const;

export const ACP_MODEL_DISCOVERY_QUERY_KEYS = {
  all: ["acp-model-discovery"] as const,
} as const;

export const AGENT_PROFILES_QUERY_KEYS = {
  all: ["agent-profiles"] as const,
  // Nested under `all` so profile mutations invalidate cached details too.
  detail: (backendId: string, orgId: string | null | undefined, name: string) =>
    ["agent-profiles", backendId, orgId, "detail", name] as const,
} as const;

export const TOOL_CATALOG_QUERY_KEYS = {
  all: ["tool-catalog"] as const,
} as const;

export const SKILL_CATALOG_QUERY_KEYS = {
  all: ["skill-catalog"] as const,
} as const;

export const PROVIDER_CONNECTIONS_QUERY_KEYS = {
  all: ["provider-connections"] as const,
} as const;

/** Fail fast when older backends lack the profile endpoint. */
export const AGENT_PROFILES_RETRY_OPTIONS = {
  retry: false,
} as const;

export const LLM_SUBSCRIPTION_QUERY_KEYS = {
  all: ["llm-subscription"] as const,
  openaiStatus: ["llm-subscription", "openai", "status"] as const,
  openaiModels: ["llm-subscription", "openai", "models"] as const,
} as const;

export const GITLAB_RELAY_QUERY_KEYS = {
  all: ["gitlab-relay"] as const,
  /** Scoped to the active backend + org: availability is per org. */
  availability: (backendId: string, orgId: string | null) =>
    ["gitlab-relay", "availability", backendId, orgId] as const,
} as const;

export const LOCAL_WORKSPACES_QUERY_KEYS = {
  all: ["local-workspaces"] as const,
} as const;

export const PLUGINS_QUERY_KEYS = {
  /** Dynamic marketplace catalog (used by `use-plugins-marketplace`). */
  marketplace: ["plugins-marketplace"] as const,
  /** Installed plugins from the local agent-server. */
  installed: ["plugins-installed"] as const,
  /** Locally-discovered ambient plugins (used by `use-local-plugins`). */
  local: ["plugins-local"] as const,
} as const;

export const MARKETPLACES_QUERY_KEYS = {
  all: ["marketplaces"] as const,
  /** Marketplace sources (used by `use-marketplaces`). */
  list: (backendId: string, orgId: string | null) =>
    ["marketplaces", "list", backendId, orgId] as const,
  /** Every marketplace's catalog together (used by `use-marketplaces`). */
  catalog: (backendId: string, orgId: string | null) =>
    ["marketplaces", "catalog", backendId, orgId] as const,
} as const;

export const CANVAS_EXTENSIONS_QUERY_KEYS = {
  all: ["canvas-extensions"] as const,
  installed: (
    backendId: string,
    orgId: string | null,
    connectionRevision: number,
  ) =>
    [
      "canvas-extensions",
      "installed",
      backendId,
      orgId,
      connectionRevision,
    ] as const,
  icon: (
    backendId: string,
    orgId: string | null,
    connectionRevision: number,
    name: string,
  ) =>
    [
      "canvas-extensions",
      "icon",
      backendId,
      orgId,
      connectionRevision,
      name,
    ] as const,
} as const;

export const SUPER_ADMIN_SETUP_QUERY_KEYS = {
  /** Every backend's setup-guide state, for invalidation. */
  all: ["super-admin-setup-state"] as const,
  /** Enterprise Super Admin setup-guide state for a cloud backend. */
  state: (backendId: string, connectionRevision: number) =>
    ["super-admin-setup-state", backendId, connectionRevision] as const,
} as const;

export const SETUP_QUERY_KEYS = {
  /** What the deployment supports. The same answer for every setup entry. */
  capabilities: () => ["setup-capabilities"] as const,
} as const;

export const AUTOMATION_WEBHOOK_QUERY_KEYS = {
  forScope: (backendId: string, orgId: string | null, revision: number) =>
    ["automation-webhooks", backendId, orgId, revision] as const,
  /** One page of sources, under the scope key so registering one refreshes it. */
  sources: (backendId: string, orgId: string | null, revision: number) =>
    [
      ...AUTOMATION_WEBHOOK_QUERY_KEYS.forScope(backendId, orgId, revision),
      "sources",
    ] as const,
} as const;

export const MARS_QUERY_KEYS = {
  all: ["mars"] as const,
  authState: ["mars", "auth-state"] as const,
  /** Every connection's agent list, for invalidating after a change. */
  allAgents: ["mars", "agents"] as const,
  /** Keyed by connection so switching teams never shows another team's list. */
  agents: (connectionId: string | null) =>
    ["mars", "agents", connectionId] as const,
  /** DigitalOcean's sandbox size catalog; the same for every team. */
  sandboxSizes: ["mars", "sandbox-sizes"] as const,
  /** A one-time link for another device; each attempt is a new link. */
  pairingLink: (attempt: number) => ["mars", "pairing-link", attempt] as const,
} as const;

/**
 * Members of this Canvas host (`/auth/*`). Not per backend: the member list
 * belongs to the host that serves the page, whatever backend is active.
 */
export const MEMBERS_QUERY_KEYS = {
  all: ["members"] as const,
  currentMember: ["members", "me"] as const,
  list: ["members", "list"] as const,
  invites: ["members", "invites"] as const,
  githubUser: (login: string) =>
    ["members", "github-user", login.toLowerCase()] as const,
} as const;

export const APP_UPDATE_QUERY_KEYS = {
  /** Latest published @openhands/agent-canvas version (npm `latest` dist-tag). */
  latestVersion: ["agent-canvas-latest-version"] as const,
} as const;

export const RUNNING_VERSIONS_QUERY_KEYS = {
  forBackend: (
    backendId: string,
    kind: string,
    host: string,
    orgId: string | null,
    connectionRevision: number,
  ) =>
    [
      "running-versions",
      backendId,
      kind,
      host,
      orgId,
      connectionRevision,
    ] as const,
  forAutomation: (
    backendId: string,
    kind: string,
    host: string,
    orgId: string | null,
    connectionRevision: number,
  ) =>
    [
      "running-automation-versions",
      backendId,
      kind,
      host,
      orgId,
      connectionRevision,
    ] as const,
} as const;

export const DEFAULT_CONVERSATION_PAGE_SIZE = 20;

export const CONVERSATION_QUERY_KEYS = {
  detail: (id: string | null, backendId: string, orgId: string | null) => [
    "user",
    "conversation",
    id,
    backendId,
    orgId,
  ],
  paginated: (limit: number, backendId: string, orgId: string | null) =>
    ["user", "conversations", "paginated", limit, backendId, orgId] as const,
  shared: (backendId: string, orgId: string | null) =>
    ["user", "conversations", "shared", backendId, orgId] as const,
  startTask: (id: string | null) => ["start-task", id] as const,
  subConversations: ["v1", "sub-conversations"] as const,
} as const;

export const LOCAL_PLANNER_MUTATION_KEYS = {
  create: ["create-local-planning-conversation"] as const,
} as const;

/** Cache configuration shared across all config-related queries */
export const CONFIG_CACHE_OPTIONS = {
  staleTime: 1000 * 60 * 5, // 5 minutes
  gcTime: 1000 * 60 * 15, // 15 minutes
} as const;
