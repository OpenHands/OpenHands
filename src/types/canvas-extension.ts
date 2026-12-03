export const CANVAS_EXTENSION_MANIFEST_SCHEMA_VERSION = 1 as const;
export const CANVAS_EXTENSION_HOST_API_VERSION = "1" as const;

export interface CanvasExtensionPageContribution {
  id: string;
  title: string;
  path: string;
  nav_label?: string | null;
  description?: string | null;
}

export interface CanvasExtensionContributions {
  pages?: CanvasExtensionPageContribution[] | null;
}

/** Parsed contents of `canvas-extension.json`. */
export interface CanvasExtensionManifest {
  schema_version: typeof CANVAS_EXTENSION_MANIFEST_SCHEMA_VERSION;
  name: string;
  display_name?: string | null;
  version: string;
  description?: string | null;
  entrypoint: string;
  backend?: { secret_refs?: string[] } | null;
  contributes?: CanvasExtensionContributions | null;
  /** Package-relative SVG path; served by the Agent Server at `/installed/{name}/icon`. */
  icon?: string | null;
}

export interface InstalledCanvasExtensionInfo {
  name: string;
  version: string;
  description?: string | null;
  enabled: boolean;
  source: string;
  requested_ref?: string | null;
  resolved_ref?: string | null;
  repo_path?: string | null;
  installed_at: string;
  install_path: string;
  /** Absent until the backend exposes page contributions (OSS-10048). */
  manifest?: CanvasExtensionManifest | null;
}

export interface InstallCanvasExtensionRequest {
  source: string;
  ref?: string | null;
  repo_path?: string | null;
  force?: boolean;
}

export type CanvasExtensionDispose = () => void;

export interface CanvasExtensionPageMountContext {
  container: HTMLElement;
  /** Remainder of the route below the page contribution's declared path. */
  path: string;
  navigate: (path: string) => void;
}

export type CanvasExtensionPageMount = (
  context: CanvasExtensionPageMountContext,
) => void | CanvasExtensionDispose | Promise<void | CanvasExtensionDispose>;

export interface CanvasExtensionConversationPanelMountContext {
  container: HTMLElement;
  /** The conversation the panel is open beside. */
  conversationId: string;
}

export type CanvasExtensionConversationPanelMount = (
  context: CanvasExtensionConversationPanelMountContext,
) => void | CanvasExtensionDispose | Promise<void | CanvasExtensionDispose>;

export interface CanvasExtensionConversationPanel {
  /** Kebab-case, unique within the App. */
  id: string;
  /** Tab label beside the chat. */
  title: string;
  mount: CanvasExtensionConversationPanelMount;
}

/** `user`: this user only. `org`: every member of the organization. */
export type CanvasExtensionStorageScope = "user" | "org";

export interface CanvasExtensionStorageOptions {
  /** Defaults to `user`. */
  scope?: CanvasExtensionStorageScope;
}

/**
 * Small JSON documents an App keeps for the current user or organization, on
 * either backend. Keys are 1-256 characters of letters, digits, `.`, `_`, `-`
 * and `/`, with at most 250 between `/` and only the last part ending in
 * `.json`; a value is at most 1 MiB once JSON-encoded.
 */
export interface CanvasExtensionStorage {
  /** The stored value, or null when the key is absent. */
  get: <T = unknown>(
    key: string,
    options?: CanvasExtensionStorageOptions,
  ) => Promise<T | null>;
  set: (
    key: string,
    value: unknown,
    options?: CanvasExtensionStorageOptions,
  ) => Promise<void>;
  /** Resolves when the key is absent too. */
  delete: (
    key: string,
    options?: CanvasExtensionStorageOptions,
  ) => Promise<void>;
  /** The keys starting with `prefix`, sorted. */
  list: (
    prefix?: string,
    options?: CanvasExtensionStorageOptions,
  ) => Promise<string[]>;
}

export interface CanvasExtensionAgentServerRequest {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  path: string;
  body?: unknown;
  headers?: Record<string, string>;
}

export interface CanvasExtensionAppBackendViewMountOptions {
  container: HTMLElement;
}

export interface CanvasExtensionAppBackendViewHost {
  mount: (
    options: CanvasExtensionAppBackendViewMountOptions,
  ) => CanvasExtensionDispose;
}

export interface CanvasExtensionHost {
  readonly apiVersion: typeof CANVAS_EXTENSION_HOST_API_VERSION;
  readonly extension: Readonly<{
    name: string;
    version: string;
    resolvedRef: string | null;
  }>;
  readonly backend: Readonly<{
    id: string;
    kind: "local" | "cloud";
    orgId: string | null;
  }>;
  registerPage: (
    contributionId: string,
    mount: CanvasExtensionPageMount,
  ) => CanvasExtensionDispose;
  /**
   * Adds a tab beside the chat of every conversation. Absent on Canvas
   * releases before conversation panels: check for it before calling.
   */
  registerConversationPanel: (
    panel: CanvasExtensionConversationPanel,
  ) => CanvasExtensionDispose;
  navigate: (path: string) => void;
  /**
   * Storage that works on local and cloud backends. Absent on Canvas releases
   * before App storage: check for it before calling.
   */
  storage: CanvasExtensionStorage;
  agentServer: {
    request: <T = unknown>(
      request: CanvasExtensionAgentServerRequest,
    ) => Promise<T>;
  };
  readonly appBackendView?: CanvasExtensionAppBackendViewHost;
}

export interface CanvasExtensionModule {
  activate: (
    host: CanvasExtensionHost,
  ) => void | CanvasExtensionDispose | Promise<void | CanvasExtensionDispose>;
}
