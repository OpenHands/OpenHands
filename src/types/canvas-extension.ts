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
 * Small JSON values per user or organization. Rejects values over 1 MiB and keys
 * not 1-256 of `A-Za-z0-9._/-`, ≤250 per `/` part, `.json` ending only the last.
 */
export interface CanvasExtensionStorage {
  /** Null when the key is absent. */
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

export interface CanvasExtensionPreviewUrl {
  /** e.g. `WORKER_1` on a Cloud backend. */
  name: string;
  url: string;
}

export type CanvasExtensionConversationStatus =
  | "starting" // sandbox or runtime not ready yet
  | "running" // the agent is working
  | "idle" // waiting for the user
  | "paused" // Cloud sandbox paused: `wake` resumes it
  | "deleted" // sandbox gone for good; history kept
  | "error"; // the conversation or its runtime failed

export type CanvasExtensionConversationItem =
  | { type: "message"; id: string; role: "user" | "agent"; text: string }
  | {
      type: "step";
      id: string;
      /** The chat's one-line action title, e.g. "Edit game/main.js". */
      summary: string;
      /** Workspace-relative paths the step created or edited; [] for other steps. */
      paths: string[];
    }
  | { type: "status"; status: CanvasExtensionConversationStatus };

export interface CanvasExtensionConversationHost {
  /**
   * URLs the sandbox serves its apps on (Cloud WORKER_1/WORKER_2). Empty on a
   * local Agent Server and while a Cloud sandbox is paused: `wake` it first.
   */
  getPreviewUrls: (
    conversationId: string,
  ) => Promise<CanvasExtensionPreviewUrl[]>;
  /**
   * Sends a user message as if typed in the composer. Rejects when the sandbox
   * is gone, failed, paused or still starting.
   */
  send: (conversationId: string, text: string) => Promise<void>;
  /**
   * Resumes a paused Cloud sandbox; resolves once it runs (at most 3 minutes), rejects if it is gone
   * or failed. Call only on user action: each running Cloud sandbox counts against the user's limit.
   */
  wake?: (conversationId: string) => Promise<void>;
  /**
   * Starts a conversation as New Chat does, with `message` as its first user message.
   * Resolves with its id once it exists.
   */
  start?: (options: { message: string }) => Promise<{ conversationId: string }>;
  /**
   * Resolves with the given ids, in order, that the user has not deleted (one whose Cloud sandbox
   * is gone still exists). At most 99 ids per call.
   */
  exists?: (conversationIds: string[]) => Promise<string[]>;
  /**
   * Deletes the conversation as the conversation list does; also resolves when it no longer
   * exists. Call it only when the user asked for it.
   */
  delete?: (conversationId: string) => Promise<void>;
  /**
   * Calls `listener` with the existing items (oldest first, then one `status`), then each new one,
   * never twice per id, until disposed. A lost connection is status "error" and recovers by itself.
   */
  watch?: (
    conversationId: string,
    listener: (item: CanvasExtensionConversationItem) => void,
  ) => CanvasExtensionDispose;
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
  /** Adds a tab beside every conversation's chat. Absent on older Canvas releases: check first. */
  registerConversationPanel: (
    panel: CanvasExtensionConversationPanel,
  ) => CanvasExtensionDispose;
  /**
   * Start, follow and message conversations; calls reject once the App is deactivated.
   * Absent on older Canvas releases: check first.
   */
  conversation: CanvasExtensionConversationHost;
  navigate: (path: string) => void;
  /** Per-App storage on any backend. Absent on older Canvas releases: check first. */
  storage?: CanvasExtensionStorage;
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
