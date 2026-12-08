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

export interface CanvasExtensionPreviewUrl {
  /** e.g. `WORKER_1` on a Cloud backend. */
  name: string;
  url: string;
}

export interface CanvasExtensionWorkspaceEntry {
  /** Relative to the workspace root, with `/` separators. */
  path: string;
  name: string;
  isDirectory: boolean;
}

export type CanvasExtensionConversationStatus =
  | "starting" // sandbox or runtime not ready yet (Cloud sandbox booting, local runtime starting)
  | "running" // the agent is working
  | "idle" // waiting for the user (finished a turn, or stopped)
  | "paused" // a Cloud sandbox paused while idle: `wake` resumes it
  | "deleted" // the sandbox is gone for good: only the history is left
  | "error"; // the conversation or its runtime failed

export type CanvasExtensionConversationItem =
  | { type: "message"; id: string; role: "user" | "agent"; text: string }
  | {
      type: "step";
      id: string;
      /** One line, as the chat's collapsed action title shows it, e.g. "Edit game/main.js". */
      summary: string;
      /** Workspace-relative paths the step created or edited (file editor / str_replace / create
       *  actions); [] for any other step, including terminal commands. */
      paths: string[];
    }
  | { type: "status"; status: CanvasExtensionConversationStatus };

export interface CanvasExtensionConversationHost {
  /**
   * URLs the conversation's sandbox serves its apps on: on a Cloud backend
   * the WORKER_1/WORKER_2 exposed ports (12000/12001). Empty when there are
   * none, which is always the case on a local Agent Server, and while a
   * Cloud sandbox is paused: `wake` it first.
   */
  getPreviewUrls: (
    conversationId: string,
  ) => Promise<CanvasExtensionPreviewUrl[]>;
  /**
   * Sends a user message to the conversation, as if typed in its composer.
   * Rejects when the conversation's sandbox is gone, or when a Cloud
   * sandbox is paused or still starting.
   */
  send: (conversationId: string, text: string) => Promise<void>;
  /**
   * Makes the conversation's sandbox run, as opening its chat does: resumes a
   * paused Cloud sandbox and resolves once it runs (at most 3 minutes); resolves
   * at once for one that already runs. Rejects when the sandbox is gone for
   * good, has failed, or the App is deactivated. Call it when the user opens or
   * acts on the conversation, never in the background: on Cloud each running
   * sandbox counts against the user's limit, and the oldest is paused to make room.
   */
  wake?: (conversationId: string) => Promise<void>;
  /**
   * Starts a conversation the way New Chat does (same backend, agent profile, model and default
   * workspace) and sends `message` as its first user message. Resolves once the conversation
   * exists, with the id `/conversations/<id>` opens. Rejects once the App is deactivated.
   */
  start?: (options: { message: string }) => Promise<{ conversationId: string }>;
  /**
   * Which of these conversations still exist: resolves with the ids, in the given order, that
   * have not been deleted, in one request. A conversation whose Cloud sandbox is gone still
   * exists (its status is "deleted", its history is kept); one the user deleted does not.
   * At most 99 ids per call, the backends' batch limit.
   */
  exists?: (conversationIds: string[]) => Promise<string[]>;
  /**
   * Deletes the conversation as Delete in the conversation list does: its history, its
   * sandbox, and its entry in the list. Resolves once it is deleted, and also when it no longer
   * exists. Call it only when the user asked for it.
   */
  delete?: (conversationId: string) => Promise<void>;
  /**
   * Follows a conversation: calls `listener` with the items already in it (oldest first, then one
   * current `status`), then with each new item as it arrives, until the returned function is
   * called or the App is deactivated. Items have stable ids; the same id is never delivered twice.
   * Only user and agent messages, agent actions (as steps) and status changes are delivered;
   * observations, system prompts, condensations and errors from tools are not.
   * A failure to connect is delivered as `{ type: "status", status: "error" }`, and following
   * resumes by itself when the connection comes back.
   */
  watch?: (
    conversationId: string,
    listener: (item: CanvasExtensionConversationItem) => void,
  ) => CanvasExtensionDispose;
}

export interface CanvasExtensionWorkspaceHost {
  /**
   * The direct children of a directory (default: the workspace root), from
   * the same listing as the Files tab: the first 2,000 files below it, so
   * empty and excluded directories (`node_modules`, `.git`, ...) are left
   * out. Identical calls in flight share one request, and each conversation
   * allows at most 5 requests per second: calls past that reject.
   */
  list: (
    conversationId: string,
    path?: string,
  ) => Promise<CanvasExtensionWorkspaceEntry[]>;
  readText: (conversationId: string, path: string) => Promise<string>;
  /** The file's exact bytes, for binary files such as a Godot `.pck`. */
  readBytes: (conversationId: string, path: string) => Promise<ArrayBuffer>;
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
  /**
   * The conversation and workspace a conversation panel is open beside.
   * Paths are relative to the workspace root; absolute paths and `..` are
   * rejected. Calls reject once the App is deactivated. Absent on Canvas
   * releases before them: check for them before calling.
   */
  conversation: CanvasExtensionConversationHost;
  workspace: CanvasExtensionWorkspaceHost;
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
