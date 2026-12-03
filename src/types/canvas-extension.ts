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

export interface CanvasExtensionConversationHost {
  /**
   * URLs the conversation's sandbox serves its apps on: on a Cloud backend
   * the WORKER_1/WORKER_2 exposed ports (12000/12001). Empty when there are
   * none, which is always the case on a local Agent Server.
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
