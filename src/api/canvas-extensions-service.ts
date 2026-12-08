import {
  AgentServerClient,
  CanvasExtensionsClient,
  type AgentServerCanvasBackendStatusResponse,
} from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "#/api/agent-server-client-options";
import { isSdkHttpStatusError } from "#/api/agent-server-compatibility";
import { activeOrgForBackend } from "#/api/cloud/client";
import { callCloudProxy, type CloudProxyRequest } from "#/api/cloud/proxy";
import type { CanvasExtensionAppViewSession } from "#/extensions/canvas-extension-app-view";
import {
  getActiveBackend,
  isNoBackend,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import type {
  CanvasExtensionAgentServerRequest,
  CanvasExtensionStorage,
  CanvasExtensionStorageOptions,
  CanvasExtensionStorageScope,
  InstallCanvasExtensionRequest,
  InstalledCanvasExtensionInfo,
} from "#/types/canvas-extension";
import { unpackTarGzip } from "#/utils/tar-unpack";

const CANVAS_EXTENSIONS_BASE_PATH = "/api/canvas-extensions";
const CANVAS_APP_BACKEND_BRIDGE_CAPABILITY = "canvas_app_backend_bridge_v1";
const REMOTE_EXTENSION_SOURCE_PATTERN =
  /^(?:github:|https?:\/\/|git:\/\/|file:\/\/|[\w.-]+@[\w.-]+:)/i;

interface AppBackendServerInfo {
  capabilities?: string[];
  app_backend_ingress_url?: string | null;
}

export interface CanvasExtensionAppBackendViewClient {
  createSession: (
    signal?: AbortSignal,
  ) => Promise<CanvasExtensionAppViewSession>;
  revokeSession: () => Promise<void>;
  dispose: () => void;
}

function parseHttpUrl(value: string): URL | null {
  try {
    const url = new URL(value);
    return url.protocol === "http:" || url.protocol === "https:" ? url : null;
  } catch {
    return null;
  }
}

export type CanvasExtensionsUnsupportedReason =
  "no-backend" | "cloud-backend" | "missing-api" | "org-not-enabled";

const UNSUPPORTED_MESSAGES: Record<CanvasExtensionsUnsupportedReason, string> =
  {
    "no-backend": "Add an Agent Server backend to use Apps.",
    "cloud-backend": "Apps are not available on Cloud backends yet.",
    "missing-api":
      "This Agent Server does not support Apps yet. Upgrade the backend and try again.",
    "org-not-enabled": "Apps are not turned on for this organization.",
  };

export class CanvasExtensionsUnsupportedError extends Error {
  readonly reason: CanvasExtensionsUnsupportedReason;

  constructor(reason: CanvasExtensionsUnsupportedReason) {
    super(UNSUPPORTED_MESSAGES[reason]);
    this.name = "CanvasExtensionsUnsupportedError";
    this.reason = reason;
  }
}

export function isCanvasExtensionsUnsupportedError(
  error: unknown,
): error is CanvasExtensionsUnsupportedError {
  return (
    error instanceof CanvasExtensionsUnsupportedError ||
    (typeof error === "object" &&
      error !== null &&
      "name" in error &&
      error.name === "CanvasExtensionsUnsupportedError")
  );
}

function requireSupportedBackend(): void {
  const { backend } = getActiveBackend();
  if (isNoBackend(backend)) {
    throw new CanvasExtensionsUnsupportedError("no-backend");
  }
  if (backend.kind === "cloud") {
    throw new CanvasExtensionsUnsupportedError("cloud-backend");
  }
}

function getClient(): AgentServerClient {
  requireSupportedBackend();
  return new AgentServerClient(getAgentServerClientOptions());
}

function getClientForBackend(backend: Backend): AgentServerClient {
  if (isNoBackend(backend)) {
    throw new CanvasExtensionsUnsupportedError("no-backend");
  }
  if (backend.kind === "cloud") {
    throw new CanvasExtensionsUnsupportedError("cloud-backend");
  }
  return new AgentServerClient(
    getAgentServerClientOptions({
      host: backend.host,
      apiKey: backend.apiKey ?? "",
      timeout: 60000,
    }),
  );
}

/**
 * Requests to a cloud backend's Apps API, which serves the Apps approved for
 * the selected organization. Null when Apps come from an Agent Server instead,
 * or from nowhere: a cloud backend with no organization selected. `capturedOrgId`
 * pins the organization an App was activated for; omit it to use the active one.
 */
function getCloudAppsRequest(backend: Backend, capturedOrgId?: string | null) {
  if (isNoBackend(backend) || backend.kind !== "cloud") return null;
  const orgId =
    capturedOrgId === undefined ? activeOrgForBackend(backend) : capturedOrgId;
  if (!orgId) return null;
  const basePath = `/api/organizations/${encodeURIComponent(orgId)}/canvas-extensions`;
  return <T>(
    method: CloudProxyRequest["method"],
    path: string,
    options?: Pick<CloudProxyRequest, "body" | "timeoutSeconds">,
  ) =>
    callCloudProxy<T>({
      backend,
      orgId,
      method,
      path: `${basePath}${path}`,
      ...options,
    });
}

type CloudAppsRequest = NonNullable<ReturnType<typeof getCloudAppsRequest>>;

const APP_STORAGE_MAX_KEY_LENGTH = 256;
// The local backend stores a key as `<segment>.json` files, and file names
// are at most 255 bytes.
const APP_STORAGE_MAX_SEGMENT_LENGTH = 250;
const APP_STORAGE_MAX_VALUE_BYTES = 1024 * 1024;
const APP_STORAGE_KEY_CHARACTERS = /^[A-Za-z0-9._/-]*$/;
const APP_STORAGE_LOCAL_DIR = ".openhands/canvas-extensions/storage";
// How long a deactivated App's storage keeps taking calls while they finish.
const APP_STORAGE_CLOSE_GRACE_MS = 10_000;

export interface CanvasExtensionStorageHandle {
  storage: CanvasExtensionStorage;
  /**
   * Closes the storage once the App's calls have finished. Calls made until
   * then still run, so a page's final save on unmount lands; calls after it
   * reject without reaching the backend.
   */
  dispose: () => void;
}

interface AppStorageBackend {
  get: (scope: CanvasExtensionStorageScope, key: string) => Promise<unknown>;
  set: (
    scope: CanvasExtensionStorageScope,
    key: string,
    value: unknown,
    json: string,
  ) => Promise<void>;
  delete: (scope: CanvasExtensionStorageScope, key: string) => Promise<void>;
  list: (
    scope: CanvasExtensionStorageScope,
    prefix: string,
  ) => Promise<string[]>;
  close: () => void;
}

function storageScope(
  options: CanvasExtensionStorageOptions | undefined,
): CanvasExtensionStorageScope {
  const scope = options?.scope ?? "user";
  if (scope !== "user" && scope !== "org") {
    throw new Error(
      `App storage scope must be "user" or "org", not "${String(scope)}".`,
    );
  }
  return scope;
}

function isStorageKey(key: unknown): key is string {
  return (
    typeof key === "string" &&
    key.length > 0 &&
    key.length <= APP_STORAGE_MAX_KEY_LENGTH &&
    APP_STORAGE_KEY_CHARACTERS.test(key) &&
    key.split("/").every(
      (segment, index, segments) =>
        segment !== "" &&
        segment !== "." &&
        segment !== ".." &&
        segment.length <= APP_STORAGE_MAX_SEGMENT_LENGTH &&
        // Key `a` is the file `a.json`, so `a.json` cannot be a directory.
        (index === segments.length - 1 || !segment.endsWith(".json")),
    )
  );
}

function checkStorageKey(key: unknown): asserts key is string {
  if (!isStorageKey(key)) {
    throw new Error(
      `App storage key ${JSON.stringify(key)} is invalid: use 1-${APP_STORAGE_MAX_KEY_LENGTH} letters, digits, ".", "_", "-" or "/", with no leading or trailing "/", no empty, "." or ".." segment, at most ${APP_STORAGE_MAX_SEGMENT_LENGTH} characters between "/", and ".json" ending only the last segment.`,
    );
  }
}

function checkStoragePrefix(prefix: unknown): asserts prefix is string {
  if (
    typeof prefix !== "string" ||
    prefix.length > APP_STORAGE_MAX_KEY_LENGTH ||
    !APP_STORAGE_KEY_CHARACTERS.test(prefix)
  ) {
    throw new Error(
      `App storage prefix ${JSON.stringify(prefix)} is invalid: use at most ${APP_STORAGE_MAX_KEY_LENGTH} letters, digits, ".", "_", "-" or "/".`,
    );
  }
}

function encodeStorageValue(value: unknown): string {
  let json: string | undefined;
  try {
    json = JSON.stringify(value);
  } catch (error) {
    throw new Error(
      `App storage values must be JSON: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (json === undefined) {
    throw new Error("App storage values must be JSON, not undefined.");
  }
  const size = new TextEncoder().encode(json).length;
  if (size > APP_STORAGE_MAX_VALUE_BYTES) {
    throw new Error(
      `App storage values must be at most 1 MiB once JSON-encoded; this one is ${size} bytes.`,
    );
  }
  return json;
}

function cloudAppStorage(
  cloud: CloudAppsRequest,
  name: string,
): AppStorageBackend {
  const basePath = `/installed/${encodeURIComponent(name)}/storage`;
  const keyPath = (scope: CanvasExtensionStorageScope, key: string) =>
    `${basePath}/${key.split("/").map(encodeURIComponent).join("/")}?scope=${scope}`;
  return {
    get: async (scope, key) => {
      try {
        const response = await cloud<{ value: unknown }>(
          "GET",
          keyPath(scope, key),
        );
        return response.value ?? null;
      } catch (error) {
        if (isSdkHttpStatusError(error, 404)) return null;
        throw error;
      }
    },
    set: async (scope, key, value) => {
      await cloud("PUT", keyPath(scope, key), { body: { value } });
    },
    delete: async (scope, key) => {
      try {
        await cloud("DELETE", keyPath(scope, key));
      } catch (error) {
        if (!isSdkHttpStatusError(error, 404)) throw error;
      }
    },
    list: async (scope, prefix) => {
      const query = new URLSearchParams({ scope });
      if (prefix) query.set("prefix", prefix);
      const response = await cloud<{ keys: string[] }>(
        "GET",
        `${basePath}?${query}`,
      );
      return response.keys ?? [];
    },
    close: () => undefined,
  };
}

/**
 * The Agent Server's file API has no delete and lists directories only, so a
 * deleted key is an empty file (no JSON document is empty) and `list` reads
 * the App's storage directory back as a tar.gz archive.
 */
function localAppStorage(backend: Backend, name: string): AppStorageBackend {
  if (!isStorageKey(name) || name.includes("/")) {
    throw new Error(`App ${name} has a name that cannot be a directory.`);
  }
  const client = getClientForBackend(backend);
  let appDirPromise: Promise<string> | null = null;
  const appDir = () => {
    appDirPromise ??= client.files
      .getHome()
      .then(({ home }) => {
        if (!home)
          throw new Error("The Agent Server reported no home directory.");
        return `${home.replace(/[/\\]+$/, "")}/${APP_STORAGE_LOCAL_DIR}/${name}`;
      })
      .catch((error: unknown) => {
        appDirPromise = null;
        throw error;
      });
    return appDirPromise;
  };
  const filePath = async (scope: CanvasExtensionStorageScope, key: string) =>
    `${await appDir()}/${scope}/${key}.json`;
  const write = async (
    scope: CanvasExtensionStorageScope,
    key: string,
    json: string,
  ) => {
    await client.files.uploadFile(
      new Blob([json], { type: "application/json" }),
      await filePath(scope, key),
      `${key.split("/").pop()}.json`,
    );
  };
  return {
    get: async (scope, key) => {
      const path = await filePath(scope, key);
      let content: ArrayBuffer;
      try {
        content = await client.files.downloadFile(path);
      } catch (error) {
        if (isSdkHttpStatusError(error, 404)) return null;
        throw error;
      }
      if (content.byteLength === 0) return null;
      try {
        return JSON.parse(new TextDecoder().decode(content));
      } catch {
        throw new Error(`App storage value "${key}" is not valid JSON.`);
      }
    },
    set: (scope, key, _value, json) => write(scope, key, json),
    delete: (scope, key) => write(scope, key, ""),
    list: async (scope, prefix) => {
      const dir = await appDir();
      let archive: ArrayBuffer;
      try {
        // The archive covers the App's directory rather than the scope's, so
        // the archive's own manifest file can never pass for a stored key.
        archive = await client.files.downloadArchiveBuffer(dir, {
          format: "tar.gz",
          useDefaultExcludes: false,
          exclude: [`${scope === "user" ? "org" : "user"}/*`],
        });
      } catch (error) {
        if (isSdkHttpStatusError(error, 404)) return [];
        throw error;
      }
      const scopePath = `${name}/${scope}/`;
      // The archive is in memory already; the budget only guards bundles.
      const entries = await unpackTarGzip(new Uint8Array(archive), {
        maxTotalBytes: Infinity,
      });
      return entries
        .filter(
          (entry) =>
            entry.size > 0 &&
            entry.path.startsWith(scopePath) &&
            entry.path.endsWith(".json"),
        )
        .map((entry) => entry.path.slice(scopePath.length, -".json".length))
        .filter((key) => isStorageKey(key) && key.startsWith(prefix))
        .sort();
    },
    close: () => client.close(),
  };
}

function createAppStorage(
  name: string,
  backend: Backend,
  orgId: string | null,
): CanvasExtensionStorageHandle {
  const cloud = getCloudAppsRequest(backend, orgId);
  let storageBackend: AppStorageBackend | null = null;
  let closing = false;
  let closed = false;
  // Calls on one key run one after another, in the order the App made them,
  // so a write never overtakes an earlier read or write of that key.
  const keyQueues = new Map<string, Promise<void>>();
  // Calls that have not settled yet; a closing storage closes once there
  // are none.
  const pending = new Set<Promise<unknown>>();

  const checkOpen = () => {
    if (closed) {
      throw new Error(
        `App ${name} is no longer active; its storage is closed.`,
      );
    }
  };
  const connect = () => {
    storageBackend ??= cloud
      ? cloudAppStorage(cloud, name)
      : localAppStorage(backend, name);
    return storageBackend;
  };
  const track = <T>(call: Promise<T>): Promise<T> => {
    pending.add(call);
    const forget = () => {
      pending.delete(call);
    };
    call.then(forget, forget);
    return call;
  };
  const inKeyOrder = <T>(
    scope: CanvasExtensionStorageScope,
    key: string,
    operation: (target: AppStorageBackend) => Promise<T>,
  ): Promise<T> => {
    checkOpen();
    const queueKey = `${scope}:${key}`;
    const result = track(
      (keyQueues.get(queueKey) ?? Promise.resolve()).then(() =>
        operation(connect()),
      ),
    );
    const settled = result.then(
      () => undefined,
      () => undefined,
    );
    keyQueues.set(queueKey, settled);
    void settled.then(() => {
      if (keyQueues.get(queueKey) === settled) keyQueues.delete(queueKey);
    });
    return result;
  };

  return {
    storage: {
      get: async <T = unknown>(
        key: string,
        options?: CanvasExtensionStorageOptions,
      ) => {
        const scope = storageScope(options);
        checkStorageKey(key);
        return (await inKeyOrder(scope, key, (target) =>
          target.get(scope, key),
        )) as T | null;
      },
      set: async (key, value, options) => {
        const scope = storageScope(options);
        checkStorageKey(key);
        const json = encodeStorageValue(value);
        await inKeyOrder(scope, key, (target) =>
          target.set(scope, key, value, json),
        );
      },
      delete: async (key, options) => {
        const scope = storageScope(options);
        checkStorageKey(key);
        await inKeyOrder(scope, key, (target) => target.delete(scope, key));
      },
      list: async (prefix = "", options) => {
        const scope = storageScope(options);
        checkStoragePrefix(prefix);
        checkOpen();
        return track(connect().list(scope, prefix));
      },
    },
    dispose: () => {
      if (closing) return;
      closing = true;
      const deadline = Date.now() + APP_STORAGE_CLOSE_GRACE_MS;
      void (async () => {
        // Wait a task past the last settled call too: a cleanup's save often
        // comes from a continuation of the cleanup or of an earlier call.
        do {
          await Promise.allSettled(pending);
          await new Promise((resolve) => {
            setTimeout(resolve, 0);
          });
        } while (pending.size > 0 && Date.now() < deadline);
        closed = true;
        storageBackend?.close();
      })();
    },
  };
}

async function mapUnsupported<T>(operation: () => Promise<T>): Promise<T> {
  try {
    return await operation();
  } catch (error) {
    if (isSdkHttpStatusError(error, 404)) {
      throw new CanvasExtensionsUnsupportedError("missing-api");
    }
    throw error;
  }
}

async function createAppBackendViewClient(
  name: string,
  backend: Backend,
): Promise<CanvasExtensionAppBackendViewClient | null> {
  const clientOptions = getAgentServerClientOptions({
    host: backend.host,
    apiKey: backend.apiKey,
    timeout: 60000,
  });
  const serverClient = new AgentServerClient(clientOptions);
  let info: AppBackendServerInfo;
  try {
    info = (await serverClient.server.getServerInfo()) as AppBackendServerInfo;
  } finally {
    serverClient.close();
  }
  const ingressUrl = info.app_backend_ingress_url
    ? parseHttpUrl(info.app_backend_ingress_url)
    : null;
  if (
    !Array.isArray(info.capabilities) ||
    !info.capabilities.includes(CANVAS_APP_BACKEND_BRIDGE_CAPABILITY) ||
    !ingressUrl
  ) {
    return null;
  }

  const sessionClient = new CanvasExtensionsClient({
    ...clientOptions,
    appBackendIngressUrl: ingressUrl.href,
  });
  let disposed = false;
  let hasSession = false;
  const revokeSession = async () => {
    if (!hasSession) return;
    try {
      await sessionClient.revokeAppBackendSession(name);
    } finally {
      hasSession = false;
    }
  };
  return {
    createSession: async (signal) => {
      if (disposed) throw new Error("Canvas App backend view is disposed");
      const session = await sessionClient.createAppBackendSession(name, signal);
      hasSession = true;
      const sessionUrl = parseHttpUrl(session.ingress_url);
      if (sessionUrl?.origin !== ingressUrl.origin) {
        await revokeSession();
        throw new Error("Canvas App backend session URL is invalid");
      }
      return {
        url: sessionUrl.href,
        expiresAt: session.expires_at,
        iframeSandbox: session.iframe_sandbox,
      };
    },
    revokeSession,
    dispose: () => {
      if (disposed) return;
      disposed = true;
      if (!hasSession) {
        sessionClient.close();
        return;
      }
      void revokeSession()
        .catch(() => undefined)
        .finally(() => sessionClient.close());
    },
  };
}

function installedExtensionPath(name: string): string {
  return `${CANVAS_EXTENSIONS_BASE_PATH}/installed/${encodeURIComponent(name)}`;
}

function joinLocalExtensionPath(source: string, repoPath: string): string {
  const separator = source.includes("\\") && !source.includes("/") ? "\\" : "/";
  const basePath = source.replace(/[\\/]+$/, "");
  const childPath = repoPath.replace(/^[\\/]+/, "");

  if (!childPath) return source;
  if (!basePath) return `${separator}${childPath}`;
  return `${basePath}${separator}${childPath}`;
}

function normalizeInstallRequest(
  request: InstallCanvasExtensionRequest,
): InstallCanvasExtensionRequest {
  const repoPath = request.repo_path?.trim();
  if (!repoPath || REMOTE_EXTENSION_SOURCE_PATTERN.test(request.source)) {
    return request;
  }

  return {
    ...request,
    source: joinLocalExtensionPath(request.source, repoPath),
    repo_path: null,
  };
}

export type CanvasAppBackendStatus = AgentServerCanvasBackendStatusResponse;

class CanvasExtensionsService {
  static async backendStatus(
    name: string,
    backend: Backend,
  ): Promise<CanvasAppBackendStatus> {
    const client = getClientForBackend(backend);
    const info = await client.server.getServerInfo();
    if (!info.capabilities?.includes("canvas_app_backend_secret_grants_v1")) {
      throw new CanvasExtensionsUnsupportedError("missing-api");
    }
    return mapUnsupported(() => client.canvasExtensions.getBackendStatus(name));
  }

  static async revokeBackendSecrets(
    name: string,
    backend: Backend,
  ): Promise<CanvasAppBackendStatus> {
    return mapUnsupported(() =>
      getClientForBackend(backend).canvasExtensions.revokeBackendSecrets(name),
    );
  }

  static async listInstalled(): Promise<InstalledCanvasExtensionInfo[]> {
    const cloud = getCloudAppsRequest(getActiveBackend().backend);
    if (cloud) {
      try {
        const response = await cloud<{
          canvas_extensions: InstalledCanvasExtensionInfo[];
        }>("GET", "/installed");
        return response.canvas_extensions ?? [];
      } catch (error) {
        // An instance can turn Apps on for some organizations only, and
        // refuses the list for the others.
        if (isSdkHttpStatusError(error, 403)) {
          throw new CanvasExtensionsUnsupportedError("org-not-enabled");
        }
        throw error;
      }
    }
    const client = getClient();
    const response = await mapUnsupported(() =>
      client.get<{ canvas_extensions: InstalledCanvasExtensionInfo[] }>(
        `${CANVAS_EXTENSIONS_BASE_PATH}/installed`,
      ),
    );
    return response.canvas_extensions ?? [];
  }

  static async install(
    request: InstallCanvasExtensionRequest,
  ): Promise<InstalledCanvasExtensionInfo> {
    const cloud = getCloudAppsRequest(getActiveBackend().backend);
    if (cloud) {
      // The backend clones the source before it answers.
      return cloud("POST", "/install", { body: request, timeoutSeconds: 120 });
    }
    const client = getClient();
    return mapUnsupported(() =>
      client.post<InstalledCanvasExtensionInfo>(
        `${CANVAS_EXTENSIONS_BASE_PATH}/install`,
        normalizeInstallRequest(request),
      ),
    );
  }

  static async setEnabled(
    name: string,
    enabled: boolean,
    consent?: { revision: string; secret_refs?: string[] },
    backend?: Backend,
  ): Promise<{ name: string; enabled: boolean }> {
    const cloud = getCloudAppsRequest(backend ?? getActiveBackend().backend);
    if (cloud) {
      return cloud("PATCH", `/installed/${encodeURIComponent(name)}`, {
        body: { enabled },
      });
    }
    const client = backend ? getClientForBackend(backend) : getClient();
    if (enabled && consent) {
      const info = await client.server.getServerInfo();
      if (
        !info.capabilities?.includes("canvas_app_backend_enable_lifecycle_v1")
      ) {
        throw new Error("Upgrade Agent Server to enable managed Apps safely.");
      }
    }
    return mapUnsupported(() =>
      client.canvasExtensions.setEnabled(name, enabled, consent),
    );
  }

  static async uninstall(name: string): Promise<{ message: string }> {
    const cloud = getCloudAppsRequest(getActiveBackend().backend);
    if (cloud) {
      return cloud("DELETE", `/installed/${encodeURIComponent(name)}`);
    }
    const client = getClient();
    return mapUnsupported(() =>
      client.delete<{ message: string }>(installedExtensionPath(name)),
    );
  }

  static async fetchBundle(name: string, backend?: Backend): Promise<string> {
    const cloud = getCloudAppsRequest(backend ?? getActiveBackend().backend);
    if (cloud) {
      // A bundle can carry a whole game engine: allow a slow connection more
      // than the default 30 s to download it.
      return cloud("GET", `/installed/${encodeURIComponent(name)}/bundle`, {
        timeoutSeconds: 120,
      });
    }
    const client = backend ? getClientForBackend(backend) : getClient();
    return mapUnsupported(() =>
      client.get<string>(`${installedExtensionPath(name)}/bundle`, {
        responseType: "text",
      }),
    );
  }

  static async createAppBackendViewClient(
    name: string,
    backend: Backend,
  ): Promise<CanvasExtensionAppBackendViewClient | null> {
    if (isNoBackend(backend) || backend.kind === "cloud") return null;
    return createAppBackendViewClient(name, backend);
  }

  static async fetchIcon(name: string): Promise<Blob> {
    const client = getClient();
    return mapUnsupported(() =>
      client.get<Blob>(`${installedExtensionPath(name)}/icon`, {
        responseType: "blob",
      }),
    );
  }

  /**
   * `host.storage` for one App, bound to the backend and organization it was
   * activated on. Dispose it with the activation.
   */
  static createAppStorage(
    name: string,
    backend: Backend,
    orgId: string | null,
  ): CanvasExtensionStorageHandle {
    return createAppStorage(name, backend, orgId);
  }

  static async requestAgentServer<T = unknown>(
    request: CanvasExtensionAgentServerRequest,
    backend?: Backend,
  ): Promise<T> {
    if (!request.path.startsWith("/") || request.path.startsWith("//")) {
      throw new Error(
        "Canvas Extension Agent Server requests must use a root-relative path.",
      );
    }
    const client = backend ? getClientForBackend(backend) : getClient();
    return client.request<T>({
      method: request.method ?? "GET",
      path: request.path,
      body: request.body,
      headers: request.headers,
    });
  }
}

export default CanvasExtensionsService;
