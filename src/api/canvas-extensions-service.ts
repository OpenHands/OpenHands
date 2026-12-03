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
  InstallCanvasExtensionRequest,
  InstalledCanvasExtensionInfo,
} from "#/types/canvas-extension";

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
 * or from nowhere: a cloud backend with no organization selected.
 */
function getCloudAppsRequest(backend: Backend) {
  if (isNoBackend(backend) || backend.kind !== "cloud") return null;
  const orgId = activeOrgForBackend(backend);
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
