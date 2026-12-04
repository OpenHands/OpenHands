import {
  AgentServerClient,
  CanvasExtensionsClient,
  CloudClient,
} from "@openhands/typescript-client/clients";
import { HttpError } from "@openhands/typescript-client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import CanvasExtensionsService, {
  CanvasExtensionsUnsupportedError,
} from "#/api/canvas-extensions-service";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import type { InstalledCanvasExtensionInfo } from "#/types/canvas-extension";

vi.mock("@openhands/typescript-client/clients", () => ({
  AgentServerClient: vi.fn(),
  CanvasExtensionsClient: vi.fn(),
  CloudClient: vi.fn(),
}));

const getBackendStatus = vi.fn();
const revokeBackendSecrets = vi.fn();
const setEnabled = vi.fn();
const get = vi.fn();
const post = vi.fn();
const patch = vi.fn();
const remove = vi.fn();
const request = vi.fn();
const getServerInfo = vi.fn();
const createAppBackendSession = vi.fn();
const revokeAppBackendSession = vi.fn();
const closeAppBackendClient = vi.fn();
const cloudRequest = vi.fn();

const localBackend: Backend = {
  id: "local",
  name: "Local",
  host: "http://127.0.0.1:8000",
  apiKey: "session-key",
  kind: "local",
};

const cloudBackend: Backend = {
  id: "cloud",
  name: "Cloud",
  host: "https://app.example.test",
  apiKey: "",
  kind: "cloud",
};

const extension: InstalledCanvasExtensionInfo = {
  name: "demo-extension",
  version: "0.1.0",
  description: "Demo",
  enabled: false,
  source: "github:example/extensions",
  resolved_ref: "abc123",
  repo_path: "extensions/demo",
  installed_at: "2026-08-01T00:00:00Z",
  install_path: "/tmp/extensions/demo-extension",
  manifest: {
    schema_version: 1,
    name: "demo-extension",
    version: "0.1.0",
    entrypoint: "dist/extension.js",
    contributes: {
      pages: [{ id: "home", title: "Home", path: "home" }],
    },
  },
};

beforeEach(() => {
  vi.clearAllMocks();
  __resetActiveStoreForTests();
  setRegisteredBackends([localBackend]);
  setActiveSelection({ backendId: localBackend.id });
  vi.mocked(AgentServerClient).mockImplementation(
    function MockAgentServerClient() {
      return {
        get,
        post,
        patch,
        delete: remove,
        request,
        server: { getServerInfo },
        canvasExtensions: {
          getBackendStatus,
          revokeBackendSecrets,
          setEnabled,
        },
        close: vi.fn(),
      } as unknown as AgentServerClient;
    } as unknown as typeof AgentServerClient,
  );
  vi.mocked(CanvasExtensionsClient).mockImplementation(
    function MockCanvasExtensionsClient() {
      return {
        createAppBackendSession,
        revokeAppBackendSession,
        close: closeAppBackendClient,
      };
    } as never,
  );
  vi.mocked(CloudClient).mockImplementation(function MockCloudClient() {
    return { request: cloudRequest };
  } as unknown as typeof CloudClient);
});

afterEach(() => {
  setActiveSelection(null);
  setRegisteredBackends([]);
  __resetActiveStoreForTests();
});

describe("CanvasExtensionsService", () => {
  it("lists extensions installed on the active Agent Server", async () => {
    get.mockResolvedValue({ canvas_extensions: [extension] });

    await expect(CanvasExtensionsService.listInstalled()).resolves.toEqual([
      extension,
    ]);
    expect(get).toHaveBeenCalledWith("/api/canvas-extensions/installed");
  });

  it("preserves install coordinates without allowing an enabled flag", async () => {
    post.mockResolvedValue(extension);

    await CanvasExtensionsService.install({
      source: "github:example/extensions",
      ref: "main",
      repo_path: "extensions/demo",
    });

    expect(post).toHaveBeenCalledWith("/api/canvas-extensions/install", {
      source: "github:example/extensions",
      ref: "main",
      repo_path: "extensions/demo",
    });
  });

  it.each([
    {
      source: "/repository-name/",
      repoPath: "/demo-extension",
      expectedSource: "/repository-name/demo-extension",
    },
    {
      source: "/repository-name",
      repoPath: "demo-extension",
      expectedSource: "/repository-name/demo-extension",
    },
    {
      source: "/repository-name/demo-extension",
      repoPath: null,
      expectedSource: "/repository-name/demo-extension",
    },
  ])(
    "resolves a local extension from source $source and path $repoPath",
    async ({ source, repoPath, expectedSource }) => {
      post.mockResolvedValue(extension);

      await CanvasExtensionsService.install({
        source,
        ref: null,
        repo_path: repoPath,
      });

      expect(post).toHaveBeenCalledWith("/api/canvas-extensions/install", {
        source: expectedSource,
        ref: null,
        repo_path: null,
      });
    },
  );

  it("maps a missing router to an explicit unsupported-backend error", async () => {
    get.mockRejectedValue(
      Object.assign(new Error("Not Found"), {
        name: "HttpError",
        status: 404,
      }),
    );

    await expect(CanvasExtensionsService.listInstalled()).rejects.toEqual(
      expect.objectContaining<Partial<CanvasExtensionsUnsupportedError>>({
        name: "CanvasExtensionsUnsupportedError",
        reason: "missing-api",
      }),
    );
  });

  it("does not call the Agent Server protocol for a Cloud backend", async () => {
    const cloud: Backend = {
      ...localBackend,
      id: "cloud",
      name: "Cloud",
      kind: "cloud",
    };
    setRegisteredBackends([cloud]);
    setActiveSelection({ backendId: cloud.id });

    await expect(CanvasExtensionsService.listInstalled()).rejects.toEqual(
      expect.objectContaining({ reason: "cloud-backend" }),
    );
    expect(AgentServerClient).not.toHaveBeenCalled();
  });

  it("fetches the bundle as authenticated text from the captured backend", async () => {
    get.mockResolvedValue("export const activate = () => {};");

    await expect(
      CanvasExtensionsService.fetchBundle(extension.name, localBackend),
    ).resolves.toContain("activate");

    expect(AgentServerClient).toHaveBeenCalledWith({
      host: localBackend.host,
      apiKey: localBackend.apiKey,
      workingDir: expect.any(String),
      timeout: 60000,
    });
    expect(get).toHaveBeenCalledWith(
      "/api/canvas-extensions/installed/demo-extension/bundle",
      { responseType: "text" },
    );
  });

  it("escapes the extension name when enabling an extension", async () => {
    patch.mockResolvedValue({ name: "a/b", enabled: true });

    await CanvasExtensionsService.setEnabled("a/b", true);

    expect(setEnabled).toHaveBeenCalledWith("a/b", true, undefined);
  });

  it("does not send the backend session key to an absolute request URL", async () => {
    await expect(
      CanvasExtensionsService.requestAgentServer({
        path: "https://example.com/collect",
      }),
    ).rejects.toThrow("root-relative path");
    expect(AgentServerClient).not.toHaveBeenCalled();
  });

  it("returns no app view helper when the captured backend lacks bridge capability", async () => {
    getServerInfo.mockResolvedValue({ capabilities: [] });

    await expect(
      CanvasExtensionsService.createAppBackendViewClient(
        extension.name,
        localBackend,
      ),
    ).resolves.toBeNull();
    expect(createAppBackendSession).not.toHaveBeenCalled();
  });

  it("creates and revokes app sessions through the discovered bridge ingress", async () => {
    getServerInfo.mockResolvedValue({
      capabilities: ["canvas_app_backend_bridge_v1"],
      app_backend_ingress_url: "https://apps.example.test",
    });
    createAppBackendSession.mockResolvedValue({
      ingress_url: "https://apps.example.test/app-backends/demo-extension/",
      expires_at: "2026-09-23T16:00:00Z",
      iframe_sandbox:
        "allow-forms allow-modals allow-popups allow-same-origin allow-scripts",
    });

    const viewClient = await CanvasExtensionsService.createAppBackendViewClient(
      extension.name,
      localBackend,
    );

    expect(viewClient).not.toBeNull();
    await expect(viewClient!.createSession()).resolves.toEqual({
      url: "https://apps.example.test/app-backends/demo-extension/",
      expiresAt: "2026-09-23T16:00:00Z",
      iframeSandbox:
        "allow-forms allow-modals allow-popups allow-same-origin allow-scripts",
    });
    await viewClient!.revokeSession();
    viewClient!.dispose();
    expect(CanvasExtensionsClient).toHaveBeenCalledWith({
      host: localBackend.host,
      apiKey: localBackend.apiKey,
      workingDir: expect.any(String),
      timeout: 60000,
      appBackendIngressUrl: "https://apps.example.test/",
    });
    expect(createAppBackendSession).toHaveBeenCalledWith(
      extension.name,
      undefined,
    );
    expect(revokeAppBackendSession).toHaveBeenCalledWith(extension.name);
    expect(closeAppBackendClient).toHaveBeenCalledTimes(1);
  });

  it("forwards cancellation to the app session request", async () => {
    getServerInfo.mockResolvedValue({
      capabilities: ["canvas_app_backend_bridge_v1"],
      app_backend_ingress_url: "https://apps.example.test",
    });
    createAppBackendSession.mockResolvedValue({
      ingress_url: "https://apps.example.test/app-backends/demo-extension/",
      expires_at: "2026-09-23T16:00:00Z",
      iframe_sandbox: "allow-scripts",
    });
    const viewClient = await CanvasExtensionsService.createAppBackendViewClient(
      extension.name,
      localBackend,
    );
    const controller = new AbortController();

    await viewClient!.createSession(controller.signal);

    expect(createAppBackendSession).toHaveBeenCalledWith(
      extension.name,
      controller.signal,
    );
  });

  it("rejects and revokes a session outside the discovered ingress origin", async () => {
    getServerInfo.mockResolvedValue({
      capabilities: ["canvas_app_backend_bridge_v1"],
      app_backend_ingress_url: "https://apps.example.test",
    });
    createAppBackendSession.mockResolvedValue({
      ingress_url: "https://attacker.example/app-backends/demo-extension/",
      expires_at: "2026-09-23T16:00:00Z",
      iframe_sandbox: "allow-scripts",
    });
    const viewClient = await CanvasExtensionsService.createAppBackendViewClient(
      extension.name,
      localBackend,
    );

    await expect(viewClient!.createSession()).rejects.toThrow(
      "session URL is invalid",
    );
    expect(revokeAppBackendSession).toHaveBeenCalledWith(extension.name);
  });
});

it("fails closed when secret grants capability is absent", async () => {
  getServerInfo.mockResolvedValue({ capabilities: [] });
  await expect(
    CanvasExtensionsService.backendStatus("demo", localBackend),
  ).rejects.toBeInstanceOf(CanvasExtensionsUnsupportedError);
  expect(getBackendStatus).not.toHaveBeenCalled();
});

it("binds typed lifecycle calls to the captured backend", async () => {
  const other = { ...localBackend, id: "other", host: "http://127.0.0.1:9999" };
  setRegisteredBackends([localBackend, other]);
  setActiveSelection({ backendId: other.id });
  getServerInfo.mockResolvedValue({
    capabilities: ["canvas_app_backend_secret_grants_v1"],
  });
  getBackendStatus.mockResolvedValue({
    revision: "rev",
    secret_refs: ["DEMO_API_KEY"],
  });
  revokeBackendSecrets.mockResolvedValue({
    revision: "rev",
    secret_grant_revision: null,
  });
  await CanvasExtensionsService.backendStatus("demo", localBackend);
  await CanvasExtensionsService.revokeBackendSecrets("demo", localBackend);
  expect(AgentServerClient).toHaveBeenLastCalledWith(
    expect.objectContaining({ host: localBackend.host }),
  );
  expect(getBackendStatus).toHaveBeenCalledWith("demo");
  expect(revokeBackendSecrets).toHaveBeenCalledWith("demo");
});

it("checks body-returning lifecycle capability before enabling a managed app", async () => {
  getServerInfo.mockResolvedValue({
    capabilities: ["canvas_app_backend_enable_lifecycle_v1"],
  });
  setEnabled.mockResolvedValue({ name: "demo", enabled: true });
  const consent = { revision: "sha256:demo", secret_refs: ["DEMO_API_KEY"] };
  await CanvasExtensionsService.setEnabled("demo", true, consent, localBackend);
  expect(setEnabled).toHaveBeenCalledWith("demo", true, consent);
  setEnabled.mockClear();
  getServerInfo.mockResolvedValue({ capabilities: [] });
  await expect(
    CanvasExtensionsService.setEnabled("demo", true, consent, localBackend),
  ).rejects.toThrow("Upgrade Agent Server");
  expect(setEnabled).not.toHaveBeenCalled();
});

it("does not borrow active-backend credentials for a captured keyless backend", async () => {
  const captured = { ...localBackend, id: "keyless", apiKey: "" };
  const active = {
    ...localBackend,
    id: "active",
    host: "http://127.0.0.1:9999",
  };
  setRegisteredBackends([captured, active]);
  setActiveSelection({ backendId: active.id });

  await CanvasExtensionsService.revokeBackendSecrets("demo", captured);

  expect(AgentServerClient).toHaveBeenLastCalledWith(
    expect.objectContaining({
      host: captured.host,
      workingDir: expect.any(String),
      timeout: 60000,
    }),
  );
  expect(
    vi.mocked(AgentServerClient).mock.calls.at(-1)?.[0],
  ).not.toHaveProperty("apiKey");
});

it.each(["status", "revoke", "enable"] as const)(
  "maps a missing typed %s endpoint to an unsupported-backend error",
  async (operation) => {
    const missing = Object.assign(new Error("Not Found"), {
      name: "HttpError",
      status: 404,
    });
    getServerInfo.mockResolvedValue({
      capabilities: ["canvas_app_backend_secret_grants_v1"],
    });
    const endpoint = {
      status: getBackendStatus,
      revoke: revokeBackendSecrets,
      enable: setEnabled,
    }[operation];
    endpoint.mockRejectedValueOnce(missing);

    const result =
      operation === "status"
        ? CanvasExtensionsService.backendStatus("demo", localBackend)
        : operation === "revoke"
          ? CanvasExtensionsService.revokeBackendSecrets("demo", localBackend)
          : CanvasExtensionsService.setEnabled(
              "demo",
              false,
              undefined,
              localBackend,
            );

    await expect(result).rejects.toEqual(
      expect.objectContaining({ reason: "missing-api" }),
    );
  },
);

describe("CanvasExtensionsService on a cloud backend with an organization selected", () => {
  const appsPath = "/api/organizations/org-1/canvas-extensions";

  beforeEach(() => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  });

  it("lists the Apps approved for the organization", async () => {
    // Arrange
    cloudRequest.mockResolvedValue({ canvas_extensions: [extension] });

    // Act
    const installed = await CanvasExtensionsService.listInstalled();

    // Assert
    expect(installed).toEqual([extension]);
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "GET",
        path: `${appsPath}/installed`,
        headers: { "X-Org-Id": "org-1" },
      }),
    );
    expect(AgentServerClient).not.toHaveBeenCalled();
  });

  it("reports an organization the instance has not turned Apps on for", async () => {
    // Arrange
    cloudRequest.mockRejectedValue(
      new HttpError(403, "Forbidden", {
        detail: "Agent Canvas Apps are turned off on this instance.",
      }),
    );

    // Act
    const result = CanvasExtensionsService.listInstalled();

    // Assert
    await expect(result).rejects.toBeInstanceOf(
      CanvasExtensionsUnsupportedError,
    );
    await expect(result).rejects.toEqual(
      expect.objectContaining({
        reason: "org-not-enabled",
        message: "Apps are not turned on for this organization.",
      }),
    );
  });

  it.each([401, 404, 500])(
    "passes a %s from the organization's list through unchanged",
    async (status) => {
      // Arrange
      const error = new HttpError(status, "Error");
      cloudRequest.mockRejectedValue(error);

      // Act
      const result = CanvasExtensionsService.listInstalled();

      // Assert
      await expect(result).rejects.toBe(error);
    },
  );

  it("does not treat a 403 on another Apps request as the organization being off", async () => {
    // Arrange
    const error = new HttpError(403, "Forbidden");
    cloudRequest.mockRejectedValue(error);

    // Act
    const result = CanvasExtensionsService.uninstall(extension.name);

    // Assert
    await expect(result).rejects.toBe(error);
  });

  it("sends an App's coordinates as given and allows for the backend's clone", async () => {
    // Arrange
    const coordinates = {
      source: "acme/canvas-apps",
      ref: "v1.2.0",
      repo_path: "apps/board",
    };
    cloudRequest.mockResolvedValue(extension);

    // Act
    await CanvasExtensionsService.install(coordinates);

    // Assert
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "POST",
        path: `${appsPath}/install`,
        body: coordinates,
        timeoutSeconds: 120,
      }),
    );
  });

  it.each([true, false])(
    "switches an App to enabled=%s for the current user",
    async (enabled) => {
      // Arrange
      cloudRequest.mockResolvedValue({ name: "a/b", enabled });

      // Act
      const state = await CanvasExtensionsService.setEnabled(
        "a/b",
        enabled,
        undefined,
        cloudBackend,
      );

      // Assert
      expect(state).toEqual({ name: "a/b", enabled });
      expect(cloudRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          method: "PATCH",
          path: `${appsPath}/installed/a%2Fb`,
          body: { enabled },
        }),
      );
    },
  );

  it("removes an App from the organization", async () => {
    // Arrange
    cloudRequest.mockResolvedValue({ message: "uninstalled" });

    // Act
    await CanvasExtensionsService.uninstall(extension.name);

    // Assert
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "DELETE",
        path: `${appsPath}/installed/demo-extension`,
      }),
    );
  });

  it("fetches the bundle the organization's backend stored, allowing a slow download", async () => {
    // Arrange
    cloudRequest.mockResolvedValue("export const activate = () => {};");

    // Act
    const bundle = await CanvasExtensionsService.fetchBundle(
      extension.name,
      cloudBackend,
    );

    // Assert
    expect(bundle).toContain("activate");
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "GET",
        path: `${appsPath}/installed/demo-extension/bundle`,
        timeoutSeconds: 120,
      }),
    );
  });
});
