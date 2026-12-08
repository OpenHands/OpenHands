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
import { packTarGzip } from "#/utils/tar-gzip";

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
const getHome = vi.fn();
const downloadFile = vi.fn();
const uploadFile = vi.fn();
const downloadArchiveBuffer = vi.fn();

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
        files: { getHome, downloadFile, uploadFile, downloadArchiveBuffer },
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

function httpError(status: number) {
  return Object.assign(new Error(`HTTP ${status}`), {
    name: "HttpError",
    status,
  });
}

function jsonFile(value: unknown): ArrayBuffer {
  return new TextEncoder().encode(JSON.stringify(value)).buffer as ArrayBuffer;
}

describe("App storage on a cloud backend", () => {
  const storagePath =
    "/api/organizations/org-1/canvas-extensions/installed/demo-extension/storage";

  beforeEach(() => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  });

  function cloudStorage() {
    return CanvasExtensionsService.createAppStorage(
      extension.name,
      cloudBackend,
      "org-1",
    ).storage;
  }

  it("reads a key from the organization's App storage", async () => {
    // Arrange
    cloudRequest.mockResolvedValue({ value: { columns: 3 } });

    // Act
    const value = await cloudStorage().get("boards/main", { scope: "org" });

    // Assert
    expect(value).toEqual({ columns: 3 });
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "GET",
        path: `${storagePath}/boards/main?scope=org`,
        headers: { "X-Org-Id": "org-1" },
      }),
    );
    expect(AgentServerClient).not.toHaveBeenCalled();
  });

  it("reads an absent key as null", async () => {
    // Arrange
    cloudRequest.mockRejectedValue(httpError(404));

    // Act
    const value = await cloudStorage().get("missing");

    // Assert
    expect(value).toBeNull();
  });

  it("writes a value for the current user by default", async () => {
    // Arrange
    cloudRequest.mockResolvedValue({ key: "prefs" });

    // Act
    await cloudStorage().set("prefs", { theme: "dark" });

    // Assert
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "PUT",
        path: `${storagePath}/prefs?scope=user`,
        body: { value: { theme: "dark" } },
      }),
    );
  });

  it.each([
    ["a stored key", () => Promise.resolve({ key: "prefs" })],
    ["an absent key", () => Promise.reject(httpError(404))],
  ])("deletes %s", async (_label, response) => {
    // Arrange
    cloudRequest.mockImplementation(response);

    // Act
    await cloudStorage().delete("prefs");

    // Assert
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "DELETE",
        path: `${storagePath}/prefs?scope=user`,
      }),
    );
  });

  it.each([
    [undefined, `${storagePath}?scope=user`],
    ["boards/", `${storagePath}?scope=user&prefix=boards%2F`],
  ])("lists keys under prefix %s", async (prefix, path) => {
    // Arrange
    cloudRequest.mockResolvedValue({ keys: ["boards/main"] });

    // Act
    const keys = await cloudStorage().list(prefix);

    // Assert
    expect(keys).toEqual(["boards/main"]);
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({ method: "GET", path }),
    );
  });

  it("stays on the organization the App was activated for", async () => {
    // Arrange
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-2" });
    cloudRequest.mockResolvedValue({ keys: [] });

    // Act
    await cloudStorage().list();

    // Assert
    expect(cloudRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        path: `${storagePath}?scope=user`,
        headers: { "X-Org-Id": "org-1" },
      }),
    );
  });

  it("propagates other backend errors", async () => {
    // Arrange
    const error = httpError(413);
    cloudRequest.mockRejectedValue(error);

    // Act
    const write = cloudStorage().set("prefs", 1);

    // Assert
    await expect(write).rejects.toBe(error);
  });
});

describe("App storage on a local backend", () => {
  const appDir = "/home/me/.openhands/canvas-extensions/storage/demo-extension";

  beforeEach(() => {
    getHome.mockResolvedValue({ home: "/home/me/" });
    uploadFile.mockResolvedValue({ success: true });
  });

  function localAppStorage() {
    return CanvasExtensionsService.createAppStorage(
      extension.name,
      localBackend,
      null,
    );
  }

  it("writes each key as a JSON file under the App's scope directory", async () => {
    // Arrange
    const { storage } = localAppStorage();

    // Act
    await storage.set("boards/main", { columns: 3 }, { scope: "org" });

    // Assert
    expect(uploadFile).toHaveBeenCalledWith(
      expect.any(Blob),
      `${appDir}/org/boards/main.json`,
      "main.json",
    );
    const [file] = uploadFile.mock.calls[0] as [Blob];
    expect(await file.text()).toBe('{"columns":3}');
  });

  it("resolves the home directory once per host", async () => {
    // Arrange
    const { storage } = localAppStorage();
    downloadFile.mockResolvedValue(jsonFile(1));

    // Act
    await storage.set("a", 1);
    await storage.get("a");
    await storage.delete("a");

    // Assert
    expect(getHome).toHaveBeenCalledTimes(1);
    expect(downloadFile).toHaveBeenCalledWith(`${appDir}/user/a.json`);
  });

  it("reads a stored value back", async () => {
    // Arrange
    downloadFile.mockResolvedValue(jsonFile({ theme: "dark" }));

    // Act
    const value = await localAppStorage().storage.get("prefs");

    // Assert
    expect(value).toEqual({ theme: "dark" });
  });

  it.each([
    ["a missing file", () => Promise.reject(httpError(404))],
    ["a deleted key", () => Promise.resolve(new ArrayBuffer(0))],
  ])("reads %s as null", async (_label, response) => {
    // Arrange
    downloadFile.mockImplementation(response);

    // Act
    const value = await localAppStorage().storage.get("prefs");

    // Assert
    expect(value).toBeNull();
  });

  it("deletes a key by emptying its file, since the file API cannot delete", async () => {
    // Act
    await localAppStorage().storage.delete("prefs");

    // Assert
    expect(uploadFile).toHaveBeenCalledWith(
      expect.any(Blob),
      `${appDir}/user/prefs.json`,
      "prefs.json",
    );
    const [file] = uploadFile.mock.calls[0] as [Blob];
    expect(file.size).toBe(0);
  });

  it("lists the scope's stored keys from an archive of the App directory", async () => {
    // Arrange
    downloadArchiveBuffer.mockResolvedValue(
      (
        await packTarGzip([
          { name: "demo-extension/user/prefs.json", content: "1" },
          { name: "demo-extension/user/boards/main.json", content: "{}" },
          { name: "demo-extension/user/boards/old.json", content: "" },
          { name: "demo-extension/user/notes.txt", content: "x" },
          { name: "demo-extension/org/shared.json", content: "1" },
          { name: "demo-extension/archive_manifest.json", content: "{}" },
        ])
      ).buffer,
    );
    const { storage } = localAppStorage();

    // Act
    const all = await storage.list();
    const boards = await storage.list("boards/");

    // Assert
    expect(all).toEqual(["boards/main", "prefs"]);
    expect(boards).toEqual(["boards/main"]);
    expect(downloadArchiveBuffer).toHaveBeenCalledWith(appDir, {
      format: "tar.gz",
      useDefaultExcludes: false,
      exclude: ["org/*"],
    });
  });

  it("does not mistake a failed home lookup for a missing key", async () => {
    // Arrange
    const error = httpError(404);
    getHome.mockRejectedValue(error);

    // Act
    const read = localAppStorage().storage.get("prefs");

    // Assert
    await expect(read).rejects.toBe(error);
    expect(downloadFile).not.toHaveBeenCalled();
  });

  it("lists no keys before the App stored anything", async () => {
    // Arrange
    downloadArchiveBuffer.mockRejectedValue(httpError(404));

    // Act
    const keys = await localAppStorage().storage.list(undefined, {
      scope: "org",
    });

    // Assert
    expect(keys).toEqual([]);
  });

  it("propagates backend errors without poisoning later writes to the key", async () => {
    // Arrange
    const error = httpError(500);
    uploadFile.mockRejectedValueOnce(error);
    const { storage } = localAppStorage();

    // Act
    const failed = storage.set("prefs", 1);
    const next = storage.set("prefs", 2);

    // Assert
    await expect(failed).rejects.toBe(error);
    await expect(next).resolves.toBeUndefined();
    expect(uploadFile).toHaveBeenCalledTimes(2);
  });

  it("runs calls on one key in the order the App made them", async () => {
    // Arrange
    let finishFirstWrite!: () => void;
    uploadFile.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finishFirstWrite = () => resolve({ success: true });
        }),
    );
    const { storage } = localAppStorage();
    const writtenPaths = () =>
      uploadFile.mock.calls.map(([, path]) => String(path).split("/").pop());

    // Act
    const first = storage.set("board", 1);
    const second = storage.set("board", 2);
    await storage.set("other", 3);

    // Assert
    expect(writtenPaths()).toEqual(["board.json", "other.json"]);
    finishFirstWrite();
    await Promise.all([first, second]);
    expect(writtenPaths()).toEqual(["board.json", "other.json", "board.json"]);
    const [secondFile] = uploadFile.mock.calls[2] as [Blob];
    expect(await secondFile.text()).toBe("2");
  });

  it("finishes calls made before the App is deactivated and rejects later ones", async () => {
    // Arrange
    let finishFirstWrite!: () => void;
    uploadFile.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finishFirstWrite = () => resolve({ success: true });
        }),
    );
    const { storage, dispose } = localAppStorage();
    const first = storage.set("board", 1);
    const queued = storage.set("board", 2);
    await vi.waitFor(() => expect(uploadFile).toHaveBeenCalledTimes(1));
    const client = vi.mocked(AgentServerClient).mock.results.at(-1)
      ?.value as AgentServerClient;

    // Act
    dispose();
    finishFirstWrite();

    // Assert
    await expect(first).resolves.toBeUndefined();
    await expect(queued).resolves.toBeUndefined();
    await vi.waitFor(() => expect(client.close).toHaveBeenCalledTimes(1));
    await expect(storage.get("board")).rejects.toThrow("no longer active");
    await expect(storage.list()).rejects.toThrow("no longer active");
    expect(uploadFile).toHaveBeenCalledTimes(2);
    expect(downloadFile).not.toHaveBeenCalled();
  });

  it("accepts the calls an App makes while it is deactivated, as a final save does", async () => {
    // Arrange
    downloadFile.mockResolvedValue(new ArrayBuffer(0));
    const { storage, dispose } = localAppStorage();
    const earlier = storage.get("board");

    // Act
    dispose();
    const flushed = Promise.resolve().then(() => storage.set("board", 1));
    const chained = earlier.then(() => storage.set("other", 2));

    // Assert
    await expect(flushed).resolves.toBeUndefined();
    await expect(chained).resolves.toBeUndefined();
    expect(uploadFile).toHaveBeenCalledTimes(2);
  });

  it("closes the backend only once the calls made before deactivation finish", async () => {
    // Arrange
    let finishWrite!: () => void;
    uploadFile.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          finishWrite = () => resolve({ success: true });
        }),
    );
    const { storage, dispose } = localAppStorage();
    const write = storage.set("board", 1);
    await vi.waitFor(() => expect(uploadFile).toHaveBeenCalledTimes(1));
    const client = vi.mocked(AgentServerClient).mock.results.at(-1)
      ?.value as AgentServerClient;

    // Act
    dispose();

    // Assert
    expect(client.close).not.toHaveBeenCalled();
    finishWrite();
    await write;
    await vi.waitFor(() => expect(client.close).toHaveBeenCalledTimes(1));
  });
});

describe("App storage validation", () => {
  const backends = [
    ["local", localBackend, null],
    ["cloud", cloudBackend, "org-1"],
  ] as const;

  function expectNoRequest() {
    expect(AgentServerClient).not.toHaveBeenCalled();
    expect(cloudRequest).not.toHaveBeenCalled();
  }

  describe.each(backends)("on a %s backend", (_kind, backend, orgId) => {
    const storage = () =>
      CanvasExtensionsService.createAppStorage(extension.name, backend, orgId)
        .storage;

    it.each([
      "",
      "..",
      "boards/../secrets",
      "./prefs",
      "/prefs",
      "prefs/",
      "boards//main",
      "has space",
      "ünïcode",
      "a".repeat(257),
      "a".repeat(251),
      `b/${"a".repeat(251)}`,
      "a.json/b",
    ])("rejects the key %j before any request", async (key) => {
      // Act
      const results = [
        storage().get(key),
        storage().set(key, 1),
        storage().delete(key),
      ];

      // Assert
      for (const result of results) {
        await expect(result).rejects.toThrow("App storage key");
      }
      expectNoRequest();
    });

    it("rejects an unknown scope before any request", async () => {
      // Act
      const read = storage().get("prefs", { scope: "team" as "org" });
      const listing = storage().list("", { scope: "team" as "org" });

      // Assert
      await expect(read).rejects.toThrow('scope must be "user" or "org"');
      await expect(listing).rejects.toThrow('scope must be "user" or "org"');
      expectNoRequest();
    });

    it("rejects a prefix with characters no key can hold", async () => {
      // Act
      const listing = storage().list("has space");

      // Assert
      await expect(listing).rejects.toThrow("App storage prefix");
      expectNoRequest();
    });

    it.each([
      ["larger than 1 MiB once JSON-encoded", "x".repeat(1024 * 1024 - 1)],
      ["undefined", undefined],
      ["not JSON", 1n],
    ])(
      "rejects a value that is %s before any request",
      async (_label, value) => {
        // Act
        const write = storage().set("prefs", value);

        // Assert
        await expect(write).rejects.toThrow("App storage values must");
        expectNoRequest();
      },
    );
  });

  it.each(["a".repeat(250), `${"a".repeat(250)}/bcdef`, "a.json", "a/b.json"])(
    "accepts the key %j, whose segments fit a file name",
    async (key) => {
      // Arrange
      getHome.mockResolvedValue({ home: "/home/me" });
      uploadFile.mockResolvedValue({ success: true });

      // Act
      const write = CanvasExtensionsService.createAppStorage(
        extension.name,
        localBackend,
        null,
      ).storage.set(key, 1);

      // Assert
      await expect(write).resolves.toBeUndefined();
    },
  );

  it("accepts a value of exactly 1 MiB once JSON-encoded", async () => {
    // Arrange
    getHome.mockResolvedValue({ home: "/home/me" });
    uploadFile.mockResolvedValue({ success: true });
    const value = "x".repeat(1024 * 1024 - 2);

    // Act
    const write = CanvasExtensionsService.createAppStorage(
      extension.name,
      localBackend,
      null,
    ).storage.set("prefs", value);

    // Assert
    await expect(write).resolves.toBeUndefined();
  });
});
