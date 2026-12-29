import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HttpError } from "@openhands/typescript-client";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import type { Automation, AutomationSpec } from "#/types/automation";
import type {
  MetricCardRead,
  ScalarMetricCardReadRequest,
} from "#/types/factory-cards";
import type { GitSyncStatus } from "#/types/git-sync";
import { AutomationImportRunBudgetError } from "#/utils/automation-export";
import { bytesToBase64 } from "#/utils/base64";
import AutomationService from "./automation-service.api";

const {
  localAxios,
  callCloudProxy,
  callCloudProxyStream,
  clearPendingLocalTelemetryRevocation,
  getTelemetryConsent,
  getTelemetryDistinctId,
  getTelemetryDistinctIdForConsentSync,
} = vi.hoisted(() => ({
  localAxios: {
    interceptors: { request: { use: vi.fn() } },
    get: vi.fn(),
    post: vi.fn(),
    put: vi.fn(),
    patch: vi.fn(),
    delete: vi.fn(),
  },
  callCloudProxy: vi.fn(),
  callCloudProxyStream: vi.fn(),
  clearPendingLocalTelemetryRevocation: vi.fn(),
  getTelemetryConsent: vi.fn(),
  getTelemetryDistinctId: vi.fn(),
  getTelemetryDistinctIdForConsentSync: vi.fn(),
}));

vi.mock("axios", () => ({
  default: {
    create: () => localAxios,
    post: vi.fn(),
  },
}));

vi.mock("#/api/cloud/proxy", () => ({
  callCloudProxy,
  callCloudProxyStream,
}));

vi.mock("#/services/telemetry", () => ({
  clearPendingLocalTelemetryRevocation,
  getTelemetryConsent,
  getTelemetryDistinctId,
  getTelemetryDistinctIdForConsentSync,
}));

const localBackend: Backend = {
  id: "local-test",
  name: "Local test backend",
  host: "http://localhost:3000",
  apiKey: "test-session-key",
  kind: "local",
};

const cloudBackend: Backend = {
  id: "cloud-test",
  name: "Cloud test backend",
  host: "https://app.example.test",
  apiKey: "cloud-api-key",
  kind: "cloud",
};

const spec: AutomationSpec = {
  name: "Imported review",
  prompt: "Review open pull requests.",
  trigger: {
    type: "cron",
    schedule: "0 9 * * *",
    schedule_human: "Daily at 09:00",
  },
  enabled: true,
  repository: "openhands/agent-canvas",
  branch: "main",
  plugins: ["github:openhands/extensions"],
  model: "fast",
  timezone: "America/Los_Angeles",
};

const createdAutomation: Automation = {
  id: "created-automation",
  name: spec.name,
  prompt: spec.prompt,
  trigger: { type: "cron", schedule: spec.trigger.schedule },
  enabled: true,
  model: spec.model,
  created_at: "2026-07-10T00:00:00Z",
  updated_at: "2026-07-10T00:00:00Z",
};

describe("AutomationService.getSdkVersion", () => {
  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("fetches the local automation SDK version from the automation sidecar", async () => {
    localAxios.get.mockResolvedValueOnce({ data: { sdk_version: "1.36.1" } });

    await expect(AutomationService.getSdkVersion()).resolves.toBe("1.36.1");

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/sdk-version",
      expect.objectContaining({
        baseURL: localBackend.host,
        headers: expect.objectContaining({
          "X-Session-API-Key": localBackend.apiKey,
        }),
        timeout: 5000,
      }),
    );
  });

  it("fetches the cloud automation SDK version through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    callCloudProxy.mockResolvedValueOnce({ sdk_version: "1.36.2" });

    await expect(AutomationService.getSdkVersion()).resolves.toBe("1.36.2");

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "GET",
        path: "/api/automation/sdk-version",
        headers: expect.objectContaining({ "X-Org-Id": "org-1" }),
        orgId: "org-1",
        timeoutSeconds: 5,
      }),
    );
  });

  it("returns null when the SDK version endpoint is unavailable", async () => {
    localAxios.get.mockRejectedValueOnce(new Error("not running"));

    await expect(AutomationService.getSdkVersion()).resolves.toBeNull();
  });
});

describe("AutomationService.getVersionInfo", () => {
  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("returns the running automation and SDK package versions locally", async () => {
    localAxios.get.mockResolvedValueOnce({
      data: { package_version: "1.32.1", sdk_version: "1.62.0" },
    });

    await expect(AutomationService.getVersionInfo()).resolves.toEqual({
      packageVersion: "1.32.1",
      sdkVersion: "1.62.0",
    });

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/server_info",
      expect.objectContaining({
        baseURL: localBackend.host,
        headers: expect.objectContaining({
          "X-Session-API-Key": localBackend.apiKey,
        }),
        timeout: 5000,
      }),
    );
  });

  it("uses the backend captured by the request when local selection changes", async () => {
    const capturedBackend = {
      ...localBackend,
      id: "local-a",
      host: "http://local-a",
      apiKey: "key-a",
    };
    const switchedBackend = {
      ...localBackend,
      id: "local-b",
      host: "http://local-b",
      apiKey: "key-b",
    };
    setRegisteredBackends([capturedBackend, switchedBackend]);
    setActiveSelection({ backendId: capturedBackend.id });
    localAxios.get.mockResolvedValueOnce({
      data: { package_version: "1.32.1", sdk_version: "1.62.0" },
    });

    const request = AutomationService.getVersionInfo({
      backend: capturedBackend,
      orgId: null,
    });
    setActiveSelection({ backendId: switchedBackend.id });
    await request;

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/server_info",
      expect.objectContaining({
        baseURL: capturedBackend.host,
        headers: expect.objectContaining({
          "X-Session-API-Key": capturedBackend.apiKey,
        }),
      }),
    );
  });

  it("fetches Cloud automation versions through the scoped Cloud API", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    const capturedActive = { backend: cloudBackend, orgId: "org-1" };
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-2" });
    callCloudProxy.mockResolvedValueOnce({
      package_version: "1.33.0",
      sdk_version: "1.62.0",
    });

    await expect(
      AutomationService.getVersionInfo(capturedActive),
    ).resolves.toEqual({
      packageVersion: "1.33.0",
      sdkVersion: "1.62.0",
    });

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "GET",
        path: "/api/automation/server_info",
        headers: expect.objectContaining({ "X-Org-Id": "org-1" }),
        orgId: "org-1",
        timeoutSeconds: 5,
      }),
    );
  });

  it("returns null when the server-info endpoint is unavailable", async () => {
    localAxios.get.mockRejectedValueOnce(new Error("not running"));

    await expect(AutomationService.getVersionInfo()).resolves.toBeNull();
  });

  it("reads the SDK version from older automation services without server info", async () => {
    localAxios.get.mockRejectedValueOnce(
      Object.assign(new Error("not found"), { response: { status: 404 } }),
    );
    localAxios.get.mockResolvedValueOnce({
      data: { sdk_version: "1.36.1" },
    });

    await expect(AutomationService.getVersionInfo()).resolves.toEqual({
      packageVersion: null,
      sdkVersion: "1.36.1",
    });

    expect(localAxios.get).toHaveBeenNthCalledWith(
      2,
      "/api/automation/sdk-version",
      expect.objectContaining({ baseURL: localBackend.host }),
    );
  });

  it("keeps the legacy Cloud SDK fallback pinned to the captured organization", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    const capturedActive = { backend: cloudBackend, orgId: "org-1" };
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-2" });
    callCloudProxy
      .mockRejectedValueOnce(new HttpError(404, "Not Found"))
      .mockResolvedValueOnce({ sdk_version: "1.36.2" });

    await expect(
      AutomationService.getVersionInfo(capturedActive),
    ).resolves.toEqual({ packageVersion: null, sdkVersion: "1.36.2" });

    expect(callCloudProxy).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        path: "/api/automation/server_info",
        headers: expect.objectContaining({ "X-Org-Id": "org-1" }),
        orgId: "org-1",
      }),
    );
    expect(callCloudProxy).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        path: "/api/automation/sdk-version",
        headers: expect.objectContaining({ "X-Org-Id": "org-1" }),
        orgId: "org-1",
      }),
    );
  });

  it("does not report unknown version sentinels as installed packages", async () => {
    localAxios.get.mockResolvedValueOnce({
      data: { package_version: "unknown", sdk_version: "unknown" },
    });

    await expect(AutomationService.getVersionInfo()).resolves.toBeNull();
  });
});

describe("AutomationService.syncTelemetryConsent", () => {
  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
    getTelemetryConsent.mockReturnValue("pending");
    getTelemetryDistinctIdForConsentSync.mockResolvedValue("ph-fe-sync");
    localAxios.post.mockResolvedValue({ data: { consent_granted: true } });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("posts local telemetry consent with the frontend PostHog distinct ID", async () => {
    await AutomationService.syncTelemetryConsent("granted");

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/telemetry/consent",
      {
        consent_granted: true,
        frontend_distinct_id: "ph-fe-sync",
      },
      { timeout: 5000 },
    );
  });

  it("uses the current telemetry consent when no explicit value is supplied", async () => {
    getTelemetryConsent.mockReturnValue("denied");

    await AutomationService.syncTelemetryConsent();

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/telemetry/consent",
      {
        consent_granted: false,
        frontend_distinct_id: "ph-fe-sync",
      },
      { timeout: 5000 },
    );
    expect(clearPendingLocalTelemetryRevocation).toHaveBeenCalledWith(
      "ph-fe-sync",
    );
  });

  it("keeps a pending local revocation when consent sync fails", async () => {
    localAxios.post.mockRejectedValueOnce(new Error("automation unavailable"));

    await expect(
      AutomationService.syncTelemetryConsent("denied"),
    ).rejects.toThrow("automation unavailable");

    expect(clearPendingLocalTelemetryRevocation).not.toHaveBeenCalled();
  });

  it("skips cloud backends because cloud consent is handled by auth", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });

    await AutomationService.syncTelemetryConsent("granted");

    expect(localAxios.post).not.toHaveBeenCalled();
  });
});

describe("AutomationService.createAutomation", () => {
  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
    localAxios.post.mockResolvedValue({ data: createdAutomation });
    localAxios.patch.mockImplementation(
      async (_path: string, body: Partial<Automation>) => ({
        data: { ...createdAutomation, ...body },
      }),
    );
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("creates plugin automations through the preset API and disables them", async () => {
    const created = await AutomationService.createAutomation(spec);

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/preset/plugin",
      {
        name: spec.name,
        prompt: spec.prompt,
        model: spec.model,
        trigger: {
          type: "event",
          source: "agent-canvas-import",
          on: expect.stringMatching(/^pending\./),
        },
        repos: [
          {
            url: spec.repository,
            ref: spec.branch,
            provider: "github",
          },
        ],
        plugins: [{ source: spec.plugins![0] }],
      },
      {
        baseURL: localBackend.host,
        headers: expect.objectContaining({
          "X-Session-API-Key": localBackend.apiKey,
        }),
      },
    );
    expect(localAxios.patch).toHaveBeenCalledWith(
      "/api/automation/v1/created-automation",
      {
        trigger: {
          type: "cron",
          schedule: spec.trigger.schedule,
          timezone: spec.timezone,
        },
        enabled: false,
      },
      {
        baseURL: localBackend.host,
        headers: expect.objectContaining({
          "X-Session-API-Key": localBackend.apiKey,
        }),
      },
    );
    expect(created.enabled).toBe(false);
  });

  it("uses the prompt preset path when no plugins are configured", async () => {
    await AutomationService.createAutomation({
      ...spec,
      plugins: undefined,
    });

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/preset/prompt",
      expect.not.objectContaining({ plugins: expect.anything() }),
      expect.any(Object),
    );
  });

  it("applies the imported event trigger while disabling the automation", async () => {
    const eventTrigger = {
      type: "event",
      source: "github",
      on: ["pull_request.opened", "pull_request.synchronize"],
      filter: "repository.full_name == 'openhands/agent-canvas'",
    };

    await AutomationService.createAutomation({
      ...spec,
      trigger: eventTrigger,
    });

    expect(localAxios.patch).toHaveBeenCalledWith(
      "/api/automation/v1/created-automation",
      { trigger: eventTrigger, enabled: false },
      expect.any(Object),
    );
  });

  it("uses the selected cloud backend and organization for both requests", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    callCloudProxy
      .mockResolvedValueOnce(createdAutomation)
      .mockResolvedValueOnce({ ...createdAutomation, enabled: false });

    const created = await AutomationService.createAutomation(spec);

    expect(callCloudProxy).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        backend: cloudBackend,
        method: "POST",
        path: "/api/automation/v1/preset/plugin",
        body: expect.objectContaining({ name: spec.name }),
        headers: expect.objectContaining({ "X-Org-Id": "org-1" }),
      }),
    );
    expect(callCloudProxy).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        backend: cloudBackend,
        method: "PATCH",
        path: "/api/automation/v1/created-automation",
        body: expect.objectContaining({ enabled: false }),
        headers: expect.objectContaining({ "X-Org-Id": "org-1" }),
      }),
    );
    expect(created.enabled).toBe(false);
  });

  it("removes the inert automation when disabling it fails", async () => {
    const updateError = new Error("update failed");
    localAxios.patch.mockRejectedValueOnce(updateError);

    await expect(AutomationService.createAutomation(spec)).rejects.toBe(
      updateError,
    );

    expect(localAxios.delete).toHaveBeenCalledWith(
      "/api/automation/v1/created-automation",
      {
        baseURL: localBackend.host,
        headers: expect.objectContaining({
          "X-Session-API-Key": localBackend.apiKey,
        }),
      },
    );
  });

  it("includes the timeout in the create request when the spec sets one", async () => {
    await AutomationService.createAutomation({ ...spec, timeout: 1200 });

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/preset/plugin",
      expect.objectContaining({ timeout: 1200 }),
      expect.any(Object),
    );
  });

  it("creates the automation in a factory only when one is given", async () => {
    await AutomationService.createAutomation(spec, "factory-1");
    await AutomationService.createAutomation(spec);

    const [inFactory, outsideFactory] = localAxios.post.mock.calls.map(
      ([, body]) => body,
    );
    expect(inFactory).toHaveProperty("factory_id", "factory-1");
    expect(outsideFactory).not.toHaveProperty("factory_id");
  });

  it("creates a script automation in a factory in its single create request", async () => {
    const scriptSpec: AutomationSpec = {
      name: "Socials monitor",
      prompt: null,
      trigger: { type: "cron", schedule: "0 9 * * *", timezone: "UTC" },
      enabled: false,
      script: {
        entrypoint: "python3 main.py",
        tarball_base64: bytesToBase64(new Uint8Array([0x1f, 0x8b, 8])),
      },
    };
    localAxios.post.mockResolvedValueOnce({
      data: { tarball_path: "oh-internal://uploads/socials-monitor" },
    });

    await AutomationService.createAutomation(scriptSpec, "factory-1");

    expect(localAxios.post).toHaveBeenNthCalledWith(
      2,
      "/api/automation/v1",
      expect.objectContaining({ factory_id: "factory-1" }),
      expect.anything(),
    );
  });

  it("uploads the bundle and creates a script automation disabled in one request", async () => {
    const bundle = new Uint8Array([0x1f, 0x8b, 8, 0, 1, 2, 3]);
    const scriptSpec: AutomationSpec = {
      name: "Socials monitor",
      prompt: null,
      trigger: { type: "cron", schedule: "0,30 9-17 * * 1-5", timezone: "UTC" },
      enabled: false,
      model: "fast",
      timeout: 900,
      script: {
        entrypoint: "python3 main.py",
        setup_script_path: "setup.sh",
        tarball_base64: bytesToBase64(bundle),
      },
    };
    localAxios.post.mockResolvedValueOnce({
      data: { tarball_path: "oh-internal://uploads/socials-monitor" },
    });

    const created = await AutomationService.createAutomation(scriptSpec);

    expect(localAxios.post).toHaveBeenNthCalledWith(
      1,
      "/api/automation/v1/uploads?name=Socials%20monitor",
      bundle,
      { headers: { "Content-Type": "application/gzip" } },
    );
    expect(localAxios.post).toHaveBeenNthCalledWith(
      2,
      "/api/automation/v1",
      {
        name: "Socials monitor",
        trigger: {
          type: "cron",
          schedule: "0,30 9-17 * * 1-5",
          timezone: "UTC",
        },
        enabled: false,
        tarball_path: "oh-internal://uploads/socials-monitor",
        entrypoint: "python3 main.py",
        setup_script_path: "setup.sh",
        model: "fast",
        timeout: 900,
      },
      expect.objectContaining({ baseURL: localBackend.host }),
    );
    expect(localAxios.patch).not.toHaveBeenCalled();
    expect(created).toEqual(createdAutomation);
  });

  describe("with a run budget", () => {
    const cappedSpec: AutomationSpec = {
      ...spec,
      plugins: undefined,
      enabled: false,
      max_budget_per_run: 0.025,
    };
    const advertiseFeatures = (features: string[]) =>
      localAxios.get.mockResolvedValue({ data: { features } });

    it("creates the disabled copy with its budget", async () => {
      advertiseFeatures(["maxBudgetPerRun"]);
      localAxios.patch.mockResolvedValueOnce({
        data: {
          ...createdAutomation,
          enabled: false,
          max_budget_per_run: 0.025,
        },
      });

      const created = await AutomationService.createAutomation(cappedSpec);

      expect(localAxios.post).toHaveBeenCalledWith(
        "/api/automation/v1/preset/prompt",
        expect.objectContaining({ max_budget_per_run: 0.025 }),
        expect.any(Object),
      );
      expect(created).toMatchObject({
        enabled: false,
        max_budget_per_run: 0.025,
      });
    });

    it.each([
      {
        name: "the service does not advertise budgets",
        arrange: () => advertiseFeatures([]),
        importedSpec: cappedSpec,
      },
      {
        name: "capability discovery fails",
        arrange: () => localAxios.get.mockRejectedValue(new Error("down")),
        importedSpec: cappedSpec,
      },
      {
        name: "the automation runs plugins",
        arrange: () => advertiseFeatures(["maxBudgetPerRun"]),
        importedSpec: { ...cappedSpec, plugins: spec.plugins },
      },
    ])(
      "refuses before writing anything when $name",
      async ({ arrange, importedSpec }) => {
        arrange();

        const result = AutomationService.createAutomation(importedSpec);

        await expect(result).rejects.toBeInstanceOf(
          AutomationImportRunBudgetError,
        );

        expect(localAxios.post).not.toHaveBeenCalled();
        expect(localAxios.patch).not.toHaveBeenCalled();
      },
    );

    it("removes the copy when the service drops its budget", async () => {
      advertiseFeatures(["maxBudgetPerRun"]);

      const result = AutomationService.createAutomation(cappedSpec);

      await expect(result).rejects.toBeInstanceOf(
        AutomationImportRunBudgetError,
      );

      expect(localAxios.delete).toHaveBeenCalledWith(
        "/api/automation/v1/created-automation",
        expect.any(Object),
      );
    });
  });
});

const gitSyncStatus: GitSyncStatus = {
  enabled: true,
  repo_url: "https://example.com/org/repo.git",
  branch: "main",
  path: "automations",
  encryption_enabled: false,
  interval_seconds: 0,
  last_synced_commit: "abc123",
  last_synced_at: "2026-07-10T00:00:00Z",
  last_error: null,
  last_error_at: null,
  dirty_count: 0,
};

describe("AutomationService.createPluginSpecAutomation", () => {
  const pluginSpecAutomation: Automation = {
    ...createdAutomation,
    id: "plugin-spec-automation",
    name: "recipe (org)",
  };

  const pluginSpecRequest = {
    name: "recipe (org)",
    plugin: {
      source: "github:org/recipe",
      ref: "main",
      repo_path: "plugins/recipe",
    },
    config: { repository: "org/repo" },
    enabled: true,
  };

  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
    localAxios.post.mockResolvedValue({
      data: pluginSpecAutomation,
      status: 201,
    });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("creates an automation from the plugin spec on the local backend", async () => {
    const { automation, created } =
      await AutomationService.createPluginSpecAutomation(pluginSpecRequest);

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/plugin-spec",
      pluginSpecRequest,
    );
    expect(automation.id).toBe("plugin-spec-automation");
    expect(created).toBe(true);
  });

  it("reports created=false when the service returns an existing automation (HTTP 200)", async () => {
    localAxios.post.mockResolvedValueOnce({
      data: pluginSpecAutomation,
      status: 200,
    });

    const { automation, created } =
      await AutomationService.createPluginSpecAutomation(pluginSpecRequest);

    expect(automation.id).toBe("plugin-spec-automation");
    expect(created).toBe(false);
  });

  it("routes cloud creates through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    callCloudProxy.mockResolvedValueOnce(pluginSpecAutomation);

    const { automation, created } =
      await AutomationService.createPluginSpecAutomation(pluginSpecRequest);

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "POST",
        path: "/api/automation/v1/plugin-spec",
        body: pluginSpecRequest,
      }),
    );
    expect(localAxios.post).not.toHaveBeenCalled();
    expect(automation.id).toBe("plugin-spec-automation");
    expect(created).toBe(true);
  });
});

describe("AutomationService git sync", () => {
  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("fetches status from the local automation backend", async () => {
    localAxios.get.mockResolvedValueOnce({ data: gitSyncStatus });

    await expect(AutomationService.getGitSyncStatus()).resolves.toEqual(
      gitSyncStatus,
    );

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1/git-sync/status",
    );
  });

  it("fetches status through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    callCloudProxy.mockResolvedValueOnce(gitSyncStatus);

    await expect(AutomationService.getGitSyncStatus()).resolves.toEqual(
      gitSyncStatus,
    );

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "GET",
        path: "/api/automation/v1/git-sync/status",
        headers: expect.objectContaining({
          "X-OpenHands-Client": "agent_canvas",
        }),
      }),
    );
  });

  it("sends a partial config update", async () => {
    localAxios.put.mockResolvedValueOnce({ data: gitSyncStatus });

    await expect(
      AutomationService.updateGitSyncConfig({ branch: "develop" }),
    ).resolves.toEqual(gitSyncStatus);

    expect(localAxios.put).toHaveBeenCalledWith(
      "/api/automation/v1/git-sync/config",
      { branch: "develop" },
    );
  });

  it("sends a null override through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    callCloudProxy.mockResolvedValueOnce(gitSyncStatus);

    await AutomationService.updateGitSyncConfig({ token: null });

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "PUT",
        path: "/api/automation/v1/git-sync/config",
        body: { token: null },
        headers: expect.objectContaining({
          "X-OpenHands-Client": "agent_canvas",
        }),
      }),
    );
  });

  it("checks a candidate configuration through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    const check = { ok: true, branch_exists: true, detail: null };
    callCloudProxy.mockResolvedValueOnce(check);

    await expect(
      AutomationService.checkGitSyncConfig({ branch: "develop" }),
    ).resolves.toEqual(check);

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "POST",
        path: "/api/automation/v1/git-sync/check",
        body: { branch: "develop" },
        headers: expect.objectContaining({
          "X-OpenHands-Client": "agent_canvas",
        }),
      }),
    );
  });

  it("triggers a sync cycle", async () => {
    localAxios.post.mockResolvedValueOnce({ data: { triggered: true } });

    await expect(AutomationService.triggerGitSync()).resolves.toEqual({
      triggered: true,
    });

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/git-sync/sync",
    );
  });
});

describe("AutomationService.pluginSpecPreflight", () => {
  const preflightResponse = {
    manifest: {
      name: "recipe",
      description: "A recipe automation",
      config_schema: {
        type: "object",
        properties: { repo: { type: "string" } },
      },
      runtime: { agent_profile: { required: true } },
    },
    resolved_ref: "main",
    suggested_trigger: { type: "cron", schedule: "0 9 * * *", timezone: "UTC" },
  };

  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
    localAxios.get.mockResolvedValue({ data: preflightResponse });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("preflights the plugin spec on the local backend", async () => {
    const result = await AutomationService.pluginSpecPreflight({
      source: "github:org/recipe",
      ref: "main",
      repo_path: "plugins/recipe",
    });

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1/plugin-spec/preflight?source=github%3Aorg%2Frecipe&ref=main&repo_path=plugins%2Frecipe",
    );
    expect(result.manifest.name).toBe("recipe");
    expect(result.suggested_trigger?.schedule).toBe("0 9 * * *");
  });

  it("omits absent query params", async () => {
    await AutomationService.pluginSpecPreflight({
      source: "github:org/recipe",
    });

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1/plugin-spec/preflight?source=github%3Aorg%2Frecipe",
    );
  });

  it("routes cloud preflights through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    callCloudProxy.mockResolvedValueOnce(preflightResponse);

    const result = await AutomationService.pluginSpecPreflight({
      source: "github:org/recipe",
    });

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "GET",
        path: "/api/automation/v1/plugin-spec/preflight?source=github%3Aorg%2Frecipe",
      }),
    );
    expect(localAxios.get).not.toHaveBeenCalled();
    expect(result.manifest.name).toBe("recipe");
  });
});

describe("AutomationService factories", () => {
  const factory = {
    id: "factory-1",
    name: "Core SDLC",
    automation_count: 3,
    created_at: "2026-11-01T00:00:00Z",
    updated_at: "2026-11-01T00:00:00Z",
  };

  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("lists factories from the local automation backend", async () => {
    localAxios.get.mockResolvedValueOnce({
      data: { factories: [factory], total: 1 },
    });

    await expect(AutomationService.listFactories()).resolves.toEqual({
      factories: [factory],
      total: 1,
    });

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1/factories",
      {
        params: { limit: 100, offset: 0 },
      },
    );
  });

  it("lists factories through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    callCloudProxy.mockResolvedValueOnce({ factories: [factory], total: 1 });

    await AutomationService.listFactories();

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "GET",
        path: "/api/automation/v1/factories?limit=100&offset=0",
      }),
    );
  });

  describe("factory page card reads", () => {
    const request = (placementId: string) => ({
      cardId: "merged-prs",
      placementId,
      key: {
        name: "merged_prs",
        kind: "flow" as const,
        reporting: "events" as const,
      },
      operation: "sum" as const,
      window: "7d" as const,
      bucket: null,
      headline: "window_total" as const,
    });
    const entry = (placementId?: string) => ({
      card_id: "merged-prs",
      ...(placementId && { placement_id: placementId }),
      as_of: "2026-12-18T00:00:00Z",
      result: {
        type: "scalar",
        value: 7,
        count: 1,
        window: { label: "7d", until: "2026-12-18T00:00:00Z" },
      },
    });

    it("names each placement of a card, and sends no placement id for a card placed once", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      callCloudProxy.mockResolvedValueOnce({ cards: [entry("merged-prs")] });

      await AutomationService.readFactoryPageCards("factory-1", [
        request("merged-prs"),
        request("merged-prs-2"),
      ]);

      expect(callCloudProxy).toHaveBeenCalledWith(
        expect.objectContaining({
          body: {
            window: "7d",
            cards: [
              { card_id: "merged-prs" },
              { card_id: "merged-prs", placement_id: "merged-prs-2" },
            ],
          },
        }),
      );
    });

    it("sends a placement's chosen window and buckets as its preview view", async () => {
      // Arrange
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      callCloudProxy.mockResolvedValueOnce({ cards: [] });

      // Act
      await AutomationService.readFactoryPageCards("factory-1", [
        request("merged-prs"),
        {
          ...request("merged-prs-2"),
          window: "24h",
          bucket: "hour",
          previewWindow: "24h",
          previewGroupBy: "hour",
        },
        { ...request("merged-prs-3"), previewGroupBy: "none" },
      ]);

      // Assert
      expect(callCloudProxy).toHaveBeenCalledWith(
        expect.objectContaining({
          body: {
            window: "7d",
            cards: [
              { card_id: "merged-prs" },
              {
                card_id: "merged-prs",
                placement_id: "merged-prs-2",
                view: { window: "24h", group_by: "hour" },
              },
              {
                card_id: "merged-prs",
                placement_id: "merged-prs-3",
                view: { group_by: "none" },
              },
            ],
          },
        }),
      );
    });

    it("answers each placement with its own read", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      callCloudProxy.mockResolvedValueOnce({
        cards: [entry("merged-prs"), entry("merged-prs-2")],
      });

      const reads = await AutomationService.readFactoryPageCards("factory-1", [
        request("merged-prs"),
        request("merged-prs-2"),
      ]);

      expect(reads.map(({ placementId }) => placementId)).toEqual([
        "merged-prs",
        "merged-prs-2",
      ]);
    });

    it("takes a read from a service that predates placement ids as the card's own", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      callCloudProxy.mockResolvedValueOnce({ cards: [entry()] });

      const [read] = await AutomationService.readFactoryPageCards("factory-1", [
        request("merged-prs"),
      ]);

      expect(read).toMatchObject({
        cardId: "merged-prs",
        placementId: "merged-prs",
      });
    });
  });

  it("streams factory card updates through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    const onCard = vi.fn();
    const signal = new AbortController().signal;
    const event = {
      card_id: "merged-prs",
      as_of: "2026-12-18T00:00:00Z",
      result: {
        type: "scalar",
        value: 7,
        count: 1,
        window: { label: "7d", until: "2026-12-18T00:00:00Z" },
      },
    };
    callCloudProxyStream.mockResolvedValueOnce(
      new Response(`event: card\ndata: ${JSON.stringify(event)}\n\n`, {
        headers: { "content-type": "text/event-stream" },
      }),
    );

    await AutomationService.streamFactoryPageCardReads(
      "factory-1",
      [
        {
          cardId: "merged-prs",
          placementId: "merged-prs",
          key: { name: "merged_prs", kind: "flow", reporting: "events" },
          operation: "sum",
          window: "7d",
          bucket: null,
          headline: "window_total",
        },
      ],
      { signal, onCard },
    );

    expect(callCloudProxyStream).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "POST",
        path: "/api/automation/v1/factories/factory-1/pages/default/reads",
        body: {
          window: "7d",
          cards: [{ card_id: "merged-prs" }],
        },
        headers: expect.objectContaining({ Accept: "text/event-stream" }),
        signal,
      }),
    );
    expect(onCard).toHaveBeenCalledWith(
      expect.objectContaining({
        cardId: "merged-prs",
        result: expect.objectContaining({ value: 7, count: 1 }),
      }),
    );
  });

  describe("time series card reads", () => {
    const seriesRequest = (
      overrides: Partial<ScalarMetricCardReadRequest> = {},
    ): ScalarMetricCardReadRequest => ({
      cardId: "merged-prs-over-time",
      placementId: "merged-prs-over-time",
      key: { name: "merged_prs", kind: "flow", reporting: "events" },
      operation: "sum",
      window: "7d",
      bucket: "day",
      headline: "window_total",
      ...overrides,
    });
    const seriesEntry = (
      points: Record<string, unknown>[],
      extra: Record<string, unknown> = {},
    ) => ({
      card_id: "merged-prs-over-time",
      as_of: "2026-12-18T11:00:00Z",
      result: {
        type: "time_series",
        group_by: "day",
        window: {
          label: "7d",
          since: "2026-12-15T00:00:00Z",
          until: "2026-12-18T11:00:00Z",
        },
        points,
        ...extra,
      },
      error: null,
    });
    const point = (
      day: number,
      value: number | null,
      count: number,
      state = "complete",
    ) => ({
      time: `2026-12-${day}T00:00:00Z`,
      value,
      count,
      state,
      reported: null,
      expected: null,
    });
    const mergedPrs = [
      point(15, 0, 0),
      point(16, 5, 2),
      point(17, 3, 1),
      point(18, 7, 1, "partial"),
    ];

    it("keeps the buckets and adds up the window for the headline", async () => {
      // Arrange
      localAxios.post.mockResolvedValueOnce({
        data: { cards: [seriesEntry(mergedPrs)] },
      });

      // Act
      const [read] = await AutomationService.readFactoryPageCards("factory-1", [
        seriesRequest(),
      ]);

      // Assert
      expect(read).toEqual({
        cardId: "merged-prs-over-time",
        placementId: "merged-prs-over-time",
        asOf: "2026-12-18T11:00:00Z",
        result: {
          value: 15,
          count: 4,
          headline: "window_total",
          total: 15,
          window: {
            label: "7d",
            since: "2026-12-15T00:00:00Z",
            until: "2026-12-18T11:00:00Z",
          },
          bucket: { type: "time", unit: "day" },
          points: [
            { time: "2026-12-15T00:00:00Z", value: 0, state: "complete" },
            { time: "2026-12-16T00:00:00Z", value: 5, state: "complete" },
            { time: "2026-12-17T00:00:00Z", value: 3, state: "complete" },
            { time: "2026-12-18T00:00:00Z", value: 7, state: "partial" },
          ],
        },
      });
    });

    it("reads a last full bucket headline from the newest complete bucket", async () => {
      // Arrange
      localAxios.post.mockResolvedValueOnce({
        data: { cards: [seriesEntry(mergedPrs)] },
      });

      // Act
      const [read] = await AutomationService.readFactoryPageCards("factory-1", [
        seriesRequest({ headline: "last_full_bucket" }),
      ]);

      // Assert
      expect(read).toMatchObject({
        result: {
          value: 3,
          count: 1,
          headline: "last_full_bucket",
          headlineBucket: "2026-12-17T00:00:00Z",
        },
      });
    });

    describe("window total of a ratio", () => {
      const ratioBuckets = [
        point(16, 0.6, 10),
        point(17, 0.4, 10),
        point(18, 0.5, 10),
      ];

      it("shows the service's ratio of the window totals, not the sum of the buckets", async () => {
        // Arrange
        localAxios.post.mockResolvedValueOnce({
          data: {
            cards: [seriesEntry(ratioBuckets, { window_value: 0.5 })],
          },
        });

        // Act
        const [read] = await AutomationService.readFactoryPageCards(
          "factory-1",
          [seriesRequest({ operation: "ratio" })],
        );

        // Assert
        expect(read).toMatchObject({
          result: { value: 0.5, headline: "window_total" },
        });
      });

      it.each([
        ["an older service that sends no window_value", {}],
        ["a null window_value", { window_value: null }],
      ])("is empty for %s", async (_name, extra) => {
        // Arrange
        localAxios.post.mockResolvedValueOnce({
          data: { cards: [seriesEntry(ratioBuckets, extra)] },
        });

        // Act
        const [read] = await AutomationService.readFactoryPageCards(
          "factory-1",
          [seriesRequest({ operation: "ratio" })],
        );

        // Assert
        expect(read).toMatchObject({
          result: { value: null, headline: "window_total" },
        });
      });
    });

    it("reads the newest complete bucket of a ratio as its last full bucket", async () => {
      // Arrange
      localAxios.post.mockResolvedValueOnce({
        data: {
          cards: [
            seriesEntry(
              [
                point(16, 0.6, 10),
                point(17, 0.4, 10),
                point(18, 0.5, 10, "partial"),
              ],
              { window_value: 0.5 },
            ),
          ],
        },
      });

      // Act
      const [read] = await AutomationService.readFactoryPageCards("factory-1", [
        seriesRequest({ operation: "ratio", headline: "last_full_bucket" }),
      ]);

      // Assert
      expect(read).toMatchObject({
        result: { value: 0.4, headline: "last_full_bucket" },
      });
    });

    it("weights bucket averages by their facts and skips missing buckets", async () => {
      // Arrange
      localAxios.post.mockResolvedValueOnce({
        data: {
          cards: [
            seriesEntry([
              point(16, 2, 1),
              point(17, null, 0, "missing"),
              point(18, 5, 3, "partial"),
            ]),
          ],
        },
      });

      // Act
      const [read] = await AutomationService.readFactoryPageCards("factory-1", [
        seriesRequest({ operation: "avg" }),
      ]);

      // Assert
      expect(read).toMatchObject({
        result: {
          value: 4.25,
          count: 4,
          points: [
            { value: 2, state: "complete" },
            { value: null, state: "missing" },
            { value: 5, state: "partial" },
          ],
        },
      });
    });

    it("keeps the reported periods of a key reported by period", async () => {
      // Arrange
      localAxios.post.mockResolvedValueOnce({
        data: {
          cards: [
            seriesEntry([
              { ...point(17, 40, 20), reported: 20, expected: 24 },
              { ...point(18, 12, 6, "partial"), reported: 6, expected: 24 },
            ]),
          ],
        },
      });

      // Act
      const [read] = await AutomationService.readFactoryPageCards("factory-1", [
        seriesRequest({ operation: "max", headline: "latest" }),
      ]);

      // Assert
      expect(read).toMatchObject({
        result: {
          value: 12,
          count: 6,
          headline: "latest",
          points: [
            { value: 40, reported: 20, expected: 24 },
            { value: 12, reported: 6, expected: 24 },
          ],
        },
      });
    });

    it("reads each placement of a time series card with the headline its own request asks for", async () => {
      // Arrange
      localAxios.post.mockResolvedValueOnce({
        data: {
          cards: [
            { ...seriesEntry(mergedPrs), placement_id: "merged-prs-over-time" },
            {
              ...seriesEntry(mergedPrs),
              placement_id: "merged-prs-over-time-2",
            },
          ],
        },
      });

      // Act
      const reads = await AutomationService.readFactoryPageCards("factory-1", [
        seriesRequest(),
        seriesRequest({
          placementId: "merged-prs-over-time-2",
          headline: "last_full_bucket",
        }),
      ]);

      // Assert
      expect(localAxios.post).toHaveBeenCalledWith(expect.any(String), {
        window: "7d",
        cards: [
          { card_id: "merged-prs-over-time" },
          {
            card_id: "merged-prs-over-time",
            placement_id: "merged-prs-over-time-2",
          },
        ],
      });
      expect(reads).toMatchObject([
        {
          placementId: "merged-prs-over-time",
          result: { value: 15, headline: "window_total" },
        },
        {
          placementId: "merged-prs-over-time-2",
          result: {
            value: 3,
            headline: "last_full_bucket",
            headlineBucket: "2026-12-17T00:00:00Z",
          },
        },
      ]);
    });

    it("streams a time series card with the headline its request asks for", async () => {
      // Arrange
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      const onCard = vi.fn();
      callCloudProxyStream.mockResolvedValueOnce(
        new Response(
          `event: card\ndata: ${JSON.stringify(seriesEntry(mergedPrs))}\n\n`,
          { headers: { "content-type": "text/event-stream" } },
        ),
      );

      // Act
      await AutomationService.streamFactoryPageCardReads(
        "factory-1",
        [seriesRequest({ headline: "last_full_bucket" })],
        { onCard },
      );

      // Assert
      expect(onCard).toHaveBeenCalledWith(
        expect.objectContaining({
          result: expect.objectContaining({
            value: 3,
            headlineBucket: "2026-12-17T00:00:00Z",
            bucket: { type: "time", unit: "day" },
          }),
        }),
      );
    });

    it("streams a bucket the service sends without a value as a gap", async () => {
      // Arrange: the reads stream leaves `value` out of an empty bucket.
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      const onCard = vi.fn();
      const { value: _empty, ...emptyDay } = point(16, null, 0);
      const latency = [point(15, 30, 1), emptyDay, point(17, 20, 1)];
      callCloudProxyStream.mockResolvedValueOnce(
        new Response(
          `event: card\ndata: ${JSON.stringify(seriesEntry(latency))}\n\n`,
          { headers: { "content-type": "text/event-stream" } },
        ),
      );

      // Act
      await AutomationService.streamFactoryPageCardReads(
        "factory-1",
        [seriesRequest({ operation: "avg" })],
        { onCard },
      );

      // Assert
      expect(onCard).toHaveBeenCalledWith(
        expect.objectContaining({
          result: expect.objectContaining({
            value: 25,
            count: 2,
            points: [
              { time: "2026-12-15T00:00:00Z", value: 30, state: "complete" },
              { time: "2026-12-16T00:00:00Z", value: null, state: "complete" },
              { time: "2026-12-17T00:00:00Z", value: 20, state: "complete" },
            ],
          }),
        }),
      );
    });
  });

  describe("reads that compare with the previous window", () => {
    const request = (
      overrides: Partial<ScalarMetricCardReadRequest> = {},
    ): ScalarMetricCardReadRequest => ({
      cardId: "merged-prs",
      placementId: "merged-prs",
      key: { name: "merged_prs", kind: "flow", reporting: "events" },
      operation: "sum",
      window: "7d",
      bucket: null,
      headline: "window_total",
      ...overrides,
    });
    const window = {
      label: "7d",
      since: "2026-12-11T00:00:00Z",
      until: "2026-12-18T00:00:00Z",
    };
    const scalarEntry = (extra: Record<string, unknown> = {}) => ({
      card_id: "merged-prs",
      as_of: "2026-12-18T00:00:00Z",
      result: { type: "scalar", value: 9, count: 3, window, ...extra },
    });
    const seriesEntry = (extra: Record<string, unknown> = {}) => ({
      card_id: "merged-prs",
      as_of: "2026-12-18T00:00:00Z",
      result: {
        type: "time_series",
        group_by: "day",
        window,
        points: [
          {
            time: "2026-12-17T00:00:00Z",
            value: 4,
            count: 2,
            state: "complete",
          },
        ],
        ...extra,
      },
    });
    const previousWindow = {
      since: "2026-12-04T00:00:00Z",
      until: "2026-12-11T00:00:00Z",
    };

    const viaRest = async (entry: unknown, view = request()) => {
      localAxios.post.mockResolvedValueOnce({ data: { cards: [entry] } });
      const [read] = await AutomationService.readFactoryPageCards("factory-1", [
        view,
      ]);
      return read;
    };
    const viaStream = async (entry: unknown, view = request()) => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      const onCard = vi.fn();
      callCloudProxyStream.mockResolvedValueOnce(
        new Response(`event: card\ndata: ${JSON.stringify(entry)}\n\n`, {
          headers: { "content-type": "text/event-stream" },
        }),
      );
      await AutomationService.streamFactoryPageCardReads("factory-1", [view], {
        onCard,
      });
      return onCard.mock.calls[0][0] as MetricCardRead;
    };

    describe.each([
      ["REST", viaRest],
      ["SSE", viaStream],
    ])("over %s", (_path, read) => {
      it("carries a scalar read's previous value and window", async () => {
        const result = await read(
          scalarEntry({
            previous: { value: 6, count: 2, window: previousWindow },
          }),
        );

        expect(result).toMatchObject({
          result: { value: 9, previous: { value: 6, window: previousWindow } },
        });
        expect(result).not.toHaveProperty("result.previous.count");
      });

      it("carries a series read's previous value and window", async () => {
        const result = await read(
          seriesEntry({
            previous: { value: 5, count: 1, window: previousWindow },
          }),
        );

        expect(result).toMatchObject({
          result: { previous: { value: 5, window: previousWindow } },
        });
      });

      it("keeps a previous window with no facts as a null value, with no window when the service sends none", async () => {
        const result = await read(
          scalarEntry({ previous: { value: null, count: 0 } }),
        );

        expect(result).toMatchObject({ result: { previous: { value: null } } });
        expect(result).not.toHaveProperty("result.previous.window");
      });

      it.each([
        ["scalar", scalarEntry],
        ["series", seriesEntry],
      ])(
        "leaves previous out of a %s read that sent none",
        async (_type, entry) => {
          const result = await read(entry());
          const nullPrevious = await read(entry({ previous: null }));

          expect(result).not.toHaveProperty("result.previous");
          expect(nullPrevious).not.toHaveProperty("result.previous");
        },
      );

      it("leaves a table read untouched", async () => {
        const result = await read(
          {
            card_id: "active-conversations",
            as_of: "2026-12-18T00:00:00Z",
            result: {
              type: "table",
              columns: [],
              rows: [],
              previous: { value: 1 },
              window,
            },
          },
          request({
            cardId: "active-conversations",
            placementId: "active-conversations",
          }),
        );

        expect(result).not.toHaveProperty("result.previous");
      });
    });
  });

  it("maps table factory card reads", async () => {
    localAxios.post.mockResolvedValueOnce({
      data: {
        cards: [
          {
            card_id: "active-conversations",
            as_of: "2026-12-18T13:10:00Z",
            result: {
              type: "table",
              columns: [
                { name: "repo", title: "Repo", type: "string" },
                { name: "started", title: "Started", type: "number" },
              ],
              rows: [["OpenHands", 12]],
              total_rows: 4,
              snapshot_at: "2026-12-18T13:09:00Z",
              headline: 12,
              window: { label: "7d", until: "2026-12-18T13:10:00Z" },
            },
          },
        ],
      },
    });

    await expect(
      AutomationService.readFactoryPageCards("factory-1", [
        {
          cardId: "active-conversations",
          placementId: "active-conversations",
          window: "7d",
        },
      ]),
    ).resolves.toEqual([
      {
        cardId: "active-conversations",
        placementId: "active-conversations",
        asOf: "2026-12-18T13:10:00Z",
        result: {
          type: "table",
          columns: [
            { name: "repo", title: "Repo", type: "string" },
            { name: "started", title: "Started", type: "number" },
          ],
          rows: [["OpenHands", 12]],
          totalRows: 4,
          snapshotAt: "2026-12-18T13:09:00Z",
          headline: 12,
          window: { label: "7d", until: "2026-12-18T13:10:00Z" },
        },
      },
    ]);
  });

  it("gets one factory by id", async () => {
    localAxios.get.mockResolvedValueOnce({ data: factory });

    await expect(AutomationService.getFactory("factory-1")).resolves.toEqual(
      factory,
    );

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1/factories/factory-1",
    );
  });

  it("creates a factory from a name", async () => {
    localAxios.post.mockResolvedValueOnce({ data: factory });

    await expect(AutomationService.createFactory("Core SDLC")).resolves.toEqual(
      factory,
    );

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/factories",
      { name: "Core SDLC" },
    );
  });

  it("renames a factory", async () => {
    localAxios.patch.mockResolvedValueOnce({ data: factory });

    await AutomationService.renameFactory("factory-1", "Renamed");

    expect(localAxios.patch).toHaveBeenCalledWith(
      "/api/automation/v1/factories/factory-1",
      { name: "Renamed" },
    );
  });

  it("loads a factory's page", async () => {
    const page = { id: "default", name: "Default", cards: null, version: 0 };
    localAxios.get.mockResolvedValueOnce({ data: page });

    await expect(
      AutomationService.getFactoryPage("factory-1"),
    ).resolves.toEqual(page);

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1/factories/factory-1/pages/default",
    );
  });

  it("saves a factory's page with the version it replaces", async () => {
    const body = {
      cards: [{ card_id: "platform:runs", view: { size: "tall" } }],
      version: 2,
    };
    const saved = { id: "default", name: "Default", ...body, version: 3 };
    localAxios.put.mockResolvedValueOnce({ data: saved });

    await expect(
      AutomationService.saveFactoryPage("factory-1", body),
    ).resolves.toEqual(saved);

    expect(localAxios.put).toHaveBeenCalledWith(
      "/api/automation/v1/factories/factory-1/pages/default",
      body,
    );
  });

  it("saves a factory's page through the cloud proxy", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    const body = { cards: null, version: 4 };
    callCloudProxy.mockResolvedValueOnce({
      id: "default",
      name: "Default",
      cards: null,
      version: 5,
    });

    await AutomationService.saveFactoryPage("factory-1", body);

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "PUT",
        path: "/api/automation/v1/factories/factory-1/pages/default",
        body,
      }),
    );
  });

  it("deletes a factory", async () => {
    localAxios.delete.mockResolvedValueOnce({ data: undefined });

    await AutomationService.deleteFactory("factory-1");

    expect(localAxios.delete).toHaveBeenCalledWith(
      "/api/automation/v1/factories/factory-1",
    );
  });

  it("takes an automation out of its factory with a null factory_id", async () => {
    localAxios.patch.mockResolvedValueOnce({ data: { id: "a-1" } });

    await AutomationService.updateAutomation("a-1", { factory_id: null });

    expect(localAxios.patch).toHaveBeenCalledWith("/api/automation/v1/a-1", {
      factory_id: null,
    });
  });

  it("scopes the automation list to a factory", async () => {
    localAxios.get.mockResolvedValueOnce({
      data: { automations: [], total: 0 },
    });

    await AutomationService.listAutomations({ factoryId: "factory-1" });

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1",
      expect.objectContaining({
        params: expect.objectContaining({ factory_id: "factory-1" }),
      }),
    );
  });

  it.each([
    [["automationDrafts", "factories"], true],
    [["automationDrafts"], false],
    [undefined, false],
  ])("reads factory support from capabilities %j", (features, expected) => {
    const capabilities = features ? { features } : undefined;

    expect(
      AutomationService.supportsFactories(
        capabilities as Parameters<
          typeof AutomationService.supportsFactories
        >[0],
      ),
    ).toBe(expected);
  });

  it.each([
    [["factories", "factoryMetricCardReads"], true],
    [["factories"], false],
    [undefined, false],
  ])(
    "reads factory metric card read support from capabilities %j",
    (features, expected) => {
      const capabilities = features ? { features } : undefined;

      expect(
        AutomationService.supportsFactoryMetricCardReads(
          capabilities as Parameters<
            typeof AutomationService.supportsFactoryMetricCardReads
          >[0],
        ),
      ).toBe(expected);
    },
  );
});

describe("AutomationService key-value store reads", () => {
  const entry = {
    key: "state/last run",
    value: { cursor: 3 },
    version: 2,
    created_at: "2026-07-10T00:00:00Z",
    updated_at: "2026-07-11T00:00:00Z",
  };

  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
  });

  afterEach(() => {
    setActiveSelection(null);
    setRegisteredBackends([]);
    vi.clearAllMocks();
  });

  it("lists the keys of an automation on a local backend", async () => {
    const page = { keys: ["a"], count: 1, total: 1, limit: 50, offset: 0 };
    localAxios.get.mockResolvedValueOnce({ data: page });

    await expect(
      AutomationService.listKvKeys("auto-1", { limit: 50 }),
    ).resolves.toEqual(page);

    expect(localAxios.get).toHaveBeenCalledWith("/api/automation/v1/kv", {
      params: { automation_id: "auto-1", limit: 50, offset: 0 },
    });
  });

  it("reads one entry with its metadata, encoding the key", async () => {
    localAxios.get.mockResolvedValueOnce({ data: entry });

    await expect(
      AutomationService.getKvEntry("auto-1", entry.key),
    ).resolves.toEqual(entry);

    expect(localAxios.get).toHaveBeenCalledWith(
      "/api/automation/v1/kv/state%2Flast%20run",
      { params: { automation_id: "auto-1", meta: true } },
    );
  });

  it("overwrites existing keys in one version-checked batch", async () => {
    localAxios.post.mockResolvedValueOnce({
      data: { version: 4, results: [] },
    });

    await AutomationService.setKvEntries(
      "auto-1",
      [
        { key: "a", value: { n: 1 } },
        { key: "b", value: "x" },
      ],
      3,
    );

    expect(localAxios.post).toHaveBeenCalledWith(
      "/api/automation/v1/kv/batch",
      {
        if_version: 3,
        operations: [
          { op: "set", key: "a", value: { n: 1 }, xx: true },
          { op: "set", key: "b", value: "x", xx: true },
        ],
      },
      { params: { automation_id: "auto-1" } },
    );
  });

  it("writes the batch through the cloud proxy on a cloud backend", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    callCloudProxy.mockResolvedValueOnce({ version: 2, results: [] });

    await AutomationService.setKvEntries("auto-1", [{ key: "a", value: 1 }], 1);

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "POST",
        path: "/api/automation/v1/kv/batch?automation_id=auto-1",
        body: {
          if_version: 1,
          operations: [{ op: "set", key: "a", value: 1, xx: true }],
        },
      }),
    );
    expect(localAxios.post).not.toHaveBeenCalled();
  });

  it("reads the store through the cloud proxy on a cloud backend", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    callCloudProxy.mockResolvedValueOnce(entry);

    await AutomationService.getKvEntry("auto-1", "k");

    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({
        backend: cloudBackend,
        method: "GET",
        path: "/api/automation/v1/kv/k?automation_id=auto-1&meta=true",
      }),
    );
    expect(localAxios.get).not.toHaveBeenCalled();
  });
});
