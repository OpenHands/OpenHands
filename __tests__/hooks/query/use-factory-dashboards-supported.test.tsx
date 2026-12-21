import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import React from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ExperimentalFeature } from "@openhands/typescript-client/clients";
import AutomationService from "#/api/automation-service/automation-service.api";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import type { LicenseStatus } from "#/api/cloud/license-service.api";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { FACTORY_DASHBOARDS_EXPERIMENTAL_FEATURE } from "#/constants/factories";
import {
  useFactoriesSupported,
  useFactoryDashboardsSupported,
  useFactoryMetricCardReadsSupported,
} from "#/hooks/query/use-factories";
import { useDeploymentSwitch } from "#/hooks/query/use-deployment-switch";
import { callCloudProxy } from "#/api/cloud/proxy";

vi.mock("#/manifests/automation-interface", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/manifests/automation-interface")
  >()),
  hasAutomationInterface: () => true,
}));

vi.mock("#/api/cloud/proxy", () => ({ callCloudProxy: vi.fn() }));

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Enterprise",
  host: "https://ohe.example.com",
  apiKey: "bearer-key",
  kind: "cloud",
};

const localBackend: Backend = {
  id: "local-1",
  name: "Local",
  host: "http://localhost:8000",
  apiKey: "session-key",
  kind: "local",
};

const feature = (key: string, enabled: boolean): ExperimentalFeature => ({
  key,
  label: key,
  description: key,
  enabled,
});

function mockLocal({
  factories = true,
  dashboards = true,
}: { factories?: boolean; dashboards?: boolean } = {}) {
  vi.spyOn(AutomationService, "getCapabilities").mockResolvedValue({
    ready: true,
    triggerKinds: [],
    eventSources: [],
    eventTypes: [],
    triggers: {},
    features: ["factories"],
  });
  vi.spyOn(
    experimentalFeaturesService,
    "listExperimentalFeatures",
  ).mockResolvedValue([
    feature("factories", factories),
    feature("factory_dashboards", dashboards),
  ]);
}

interface Enterprise {
  flags?: Record<string, boolean>;
  license?: Partial<LicenseStatus> | "html";
}

function mockEnterprise({
  flags = { enable_factories: true, enable_factory_dashboards: true },
  license = { features: { factory_dashboards: true } },
}: Enterprise = {}) {
  vi.spyOn(AutomationService, "getCapabilities").mockResolvedValue({
    ready: true,
    triggerKinds: [],
    eventSources: [],
    eventTypes: [],
    triggers: {},
    features: ["factories"],
  });
  vi.mocked(callCloudProxy).mockImplementation(async ({ path }) => {
    if (path === "/api/v1/web-client/config") return { feature_flags: flags };
    if (path === "/api/license/status") {
      if (license === "html") return "<html></html>";
      return {
        state: "valid",
        reason: null,
        offline: false,
        type: "paid",
        license_ends_at: null,
        expires_at: null,
        last_checked_at: null,
        customer_center_url: "https://customercenter.openhands.dev",
        ...license,
      } satisfies LicenseStatus;
    }
    throw new Error(`unexpected request: ${path}`);
  });
}

function Wrapper({ children }: { children: React.ReactNode }) {
  const [queryClient] = React.useState(
    () => new QueryClient({ defaultOptions: { queries: { retry: false } } }),
  );
  return (
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>{children}</ActiveBackendProvider>
    </QueryClientProvider>
  );
}

function renderSupported() {
  return renderHook(() => useFactoryDashboardsSupported(), {
    wrapper: Wrapper,
  });
}

async function settled() {
  const rendered = renderSupported();
  await waitFor(() => expect(rendered.result.current.isLoading).toBe(false));
  return rendered.result.current.isSupported;
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend, localBackend]);
  setActiveSelection({ backendId: localBackend.id });
  vi.mocked(callCloudProxy).mockReset();
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("useFactoryMetricCardReadsSupported", () => {
  async function metricReadsSupported(features: string[]) {
    vi.spyOn(AutomationService, "getCapabilities").mockResolvedValue({
      ready: true,
      triggerKinds: [],
      eventSources: [],
      eventTypes: [],
      triggers: {},
      features,
    });
    const rendered = renderHook(() => useFactoryMetricCardReadsSupported(), {
      wrapper: Wrapper,
    });
    await waitFor(() => expect(rendered.result.current.isLoading).toBe(false));
    return rendered.result.current.isSupported;
  }

  it("is supported when the automation service advertises metric card reads", async () => {
    expect(
      await metricReadsSupported(["factories", "factoryMetricCardReads"]),
    ).toBe(true);
  });

  it("stays off when the automation service does not advertise metric card reads", async () => {
    expect(await metricReadsSupported(["factories"])).toBe(false);
  });
});

describe("useFactoryDashboardsSupported on a local backend", () => {
  it("is supported when factories and the dashboards feature are on", async () => {
    mockLocal();

    expect(await settled()).toBe(true);
  });

  it("stays off while the dashboards feature is off", async () => {
    mockLocal({ dashboards: false });

    expect(await settled()).toBe(false);
  });

  it("stays off while factories are off", async () => {
    mockLocal({ factories: false });

    expect(await settled()).toBe(false);
  });

  it("does not ask for a license", async () => {
    mockLocal();

    await settled();

    expect(callCloudProxy).not.toHaveBeenCalled();
  });
});

describe("useFactoryDashboardsSupported on a cloud backend", () => {
  beforeEach(() => {
    vi.stubEnv("VITE_LOCK_TO_CLOUD", cloudBackend.host);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  });

  it("is supported when the instance flag is on and the license grants dashboards", async () => {
    mockEnterprise();

    expect(await settled()).toBe(true);
  });

  it("stays off when the instance flag is off", async () => {
    mockEnterprise({
      flags: { enable_factories: true, enable_factory_dashboards: false },
    });

    expect(await settled()).toBe(false);
  });

  it("stays off when the instance flag is missing", async () => {
    mockEnterprise({ flags: { enable_factories: true } });

    expect(await settled()).toBe(false);
  });

  it("stays off when the license lacks the capability", async () => {
    mockEnterprise({ license: { features: { sso: true, worklogs: true } } });

    expect(await settled()).toBe(false);
  });

  it("stays off when the license denies the capability", async () => {
    mockEnterprise({ license: { features: { factory_dashboards: false } } });

    expect(await settled()).toBe(false);
  });

  it("stays off when the instance does not serve the license route", async () => {
    mockEnterprise({ license: "html" });

    expect(await settled()).toBe(false);
  });

  it("stays off when factories are off, even with the flag and license", async () => {
    mockEnterprise({
      flags: { enable_factories: false, enable_factory_dashboards: true },
    });

    expect(await settled()).toBe(false);
  });

  it("ignores the agent server's experimental feature", async () => {
    mockEnterprise({
      flags: { enable_factories: true, enable_factory_dashboards: false },
    });
    mockLocal({ dashboards: true });
    vi.mocked(AutomationService.getCapabilities).mockResolvedValue({
      ready: true,
      triggerKinds: [],
      eventSources: [],
      eventTypes: [],
      triggers: {},
      features: ["factories"],
    });

    expect(await settled()).toBe(false);
  });

  it("is loading until the license has answered", async () => {
    mockEnterprise();
    const answer = vi.mocked(callCloudProxy).getMockImplementation()!;
    vi.mocked(callCloudProxy).mockImplementation((request) =>
      request.path === "/api/license/status"
        ? new Promise(() => {})
        : answer(request),
    );

    const { result } = renderHook(
      () => ({
        dashboards: useFactoryDashboardsSupported(),
        factories: useFactoriesSupported(),
        flag: useDeploymentSwitch(
          "isFactoryDashboardsEnabled",
          FACTORY_DASHBOARDS_EXPERIMENTAL_FEATURE,
        ),
      }),
      { wrapper: Wrapper },
    );
    await waitFor(() => {
      expect(result.current.factories.isLoading).toBe(false);
      expect(result.current.flag.isLoading).toBe(false);
    });

    expect(result.current.dashboards.isLoading).toBe(true);
    expect(result.current.dashboards.isSupported).toBe(false);
  });
});
