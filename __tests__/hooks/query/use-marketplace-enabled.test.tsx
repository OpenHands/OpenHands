import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import React from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ExperimentalFeature } from "@openhands/typescript-client/clients";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { useMarketplaceEnabled } from "#/hooks/query/use-marketplace-enabled";
import { callCloudProxy } from "#/api/cloud/proxy";

vi.mock("#/api/cloud/proxy", () => ({ callCloudProxy: vi.fn() }));

const WEB_CLIENT_CONFIG_PATH = "/api/v1/web-client/config";

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Production",
  host: "https://app.all-hands.dev",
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

const marketplaceFeature = (enabled: boolean): ExperimentalFeature => ({
  key: "marketplace",
  label: "Marketplace",
  description: "Shows the Marketplace under Customize.",
  enabled,
});

function mockExperimentalFeatures(features: ExperimentalFeature[]) {
  vi.spyOn(
    experimentalFeaturesService,
    "listExperimentalFeatures",
  ).mockResolvedValue(features);
}

function mockWebClientConfig(featureFlags: Record<string, boolean>) {
  vi.mocked(callCloudProxy).mockImplementation(({ path }) =>
    path === WEB_CLIENT_CONFIG_PATH
      ? Promise.resolve({ feature_flags: featureFlags })
      : Promise.reject(new Error(`unexpected request: ${path}`)),
  );
}

function renderEnabled() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return renderHook(() => useMarketplaceEnabled(), {
    wrapper: ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    ),
  });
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
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("useMarketplaceEnabled on a local backend", () => {
  it.each([
    ["on", [marketplaceFeature(true)], true],
    ["off", [marketplaceFeature(false)], false],
    ["not listed by an older agent server", [], false],
  ])(
    "follows the experimental feature when it is %s",
    async (_state, features, isEnabled) => {
      mockExperimentalFeatures(features);

      const { result } = renderEnabled();

      await waitFor(() => expect(result.current.isLoading).toBe(false));
      expect(result.current.isEnabled).toBe(isEnabled);
    },
  );

  it("is loading until the feature list has answered", () => {
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockReturnValue(new Promise(() => {}));

    const { result } = renderEnabled();

    expect(result.current).toEqual({ isEnabled: false, isLoading: true });
  });

  it("ignores the instance flag", async () => {
    mockExperimentalFeatures([marketplaceFeature(false)]);
    mockWebClientConfig({ enable_marketplace: true });

    const { result } = renderEnabled();

    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.isEnabled).toBe(false);
    expect(callCloudProxy).not.toHaveBeenCalled();
  });
});

describe("useMarketplaceEnabled on a cloud backend", () => {
  beforeEach(() => {
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  });

  it.each([
    ["on", { enable_marketplace: true }, true],
    ["off", { enable_marketplace: false }, false],
    ["not reported", {}, false],
  ])(
    "follows the instance flag when it is %s",
    async (_state, flags, isEnabled) => {
      mockExperimentalFeatures([marketplaceFeature(true)]);
      mockWebClientConfig(flags);

      const { result } = renderEnabled();

      await waitFor(() => expect(result.current.isLoading).toBe(false));
      expect(result.current.isEnabled).toBe(isEnabled);
    },
  );
});
