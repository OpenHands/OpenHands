import { HttpError } from "@openhands/typescript-client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import React from "react";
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
import { callCloudProxy } from "#/api/cloud/proxy";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  useCanvasExtensions,
  useCanvasExtensionsSupported,
} from "#/hooks/query/use-canvas-extensions";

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

function selectCloudOrganization(appsEnabled: boolean) {
  setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  vi.mocked(callCloudProxy).mockImplementation(async ({ path }) => {
    if (path === WEB_CLIENT_CONFIG_PATH) {
      return {
        providers_configured: [],
        feature_flags: { enable_canvas_apps: appsEnabled },
      };
    }
    throw new Error(`unexpected request: ${path}`);
  });
}

/** Renders both hooks together, as the Apps page and the runtime use them. */
function renderAppsHooks() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return renderHook(
    () => ({
      support: useCanvasExtensionsSupported(),
      installed: useCanvasExtensions(),
    }),
    {
      wrapper: ({ children }: { children: React.ReactNode }) => (
        <QueryClientProvider client={queryClient}>
          <ActiveBackendProvider>{children}</ActiveBackendProvider>
        </QueryClientProvider>
      ),
    },
  );
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend, localBackend]);
  vi.mocked(callCloudProxy).mockReset();
});

afterEach(() => {
  vi.restoreAllMocks();
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("useCanvasExtensionsSupported", () => {
  it("supports a local Agent Server without asking it for its Apps", () => {
    // Arrange
    setActiveSelection({ backendId: localBackend.id });
    const listSpy = vi.spyOn(CanvasExtensionsService, "listInstalled");

    // Act
    const { result } = renderHook(() => useCanvasExtensionsSupported(), {
      wrapper: ({ children }: { children: React.ReactNode }) => (
        <QueryClientProvider client={new QueryClient()}>
          <ActiveBackendProvider>{children}</ActiveBackendProvider>
        </QueryClientProvider>
      ),
    });

    // Assert
    expect(result.current).toEqual({ isSupported: true, isLoading: false });
    expect(listSpy).not.toHaveBeenCalled();
  });

  it("stays loading, and unsupported, until the organization's list answers", async () => {
    // Arrange
    selectCloudOrganization(true);
    let answer: (apps: []) => void = () => {};
    vi.spyOn(CanvasExtensionsService, "listInstalled").mockImplementation(
      () =>
        new Promise((resolve) => {
          answer = resolve;
        }),
    );

    // Act
    const { result } = renderAppsHooks();
    await waitFor(() =>
      expect(CanvasExtensionsService.listInstalled).toHaveBeenCalled(),
    );

    // Assert
    expect(result.current.support).toEqual({
      isSupported: false,
      isLoading: true,
    });
    answer([]);
    await waitFor(() =>
      expect(result.current.support).toEqual({
        isSupported: true,
        isLoading: false,
      }),
    );
  });

  it("is unsupported for an organization whose list the instance refuses", async () => {
    // Arrange
    selectCloudOrganization(true);
    vi.spyOn(CanvasExtensionsService, "listInstalled").mockRejectedValue(
      new CanvasExtensionsUnsupportedError("org-not-enabled"),
    );

    // Act
    const { result } = renderAppsHooks();

    // Assert
    await waitFor(() =>
      expect(result.current.support).toEqual({
        isSupported: false,
        isLoading: false,
      }),
    );
    expect(result.current.installed.data).toBeNull();
    expect(result.current.installed.isError).toBe(false);
  });

  it("does not ask for the list while the instance has Apps turned off", async () => {
    // Arrange
    selectCloudOrganization(false);
    const listSpy = vi.spyOn(CanvasExtensionsService, "listInstalled");

    // Act
    const { result } = renderAppsHooks();

    // Assert
    await waitFor(() =>
      expect(result.current.support).toEqual({
        isSupported: false,
        isLoading: false,
      }),
    );
    expect(listSpy).not.toHaveBeenCalled();
  });

  it("keeps a failing list supported without refetching it in a loop", async () => {
    // Arrange
    selectCloudOrganization(true);
    const listSpy = vi
      .spyOn(CanvasExtensionsService, "listInstalled")
      .mockRejectedValue(new HttpError(500, "Internal Server Error"));

    // Act
    const { result } = renderAppsHooks();
    await waitFor(() => expect(result.current.installed.isError).toBe(true));
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });

    // Assert
    expect(result.current.support).toEqual({
      isSupported: true,
      isLoading: false,
    });
    expect(listSpy.mock.calls.length).toBeLessThanOrEqual(2);
  });
});
