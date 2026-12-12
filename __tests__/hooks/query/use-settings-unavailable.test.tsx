import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import SettingsService from "#/api/settings-service/settings-service.api";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { DEFAULT_SETTINGS } from "#/services/settings";
import {
  SETTINGS_UNAVAILABLE_REFETCH_MS,
  useSettings,
} from "#/hooks/query/use-settings";

vi.mock("#/api/settings-service/settings-service.api", () => ({
  default: { getSettings: vi.fn() },
}));

const localBackend: Backend = {
  id: "local",
  name: "Local",
  host: "http://localhost:8000",
  apiKey: "",
  kind: "local",
};

function createWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  function Wrapper({ children }: { children: React.ReactNode }) {
    return (
      <QueryClientProvider client={queryClient}>
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    );
  }
  return Wrapper;
}

describe("useSettings while the backend is unreachable", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("replaces fallback defaults with the stored settings once the server answers", async () => {
    // Arrange — the first request fails over to defaults, the next one
    // reaches a server that stores consent as false.
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.mocked(SettingsService.getSettings)
      .mockResolvedValueOnce({
        ...DEFAULT_SETTINGS,
        settings_unavailable: true,
      })
      .mockResolvedValue({
        ...DEFAULT_SETTINGS,
        user_consents_to_analytics: false,
      });

    // Act
    const { result } = renderHook(() => useSettings(), {
      wrapper: createWrapper(),
    });
    await waitFor(() =>
      expect(result.current.data?.settings_unavailable).toBe(true),
    );
    await vi.advanceTimersByTimeAsync(SETTINGS_UNAVAILABLE_REFETCH_MS + 100);

    // Assert
    await waitFor(() =>
      expect({
        unavailable: result.current.data?.settings_unavailable,
        consent: result.current.data?.user_consents_to_analytics,
      }).toEqual({ unavailable: undefined, consent: false }),
    );
  });

  it("does not poll settings the server answered", async () => {
    // Arrange
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      ...DEFAULT_SETTINGS,
      user_consents_to_analytics: true,
    });

    // Act
    const { result } = renderHook(() => useSettings(), {
      wrapper: createWrapper(),
    });
    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    await vi.advanceTimersByTimeAsync(SETTINGS_UNAVAILABLE_REFETCH_MS * 3);

    // Assert
    expect(SettingsService.getSettings).toHaveBeenCalledTimes(1);
  });
});
