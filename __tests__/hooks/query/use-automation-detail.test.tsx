import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClientProvider, QueryClient } from "@tanstack/react-query";
import { useAutomationDetail } from "#/hooks/query/use-automation-detail";
import AutomationService from "#/api/automation-service/automation-service.api";

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    getAutomation: vi.fn(),
  },
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: { id: "test-backend", kind: "local" },
    orgId: null,
  }),
}));

/**
 * A client with the production defaults (no `retry: false`), so the query's
 * own retry option is what decides how many times the request runs.
 */
function createWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retryDelay: 0 } },
  });
  return function Wrapper({ children }: { children: React.ReactNode }) {
    return (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );
  };
}

describe("useAutomationDetail", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("requests a missing automation once so the page can say it is not found", async () => {
    // Arrange — a 404 is a final answer, not a transient failure.
    const getAutomation = vi.mocked(AutomationService.getAutomation);
    getAutomation.mockRejectedValue({ status: 404 });

    // Act
    const { result } = renderHook(
      () => useAutomationDetail({ id: "00000000-0000-0000-0000-000000000000" }),
      { wrapper: createWrapper() },
    );
    await waitFor(() => expect(result.current.isError).toBe(true));

    // Assert
    expect(getAutomation).toHaveBeenCalledTimes(1);
  });

  it("still retries a transient server error", async () => {
    // Arrange
    const getAutomation = vi.mocked(AutomationService.getAutomation);
    getAutomation.mockRejectedValue({ status: 503 });

    // Act
    const { result } = renderHook(() => useAutomationDetail({ id: "auto-1" }), {
      wrapper: createWrapper(),
    });
    await waitFor(() => expect(result.current.isError).toBe(true));

    // Assert — the initial request plus the three transient retries.
    expect(getAutomation).toHaveBeenCalledTimes(4);
  });
});
