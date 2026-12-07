import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";

const listConnections = vi.hoisted(() => vi.fn());
vi.mock(
  "#/api/provider-connections-service/provider-connections-service.api",
  () => ({
    default: { list: listConnections },
  }),
);

const activeBackend = vi.hoisted(() => ({
  id: "backend-1",
  kind: "local" as "local" | "cloud",
  orgId: null as string | null,
}));
vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: { id: activeBackend.id, kind: activeBackend.kind },
    orgId: activeBackend.orgId,
  }),
}));

import { useProviderConnections } from "#/hooks/query/use-provider-connections";

const renderConnections = () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return renderHook(() => useProviderConnections(), {
    wrapper: ({ children }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
};

describe("useProviderConnections", () => {
  beforeEach(() => {
    listConnections.mockReset();
    listConnections.mockResolvedValue([]);
    activeBackend.id = "backend-1";
    activeBackend.kind = "local";
    activeBackend.orgId = null;
  });

  it("loads connections on a local backend", async () => {
    const { result } = renderConnections();

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(listConnections).toHaveBeenCalledTimes(1);
  });

  it("loads the org-scoped connections on cloud when an org is bound", async () => {
    activeBackend.kind = "cloud";
    activeBackend.orgId = "org-1";

    const { result } = renderConnections();

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(listConnections).toHaveBeenCalledTimes(1);
  });

  it("fires no request on a cloud backend without an org", async () => {
    activeBackend.kind = "cloud";
    activeBackend.orgId = null;

    const { result } = renderConnections();

    // The org-scoped route is unaddressable there, so the query stays disabled
    // — the composer's source labels simply degrade, with no unauthorized call.
    await waitFor(() => expect(result.current.fetchStatus).toBe("idle"));
    expect(listConnections).not.toHaveBeenCalled();
  });
});
