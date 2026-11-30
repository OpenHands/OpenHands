import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { callCloudProxy } from "#/api/cloud/proxy";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { useConversationLlmCapabilities } from "#/hooks/query/use-conversation-configuration-capability";

vi.mock("#/api/cloud/proxy", () => ({ callCloudProxy: vi.fn() }));

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-key",
  kind: "cloud",
};

function renderCapability() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return renderHook(() => useConversationLlmCapabilities(true), {
    wrapper: ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    ),
  });
}

describe("useConversationLlmCapabilities", () => {
  beforeEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    vi.mocked(callCloudProxy).mockReset();
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it("enables Cloud conversation LLM additions when Model Router is enabled", async () => {
    vi.mocked(callCloudProxy).mockResolvedValue({
      feature_flags: { enable_model_router: true },
    });

    const { result } = renderCapability();

    await waitFor(() => expect(result.current.canRoute).toBe(true));
  });

  it("keeps Cloud conversation LLM additions hidden when Model Router is disabled", async () => {
    vi.mocked(callCloudProxy).mockResolvedValue({
      feature_flags: { enable_model_router: false },
    });

    const { result } = renderCapability();

    await waitFor(() => expect(callCloudProxy).toHaveBeenCalled());
    expect(result.current.canRoute).toBe(false);
  });
});
