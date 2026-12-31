import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ServerClient } from "@openhands/typescript-client/clients";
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
import {
  useConversationConfigurationCapability,
  useConversationLlmCapabilities,
  useConversationMcpCapabilities,
} from "#/hooks/query/use-conversation-configuration-capability";

const mocks = vi.hoisted(() => ({
  getServerInfo: vi.fn(),
}));

vi.mock("#/api/cloud/proxy", () => ({ callCloudProxy: vi.fn() }));
vi.mock("@openhands/typescript-client/clients", () => ({
  ServerClient: vi.fn(function ServerClient() {
    return { getServerInfo: mocks.getServerInfo };
  }),
}));

const CONFIGURATION_ADDITIONS_CAPABILITY =
  "conversation_configuration_additions_v1";
const MCP_INSTALL_CAPABILITY = "conversation_mcp_install_v1";
const MODEL_ROUTER_ROUTES_CAPABILITY = "conversation_model_router_routes_v1";
const ALL_CAPABILITIES = [
  CONFIGURATION_ADDITIONS_CAPABILITY,
  MCP_INSTALL_CAPABILITY,
  MODEL_ROUTER_ROUTES_CAPABILITY,
];

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-key",
  kind: "cloud",
};

const localBackend: Backend = {
  id: "local-1",
  name: "Local",
  host: "http://localhost:3000",
  apiKey: "local-key",
  kind: "local",
};

const cloudRuntime = {
  conversationUrl: "https://runtime.example.test/api/conversations/conv-1",
  sessionApiKey: "session-key",
  sandboxStatus: "RUNNING",
};

function mockCloudCapabilities({
  appCapabilities = ALL_CAPABILITIES,
  modelRouterEnabled = true,
}: {
  appCapabilities?: string[];
  modelRouterEnabled?: boolean;
} = {}) {
  vi.mocked(callCloudProxy).mockImplementation(async ({ path }) => {
    if (path === "/server_info") {
      return { capabilities: appCapabilities };
    }
    return { feature_flags: { enable_model_router: modelRouterEnabled } };
  });
}

function renderCapabilities(
  runtime: {
    conversationUrl?: string | null;
    sessionApiKey?: string | null;
    sandboxStatus?: string | null;
  } = cloudRuntime,
) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return renderHook(
    () => ({
      configuration: useConversationConfigurationCapability(true, runtime).data,
      mcp: useConversationMcpCapabilities(true, runtime).canInstall,
      llm: useConversationLlmCapabilities(true, runtime).canRoute,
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

describe("conversation configuration capability hooks", () => {
  beforeEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
    vi.mocked(callCloudProxy).mockReset();
    vi.mocked(ServerClient).mockClear();
    mocks.getServerInfo.mockReset();
    mocks.getServerInfo.mockResolvedValue({ capabilities: ALL_CAPABILITIES });
    mockCloudCapabilities();
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it("enables Cloud dropdown actions only when Enterprise and runtime both advertise support", async () => {
    const { result } = renderCapabilities();

    await waitFor(() => expect(result.current.configuration).toBe(true));
    expect(result.current.mcp).toBe(true);
    expect(result.current.llm).toBe(true);
    expect(callCloudProxy).toHaveBeenCalledWith(
      expect.objectContaining({ path: "/server_info" }),
    );
    expect(ServerClient).toHaveBeenCalledWith(
      expect.objectContaining({
        host: "https://runtime.example.test",
        conversationId: "conv-1",
        apiKey: "session-key",
      }),
    );
  });

  it("hides Cloud LLM additions when the Enterprise server lacks the route capability", async () => {
    mockCloudCapabilities({
      appCapabilities: [
        CONFIGURATION_ADDITIONS_CAPABILITY,
        MCP_INSTALL_CAPABILITY,
      ],
      modelRouterEnabled: true,
    });

    const { result } = renderCapabilities();

    await waitFor(() => expect(callCloudProxy).toHaveBeenCalled());
    expect(result.current.llm).toBe(false);
  });

  it("hides Cloud LLM additions when the runtime lacks the agent-server capability", async () => {
    mocks.getServerInfo.mockResolvedValue({
      capabilities: [
        CONFIGURATION_ADDITIONS_CAPABILITY,
        MCP_INSTALL_CAPABILITY,
      ],
    });

    const { result } = renderCapabilities();

    await waitFor(() => expect(mocks.getServerInfo).toHaveBeenCalled());
    expect(result.current.llm).toBe(false);
  });

  it("hides Cloud LLM additions when Model Router is disabled for the deployment", async () => {
    mockCloudCapabilities({ modelRouterEnabled: false });

    const { result } = renderCapabilities();

    await waitFor(() => expect(callCloudProxy).toHaveBeenCalled());
    expect(result.current.llm).toBe(false);
  });

  it("checks only the agent server capability for local backends", async () => {
    __resetActiveStoreForTests();
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id, orgId: null });
    mocks.getServerInfo.mockResolvedValue({
      capabilities: [MODEL_ROUTER_ROUTES_CAPABILITY],
    });

    const { result } = renderCapabilities({});

    await waitFor(() => expect(result.current.llm).toBe(true));
    expect(result.current.configuration).toBe(false);
    expect(result.current.mcp).toBe(false);
    expect(callCloudProxy).not.toHaveBeenCalled();
  });

  it("reports no capability to a disabled caller after a conversation cached the backend's answer", async () => {
    // Arrange: a local backend keys its capabilities by host, so a caller
    // inside a conversation and one on Home share a cache entry (#20509).
    __resetActiveStoreForTests();
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id, orgId: null });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const { result, rerender } = renderHook(
      ({ enabled }: { enabled: boolean }) => ({
        configuration: useConversationConfigurationCapability(enabled, {}).data,
        mcp: useConversationMcpCapabilities(enabled, {}).canInstall,
        llm: useConversationLlmCapabilities(enabled, {}).canRoute,
      }),
      {
        initialProps: { enabled: true },
        wrapper: ({ children }: { children: React.ReactNode }) => (
          <QueryClientProvider client={queryClient}>
            <ActiveBackendProvider>{children}</ActiveBackendProvider>
          </QueryClientProvider>
        ),
      },
    );
    await waitFor(() => expect(result.current.llm).toBe(true));

    // Act: the conversation closes and the same composer renders on Home.
    rerender({ enabled: false });

    // Assert
    expect(result.current).toEqual({
      configuration: false,
      mcp: false,
      llm: false,
    });
  });
});
