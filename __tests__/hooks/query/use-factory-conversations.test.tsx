import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";
import {
  QueryClient,
  QueryClientProvider,
  type InfiniteData,
} from "@tanstack/react-query";
import { AUTOMATION_ID_TAG_KEY } from "#/api/agent-server-adapter";
import {
  __resetActiveStoreForTests,
  NO_BACKEND,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import AutomationService from "#/api/automation-service/automation-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type {
  AppConversation,
  AppConversationPage,
} from "#/api/conversation-service/agent-server-conversation-service.types";
import { NavigationProvider } from "#/context/navigation-context";
import { patchConversationInCache } from "#/hooks/mutation/conversation-mutation-utils";
import { useUpdateConversation } from "#/hooks/mutation/use-update-conversation";
import { CONVERSATION_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useFactoryConversations } from "#/hooks/query/use-factory-conversations";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import type { Automation } from "#/types/automation";

const { useActiveBackendMock, useIsAuthedMock } = vi.hoisted(() => ({
  useActiveBackendMock: vi.fn(),
  useIsAuthedMock: vi.fn(),
}));

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      searchConversations: vi.fn(),
      updateConversationTitle: vi.fn(),
    },
  }),
);

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    getAutomations: vi.fn(),
  },
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: useActiveBackendMock,
}));

vi.mock("#/hooks/query/use-is-authed", () => ({
  useIsAuthed: useIsAuthedMock,
}));

function makeConversation(
  overrides: Partial<AppConversation> & { id: string },
): AppConversation {
  return {
    created_by_user_id: null,
    selected_repository: null,
    selected_branch: null,
    git_provider: null,
    title: `Conversation ${overrides.id}`,
    trigger: null,
    pr_number: [],
    llm_model: null,
    metrics: null,
    created_at: "2026-12-23T09:00:00Z",
    updated_at: "2026-12-23T09:00:00Z",
    execution_status: ExecutionStatus.RUNNING,
    conversation_url: `http://localhost:3000/api/conversations/${overrides.id}`,
    session_api_key: null,
    sandbox_id: null,
    sub_conversation_ids: [],
    ...overrides,
  };
}

function makeAutomation(id: string, factoryId: string): Automation {
  return {
    id,
    factory_id: factoryId,
    name: `Automation ${id}`,
    trigger: { type: "cron", schedule: "0 9 * * *" },
    enabled: true,
    prompt: "Run checks",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    tags: [],
  };
}

function createWrapper(currentPath: string, queryClient?: QueryClient) {
  const client =
    queryClient ??
    new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
  const navigation = {
    currentPath,
    conversationId: null,
    isNavigating: false,
    navigate: () => {},
  };
  return {
    queryClient: client,
    wrapper: ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>
        <NavigationProvider value={navigation}>{children}</NavigationProvider>
      </QueryClientProvider>
    ),
  };
}

async function flushAsync(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

const localBackend: Backend = {
  id: "local-1",
  kind: "local",
  name: "Local",
  host: "http://localhost:8000",
  apiKey: "",
};

describe("useFactoryConversations — filtering, ordering, and cache patching", () => {
  beforeEach(() => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id, orgId: null });
    vi.mocked(AgentServerConversationService.searchConversations).mockReset();
    vi.mocked(
      AgentServerConversationService.updateConversationTitle,
    ).mockReset();
    vi.mocked(AutomationService.getAutomations).mockReset();
    useIsAuthedMock.mockReset();
    useIsAuthedMock.mockReturnValue({ data: true });
    useActiveBackendMock.mockReset();
    useActiveBackendMock.mockReturnValue({
      backend: localBackend,
      orgId: null,
    });
  });

  afterEach(() => {
    __resetActiveStoreForTests();
  });

  it("matches conversations tagged with the factory's automation ids and orders them most recently updated first", async () => {
    // Arrange
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [
        makeAutomation("auto-1", "factory-1"),
        makeAutomation("auto-2", "factory-1"),
      ],
      total: 2,
    });
    const olderMatch = makeConversation({
      id: "conv-old",
      title: "Older triage",
      updated_at: "2026-12-23T08:00:00Z",
      tags: { [AUTOMATION_ID_TAG_KEY]: "auto-1" },
    });
    const newerMatch = makeConversation({
      id: "conv-new",
      title: "Newer review",
      updated_at: "2026-12-23T11:00:00Z",
      tags: { [AUTOMATION_ID_TAG_KEY]: "auto-2" },
    });
    const foreignAutomation = makeConversation({
      id: "conv-other-factory",
      title: "Other factory",
      updated_at: "2026-12-23T12:00:00Z",
      tags: { [AUTOMATION_ID_TAG_KEY]: "auto-other" },
    });
    const untagged = makeConversation({
      id: "conv-manual",
      title: "Manual chat",
      updated_at: "2026-12-23T12:05:00Z",
    });

    vi.mocked(
      AgentServerConversationService.searchConversations,
    ).mockResolvedValue({
      items: [olderMatch, foreignAutomation, untagged, newerMatch],
      next_page_id: null,
    });

    const { wrapper, queryClient } = createWrapper(
      "/factories/factory-1/overview",
    );

    // Act
    const { result } = renderHook(() => useFactoryConversations("factory-1"), {
      wrapper,
    });

    // Assert
    await waitFor(() =>
      expect(result.current.conversations.map(({ id }) => id)).toEqual([
        "conv-new",
        "conv-old",
      ]),
    );
    const cacheKey = CONVERSATION_QUERY_KEYS.factory(
      "factory-1",
      null,
      "local-1",
      null,
    );
    const cached =
      queryClient.getQueryData<InfiniteData<AppConversationPage>>(cacheKey);
    expect(cached?.pages).toHaveLength(1);
    expect(cached?.pages[0].items).toHaveLength(4);
  });

  it("updates rows immediately on stop, start, and retitle cache patches without reloading", async () => {
    // Arrange
    const conv = makeConversation({
      id: "conv-1",
      title: "Original title",
      execution_status: ExecutionStatus.RUNNING,
      updated_at: "2026-12-23T10:00:00Z",
      tags: { [AUTOMATION_ID_TAG_KEY]: "auto-1" },
    });
    vi.mocked(
      AgentServerConversationService.searchConversations,
    ).mockResolvedValue({
      items: [conv],
      next_page_id: null,
    });
    vi.mocked(
      AgentServerConversationService.updateConversationTitle,
    ).mockResolvedValue({ ...conv, title: "Renamed in app" });

    const { wrapper, queryClient } = createWrapper(
      "/factories/factory-1/overview",
    );

    const { result } = renderHook(
      () => ({
        factory: useFactoryConversations("factory-1", null, {
          automationIds: ["auto-1"],
          isAutomationsLoading: false,
        }),
        rename: useUpdateConversation(),
      }),
      { wrapper },
    );

    await waitFor(() =>
      expect(result.current.factory.conversations).toHaveLength(1),
    );
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);

    // Act 1: stop via ["user", "conversations"] cache patch
    act(() => {
      patchConversationInCache(queryClient, "conv-1", {
        execution_status: ExecutionStatus.PAUSED,
      });
    });

    // Assert 1
    await waitFor(() =>
      expect(result.current.factory.conversations[0].execution_status).toBe(
        ExecutionStatus.PAUSED,
      ),
    );

    // Act 2: start via ["user", "conversations"] cache patch
    act(() => {
      patchConversationInCache(queryClient, "conv-1", {
        execution_status: ExecutionStatus.RUNNING,
      });
    });

    // Assert 2
    await waitFor(() =>
      expect(result.current.factory.conversations[0].execution_status).toBe(
        ExecutionStatus.RUNNING,
      ),
    );

    // Act 3: retitle via ["user", "conversations"] cache patch
    act(() => {
      patchConversationInCache(queryClient, "conv-1", {
        title: "Patched title",
      });
    });

    // Assert 3
    await waitFor(() =>
      expect(result.current.factory.conversations[0].title).toBe(
        "Patched title",
      ),
    );
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);

    // Act 4: retitle via useUpdateConversation optimistic mutation (no reload)
    let resolveRename!: (value: AppConversation) => void;
    vi.mocked(
      AgentServerConversationService.updateConversationTitle,
    ).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveRename = resolve;
        }),
    );
    act(() => {
      result.current.rename.mutate({
        conversationId: "conv-1",
        newTitle: "Renamed in app",
      });
    });

    await waitFor(() =>
      expect(result.current.factory.conversations[0].title).toBe(
        "Renamed in app",
      ),
    );
    act(() => resolveRename({ ...conv, title: "Renamed in app" }));
  });
});

describe("useFactoryConversations — polling and auth/backend gating", () => {
  const emptyPage: AppConversationPage = { items: [], next_page_id: null };

  beforeEach(() => {
    vi.useFakeTimers();
    vi.mocked(AgentServerConversationService.searchConversations).mockReset();
    vi.mocked(
      AgentServerConversationService.searchConversations,
    ).mockResolvedValue(emptyPage);
    vi.mocked(AutomationService.getAutomations).mockReset();
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [],
      total: 0,
    });
    useIsAuthedMock.mockReset();
    useIsAuthedMock.mockReturnValue({ data: true });
    useActiveBackendMock.mockReset();
    useActiveBackendMock.mockReturnValue({
      backend: { id: "local-1", kind: "local" },
      orgId: null,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("polls every 30s while mounted on /factories/* routes", async () => {
    // Arrange & Act
    const { wrapper } = createWrapper("/factories/factory-1/overview");
    renderHook(
      () =>
        useFactoryConversations("factory-1", null, {
          automationIds: ["auto-1"],
          isAutomationsLoading: false,
        }),
      { wrapper },
    );
    await flushAsync();
    await flushAsync();
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);

    // Assert: one 30s poll window later, a second fetch fires
    await flushAsync(31_000);
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(2);
  });

  it("pauses interval polling on /automations routes", async () => {
    // Arrange & Act
    const { wrapper } = createWrapper("/automations");
    renderHook(
      () =>
        useFactoryConversations("factory-1", null, {
          automationIds: ["auto-1"],
          isAutomationsLoading: false,
        }),
      { wrapper },
    );
    await flushAsync();
    await flushAsync();
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);

    // Assert: poll does not fire while on /automations
    await flushAsync(31_000);
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);
  });

  it("neither fetches nor polls when signed out", async () => {
    // Arrange
    useIsAuthedMock.mockReturnValue({ data: false });
    const { wrapper } = createWrapper("/factories/factory-1/overview");

    // Act
    renderHook(() => useFactoryConversations("factory-1"), { wrapper });
    await flushAsync();
    await flushAsync(31_000);

    // Assert
    expect(
      AgentServerConversationService.searchConversations,
    ).not.toHaveBeenCalled();
    expect(AutomationService.getAutomations).not.toHaveBeenCalled();
  });

  it("neither fetches nor polls when no backend is selected", async () => {
    // Arrange
    useActiveBackendMock.mockReturnValue({
      backend: NO_BACKEND,
      orgId: null,
    });
    const { wrapper } = createWrapper("/factories/factory-1/overview");

    // Act
    renderHook(() => useFactoryConversations("factory-1"), { wrapper });
    await flushAsync();
    await flushAsync(31_000);

    // Assert
    expect(
      AgentServerConversationService.searchConversations,
    ).not.toHaveBeenCalled();
    expect(AutomationService.getAutomations).not.toHaveBeenCalled();
  });

  it("neither fetches nor polls on a Cloud backend before an org is selected", async () => {
    // Arrange
    useActiveBackendMock.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    const { wrapper } = createWrapper("/factories/factory-1/overview");

    // Act
    renderHook(() => useFactoryConversations("factory-1"), { wrapper });
    await flushAsync();
    await flushAsync(31_000);

    // Assert
    expect(
      AgentServerConversationService.searchConversations,
    ).not.toHaveBeenCalled();
    expect(AutomationService.getAutomations).not.toHaveBeenCalled();
  });
});
