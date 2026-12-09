import * as attachmentDelivery from "#/utils/flush-pending-task-attachments";
import { usePendingTaskAttachmentsStore } from "#/stores/pending-task-attachments-store";
import React from "react";
import { HttpError } from "@openhands/typescript-client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversationStartTask } from "#/api/conversation-service/agent-server-conversation-service.types";
import { NavigationProvider } from "#/context/navigation-context";
import {
  useTaskPolling,
  useTaskPollingController,
} from "#/hooks/query/use-task-polling";
import { trackCloudConversationReady } from "#/services/cloud-funnel-analytics";
import { useOptimisticUserMessageStore } from "#/stores/optimistic-user-message-store";
import {
  consumePendingTaskDraft,
  getConversationState,
  setPendingTaskDraft,
} from "#/utils/conversation-local-storage";
import { resetPendingTaskMessageLinkState } from "#/utils/pending-task-message-link";
import { getStoredConversationMetadata } from "#/api/conversation-metadata-store";
import {
  clearAutomationFormSession,
  getAutomationFormSession,
  initializeAutomationFormSession,
} from "#/api/automation-form-session";
import { consumeAutomationSetupHandoff } from "#/api/automation-setup-handoff-store";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import {
  sessionActivityKey,
  useSessionActivityStore,
} from "#/stores/session-activity-store";

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      getStartTask: vi.fn(),
    },
  }),
);
vi.mock("#/services/cloud-funnel-analytics", () => ({
  trackCloudConversationReady: vi.fn(),
}));

const readyTask: AppConversationStartTask = {
  id: "123",
  created_by_user_id: "user-1",
  status: "READY",
  detail: null,
  app_conversation_id: "conversation-1",
  agent_server_url: null,
  request: {},
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
};

describe("useTaskPolling", () => {
  let queryClient: QueryClient;
  const navigate = vi.fn();

  const createWrapper = () => {
    queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false, retryDelay: 1 } },
    });

    return function Wrapper({ children }: { children: React.ReactNode }) {
      return (
        <QueryClientProvider client={queryClient}>
          <NavigationProvider
            value={{
              currentPath: "/conversations/task-123",
              conversationId: "task-123",
              isNavigating: false,
              navigate,
            }}
          >
            {children}
          </NavigationProvider>
        </QueryClientProvider>
      );
    };
  };

  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    sessionStorage.clear();
    clearAutomationFormSession("task-123");
    clearAutomationFormSession("conversation-1");
    resetPendingTaskMessageLinkState();
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    usePendingTaskAttachmentsStore.setState({ byTaskId: {} });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    queryClient?.clear();
    vi.useRealTimers();
    localStorage.clear();
    sessionStorage.clear();
  });

  it("does not redirect after leaving while initial attachments are uploading", async () => {
    let finish!: () => void;
    const delivery = vi
      .spyOn(attachmentDelivery, "flushPendingTaskAttachments")
      .mockReturnValue(
        new Promise<void>((resolve) => {
          finish = resolve;
        }),
      );
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue(
      readyTask,
    );
    const { unmount } = renderHook(() => useTaskPollingController(), {
      wrapper: createWrapper(),
    });
    await waitFor(() => expect(delivery).toHaveBeenCalled());
    unmount();
    await act(async () => finish());
    expect(navigate).not.toHaveBeenCalled();
  });

  it("opens the created conversation for draft recovery after an upload fails", async () => {
    usePendingTaskAttachmentsStore.getState().setPendingTaskAttachments("123", {
      content: "Read my file",
      files: [new File(["notes"], "notes.txt")],
      images: [],
      imagesMarkedUploadAsFile: [],
      conversationId: "conversation-1",
      error: "Upload interrupted",
      recoverInConversation: true,
    });
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue(
      readyTask,
    );
    renderHook(() => useTaskPollingController(), { wrapper: createWrapper() });
    await waitFor(() =>
      expect(navigate).toHaveBeenCalledWith(
        "/conversations/conversation-1?backend=default-local",
        {
          replace: true,
        },
      ),
    );
    expect(
      usePendingTaskAttachmentsStore.getState().byTaskId["123"].files,
    ).toHaveLength(1);
  });

  it("moves pending task drafts onto the real conversation before redirecting", async () => {
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue(
      readyTask,
    );
    setPendingTaskDraft("123", "Create this automation draft");

    const { result } = renderHook(() => useTaskPollingController(), {
      wrapper: createWrapper(),
    });

    await waitFor(() => expect(result.current.taskStatus).toBe("READY"));
    await waitFor(() => {
      expect(navigate).toHaveBeenCalledWith(
        "/conversations/conversation-1?backend=default-local",
        {
          replace: true,
        },
      );
    });

    expect(getConversationState("conversation-1").draftMessage).toBe(
      "Create this automation draft",
    );
    expect(consumePendingTaskDraft("123")).toBeNull();
    expect(AgentServerConversationService.getStartTask).toHaveBeenCalledWith(
      "123",
    );
  });

  it("stores cloud task plugin coordinates on the real conversation", async () => {
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue({
      ...readyTask,
      request: {
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
        plugins: [
          {
            source: "github:OpenHands/extensions",
            ref: "v1",
            repo_path: "plugins/weather",
            parameters: { apiKey: "secret" },
          },
        ],
      },
    });

    renderHook(() => useTaskPollingController(), { wrapper: createWrapper() });

    await waitFor(() => {
      expect(navigate).toHaveBeenCalledWith(
        "/conversations/conversation-1?backend=default-local",
        {
          replace: true,
        },
      );
    });
    expect(getStoredConversationMetadata("conversation-1")).toEqual({
      selected_repository: "OpenHands/agent-canvas",
      selected_branch: "main",
      git_provider: "github",
      plugins: [
        {
          source: "github:OpenHands/extensions",
          ref: "v1",
          repo_path: "plugins/weather",
        },
      ],
    });
  });

  it("reassigns optimistic pending messages on the real conversation route", async () => {
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue(
      readyTask,
    );
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: "task-123",
      text: "hello from home",
    });

    const createWrapperForConversation = (conversationId: string) => {
      queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false, retryDelay: 1 } },
      });

      return function Wrapper({ children }: { children: React.ReactNode }) {
        return (
          <QueryClientProvider client={queryClient}>
            <NavigationProvider
              value={{
                currentPath: `/conversations/${conversationId}`,
                conversationId,
                isNavigating: false,
                navigate,
              }}
            >
              {children}
            </NavigationProvider>
          </QueryClientProvider>
        );
      };
    };

    renderHook(() => useTaskPollingController(), {
      wrapper: createWrapperForConversation("task-123"),
    });

    await waitFor(() => {
      expect(navigate).toHaveBeenCalledWith(
        "/conversations/conversation-1?backend=default-local",
        {
          replace: true,
        },
      );
    });

    renderHook(() => useTaskPollingController(), {
      wrapper: createWrapperForConversation("conversation-1"),
    });

    await waitFor(() => {
      const pending = useOptimisticUserMessageStore.getState().pendingMessages;
      expect(pending).toHaveLength(1);
      expect(pending[0].conversationId).toBe("conversation-1");
      expect(pending[0].text).toBe("hello from home");
    });
  });

  it("carries an automation edit through sandbox provisioning to the real conversation", async () => {
    const draft = {
      kind: "prompt" as const,
      prompt: "Review PRs",
      editingAutomationId: "reviewer-123",
      form: { name: "Unsaved reviewer name" },
    };
    initializeAutomationFormSession("task-123", draft);
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue(
      readyTask,
    );

    renderHook(() => useTaskPollingController(), { wrapper: createWrapper() });

    await waitFor(() => expect(navigate).toHaveBeenCalledOnce());
    expect(getAutomationFormSession("conversation-1")).toMatchObject(draft);
    expect(consumeAutomationSetupHandoff("conversation-1")).toBe(true);
    expect(getAutomationFormSession("task-123")).toBeNull();
  });

  it("marks the sidebar conversation list stale once the task is ready", async () => {
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue(
      readyTask,
    );
    const wrapper = createWrapper();
    // Same key shapes `usePaginatedConversations` and `useStartTasks` read.
    const conversationsKey = [
      "user",
      "conversations",
      "paginated",
      20,
      "default-local",
      null,
    ];
    const startTasksKey = ["start-tasks", "search", 10];
    queryClient.setQueryData(conversationsKey, { pages: [], pageParams: [] });
    queryClient.setQueryData(startTasksKey, []);

    renderHook(() => useTaskPollingController(), { wrapper });

    await waitFor(() => expect(navigate).toHaveBeenCalledOnce());
    expect(queryClient.getQueryState(conversationsKey)?.isInvalidated).toBe(
      true,
    );
    expect(queryClient.getQueryState(startTasksKey)?.isInvalidated).toBe(true);
  });

  it("records on the startup session whether the task's sandbox is warm", async () => {
    // Arrange
    useSessionActivityStore.setState({ entries: {} });
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue({
      ...readyTask,
      status: "WAITING_FOR_SANDBOX",
      app_conversation_id: null,
      sandbox_from_warm_pool: true,
    });
    const { backend, orgId } = getActiveBackend();
    const key = sessionActivityKey(backend.id, orgId, "task-123");

    // Act
    renderHook(() => useTaskPollingController(), { wrapper: createWrapper() });

    // Assert
    await waitFor(() =>
      expect(
        useSessionActivityStore.getState().entries[key]?.at(-1),
      ).toMatchObject({
        currentStatus: "WAITING_FOR_SANDBOX",
        sandboxFromWarmPool: true,
      }),
    );
  });

  it("records on the startup session that the task found no sandbox to reuse", async () => {
    // Arrange
    useSessionActivityStore.setState({ entries: {} });
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue({
      ...readyTask,
      status: "WAITING_FOR_SANDBOX",
      app_conversation_id: null,
      sandbox_reuse_fallback: true,
    });
    const { backend, orgId } = getActiveBackend();
    const key = sessionActivityKey(backend.id, orgId, "task-123");

    // Act
    renderHook(() => useTaskPollingController(), { wrapper: createWrapper() });

    // Assert
    await waitFor(() =>
      expect(
        useSessionActivityStore.getState().entries[key]?.at(-1),
      ).toMatchObject({
        currentStatus: "WAITING_FOR_SANDBOX",
        sandboxReuseFallback: true,
      }),
    );
  });

  it("handles a ready task once when multiple components consume polling state", async () => {
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue(
      readyTask,
    );

    const { result } = renderHook(
      () => {
        const controller = useTaskPollingController();
        useTaskPolling();
        useTaskPolling();
        return controller;
      },
      { wrapper: createWrapper() },
    );

    await waitFor(() => expect(result.current.taskStatus).toBe("READY"));
    await waitFor(() => expect(navigate).toHaveBeenCalledTimes(1));

    expect(trackCloudConversationReady).toHaveBeenCalledOnce();
    expect(trackCloudConversationReady).toHaveBeenCalledWith(
      "123",
      "conversation-1",
    );
  });
  it("recovers the first task read after a transient failure and navigates once", async () => {
    vi.mocked(AgentServerConversationService.getStartTask)
      .mockRejectedValueOnce(new HttpError(503, "Unavailable", null))
      .mockResolvedValue(readyTask);
    renderHook(() => useTaskPollingController(), { wrapper: createWrapper() });
    await waitFor(() => expect(navigate).toHaveBeenCalledOnce());
    expect(AgentServerConversationService.getStartTask).toHaveBeenCalledTimes(
      2,
    );
  });

  it("stops polling after a terminal request error", async () => {
    vi.mocked(AgentServerConversationService.getStartTask).mockRejectedValue(
      new HttpError(404, "Not found", null),
    );
    const { result } = renderHook(() => useTaskPolling(), {
      wrapper: createWrapper(),
    });
    await waitFor(() => expect(result.current.taskError).toBeTruthy());
    expect(AgentServerConversationService.getStartTask).toHaveBeenCalledTimes(
      1,
    );
    expect(navigate).not.toHaveBeenCalled();
  });
  it("discovers a ready session within a second and stops polling", async () => {
    vi.useFakeTimers();
    vi.mocked(AgentServerConversationService.getStartTask)
      .mockResolvedValueOnce({
        ...readyTask,
        status: "WORKING",
        app_conversation_id: null,
      })
      .mockResolvedValue(readyTask);
    const { result } = renderHook(() => useTaskPolling(), {
      wrapper: createWrapper(),
    });
    await act(() => vi.advanceTimersByTimeAsync(1000));
    expect(result.current.taskStatus).toBe("READY");
    const calls = vi.mocked(AgentServerConversationService.getStartTask).mock
      .calls.length;
    await act(() => vi.advanceTimersByTimeAsync(10000));
    expect(AgentServerConversationService.getStartTask).toHaveBeenCalledTimes(
      calls,
    );
  });

  it("backs off long starts and releases the polling timer on unmount", async () => {
    vi.useFakeTimers();
    vi.mocked(AgentServerConversationService.getStartTask).mockResolvedValue({
      ...readyTask,
      status: "WORKING",
      app_conversation_id: null,
    });
    const { unmount } = renderHook(() => useTaskPolling(), {
      wrapper: createWrapper(),
    });
    await act(() => vi.advanceTimersByTimeAsync(31000));
    const calls = vi.mocked(AgentServerConversationService.getStartTask).mock
      .calls.length;
    await act(() => vi.advanceTimersByTimeAsync(3000));
    expect(AgentServerConversationService.getStartTask).toHaveBeenCalledTimes(
      calls + 1,
    );
    unmount();
    await act(() => vi.advanceTimersByTimeAsync(10000));
    expect(AgentServerConversationService.getStartTask).toHaveBeenCalledTimes(
      calls + 1,
    );
  });
});
