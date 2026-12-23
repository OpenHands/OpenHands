import { useLayoutEffect } from "react";
import { afterEach, beforeEach, describe, expect, it, test, vi } from "vitest";
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { flushSync } from "react-dom";
import { MemoryRouter, Route, Routes } from "react-router";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderWithProviders, useParamsMock } from "test-utils";
import { SUGGESTIONS } from "#/utils/suggestions";
import { ChatInterface } from "#/components/features/chat/chat-interface";
import {
  useConversationId,
  useOptionalConversationId,
} from "#/hooks/use-conversation-id";
import { useErrorMessageStore } from "#/stores/error-message-store";
import { useOptimisticUserMessageStore } from "#/stores/optimistic-user-message-store";
import { useConfig } from "#/hooks/query/use-config";
import { useUnifiedUploadFiles } from "#/hooks/mutation/use-unified-upload-files";
import {
  SecurityRisk,
  type ActionEvent,
  type MessageEvent,
} from "#/types/agent-server/core";
import { useEventStore } from "#/stores/use-event-store";
import { useAgentState } from "#/hooks/use-agent-state";
import * as conversationWebSocket from "#/contexts/conversation-websocket-context";
import { useLoadOlderEvents } from "#/hooks/use-load-older-events";
import { useTaskPolling } from "#/hooks/query/use-task-polling";
import { AgentState } from "#/types/agent-state";
import { useConversationStore } from "#/stores/conversation-store";
import {
  __resetActiveStoreForTests,
  getActiveBackend,
  setActiveSelection,
  setRegisteredBackends,
  NO_BACKEND,
} from "#/api/backend-registry/active-store";
import * as cloudOrganizationService from "#/api/cloud/organization-service.api";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  sessionActivityKey,
  useSessionActivityStore,
} from "#/stores/session-activity-store";
import { useGoalStore } from "#/stores/goal-store";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import {
  getConversationState,
  getConversationDraftRevision,
  setConversationState,
} from "#/utils/conversation-local-storage";

import { makeDefaultLocalBackend } from "#/api/backend-registry/default-backend";
import { experimentalFeaturesQueryKey } from "#/hooks/query/use-experimental-features";
import { SERVER_CONNECTION_ERROR_MESSAGE } from "#/constants/server-connection-error";
import { I18nKey } from "#/i18n/declaration";
import EventService from "#/api/event-service/event-service.api";

const mockSend = vi.fn();
vi.mock("#/hooks/use-send-message", () => ({
  useSendMessage: () => ({ send: mockSend }),
}));

vi.mock("#/hooks/query/use-config");
vi.mock("#/hooks/mutation/use-unified-upload-files");
// Treat the LLM as configured by default so the "not configured" gate/banner
// stays inert for these tests (its own behavior is covered elsewhere).
vi.mock("#/hooks/use-llm-configured", () => ({
  useLlmConfigured: () => ({ isConfigured: true, isLoading: false }),
}));
vi.mock("#/hooks/use-conversation-id", () => ({
  useConversationId: vi.fn(),
  useOptionalConversationId: vi.fn(),
}));

vi.mock("#/hooks/use-user-providers", () => ({
  useUserProviders: () => ({
    providers: [],
  }),
}));

vi.mock("#/hooks/use-conversation-name-context-menu", () => ({
  useConversationNameContextMenu: () => ({
    isOpen: false,
    contextMenuRef: { current: null },
    handleContextMenu: vi.fn(),
    handleClose: vi.fn(),
    handleRename: vi.fn(),
    handleDelete: vi.fn(),
  }),
}));

vi.mock("#/hooks/use-load-older-events", () => ({
  useLoadOlderEvents: vi.fn(),
}));

vi.mock("#/hooks/query/use-task-polling", () => ({
  useTaskPolling: vi.fn(),
}));

vi.mock("#/hooks/use-agent-state", () => ({
  useAgentState: vi.fn(() => ({
    curAgentState: AgentState.AWAITING_USER_INPUT,
  })),
  usePlanningAgentState: vi.fn(() => ({
    localPlanningConversationId: null,
    curPlanningAgentState: AgentState.AWAITING_USER_INPUT,
    isPlanningAgentRunning: false,
  })),
}));

const trackInitialQuerySubmittedMock = vi.fn();
const trackUserMessageSentMock = vi.fn();
vi.mock("#/hooks/use-tracking", () => ({
  useTracking: () => ({
    trackInitialQuerySubmitted: trackInitialQuerySubmittedMock,
    trackUserMessageSent: trackUserMessageSentMock,
  }),
}));

// Helper function to render with Router context
const renderChatInterfaceWithRouter = () =>
  renderWithProviders(
    <MemoryRouter>
      <ChatInterface />
    </MemoryRouter>,
  );

// Helper function to render with QueryClientProvider and Router (for newer tests)
const renderWithQueryClient = (
  ui: React.ReactElement,
  queryClient: QueryClient,
  route = "/test-conversation-id",
) =>
  render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[route]}>
        <Routes>
          <Route path="/:conversationId" element={ui} />
          <Route path="/" element={ui} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );

beforeEach(() => {
  useParamsMock.mockReturnValue({ conversationId: "test-conversation-id" });
  vi.mocked(useConversationId).mockReturnValue({
    conversationId: "test-conversation-id",
  });
  vi.mocked(useOptionalConversationId).mockReturnValue({
    conversationId: "test-conversation-id",
  });
  vi.mocked(useTaskPolling).mockReturnValue({
    isTask: false,
    taskId: null,
    conversationId: "test-conversation-id",
    task: undefined,
    taskStatus: undefined,
    taskDetail: undefined,
    taskError: null,
    isLoadingTask: false,
    repositoryInfo: {
      selectedRepository: undefined,
      selectedBranch: undefined,
      gitProvider: undefined,
    },
  });
  // Default: pagination disabled (hasMore=false) so unrelated tests don't
  // accidentally trigger loadOlder via the on-mount auto-trigger effect.
  // Tests that exercise pagination override this.
  vi.mocked(useLoadOlderEvents).mockReturnValue({
    isLoading: false,
    hasMore: false,
    loadOlder: vi.fn().mockResolvedValue(undefined),
  });
});

describe("ChatInterface - Chat Suggestions", () => {
  // Create a new QueryClient for each test
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    vi.mocked(useTaskPolling).mockReturnValue({
      isTask: false,
      taskId: null,
      conversationId: "test-conversation-id",
      task: undefined,
      taskStatus: undefined,
      taskDetail: undefined,
      taskError: null,
      isLoadingTask: false,
      repositoryInfo: {
        selectedRepository: undefined,
        selectedBranch: undefined,
        gitProvider: undefined,
      },
    });

    useOptimisticUserMessageStore.getState().clearPendingMessages();

    useErrorMessageStore.setState({
      errorMessage: null,
    });

    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({
      mutateAsync: vi
        .fn()
        .mockResolvedValue({ skipped_files: [], uploaded_files: [] }),
      isLoading: false,
    });
  });

  test("should hide chat suggestions when there is a user message", () => {
    const mockUserEvent: MessageEvent = {
      id: "msg-1",
      timestamp: "2025-07-01T00:00:00Z",
      source: "user",
      llm_message: {
        role: "user",
        content: [{ type: "text", text: "Hello" }],
      },
      activated_skills: [],
      extended_content: [],
    };

    useEventStore.setState({
      events: [mockUserEvent],
      eventIds: new Set(["msg-1"]),
      uiEvents: [mockUserEvent],
    });

    renderWithQueryClient(<ChatInterface />, queryClient);

    // Check if ChatSuggestions is not rendered with user events
    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
  });

  test("should hide chat suggestions when there is an optimistic user message", () => {
    useOptimisticUserMessageStore.getState().enqueuePendingMessage({
      conversationId: "test-conversation-id",
      text: "Optimistic message",
    });

    renderWithQueryClient(<ChatInterface />, queryClient);

    // Check if ChatSuggestions is not rendered with optimistic user message
    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
  });

  test("should hide chat suggestions while a cloud start task is provisioning", () => {
    vi.mocked(useTaskPolling).mockReturnValue({
      isTask: true,
      taskId: "abc",
      conversationId: null,
      task: undefined,
      taskStatus: "WORKING",
      taskDetail: undefined,
      taskError: null,
      isLoadingTask: false,
      repositoryInfo: {
        selectedRepository: undefined,
        selectedBranch: undefined,
        gitProvider: undefined,
      },
    });

    renderWithQueryClient(<ChatInterface />, queryClient, "/task-abc");

    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
  });

  test("should hide chat suggestions on a task route even when the task is READY", () => {
    vi.mocked(useTaskPolling).mockReturnValue({
      isTask: true,
      taskId: "abc",
      conversationId: null,
      task: undefined,
      taskStatus: "READY",
      taskDetail: undefined,
      taskError: null,
      isLoadingTask: false,
      repositoryInfo: {
        selectedRepository: undefined,
        selectedBranch: undefined,
        gitProvider: undefined,
      },
    });

    renderWithQueryClient(<ChatInterface />, queryClient, "/task-abc");

    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
  });
});

describe("ChatInterface - Empty state", () => {
  it.todo("should render suggestions if empty");

  it("should render the default suggestions", () => {
    renderChatInterfaceWithRouter();

    const suggestions = screen.getByTestId("chat-suggestions");
    const repoSuggestions = Object.keys(SUGGESTIONS.repo);

    // check that there are at most 4 suggestions displayed
    const displayedSuggestions = within(suggestions).getAllByRole("button");
    expect(displayedSuggestions.length).toBeLessThanOrEqual(4);

    // Check that each displayed suggestion is one of the repo suggestions
    displayedSuggestions.forEach((suggestion) => {
      expect(repoSuggestions).toContain(suggestion.textContent);
    });
  });

  it("hides the empty-state suggestions in an automation thread", () => {
    renderWithProviders(
      <MemoryRouter>
        <ChatInterface showEmptyStateSuggestions={false} />
      </MemoryRouter>,
    );

    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
  });
});

describe("ChatInterface - Scroll-up loads older events", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });

    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useErrorMessageStore.setState({ errorMessage: null });

    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({
      mutateAsync: vi.fn(),
      isLoading: false,
    });
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useEventStore.setState({
      events: [],
      eventIds: new Set(),
      uiEvents: [],
      loadedConversationId: null,
    });
    vi.clearAllMocks();
  });

  // Helper: install a controllable mock of useLoadOlderEvents and seed the
  // store with one renderable user message so the chat mounts a scroll area.
  const setupPaginationTest = () => {
    const loadOlder = vi.fn().mockResolvedValue(undefined);
    vi.mocked(useLoadOlderEvents).mockReturnValue({
      isLoading: false,
      hasMore: true,
      loadOlder,
    });
    const seedEvent: MessageEvent = {
      id: "msg-seed",
      timestamp: "2025-07-01T00:00:00Z",
      source: "user",
      llm_message: {
        role: "user",
        content: [{ type: "text", text: "Existing message" }],
      },
      activated_skills: [],
      extended_content: [],
    };
    useEventStore.setState({
      events: [seedEvent],
      eventIds: new Set(["msg-seed"]),
      uiEvents: [seedEvent],
      loadedConversationId: "test-conversation-id",
    });
    return loadOlder;
  };

  // The auto-scroll-to-bottom hook schedules a rAF that does
  // `dom.scrollTop = dom.scrollHeight`, which clobbers any value we set
  // here before the test's event fires. Pin `scrollTop` as a stable
  // getter so those assignments are no-ops.
  const setScrollMetrics = (
    el: HTMLElement,
    metrics: { scrollTop: number; scrollHeight: number; clientHeight: number },
  ) => {
    Object.defineProperty(el, "scrollTop", {
      configurable: true,
      get: () => metrics.scrollTop,
      set: () => {
        /* swallow assignments from auto-scroll-to-bottom */
      },
    });
    Object.defineProperty(el, "scrollHeight", {
      configurable: true,
      writable: true,
      value: metrics.scrollHeight,
    });
    Object.defineProperty(el, "clientHeight", {
      configurable: true,
      writable: true,
      value: metrics.clientHeight,
    });
  };

  it("calls loadOlder when the user scrolls near the top", async () => {
    const loadOlder = setupPaginationTest();
    renderWithQueryClient(<ChatInterface />, queryClient);

    const scrollContainer = document.querySelector(
      "[data-testid='chat-scroll-container']",
    ) as HTMLElement | null;
    expect(scrollContainer).not.toBeNull();

    // Pretend the user just scrolled near the top of an overflowing list.
    setScrollMetrics(scrollContainer!, {
      scrollTop: 0,
      scrollHeight: 5000,
      clientHeight: 800,
    });
    // Drop any on-mount auto-trigger so we exclusively assert the scroll path.
    await new Promise((r) => {
      setTimeout(r, 0);
    });
    loadOlder.mockClear();

    fireEvent.scroll(scrollContainer!);

    await new Promise((r) => {
      setTimeout(r, 0);
    });

    expect(loadOlder).toHaveBeenCalledTimes(1);
  });

  it("does not restore scroll geometry saved by a previous conversation", async () => {
    const loadOlder = setupPaginationTest();
    const renderChat = () => (
      <QueryClientProvider client={queryClient}>
        <MemoryRouter>
          <ChatInterface />
        </MemoryRouter>
      </QueryClientProvider>
    );
    const view = render(renderChat());

    const scrollContainer = document.querySelector(
      "[data-testid='chat-scroll-container']",
    ) as HTMLElement;
    setScrollMetrics(scrollContainer, {
      scrollTop: 50,
      scrollHeight: 5000,
      clientHeight: 800,
    });

    await new Promise((resolve) => {
      setTimeout(resolve, 0);
    });
    loadOlder.mockClear();
    fireEvent.scroll(scrollContainer);
    expect(loadOlder).toHaveBeenCalledTimes(1);

    vi.mocked(useConversationId).mockReturnValue({
      conversationId: "next-conversation-id",
    });
    vi.mocked(useOptionalConversationId).mockReturnValue({
      conversationId: "next-conversation-id",
    });
    view.rerender(renderChat());

    const setScrollTop = vi.fn();
    Object.defineProperty(scrollContainer, "scrollTop", {
      configurable: true,
      get: () => 0,
      set: setScrollTop,
    });
    Object.defineProperty(scrollContainer, "scrollHeight", {
      configurable: true,
      value: 6000,
    });

    const nextConversationEvent: MessageEvent = {
      id: "msg-next-conversation",
      timestamp: "2025-07-02T00:00:00Z",
      source: "user",
      llm_message: {
        role: "user",
        content: [{ type: "text", text: "Next conversation message" }],
      },
      activated_skills: [],
      extended_content: [],
    };
    act(() => {
      useEventStore.getState().addEvent(nextConversationEvent);
    });

    // Restoring the previous conversation's geometry would assign
    // prevTop + (newHeight - prevHeight) = 50 + (6000 - 5000) = 1050.
    expect(setScrollTop).not.toHaveBeenCalledWith(1050);
  });

  it.each(["cached", "hydrated"])(
    "does not fetch older history before the initial bottom scroll (%s)",
    async (mode) => {
      setupPaginationTest();
      const initialEvents = useEventStore.getState().events;
      if (mode === "hydrated") {
        useEventStore
          .getState()
          .clearEventsForConversation("test-conversation-id");
      }
      function HydratedChat() {
        useLayoutEffect(() => {
          if (mode === "hydrated")
            useEventStore.getState().addEvents(initialEvents);
        }, []);
        return <ChatInterface />;
      }
      const actual = await vi.importActual<
        typeof import("#/hooks/use-load-older-events")
      >("#/hooks/use-load-older-events");
      vi.mocked(useLoadOlderEvents).mockImplementation(
        actual.useLoadOlderEvents,
      );
      const { CONVERSATION_QUERY_KEYS } =
        await import("#/hooks/query/query-keys");
      const backend = makeDefaultLocalBackend() ?? NO_BACKEND;
      queryClient.setQueryData(
        CONVERSATION_QUERY_KEYS.detail(
          "test-conversation-id",
          backend.id,
          null,
        ),
        { conversation_id: "test-conversation-id", conversation_url: null },
      );
      const { default: events } =
        await import("#/api/event-service/event-service.api");
      const search = vi
        .spyOn(events, "searchEvents")
        .mockImplementation((_id, _url, _key, options) =>
          options?.timestampLt
            ? Promise.resolve({ items: [], next_page_id: null })
            : new Promise(() => {}),
        );
      vi.spyOn(HTMLElement.prototype, "scrollHeight", "get").mockImplementation(
        function (this: HTMLElement) {
          return this.querySelector('[data-testid="user-message"]')
            ? 5000
            : 500;
        },
      );
      vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(
        800,
      );
      vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);

      renderWithQueryClient(<HydratedChat />, queryClient);
      const olderCalls = () =>
        search.mock.calls.filter((call) => call[3]?.timestampLt);
      expect(olderCalls()).toHaveLength(0);

      fireEvent.wheel(screen.getByTestId("chat-scroll-container"), {
        deltaY: -100,
      });
      await waitFor(() => expect(olderCalls()).toHaveLength(1));
    },
  );

  it("auto-loads older events when the chat content does not overflow the viewport", async () => {
    // No overflow ⇒ no scrollbar ⇒ user can't trigger loadOlder by
    // scrolling. The component must auto-trigger via useEffect.
    const loadOlder = setupPaginationTest();
    renderWithQueryClient(<ChatInterface />, queryClient);

    // Allow the on-mount auto-trigger useEffect to fire.
    await new Promise((r) => {
      setTimeout(r, 0);
    });

    expect(loadOlder).toHaveBeenCalled();
  });

  it("loads older events when the user wheels up while pinned at scrollTop=0", async () => {
    // Overscroll-at-top: scrollTop is already 0 so the browser does not
    // dispatch a scroll event. Wheel handler must catch this.
    const loadOlder = setupPaginationTest();
    renderWithQueryClient(<ChatInterface />, queryClient);

    const scrollContainer = document.querySelector(
      "[data-testid='chat-scroll-container']",
    ) as HTMLElement | null;
    expect(scrollContainer).not.toBeNull();

    // Plenty of scrollable content overhead so the no-overflow branch
    // doesn't claim the call — we want to exercise the wheel path.
    setScrollMetrics(scrollContainer!, {
      scrollTop: 0,
      scrollHeight: 10000,
      clientHeight: 800,
    });

    // Let any on-mount auto-trigger settle.
    await new Promise((r) => {
      setTimeout(r, 0);
    });
    loadOlder.mockClear();

    // User is pinned at the top and wheels upward — no scroll event
    // would fire here in a real browser.
    fireEvent.wheel(scrollContainer!, { deltaY: -100 });

    await new Promise((r) => {
      setTimeout(r, 0);
    });

    expect(loadOlder).toHaveBeenCalledTimes(1);
  });

  it("shows an error banner if loading older events fails", async () => {
    // This test exercises the real useLoadOlderEvents (so a rejected
    // searchEvents propagates through to the chat's error banner).
    // Override the global mock with the actual implementation.
    const actualLoadOlderModule = await vi.importActual<
      typeof import("#/hooks/use-load-older-events")
    >("#/hooks/use-load-older-events");
    vi.mocked(useLoadOlderEvents).mockImplementation(
      actualLoadOlderModule.useLoadOlderEvents,
    );

    const seedEvent: MessageEvent = {
      id: "msg-seed",
      timestamp: "2025-07-01T00:00:00Z",
      source: "user",
      llm_message: {
        role: "user",
        content: [{ type: "text", text: "Existing message" }],
      },
      activated_skills: [],
      extended_content: [],
    };
    useEventStore.setState({
      events: [seedEvent],
      eventIds: new Set(["msg-seed"]),
      uiEvents: [seedEvent],
      loadedConversationId: "test-conversation-id",
    });

    const useUserConversationModule =
      await import("#/hooks/query/use-user-conversation");
    vi.spyOn(useUserConversationModule, "useUserConversation").mockReturnValue({
      data: {
        conversation_id: "test-conversation-id",
        conversation_url: "https://example.com",
        session_api_key: "k",
        conversation_version: "V1",
      },
      isLoading: false,
      isPending: false,
      isError: false,
      error: null,
      refetch: vi.fn(),
    } as unknown as ReturnType<
      typeof useUserConversationModule.useUserConversation
    >);

    const eventServiceModule =
      await import("#/api/event-service/event-service.api");
    vi.spyOn(eventServiceModule.default, "searchEvents").mockRejectedValue(
      new Error("Older events request failed"),
    );

    renderWithQueryClient(<ChatInterface />, queryClient);

    const scrollContainer = document.querySelector(
      "[data-testid='chat-scroll-container']",
    ) as HTMLElement | null;
    expect(scrollContainer).not.toBeNull();

    Object.defineProperty(scrollContainer!, "scrollTop", {
      configurable: true,
      writable: true,
      value: 0,
    });
    Object.defineProperty(scrollContainer!, "scrollHeight", {
      configurable: true,
      writable: true,
      value: 5000,
    });

    scrollContainer!.dispatchEvent(new Event("scroll", { bubbles: true }));

    expect(
      await screen.findByText("Older events request failed"),
    ).toBeInTheDocument();
  });

  it("renders renderable agent events even when the loaded window has no user message (so the user has something to scroll up from)", () => {
    // Simulate the lazy-loaded "50 most recent" window landing in the
    // store with only agent / environment events — the original user
    // prompt is older than this window.
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const agentAction: any = {
      id: "act-1",
      timestamp: "2025-07-01T00:00:10Z",
      source: "agent",
      kind: "ActionEvent",
      action: {
        kind: "ExecuteBashAction",
        command: "ls",
      },
      tool_name: "terminal",
      tool_call_id: "call-1",
      tool_call: {
        id: "call-1",
        name: "terminal",
        arguments: { command: "ls" },
      },
      llm_response_id: "resp-1",
      thought: [],
      reasoning_content: "",
      thinking_blocks: [],
    };

    useEventStore.setState({
      events: [agentAction],
      eventIds: new Set(["act-1"]),
      uiEvents: [agentAction],
    });

    renderWithQueryClient(<ChatInterface />, queryClient);

    // The scroll container exists (so the user can scroll up to load older).
    const scrollContainer = document.querySelector(
      "[data-testid='chat-scroll-container']",
    ) as HTMLElement | null;
    expect(scrollContainer).not.toBeNull();

    // ChatSuggestions should NOT take over the chat area when agent
    // actions are present in the loaded window.
    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();

    // The Messages list should be rendered (the bug was that it was
    // gated on `conversationUserEventsExist` and stayed hidden here,
    // leaving a blank chat with nothing to scroll).
    expect(scrollContainer!.children.length).toBeGreaterThan(0);
  });
});

describe("ChatInterface - Pending message queue", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    mockSend.mockReset();
    queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useErrorMessageStore.setState({ errorMessage: null });
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({
      mutateAsync: vi
        .fn()
        .mockResolvedValue({ skipped_files: [], uploaded_files: [] }),
      isLoading: false,
    });
    useEventStore.setState({
      events: [],
      eventIds: new Set(),
      uiEvents: [],
    });
  });

  afterEach(() => {
    useOptimisticUserMessageStore.getState().clearPendingMessages();
  });

  function submitMessage(text: string) {
    // The chat input is a contenteditable div; the conversation store exposes
    // `submittedMessage` which CustomChatInput watches and forwards to the
    // ChatInterface's `onSubmit` handler. Driving that store directly is the
    // most reliable way to simulate "the user pressed send" in jsdom.
    act(() => {
      useConversationStore.setState({ submittedMessage: text });
    });
  }

  function renderInterface() {
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/test-conversation-id"]}>
          <Routes>
            <Route path=":conversationId" element={<ChatInterface />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
  }

  it("shows resume progress in place of the connection warning only while a send waits", async () => {
    const conversationId = "test-conversation-id";
    const queryKey = [
      "user",
      "conversation",
      conversationId,
      (makeDefaultLocalBackend() ?? NO_BACKEND).id,
      null,
    ];
    queryClient.setQueryData(queryKey, {
      id: conversationId,
      sandbox_status: "PAUSED",
    });
    const id = useOptimisticUserMessageStore
      .getState()
      .enqueuePendingMessage({ conversationId, text: "resume my work" });
    useErrorMessageStore.setState({
      errorMessage: SERVER_CONNECTION_ERROR_MESSAGE,
      errorType: "connection",
      errorCode: null,
    });
    renderInterface();
    expect(
      screen.getByText(I18nKey.CHAT_INTERFACE$RESUMING_SANDBOX),
    ).toBeVisible();
    expect(
      screen.queryByText(SERVER_CONNECTION_ERROR_MESSAGE),
    ).not.toBeInTheDocument();

    act(() => useErrorMessageStore.setState({ errorType: "conversation" }));
    expect(screen.getByText(SERVER_CONNECTION_ERROR_MESSAGE)).toBeVisible();
    act(() =>
      useErrorMessageStore.setState({
        errorMessage: "Resume permission denied",
      }),
    );
    expect(screen.getByText("Resume permission denied")).toBeVisible();
    act(() => {
      useErrorMessageStore.setState({
        errorMessage: SERVER_CONNECTION_ERROR_MESSAGE,
        errorType: "connection",
        errorCode: null,
      });
      useOptimisticUserMessageStore
        .getState()
        .markPendingMessageError(id, "Resume failed");
    });
    expect(screen.getByText(SERVER_CONNECTION_ERROR_MESSAGE)).toBeVisible();
    expect(screen.getByTestId("chat-message-retry")).toBeVisible();
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$RESUMING_SANDBOX),
    ).not.toBeInTheDocument();
  });

  it("shows the message in 'sending' state immediately when submitted", async () => {
    let resolveSend: ((value: unknown) => void) | undefined;
    mockSend.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveSend = resolve;
        }),
    );

    renderInterface();
    submitMessage("hello world");

    const pendingMessage = await screen.findByTestId("user-message");
    expect(pendingMessage).toHaveTextContent("hello world");
    expect(pendingMessage).toHaveAttribute("data-pending-status", "sending");
    expect(screen.getByTestId("chat-message-sending")).toBeInTheDocument();
    expect(screen.queryByTestId("chat-message-retry")).not.toBeInTheDocument();

    resolveSend?.({ queued: false });
  });

  it("flips the message to 'error' with a retry link when send rejects", async () => {
    mockSend.mockRejectedValue(new Error("network down"));

    renderInterface();
    submitMessage("hello");

    await waitFor(() => {
      expect(screen.getByTestId("user-message")).toHaveAttribute(
        "data-pending-status",
        "error",
      );
    });
    expect(screen.getByTestId("chat-message-error")).toBeInTheDocument();
    expect(screen.getByTestId("chat-message-retry")).toBeInTheDocument();
  });

  it("queues multiple submitted messages, each with its own pending entry", async () => {
    mockSend.mockResolvedValue({ queued: false });

    renderInterface();
    submitMessage("first");
    submitMessage("second");

    await waitFor(() => {
      expect(screen.getAllByTestId("user-message")).toHaveLength(2);
    });
    const messages = screen.getAllByTestId("user-message");
    expect(messages[0]).toHaveTextContent("first");
    expect(messages[1]).toHaveTextContent("second");
  });

  function seedResolvedConversation(sandboxStatus = "RUNNING") {
    // The banner belongs to Projects, an experimental feature.
    queryClient.setQueryData(
      experimentalFeaturesQueryKey(makeDefaultLocalBackend() ?? NO_BACKEND),
      [{ key: "projects", label: "Projects", description: "", enabled: true }],
    );
    queryClient.setQueryData(
      [
        "user",
        "conversation",
        "test-conversation-id",
        (makeDefaultLocalBackend() ?? NO_BACKEND).id,
        null,
      ],
      {
        id: "test-conversation-id",
        sandbox_status: sandboxStatus,
        tags: { resolved: "auto", project: "abc" },
      },
    );
  }

  it("shows the resolved banner above a usable composer", () => {
    seedResolvedConversation();

    renderInterface();

    const banner = screen.getByTestId("resolved-conversation-banner");
    expect(banner).toHaveTextContent(I18nKey.CHAT_INTERFACE$RESOLVED_TITLE);
    expect(screen.getByTestId("chat-input")).toHaveAttribute(
      "contenteditable",
      "true",
    );
    expect(
      banner.compareDocumentPosition(screen.getByTestId("chat-input")) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("does not show the resolved banner on an archived conversation", () => {
    seedResolvedConversation("MISSING");

    renderInterface();

    expect(
      screen.getByTestId("archived-conversation-banner"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("resolved-conversation-banner"),
    ).not.toBeInTheDocument();
  });
});

describe("ChatInterface - Saved draft after submit", () => {
  const CONVERSATION_ID = "test-conversation-id";
  let listProfilesSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    // jsdom has no innerText, which the composer reads its text from.
    Object.defineProperty(HTMLElement.prototype, "innerText", {
      configurable: true,
      get(this: HTMLElement) {
        return this.textContent ?? "";
      },
    });
    mockSend.mockReset();
    mockSend.mockResolvedValue({ queued: false });
    localStorage.clear();
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({ mutateAsync: vi.fn(), isLoading: false });
    listProfilesSpy = vi
      .spyOn(ProfilesService, "listProfiles")
      .mockResolvedValue({
        profiles: [],
        active_profile: null,
      } as Awaited<ReturnType<typeof ProfilesService.listProfiles>>);
  });

  afterEach(() => {
    // Unmount before restoring mocks, so no late re-render reads a restored mock.
    cleanup();
    Reflect.deleteProperty(HTMLElement.prototype, "innerText");
    listProfilesSpy.mockRestore();
    useOptimisticUserMessageStore.getState().clearPendingMessages();
  });

  function renderInterface() {
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter initialEntries={[`/${CONVERSATION_ID}`]}>
          <Routes>
            <Route path=":conversationId" element={<ChatInterface />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
  }

  async function typeAndWaitForSavedDraft(text: string) {
    const input = screen.getByTestId("chat-input");
    input.textContent = text;
    fireEvent.input(input);
    // The draft is saved after the input debounce.
    await waitFor(
      () =>
        expect(getConversationState(CONVERSATION_ID).draftMessage).toBe(text),
      { timeout: 2000 },
    );
    return input;
  }

  it.each(["/model", "/new"])(
    "clears the saved draft of a %s command that the chat handles itself",
    async (command) => {
      renderInterface();
      const input = await typeAndWaitForSavedDraft(command);

      fireEvent.keyDown(input, { key: "Enter" });

      expect(input).toHaveTextContent("");
      expect(getConversationState(CONVERSATION_ID).draftMessage).toBeNull();
      expect(mockSend).not.toHaveBeenCalled();
    },
  );

  it("keeps the saved draft of a sent message until the agent confirms it", async () => {
    renderInterface();
    const input = await typeAndWaitForSavedDraft("hello");

    fireEvent.keyDown(input, { key: "Enter" });

    await waitFor(() => expect(mockSend).toHaveBeenCalled());
    expect(getConversationState(CONVERSATION_ID).draftMessage).toBe("hello");
  });
});

describe("ChatInterface - Auto-scroll on submit (issue #817)", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    mockSend.mockReset();
    mockSend.mockResolvedValue({ queued: false });
    queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useErrorMessageStore.setState({ errorMessage: null });
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({
      mutateAsync: vi
        .fn()
        .mockResolvedValue({ skipped_files: [], uploaded_files: [] }),
      isLoading: false,
    });
    useEventStore.setState({
      events: [],
      eventIds: new Set(),
      uiEvents: [],
    });
  });

  afterEach(() => {
    useOptimisticUserMessageStore.getState().clearPendingMessages();
  });

  it("scrolls to bottom when a new prompt is submitted while the user is scrolled up", async () => {
    // Arrange: render and grab the chat scroll container.
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/test-conversation-id"]}>
          <Routes>
            <Route path=":conversationId" element={<ChatInterface />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    const scrollContainer = document.querySelector(
      "[data-testid='chat-scroll-container']",
    ) as HTMLElement | null;
    expect(scrollContainer).not.toBeNull();

    // Let the mount-time auto-scroll rAF (which re-arms autoScroll=true)
    // run and settle BEFORE the scroll-up sim. Otherwise that rAF would
    // fire later and undo the autoScroll=false precondition for the bug.
    await new Promise((r) => {
      setTimeout(r, 0);
    });

    // Capture every scrollTop write so we can detect the rAF inside
    // scrollDomToBottom landing `dom.scrollTop = dom.scrollHeight`.
    const scrollWrites: number[] = [];
    let scrollTopRead = 200;
    Object.defineProperty(scrollContainer!, "scrollTop", {
      configurable: true,
      get: () => scrollTopRead,
      set: (value: number) => {
        scrollWrites.push(value);
      },
    });
    Object.defineProperty(scrollContainer!, "scrollHeight", {
      configurable: true,
      writable: true,
      value: 10000,
    });
    Object.defineProperty(scrollContainer!, "clientHeight", {
      configurable: true,
      writable: true,
      value: 800,
    });

    // Simulate the user scrolling up: first event seeds prev=200, the
    // second event at scrollTop=50 is detected as scrolling up and flips
    // the hook's `autoScroll` to false (the precondition for the bug).
    fireEvent.scroll(scrollContainer!);
    scrollTopRead = 50;
    fireEvent.scroll(scrollContainer!);
    scrollWrites.length = 0;

    // Act: submit a new prompt (same path InteractiveChatBox uses).
    act(() => {
      useConversationStore.setState({ submittedMessage: "hello" });
    });

    // Assert: scrollDomToBottom landed scrollHeight onto scrollTop even
    // though autoScroll was off. Without the fix the auto-scroll effect
    // would skip the call and `scrollWrites` would stay empty.
    await waitFor(() => {
      expect(scrollWrites).toContain(10000);
    });
  });

  it("follows the live goal banner into view when an active goal advances", async () => {
    vi.mocked(useOptionalConversationId).mockReturnValue({
      conversationId: "test-conversation-id",
    });
    useGoalStore.setState({ statusByConversation: {} });

    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/test-conversation-id"]}>
          <Routes>
            <Route path=":conversationId" element={<ChatInterface />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    const scrollContainer = document.querySelector(
      "[data-testid='chat-scroll-container']",
    ) as HTMLElement | null;
    expect(scrollContainer).not.toBeNull();

    // Let the mount-time auto-scroll settle; the user stays pinned to the
    // bottom (autoScroll=true) since we never simulate a scroll-up.
    await new Promise((r) => {
      setTimeout(r, 0);
    });

    const scrollWrites: number[] = [];
    Object.defineProperty(scrollContainer!, "scrollTop", {
      configurable: true,
      get: () => 9200,
      set: (value: number) => {
        scrollWrites.push(value);
      },
    });
    Object.defineProperty(scrollContainer!, "scrollHeight", {
      configurable: true,
      writable: true,
      value: 10000,
    });
    Object.defineProperty(scrollContainer!, "clientHeight", {
      configurable: true,
      writable: true,
      value: 800,
    });
    scrollWrites.length = 0;

    // Act: an in-progress goal advances — a store update only, with no change
    // to `renderableEvents` (in-progress goal events are filtered out).
    act(() => {
      useGoalStore.getState().setStatus("test-conversation-id", {
        active: true,
        status: "running",
        iteration: 1,
        max_iterations: 10,
        objective: "make pytest pass",
        verdict: { score: 0.5, complete: false, missing: "needs tests" },
      });
    });

    // Assert: the bottom-following effect scrolled the banner into view.
    // Without wiring the active goal status into that effect, scrollWrites
    // would stay empty.
    await waitFor(() => {
      expect(scrollWrites).toContain(10000);
    });
  });
});

describe("ChatInterface - Status Indicator", () => {
  it("shows the running step as the last line of the chat instead of a chip", () => {
    const terminalAction: ActionEvent = {
      id: "action-running-terminal",
      timestamp: "2026-07-27T18:00:00Z",
      source: "agent",
      thought: [],
      thinking_blocks: [],
      action: {
        kind: "TerminalAction",
        command: "git status",
        is_input: false,
        timeout: null,
        reset: false,
      },
      tool_name: "terminal",
      tool_call_id: "tool-running-terminal",
      tool_call: {
        id: "tool-running-terminal",
        type: "function",
        function: {
          name: "terminal",
          arguments: '{"command":"git status"}',
        },
      },
      llm_response_id: "response-running-terminal",
      security_risk: SecurityRisk.LOW,
    };
    useEventStore.setState({
      events: [terminalAction],
      eventIds: new Set([terminalAction.id]),
      uiEvents: [terminalAction],
    });
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.RUNNING,
    });

    renderChatInterfaceWithRouter();

    expect(screen.queryByTestId("live-activity-chip")).not.toBeInTheDocument();
    const live = screen.getByTestId("event-group-toggle");
    expect(live).toHaveTextContent("ACTION_MESSAGE$RUN");
    expect(live.querySelector('[data-testid="spinner-icon"]')).not.toBeNull();
  });

  it("hides the live activity chip when the agent is no longer running", () => {
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.PAUSED,
    });

    renderChatInterfaceWithRouter();

    expect(screen.queryByTestId("live-activity-chip")).not.toBeInTheDocument();
  });

  it("should render ChatStatusIndicator when agent is not awaiting user input / conversation is NOT ready", () => {
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.LOADING,
    });

    renderChatInterfaceWithRouter();

    expect(screen.getByTestId("chat-status-indicator")).toBeInTheDocument();
  });

  it("should NOT render ChatStatusIndicator when agent is awaiting user input / conversation is ready", () => {
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.AWAITING_USER_INPUT,
    });

    renderChatInterfaceWithRouter();

    expect(
      screen.queryByTestId("chat-status-indicator"),
    ).not.toBeInTheDocument();
  });
});

describe("ChatInterface - Tracking", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    vi.clearAllMocks();
    mockSend.mockResolvedValue({ queued: false });
    queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useErrorMessageStore.setState({ errorMessage: null });
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({
      mutateAsync: vi
        .fn()
        .mockResolvedValue({ skipped_files: [], uploaded_files: [] }),
      isLoading: false,
    });
    useEventStore.setState({ events: [], eventIds: new Set(), uiEvents: [] });
  });

  function renderInterface() {
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/test-conversation-id"]}>
          <Routes>
            <Route path=":conversationId" element={<ChatInterface />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
  }

  it("calls trackInitialQuerySubmitted when the first message is sent (empty conversation)", async () => {
    renderInterface();

    act(() => {
      useConversationStore.setState({ submittedMessage: "my first task" });
    });

    await waitFor(() => {
      expect(trackInitialQuerySubmittedMock).toHaveBeenCalledWith(
        expect.objectContaining({
          queryCharacterLength: "my first task".length,
        }),
      );
    });
  });

  it("calls trackUserMessageSent when a follow-up message is sent (non-empty conversation)", async () => {
    // totalEvents = uiEvents.filter(shouldRenderAgentServerEvent).length.
    // A MessageEvent (has llm_message.role + content) passes that filter,
    // so seeding uiEvents with one makes totalEvents = 1.
    useEventStore.setState({
      events: [],
      eventIds: new Set(),
      uiEvents: [
        {
          id: "e1",
          source: "user",
          llm_message: { role: "user", content: "prior message" },
        } as never,
      ],
    });

    renderInterface();

    act(() => {
      useConversationStore.setState({ submittedMessage: "follow-up" });
    });

    await waitFor(() => {
      expect(trackUserMessageSentMock).toHaveBeenCalledWith(
        expect.objectContaining({
          currentMessageLength: "follow-up".length,
        }),
      );
    });
    expect(trackInitialQuerySubmittedMock).not.toHaveBeenCalled();
  });
});

describe("ChatInterface - Build plan keyboard shortcut", () => {
  let queryClient: QueryClient;

  const BUILD_PROMPT =
    "Execute the plan based on the .agents_tmp/PLAN.md file.";

  beforeEach(() => {
    vi.clearAllMocks();
    mockSend.mockResolvedValue({ queued: false });
    queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useErrorMessageStore.setState({ errorMessage: null });
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({
      mutateAsync: vi
        .fn()
        .mockResolvedValue({ skipped_files: [], uploaded_files: [] }),
      isLoading: false,
    });
    useEventStore.setState({ events: [], eventIds: new Set(), uiEvents: [] });
  });

  function renderInterface() {
    render(
      <QueryClientProvider client={queryClient}>
        <MemoryRouter initialEntries={["/test-conversation-id"]}>
          <Routes>
            <Route path=":conversationId" element={<ChatInterface />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    );
  }

  const pressBuildShortcut = () => {
    fireEvent.keyDown(document, { key: "Enter", metaKey: true });
    fireEvent.keyDown(document, { key: "Enter", ctrlKey: true });
  };

  const sentBuildPrompt = () =>
    mockSend.mock.calls.some(([message]) =>
      JSON.stringify(message).includes(BUILD_PROMPT),
    );

  it("does not send the build prompt in code mode", () => {
    act(() => {
      useConversationStore.setState({
        conversationMode: "code",
        planContent: null,
      });
    });

    renderInterface();
    pressBuildShortcut();

    expect(sentBuildPrompt()).toBe(false);
  });

  it("does not send the build prompt in code mode when a plan exists", () => {
    act(() => {
      useConversationStore.setState({
        conversationMode: "code",
        planContent: "# Plan\n\n- step one",
      });
    });

    renderInterface();
    pressBuildShortcut();

    expect(sentBuildPrompt()).toBe(false);
  });

  it("does not send the build prompt in plan mode when no plan exists", () => {
    act(() => {
      useConversationStore.setState({
        conversationMode: "plan",
        planContent: null,
      });
    });

    renderInterface();
    pressBuildShortcut();

    expect(sentBuildPrompt()).toBe(false);
  });

  it("sends the build prompt in plan mode when a plan exists", async () => {
    act(() => {
      useConversationStore.setState({
        conversationMode: "plan",
        planContent: "# Plan\n\n- step one",
      });
    });

    renderInterface();
    fireEvent.keyDown(document, { key: "Enter", metaKey: true });

    await waitFor(() => {
      expect(sentBuildPrompt()).toBe(true);
    });
  });

  it("sends the build prompt from the empty composer when the chat re-renders during the keypress", async () => {
    act(() => {
      useConversationStore.setState({
        conversationMode: "plan",
        planContent: "# Plan\n\n- step one",
      });
    });
    // In the app React's root listeners sit on `document` ahead of this
    // shortcut, and the browser commits the composer's keydown update between
    // listeners. Commit a re-render at that point.
    const commitMidKeypress = () => {
      flushSync(() => {
        useConversationStore.setState({
          planContent: "# Plan\n\n- step one\n- step two",
        });
      });
    };
    document.addEventListener("keydown", commitMidKeypress, { once: true });
    renderInterface();
    const composer = screen.getByTestId("chat-input");
    composer.focus();

    composer.dispatchEvent(
      new KeyboardEvent("keydown", {
        key: "Enter",
        ctrlKey: true,
        bubbles: true,
        cancelable: true,
      }),
    );

    await waitFor(() => {
      expect(sentBuildPrompt()).toBe(true);
    });
  });

  it("leaves Ctrl+Enter to a pending confirmation", () => {
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.AWAITING_USER_CONFIRMATION,
    });
    act(() => {
      useConversationStore.setState({
        conversationMode: "plan",
        planContent: "# Plan\n\n- step one",
      });
    });

    try {
      renderInterface();
      pressBuildShortcut();

      expect(sentBuildPrompt()).toBe(false);
    } finally {
      vi.mocked(useAgentState).mockReturnValue({
        curAgentState: AgentState.AWAITING_USER_INPUT,
      });
    }
  });

  it("leaves Ctrl+Enter to the composer when it has text", () => {
    act(() => {
      useConversationStore.setState({
        conversationMode: "plan",
        planContent: "# Plan\n\n- step one",
      });
    });
    renderInterface();
    const composer = screen.getByTestId("chat-input");
    composer.focus();
    composer.textContent = "Refine step one";
    fireEvent.input(composer);

    fireEvent.keyDown(composer, { key: "Enter", ctrlKey: true });

    expect(sentBuildPrompt()).toBe(false);
  });

  it("does not trigger Build on a repeated Ctrl/Cmd+Enter while an attachment upload is pending", async () => {
    const file = new File(["notes"], "notes.txt", { type: "text/plain" });
    let finishUpload!: (result: {
      skipped_files: [];
      uploaded_files: string[];
    }) => void;
    const upload = vi.fn(
      () =>
        new Promise((resolve) => {
          finishUpload = resolve;
        }),
    );
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({
      mutateAsync: upload,
      isLoading: false,
    });
    act(() => {
      useConversationStore.getState().clearAllFiles();
      useConversationStore.getState().addFiles([file]);
      useConversationStore.setState({
        conversationMode: "plan",
        planContent: "# Plan\n\n- step one",
      });
    });

    try {
      renderInterface();
      const composer = screen.getByTestId("chat-input");
      Object.defineProperty(composer, "innerText", {
        configurable: true,
        get() {
          return this.textContent ?? "";
        },
      });
      composer.focus();
      composer.textContent = "Refine step one";
      fireEvent.input(composer);

      fireEvent.keyDown(composer, { key: "Enter", ctrlKey: true });
      await waitFor(() => expect(upload).toHaveBeenCalledTimes(1));
      await waitFor(() =>
        expect(composer).not.toHaveAttribute("contenteditable", "true"),
      );

      // Repeated Ctrl/Cmd+Enter while the read-only composer still has focus
      // must neither trigger Build nor start a second upload.
      fireEvent.keyDown(composer, { key: "Enter", ctrlKey: true });
      fireEvent.keyDown(composer, { key: "Enter", metaKey: true });
      await act(async () => {
        await Promise.resolve();
      });

      expect(sentBuildPrompt()).toBe(false);
      expect(upload).toHaveBeenCalledTimes(1);
      expect(useConversationStore.getState().conversationMode).toBe("plan");
      expect(composer.textContent).toBe("Refine step one");

      await act(async () => {
        finishUpload({ skipped_files: [], uploaded_files: [file.name] });
      });
      await waitFor(() => expect(mockSend).toHaveBeenCalledTimes(1));
      expect(sentBuildPrompt()).toBe(false);
    } finally {
      act(() => {
        useConversationStore.getState().clearAllFiles();
      });
    }
  });
});

describe("ChatInterface - initial attachment recovery", () => {
  it("captures the submitted draft before an attachment upload yields to a newer edit", async () => {
    localStorage.clear();
    sessionStorage.clear();
    useConversationStore.getState().resetConversationState();
    useConversationStore.getState().clearMessageToSend();
    useConversationStore.getState().clearAllFiles();
    useErrorMessageStore.getState().removeErrorMessage();
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useEventStore.setState({ events: [], eventIds: new Set(), uiEvents: [] });
    const file = new File(["notes"], "notes.txt");
    useConversationStore.getState().addFiles([file]);
    let finishUpload!: (result: {
      skipped_files: [];
      uploaded_files: string[];
    }) => void;
    const upload = vi.fn(
      () =>
        new Promise((resolve) => {
          finishUpload = resolve;
        }),
    );
    vi.mocked(useUnifiedUploadFiles).mockReturnValue({
      mutateAsync: upload,
      isLoading: false,
    } as never);
    vi.mocked(useConfig).mockReturnValue({ data: {} } as never);
    mockSend.mockReset().mockResolvedValue({ queued: false });
    setConversationState("test-conversation-id", {
      draftMessage: "Read my notes",
    });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const page = renderWithQueryClient(<ChatInterface />, queryClient);
    const input = screen.getByTestId("chat-input");
    Object.defineProperty(input, "innerText", {
      configurable: true,
      get() {
        return this.textContent ?? "";
      },
    });
    input.textContent = "Read my notes";
    fireEvent.input(input);
    const submittedRevision = getConversationDraftRevision(
      "test-conversation-id",
    );
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(upload).toHaveBeenCalledOnce());

    // The same text typed again while upload is in flight is a different draft.
    input.textContent = "Read my notes";
    fireEvent.input(input);
    expect(getConversationDraftRevision("test-conversation-id")).not.toBe(
      submittedRevision,
    );
    await act(async () =>
      finishUpload({ skipped_files: [], uploaded_files: [file.name] }),
    );
    await waitFor(() => expect(mockSend).toHaveBeenCalledOnce());
    expect(
      useOptimisticUserMessageStore.getState().pendingMessages[0].draftRevision,
    ).toBe(submittedRevision);
    page.unmount();
    queryClient.clear();
  });

  it("keeps a second failed upload unsent and clears the error after a successful retry", async () => {
    localStorage.clear();
    sessionStorage.clear();
    useConversationStore.getState().resetConversationState();
    useConversationStore.getState().clearMessageToSend();
    const file = new File(["notes"], "notes.txt");
    const upload = vi
      .fn()
      .mockResolvedValueOnce({
        skipped_files: [{ name: file.name, reason: "Interrupted" }],
        uploaded_files: [],
      })
      .mockResolvedValueOnce({
        skipped_files: [],
        uploaded_files: [file.name],
      });
    vi.mocked(useUnifiedUploadFiles).mockReturnValue({
      mutateAsync: upload,
      isLoading: false,
    } as never);
    vi.mocked(useConfig).mockReturnValue({ data: {} } as never);
    mockSend.mockReset();
    mockSend.mockResolvedValue({ queued: false });
    useEventStore.setState({ events: [], eventIds: new Set(), uiEvents: [] });
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useConversationStore.getState().clearAllFiles();
    useConversationStore.getState().addFiles([file]);
    useErrorMessageStore
      .getState()
      .setErrorMessage(
        "Upload failed",
        "conversation",
        "StartupAttachmentUploadFailed",
      );
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const page = renderWithQueryClient(<ChatInterface />, queryClient);
    const input = screen.getByTestId("chat-input");
    Object.defineProperty(input, "innerText", {
      configurable: true,
      get() {
        return this.textContent ?? "";
      },
    });
    input.textContent = "Read my notes";
    fireEvent.input(input);
    await waitFor(() =>
      expect(getConversationState("test-conversation-id").draftMessage).toBe(
        "Read my notes",
      ),
    );
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(upload).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(useConversationStore.getState().files).toEqual([file]),
    );
    expect(mockSend).not.toHaveBeenCalled();
    await waitFor(() => expect(input).toHaveTextContent("Read my notes"));
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(mockSend).toHaveBeenCalledTimes(1));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    page.unmount();
    queryClient.clear();
  });
  it("ignores a repeated Enter while an attachment upload is still pending", async () => {
    localStorage.clear();
    sessionStorage.clear();
    useConversationStore.getState().resetConversationState();
    useConversationStore.getState().clearMessageToSend();
    useConversationStore.getState().clearAllFiles();
    useErrorMessageStore.getState().removeErrorMessage();
    useEventStore.setState({ events: [], eventIds: new Set(), uiEvents: [] });
    const file = new File(["notes"], "notes.txt");
    useConversationStore.getState().addFiles([file]);
    let finishUpload!: (result: {
      skipped_files: [];
      uploaded_files: string[];
    }) => void;
    const upload = vi.fn(
      () =>
        new Promise((resolve) => {
          finishUpload = resolve;
        }),
    );
    vi.mocked(useUnifiedUploadFiles).mockReturnValue({
      mutateAsync: upload,
      isLoading: false,
    } as never);
    vi.mocked(useConfig).mockReturnValue({ data: {} } as never);
    mockSend.mockReset().mockResolvedValue({ queued: false });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const page = renderWithQueryClient(<ChatInterface />, queryClient);
    const input = screen.getByTestId("chat-input");
    Object.defineProperty(input, "innerText", {
      configurable: true,
      get() {
        return this.textContent ?? "";
      },
    });
    input.textContent = "Read my notes";
    fireEvent.input(input);
    await waitFor(() =>
      expect(getConversationState("test-conversation-id").draftMessage).toBe(
        "Read my notes",
      ),
    );
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(upload).toHaveBeenCalledTimes(1));
    // The editor becomes read-only while the upload is pending, so a repeated
    // Enter can neither submit again nor insert a newline.
    await waitFor(() =>
      expect(input).not.toHaveAttribute("contenteditable", "true"),
    );

    fireEvent.keyDown(input, { key: "Enter" });
    await act(async () => {
      await Promise.resolve();
    });
    expect(upload).toHaveBeenCalledTimes(1);
    expect(input.textContent).toBe("Read my notes");

    await act(async () =>
      finishUpload({ skipped_files: [], uploaded_files: [file.name] }),
    );
    await waitFor(() => expect(mockSend).toHaveBeenCalledTimes(1));
    page.unmount();
    queryClient.clear();
  });

  it("removes an image that was submitted as a file from the images list", async () => {
    localStorage.clear();
    sessionStorage.clear();
    useConversationStore.getState().resetConversationState();
    useConversationStore.getState().clearMessageToSend();
    useConversationStore.getState().clearAllFiles();
    useErrorMessageStore.getState().removeErrorMessage();
    useEventStore.setState({ events: [], eventIds: new Set(), uiEvents: [] });
    const image = new File(["png"], "diagram.png", { type: "image/png" });
    useConversationStore.getState().addImages([image]);
    useConversationStore.getState().markImagesAsPasted([image.name]);
    const upload = vi
      .fn()
      .mockResolvedValue({ skipped_files: [], uploaded_files: [image.name] });
    vi.mocked(useUnifiedUploadFiles).mockReturnValue({
      mutateAsync: upload,
      isLoading: false,
    } as never);
    vi.mocked(useConfig).mockReturnValue({ data: {} } as never);
    mockSend.mockReset().mockResolvedValue({ queued: false });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const page = renderWithQueryClient(<ChatInterface />, queryClient);
    const input = screen.getByTestId("chat-input");
    Object.defineProperty(input, "innerText", {
      configurable: true,
      get() {
        return this.textContent ?? "";
      },
    });
    input.textContent = "Review the layout";
    fireEvent.input(input);
    await waitFor(() =>
      expect(getConversationState("test-conversation-id").draftMessage).toBe(
        "Review the layout",
      ),
    );
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(mockSend).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(useConversationStore.getState().images).toEqual([]),
    );
    expect(useConversationStore.getState().files).toEqual([]);
    page.unmount();
    queryClient.clear();
  });

  it("does not drop a file attached while a text-only send is still in flight", async () => {
    localStorage.clear();
    sessionStorage.clear();
    useConversationStore.getState().resetConversationState();
    useConversationStore.getState().clearMessageToSend();
    useConversationStore.getState().clearAllFiles();
    useErrorMessageStore.getState().removeErrorMessage();
    useEventStore.setState({ events: [], eventIds: new Set(), uiEvents: [] });
    let finishSend!: (value: { queued: boolean }) => void;
    mockSend.mockReset().mockImplementation(
      () =>
        new Promise((resolve) => {
          finishSend = resolve;
        }),
    );
    vi.mocked(useUnifiedUploadFiles).mockReturnValue({
      mutateAsync: vi.fn(),
      isLoading: false,
    } as never);
    vi.mocked(useConfig).mockReturnValue({ data: {} } as never);
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const page = renderWithQueryClient(<ChatInterface />, queryClient);
    const input = screen.getByTestId("chat-input");
    Object.defineProperty(input, "innerText", {
      configurable: true,
      get() {
        return this.textContent ?? "";
      },
    });
    input.textContent = "Check the build";
    fireEvent.input(input);
    await waitFor(() =>
      expect(getConversationState("test-conversation-id").draftMessage).toBe(
        "Check the build",
      ),
    );
    fireEvent.keyDown(input, { key: "Enter" });
    await waitFor(() => expect(mockSend).toHaveBeenCalledTimes(1));

    const buildLog = new File(["log"], "build.log");
    act(() => {
      useConversationStore.getState().addFiles([buildLog]);
    });

    await act(async () => {
      finishSend({ queued: false });
    });
    await waitFor(() =>
      expect(useConversationStore.getState().files).toEqual([buildLog]),
    );
    page.unmount();
    queryClient.clear();
  });
});

describe("ChatInterface - recovery visibility", () => {
  beforeEach(() => {
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({ mutateAsync: vi.fn(), isLoading: false });
    vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue({
      profiles: [],
      active_profile: null,
    } as Awaited<ReturnType<typeof ProfilesService.listProfiles>>);
    useConversationStore.setState({ conversationMode: "code" });
    useErrorMessageStore.getState().removeErrorMessage();
    useOptimisticUserMessageStore.setState({ pendingMessages: [] });
    vi.spyOn(conversationWebSocket, "useConversationWebSocket").mockReturnValue(
      {
        connectionState: "CLOSED",
        mainConnectionState: "CLOSED",
        recoveryState: "retryable",
        sendMessage: vi.fn().mockResolvedValue({ queued: false }),
        isLoadingHistory: false,
        isHistoryReady: false,
        reconnect: vi.fn(),
        hasConnectedOnce: true,
      },
    );
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it.each([
    AgentState.AWAITING_USER_INPUT,
    AgentState.PAUSED,
    AgentState.FINISHED,
    AgentState.LOADING,
  ])("keeps recovery silent when the selected agent is %s", (state) => {
    vi.mocked(useAgentState).mockReturnValue({ curAgentState: state });
    renderChatInterfaceWithRouter();
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$STILL_RECONNECTING),
    ).not.toBeInTheDocument();
  });

  it("shows delayed feedback while running and clears it when work finishes", () => {
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.RUNNING,
    });
    const view = renderChatInterfaceWithRouter();
    expect(
      screen.getByText(I18nKey.CHAT_INTERFACE$STILL_RECONNECTING),
    ).toBeVisible();
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.FINISHED,
    });
    view.rerender(
      <MemoryRouter>
        <ChatInterface />
      </MemoryRouter>,
    );
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$STILL_RECONNECTING),
    ).not.toBeInTheDocument();
  });

  it("uses the planner's activity instead of the main agent in plan mode", () => {
    useConversationStore.setState({ conversationMode: "plan" });
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.RUNNING,
    });
    const socket = conversationWebSocket.useConversationWebSocket()!;
    vi.mocked(conversationWebSocket.useConversationWebSocket).mockReturnValue({
      ...socket,
      recoveryConversationId: "planner",
    });
    vi.mocked(useAgentState).mockImplementation((id) => ({
      curAgentState:
        id === "planner" ? AgentState.AWAITING_USER_INPUT : AgentState.RUNNING,
    }));
    const view = renderChatInterfaceWithRouter();
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$STILL_RECONNECTING),
    ).not.toBeInTheDocument();
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.RUNNING,
    });
    view.rerender(
      <MemoryRouter>
        <ChatInterface />
      </MemoryRouter>,
    );
    expect(
      screen.getByText(I18nKey.CHAT_INTERFACE$STILL_RECONNECTING),
    ).toBeVisible();
  });
});

describe("ChatInterface - session connection handoff", () => {
  beforeEach(() => {
    vi.mocked(useConfig).mockReturnValue({ data: {} } as ReturnType<
      typeof useConfig
    >);
    vi.mocked(useUnifiedUploadFiles).mockReturnValue({
      mutateAsync: vi.fn(),
    } as unknown as ReturnType<typeof useUnifiedUploadFiles>);
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.RUNNING,
    });
    useSessionActivityStore.setState({ entries: {} });
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useErrorMessageStore.getState().removeErrorMessage();
    useEventStore.setState({
      events: [],
      uiEvents: [],
      eventIds: new Set(),
      loadedConversationId: "test-conversation-id",
    });
  });
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useSessionActivityStore.setState({ entries: {} });
    useOptimisticUserMessageStore.getState().clearPendingMessages();
  });

  describe("failed REST history recovery", () => {
    // Keep the real socket hook, provider, and history query in the path. Only
    // the browser transport and EventService responses are controlled here.
    class HistoryWebSocket {
      static readonly CONNECTING = 0;
      static readonly OPEN = 1;
      static readonly CLOSED = 3;
      static instances: HistoryWebSocket[] = [];

      readyState = HistoryWebSocket.CONNECTING;
      onopen: ((event: Event) => void) | null = null;
      onmessage: ((event: globalThis.MessageEvent) => void) | null = null;
      onclose: ((event: CloseEvent) => void) | null = null;
      onerror: ((event: Event) => void) | null = null;
      send = vi.fn();

      constructor(readonly url: string) {
        HistoryWebSocket.instances.push(this);
      }

      open() {
        this.readyState = HistoryWebSocket.OPEN;
        this.onopen?.(new Event("open"));
      }

      receive(frame: unknown) {
        this.onmessage?.(
          new window.MessageEvent("message", { data: JSON.stringify(frame) }),
        );
      }

      close(code = 1000) {
        this.readyState = HistoryWebSocket.CLOSED;
        this.onclose?.(new CloseEvent("close", { code }));
      }
    }

    let queryClient: QueryClient;
    let originalWebSocket: typeof WebSocket;

    beforeEach(() => {
      HistoryWebSocket.instances = [];
      originalWebSocket = globalThis.WebSocket;
      vi.stubGlobal("WebSocket", HistoryWebSocket);
      queryClient = new QueryClient({
        defaultOptions: { queries: { retryDelay: 0 } },
      });
    });

    afterEach(() => {
      cleanup();
      queryClient.clear();
      globalThis.WebSocket = originalWebSocket;
    });

    const renderFailedHistory = async (
      eventCount: number,
      hasSession = true,
    ) => {
      const conversationId = "test-conversation-id";
      const conversationUrl = `http://localhost:8000/api/conversations/${conversationId}`;
      const { backend, orgId } = getActiveBackend();
      if (hasSession) {
        const key = sessionActivityKey(backend.id, orgId, conversationId);
        const activity = useSessionActivityStore.getState();
        activity.begin(key, "initialize");
        activity.observe(key, "READY");
        activity.complete(
          key,
          useSessionActivityStore.getState().entries[key][0].id,
        );
      }
      vi.spyOn(EventService, "getEventCount").mockResolvedValue(eventCount);
      const search = vi
        .spyOn(EventService, "searchEvents")
        .mockRejectedValue(new Error("HTTP 502"));
      queryClient.setQueryData(
        ["user", "conversation", conversationId, backend.id, orgId],
        {
          id: conversationId,
          sandbox_status: null,
          conversation_url: conversationUrl,
          session_api_key: null,
          sub_conversation_ids: [],
        },
      );
      renderWithProviders(
        <QueryClientProvider client={queryClient}>
          <MemoryRouter>
            <conversationWebSocket.ConversationWebSocketProvider
              conversationId={conversationId}
              conversationUrl={conversationUrl}
            >
              <ChatInterface />
            </conversationWebSocket.ConversationWebSocketProvider>
          </MemoryRouter>
        </QueryClientProvider>,
      );
      await waitFor(() => expect(HistoryWebSocket.instances).toHaveLength(1));
      // Exhausting the real query's retry opens the supported full-log fallback.
      expect(search).toHaveBeenCalledTimes(2);
      const socket = HistoryWebSocket.instances[0];
      expect(new URL(socket.url).searchParams.get("after_seq")).toBe("-1");
      return socket;
    };

    const savedMessage: MessageEvent = {
      id: "saved-user-message",
      timestamp: "2026-11-05T10:00:00Z",
      source: "user",
      llm_message: {
        role: "user",
        content: [{ type: "text", text: "Saved conversation history" }],
      },
      activated_skills: [],
      extended_content: [],
    };

    it.each([
      { tab: "originating", hasSession: true },
      { tab: "another", hasSession: false },
    ])(
      "keeps suggestions hidden while saved history replays in the $tab tab",
      async ({ hasSession }) => {
        const socket = await renderFailedHistory(1, hasSession);

        act(() => socket.open());
        expect
          .soft(screen.queryByTestId("chat-suggestions"))
          .not.toBeInTheDocument();
        act(() =>
          socket.receive({ type: "sync", from_seq: -1, through_seq: 0 }),
        );
        expect
          .soft(screen.queryByTestId("chat-suggestions"))
          .not.toBeInTheDocument();
        act(() =>
          socket.receive({ type: "durable", seq: 0, event: savedMessage }),
        );

        expect(
          await screen.findByText("Saved conversation history"),
        ).toBeVisible();
        expect(
          screen.queryByTestId("chat-suggestions"),
        ).not.toBeInTheDocument();
      },
    );

    it("shows a truly empty fallback after sync and waits for replay again on reconnect", async () => {
      const socket = await renderFailedHistory(0);

      act(() => socket.open());
      expect
        .soft(screen.queryByTestId("chat-suggestions"))
        .not.toBeInTheDocument();
      act(() =>
        socket.receive({ type: "sync", from_seq: -1, through_seq: null }),
      );
      expect(screen.getByTestId("chat-suggestions")).toBeInTheDocument();

      // The conversation can gain history while disconnected. A previous empty
      // sync must not let a new transport OPEN bypass this connection's replay.
      act(() => socket.close(1006));
      await waitFor(() => expect(HistoryWebSocket.instances).toHaveLength(2), {
        timeout: 2000,
      });
      const reconnected = HistoryWebSocket.instances[1];
      act(() => reconnected.open());
      expect
        .soft(screen.queryByTestId("chat-suggestions"))
        .not.toBeInTheDocument();
      act(() =>
        reconnected.receive({ type: "sync", from_seq: -1, through_seq: 0 }),
      );
      expect
        .soft(screen.queryByTestId("chat-suggestions"))
        .not.toBeInTheDocument();
      act(() =>
        reconnected.receive({ type: "durable", seq: 0, event: savedMessage }),
      );

      expect(
        await screen.findByText("Saved conversation history"),
      ).toBeVisible();
      expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
    });
  });

  it("does not flash empty-chat suggestions while reconnecting saved session history", () => {
    const { backend, orgId } = getActiveBackend();
    const key = sessionActivityKey(backend.id, orgId, "test-conversation-id");
    const activity = useSessionActivityStore.getState();
    activity.begin(key, "initialize");
    activity.observe(key, "READY");
    activity.complete(
      key,
      useSessionActivityStore.getState().entries[key][0].id,
    );
    vi.spyOn(conversationWebSocket, "useConversationWebSocket").mockReturnValue(
      {
        connectionState: "CONNECTING",
        mainConnectionState: "CONNECTING",
        recoveryState: "idle",
        isLoadingHistory: false,
        isHistoryReady: false,
        hasConnectedOnce: false,
        sendMessage: vi.fn(),
        reconnect: vi.fn(),
      },
    );
    renderWithProviders(
      <MemoryRouter>
        <ChatInterface />
      </MemoryRouter>,
    );
    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
    expect(screen.getByTestId("event-group-toggle")).toBeVisible();
  });

  it("shows empty-chat suggestions once a started session is connected with no history", () => {
    const { backend, orgId } = getActiveBackend();
    const key = sessionActivityKey(backend.id, orgId, "test-conversation-id");
    const activity = useSessionActivityStore.getState();
    activity.begin(key, "initialize");
    activity.observe(key, "READY");
    activity.complete(
      key,
      useSessionActivityStore.getState().entries[key][0].id,
    );
    vi.spyOn(conversationWebSocket, "useConversationWebSocket").mockReturnValue(
      {
        connectionState: "OPEN",
        mainConnectionState: "OPEN",
        recoveryState: "idle",
        isLoadingHistory: false,
        isHistoryReady: true,
        hasConnectedOnce: true,
        sendMessage: vi.fn(),
        reconnect: vi.fn(),
      },
    );
    renderWithProviders(
      <MemoryRouter>
        <ChatInterface />
      </MemoryRouter>,
    );
    expect(screen.getByTestId("chat-suggestions")).toBeInTheDocument();
    expect(screen.getByTestId("event-group-toggle")).toBeVisible();
  });

  it("keeps empty-chat suggestions hidden while a started session is still pending", () => {
    const { backend, orgId } = getActiveBackend();
    const key = sessionActivityKey(backend.id, orgId, "test-conversation-id");
    const activity = useSessionActivityStore.getState();
    activity.begin(key, "initialize");
    vi.spyOn(conversationWebSocket, "useConversationWebSocket").mockReturnValue(
      {
        connectionState: "OPEN",
        mainConnectionState: "OPEN",
        recoveryState: "idle",
        isLoadingHistory: false,
        isHistoryReady: true,
        hasConnectedOnce: true,
        sendMessage: vi.fn(),
        reconnect: vi.fn(),
      },
    );
    renderWithProviders(
      <MemoryRouter>
        <ChatInterface />
      </MemoryRouter>,
    );
    expect(screen.queryByTestId("chat-suggestions")).not.toBeInTheDocument();
  });

  it.each(["initialize", "resume"] as const)(
    "keeps %s, connecting and message delivery in one group",
    (kind) => {
      const conversationId = "test-conversation-id";
      const { backend, orgId } = getActiveBackend();
      const key = sessionActivityKey(backend.id, orgId, conversationId);
      const history: MessageEvent[] =
        kind === "resume"
          ? [
              {
                id: "previous-reply",
                timestamp: "2026-10-01T00:00:00Z",
                source: "agent",
                llm_message: {
                  role: "assistant",
                  content: [{ type: "text", text: "Previous answer" }],
                },
                activated_skills: [],
                extended_content: [],
              },
            ]
          : [];
      useEventStore.setState({
        events: history,
        uiEvents: history,
        eventIds: new Set(history.map((e) => e.id)),
      });
      vi.mocked(useLoadOlderEvents).mockReturnValue({
        isLoading: false,
        hasMore: true,
        loadOlder: vi.fn().mockResolvedValue(undefined),
      });
      const activity = useSessionActivityStore.getState();
      activity.begin(key, kind, history.at(-1)?.id);
      activity.observe(key, "READY");
      const pending = useOptimisticUserMessageStore.getState();
      pending.enqueuePendingMessage({
        conversationId,
        text: "Please continue",
      });
      const socket = {
        connectionState: "CONNECTING" as "CONNECTING" | "OPEN",
        mainConnectionState: "CONNECTING" as "CONNECTING" | "OPEN",
        recoveryState: "idle" as const,
        isLoadingHistory: false,
        isHistoryReady: false,
        sendMessage: vi.fn(),
        reconnect: vi.fn(),
        hasConnectedOnce: false,
      };
      vi.spyOn(
        conversationWebSocket,
        "useConversationWebSocket",
      ).mockImplementation(() => socket);
      const client = new QueryClient({
        defaultOptions: { queries: { retry: false, staleTime: Infinity } },
      });
      client.setQueryData(
        ["user", "conversation", conversationId, backend.id, orgId],
        { id: conversationId, sandbox_status: "RUNNING" },
      );
      const view = () => (
        <QueryClientProvider client={client}>
          <MemoryRouter>
            <ChatInterface />
          </MemoryRouter>
        </QueryClientProvider>
      );
      const page = renderWithProviders(view());
      const header = screen.getByTestId("event-group-toggle");
      expect(
        screen.queryByTestId("chat-message-sending"),
      ).not.toBeInTheDocument();
      expect(header).not.toHaveTextContent(I18nKey.ACTION_MESSAGE$THINK);
      expect(screen.getAllByRole("status")).toHaveLength(1);
      expect(
        within(screen.getByTestId("chat-scroll-container")).queryByText(
          I18nKey.CHAT_INTERFACE$CONNECTING,
        ),
      ).not.toBeInTheDocument();
      expect(
        screen.getByTestId("user-message").compareDocumentPosition(header) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      fireEvent.click(header);
      expect(header).toHaveAttribute("aria-expanded", "true");

      socket.connectionState = socket.mainConnectionState = "OPEN";
      socket.isHistoryReady = true;
      page.rerender(view());
      expect(
        screen.queryByTestId("chat-message-sending"),
      ).not.toBeInTheDocument();
      expect(header).not.toHaveTextContent(I18nKey.ACTION_MESSAGE$THINK);
      const echo: MessageEvent = {
        id: "echo",
        timestamp: new Date().toISOString(),
        source: "user",
        llm_message: {
          role: "user",
          content: [{ type: "text", text: "Please continue" }],
        },
        activated_skills: [],
        extended_content: [],
      };
      vi.mocked(useLoadOlderEvents).mockReturnValue({
        isLoading: false,
        hasMore: false,
        loadOlder: vi.fn().mockResolvedValue(undefined),
      });
      act(() => {
        pending.consumeMatchingPendingMessage(
          conversationId,
          "Please continue",
          echo,
        );
        useEventStore.setState({
          events: [...history, echo],
          uiEvents: [...history, echo],
          eventIds: new Set([...history, echo].map((e) => e.id)),
        });
      });
      expect(screen.getByTestId("event-group-toggle")).toBe(header);
      expect(header).toHaveAttribute("aria-expanded", "true");
      expect(header).toHaveTextContent(I18nKey.ACTION_MESSAGE$THINK);
      expect(screen.getAllByTestId("user-message")).toHaveLength(1);
      expect(
        screen.getByTestId("user-message").compareDocumentPosition(header) &
          Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      act(() => {
        pending.enqueuePendingMessage({
          conversationId,
          text: "Another message",
        });
      });
      expect(screen.getByTestId("chat-message-sending")).toBeVisible();
    },
  );
});

describe("ChatInterface - Budget limit error", () => {
  beforeEach(() => {
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({ mutateAsync: vi.fn(), isLoading: false });
    vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue({
      profiles: [],
      active_profile: null,
    } as Awaited<ReturnType<typeof ProfilesService.listProfiles>>);
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([
      {
        id: "ohe",
        name: "OpenHands Enterprise",
        host: "https://ohe.example.com",
        apiKey: "bearer-token",
        kind: "cloud",
      },
    ]);
    setActiveSelection({ backendId: "ohe", orgId: "org-1" });
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    useErrorMessageStore.getState().removeErrorMessage();
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  it("replaces LiteLLM's raw budget error with the readable one", async () => {
    // Arrange
    vi.spyOn(cloudOrganizationService, "getCloudMyBudget").mockResolvedValue({
      enabled: true,
      monthly_limit: 500,
      limit_reached_instructions: "Contact #it-help",
    });
    useErrorMessageStore.setState({
      errorMessage:
        "litellm.RateLimitError: Budget has been exceeded! TeamMember=user-1:org-1 Current cost: 501, Max budget: 500",
      errorType: "conversation",
      errorCode: "LLMRateLimitError",
    });

    // Act
    render(
      <QueryClientProvider client={new QueryClient()}>
        <ActiveBackendProvider>
          <MemoryRouter initialEntries={["/test-conversation-id"]}>
            <Routes>
              <Route path=":conversationId" element={<ChatInterface />} />
            </Routes>
          </MemoryRouter>
        </ActiveBackendProvider>
      </QueryClientProvider>,
    );

    // Assert
    expect(
      await screen.findByRole("link", {
        name: I18nKey.ERROR$BUDGET_VIEW_YOUR_BUDGET,
      }),
    ).toHaveAttribute(
      "href",
      "https://ohe.example.com/settings/your-budget?org=org-1",
    );
    expect(
      screen.getByTestId("error-message-banner-content"),
    ).toHaveTextContent("Contact #it-help");
  });
});

describe("ChatInterface - ACP authentication error recovery", () => {
  beforeEach(() => {
    (useConfig as unknown as ReturnType<typeof vi.fn>).mockReturnValue({
      data: {},
    });
    (
      useUnifiedUploadFiles as unknown as ReturnType<typeof vi.fn>
    ).mockReturnValue({ mutateAsync: vi.fn(), isLoading: false });
    vi.spyOn(ProfilesService, "listProfiles").mockResolvedValue({
      profiles: [],
      active_profile: null,
    } as Awaited<ReturnType<typeof ProfilesService.listProfiles>>);
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([
      {
        id: "cloud",
        name: "OpenHands Cloud",
        host: "https://cloud.example.com/",
        apiKey: "bearer-token",
        kind: "cloud",
      },
    ]);
    setActiveSelection({ backendId: "cloud", orgId: "org-1" });
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
    useErrorMessageStore.getState().removeErrorMessage();
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  const renderWithError = (errorCode: string) => {
    useErrorMessageStore.setState({
      errorMessage: "Agent rejected the credentials",
      errorType: "conversation",
      errorCode,
    });
    render(
      <QueryClientProvider client={new QueryClient()}>
        <ActiveBackendProvider>
          <MemoryRouter initialEntries={["/test-conversation-id"]}>
            <Routes>
              <Route path=":conversationId" element={<ChatInterface />} />
              <Route
                path="/settings/agents"
                element={<div data-testid="canvas-agent-settings" />}
              />
            </Routes>
          </MemoryRouter>
        </ActiveBackendProvider>
      </QueryClientProvider>,
    );
  };

  it("opens the Canvas agent settings when the canvas is not locked to Cloud", () => {
    renderWithError("ACPAuthRequired");

    fireEvent.click(screen.getByTestId("error-message-banner-reauth"));

    expect(screen.getByTestId("canvas-agent-settings")).toBeInTheDocument();
  });

  it("links to the Cloud agent settings in the same tab when locked to Cloud", () => {
    vi.stubEnv("VITE_LOCK_TO_CLOUD", "https://cloud.example.com");

    renderWithError("ACPAuthRequired");

    const link = screen.getByRole("link", {
      name: I18nKey.ERROR$ACP_UPDATE_CREDENTIALS,
    });
    expect(link).toHaveAttribute(
      "href",
      "https://cloud.example.com/settings/agent?org=org-1",
    );
    expect(link).not.toHaveAttribute("target");
    expect(
      screen.queryByTestId("error-message-banner-reauth"),
    ).not.toBeInTheDocument();
  });

  it("omits the org from the Cloud link when no org is selected", () => {
    vi.stubEnv("VITE_LOCK_TO_CLOUD", "https://cloud.example.com");
    setActiveSelection({ backendId: "cloud", orgId: null });

    renderWithError("ACPAuthRequired");

    expect(screen.getByTestId("error-message-banner-link")).toHaveAttribute(
      "href",
      "https://cloud.example.com/settings/agent",
    );
  });

  it("names the Cloud agent settings page when no Cloud backend is active", () => {
    vi.stubEnv("VITE_LOCK_TO_CLOUD", "https://cloud.example.com");
    setRegisteredBackends([
      {
        id: "local",
        name: "Local",
        host: "http://localhost:3001",
        apiKey: "local-key",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "local" });

    renderWithError("ACPAuthRequired");

    expect(screen.getByTestId("error-message-banner")).toHaveTextContent(
      I18nKey.ERROR$ACP_UPDATE_CREDENTIALS_CLOUD_HINT,
    );
    expect(
      screen.queryByTestId("error-message-banner-link"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("error-message-banner-reauth"),
    ).not.toBeInTheDocument();
  });

  it.each([false, true])(
    "offers no credential action for a non-ACP error (locked: %s)",
    (locked) => {
      if (locked) vi.stubEnv("VITE_LOCK_TO_CLOUD", "https://cloud.example.com");

      renderWithError("LLMAuthenticationError");

      expect(screen.getByTestId("error-message-banner")).toBeVisible();
      expect(
        screen.queryByTestId("error-message-banner-reauth"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("error-message-banner-link"),
      ).not.toBeInTheDocument();
    },
  );
});
