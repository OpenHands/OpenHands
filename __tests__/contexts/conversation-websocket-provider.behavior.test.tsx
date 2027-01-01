import React from "react";
import {
  act,
  render,
  renderHook,
  screen,
  waitFor,
} from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  afterEach,
  beforeEach,
  describe,
  expect,
  it,
  onTestFinished,
  vi,
} from "vitest";
import {
  ConversationWebSocketProvider,
  useConversationWebSocket,
} from "#/contexts/conversation-websocket-context";
import type { WebSocketHookOptions } from "#/hooks/use-websocket";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { NavigationProvider } from "#/context/navigation-context";
import { useLiveConversationMetrics } from "#/hooks/use-live-conversation-metrics";
import type { MessageEvent as AgentMessageEvent } from "#/types/agent-server/core/events/message-event";
import {
  ExecutionStatus,
  type OpenHandsEvent,
} from "#/types/agent-server/core";
import { useEventStore } from "#/stores/use-event-store";
import { useErrorMessageStore } from "#/stores/error-message-store";
import { useOptimisticUserMessageStore } from "#/stores/optimistic-user-message-store";
import { useConversationStateStore } from "#/stores/conversation-state-store";
import { useConversationStore } from "#/stores/conversation-store";
import { getTerminalCommands } from "#/utils/terminal-commands";
import { useBrowserStore } from "#/stores/browser-store";
import { useGoalStore } from "#/stores/goal-store";
import { useModelStore } from "#/stores/model-store";
import useMetricsStore from "#/stores/metrics-store";
import { useFilesTabStore } from "#/stores/files-tab-store";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { HttpError } from "@openhands/typescript-client";
import EventService from "#/api/event-service/event-service.api";
import { SERVER_CONNECTION_ERROR_MESSAGE } from "#/constants/server-connection-error";
import { getStoredConversationMetadata } from "#/api/conversation-metadata-store";
import {
  getConversationState,
  getConversationDraftRevision,
  setConversationState,
} from "#/utils/conversation-local-storage";

import { useDraftPersistence } from "#/hooks/chat/use-draft-persistence";
import {
  clearPendingTaskMessageLink,
  linkPendingTaskMessages,
} from "#/utils/pending-task-message-link";

interface TestSocket {
  readonly readyState: number;
  send: WebSocket["send"];
}

const socketCapture = vi.hoisted(() => ({
  callIndex: 0,
  mainUrl: "",
  planningUrl: "",
  mainOptions: null as WebSocketHookOptions | null,
  planningOptions: null as WebSocketHookOptions | null,
  mainSocket: null as TestSocket | null,
  planningSocket: null as TestSocket | null,
  reconnectMain: vi.fn(),
  reconnectPlanning: vi.fn(),
  disconnectMain: vi.fn(),
  disconnectPlanning: vi.fn(),
  queueMessage: vi.fn(),
  clientOptions: vi.fn(),
  readConversationFile: vi.fn(),
  trackError: vi.fn(),
  launchChild: vi.fn(),
}));

const historyCapture = vi.hoisted(() => ({
  scope: "test-scope",
  persistedData: undefined as
    | {
        events: OpenHandsEvent[];
        afterSeq?: number | null;
        nextPageId?: string | null;
        hasMore?: boolean;
      }
    | undefined,
  result: {
    data: { events: [] as OpenHandsEvent[] } as
      | {
          events: OpenHandsEvent[];
          afterSeq?: number | null;
          nextPageId?: string | null;
          hasMore?: boolean;
        }
      | undefined,
    isPending: false,
    isFetching: false,
    isError: false,
  },
}));

vi.mock("#/hooks/use-websocket", () => ({
  useWebSocket: vi.fn((url: string, options?: WebSocketHookOptions) => {
    const isMain = socketCapture.callIndex % 2 === 0;
    socketCapture.callIndex += 1;

    if (isMain) {
      socketCapture.mainUrl = url;
      socketCapture.mainOptions = options ?? null;
      return {
        socket: socketCapture.mainSocket,
        reconnect: socketCapture.reconnectMain,
        disconnect: socketCapture.disconnectMain,
      };
    }

    socketCapture.planningUrl = url;
    socketCapture.planningOptions = options ?? null;
    return {
      socket: socketCapture.planningSocket,
      reconnect: socketCapture.reconnectPlanning,
      disconnect: socketCapture.disconnectPlanning,
    };
  }),
}));

vi.mock("#/hooks/query/use-conversation-history", () => ({
  useConversationHistory: () => historyCapture.result,
  usePersistedConversationHistory: () => ({
    data: historyCapture.persistedData,
  }),
  getConversationHistoryScope: () => historyCapture.scope,
}));

vi.mock("#/hooks/mutation/use-read-conversation-file", () => ({
  useReadConversationFile: () => ({
    mutate: socketCapture.readConversationFile,
  }),
}));

vi.mock("#/services/child-conversation-launch", () => ({
  handleLaunchChildConversationAction: (...args: unknown[]) =>
    socketCapture.launchChild(...args),
}));

vi.mock("#/utils/error-handler", () => ({
  trackError: (...args: unknown[]) => socketCapture.trackError(...args),
}));

vi.mock("#/api/agent-server-client-options", () => ({
  getAgentServerClientOptions: (...args: unknown[]) => {
    socketCapture.clientOptions(...args);
    return { baseUrl: "http://agent-server.test" };
  },
}));

vi.mock("@openhands/typescript-client/clients", () => ({
  ConversationClient: class ConversationClient {
    sendEvent(...args: unknown[]) {
      return socketCapture.queueMessage(...args);
    }
  },
}));

const contextCapture: {
  current: ReturnType<typeof useConversationWebSocket>;
} = { current: null };

function ContextProbe() {
  const context = useConversationWebSocket();
  contextCapture.current = context;

  return (
    <>
      <div data-testid="connection-state">{context?.connectionState}</div>
      <div data-testid="loading-history">
        {String(context?.isLoadingHistory)}
      </div>
    </>
  );
}

type ProviderProps = Omit<
  React.ComponentProps<typeof ConversationWebSocketProvider>,
  "children"
>;

function renderProvider(
  overrides: Partial<ProviderProps> = {},
  children: React.ReactNode = <ContextProbe />,
) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const props: ProviderProps = {
    conversationId: "conv-main",
    conversationUrl: "http://localhost:8000/api/conversations/conv-main",
    ...overrides,
  };

  const view = render(
    <QueryClientProvider client={queryClient}>
      <ConversationWebSocketProvider {...props}>
        {children}
      </ConversationWebSocketProvider>
    </QueryClientProvider>,
  );

  return { ...view, queryClient };
}

function makeSocket(readyState: number = WebSocket.OPEN): TestSocket {
  return {
    readyState,
    send: vi.fn(),
  };
}

const makeSendRequest = (text: string) => ({
  role: "user" as const,
  content: [{ type: "text" as const, text }],
});

function makeSubConversation(
  overrides: Partial<AppConversation> = {},
): AppConversation {
  return {
    id: "conv-planning",
    created_by_user_id: null,
    selected_repository: null,
    selected_branch: null,
    git_provider: null,
    title: "Planning",
    trigger: null,
    pr_number: [],
    llm_model: null,
    metrics: null,
    created_at: "2024-01-01T00:00:00.000Z",
    updated_at: "2024-01-01T00:00:00.000Z",
    execution_status: null,
    conversation_url: "http://localhost:8000/api/conversations/conv-planning",
    session_api_key: "planning-key",
    sandbox_id: null,
    sub_conversation_ids: [],
    ...overrides,
  };
}

const baseEvent = (
  id: string,
  source: "agent" | "user" | "environment" = "environment",
) => ({
  id,
  timestamp: `2024-01-01T00:00:${id.padStart(2, "0")}.000Z`,
  source,
});

function makeMessageEvent(
  id: string,
  role: "user" | "assistant",
  textParts: string[],
): OpenHandsEvent {
  return {
    ...baseEvent(id, role === "user" ? "user" : "agent"),
    llm_message: {
      role,
      content: textParts.flatMap<
        AgentMessageEvent["llm_message"]["content"][number]
      >((text, index) =>
        index === 0
          ? [
              {
                type: "image" as const,
                image_urls: ["data:image/png;base64,AA"],
              },
              { type: "text" as const, text },
            ]
          : [{ type: "text" as const, text }],
      ),
    },
    activated_skills: [],
    extended_content: [],
  } as OpenHandsEvent;
}

function makeActionEvent(
  id: string,
  action: Record<string, unknown>,
  toolName = "execute_bash",
): OpenHandsEvent {
  return {
    ...baseEvent(id, "agent"),
    thought: [],
    thinking_blocks: [],
    action,
    tool_name: toolName,
    tool_call_id: `call-${id}`,
    tool_call: {
      id: `call-${id}`,
      type: "function",
      function: { name: toolName, arguments: "{}" },
    },
    llm_response_id: `response-${id}`,
    security_risk: "UNKNOWN",
  } as OpenHandsEvent;
}

function makeObservationEvent(
  id: string,
  observation: Record<string, unknown>,
  toolName = "execute_bash",
): OpenHandsEvent {
  return {
    ...baseEvent(id),
    action_id: `action-${id}`,
    tool_name: toolName,
    tool_call_id: `call-${id}`,
    observation,
  } as OpenHandsEvent;
}

function makeStateEvent(
  id: string,
  key: "full_state" | "execution_status" | "stats" | "goal",
  value: unknown,
): OpenHandsEvent {
  return {
    ...baseEvent(id),
    kind: "ConversationStateUpdateEvent",
    key,
    value,
  } as OpenHandsEvent;
}

function mainOptions(): WebSocketHookOptions {
  expect(socketCapture.mainOptions).not.toBeNull();
  return socketCapture.mainOptions!;
}

function planningOptions(): WebSocketHookOptions {
  expect(socketCapture.planningOptions).not.toBeNull();
  return socketCapture.planningOptions!;
}

/** Resolve a socket's query params the way `useWebSocket` does at connect. */
function queryParamsOf(options: WebSocketHookOptions) {
  const params = options.queryParams;
  return typeof params === "function" ? params() : params;
}

let nextSeq = 0;

/** Send a raw session-socket frame (progress frames, malformed payloads). */
function dispatchMainFrame(frame: unknown) {
  act(() => {
    mainOptions().onMessage?.({ data: JSON.stringify(frame) } as MessageEvent);
  });
}

function dispatchPlanningFrame(frame: unknown) {
  act(() => {
    planningOptions().onMessage?.({
      data: JSON.stringify(frame),
    } as MessageEvent);
  });
}

/** Deliver an event the way `/sockets/session/{id}` does: as a durable frame. */
function dispatchMain(event: unknown) {
  dispatchMainFrame({ type: "durable", seq: nextSeq++, event });
}

function dispatchPlanning(event: unknown) {
  dispatchPlanningFrame({ type: "durable", seq: nextSeq++, event });
}

describe("Conversation websocket behavior", () => {
  beforeEach(() => {
    socketCapture.callIndex = 0;
    socketCapture.mainUrl = "";
    socketCapture.planningUrl = "";
    socketCapture.mainOptions = null;
    socketCapture.planningOptions = null;
    socketCapture.mainSocket = null;
    socketCapture.planningSocket = null;
    socketCapture.reconnectMain.mockReset();
    socketCapture.reconnectPlanning.mockReset();
    socketCapture.disconnectMain.mockReset();
    socketCapture.disconnectPlanning.mockReset();
    socketCapture.queueMessage.mockReset().mockResolvedValue(undefined);
    socketCapture.clientOptions.mockReset();
    socketCapture.readConversationFile.mockReset();
    socketCapture.trackError.mockReset();
    socketCapture.launchChild.mockReset().mockResolvedValue(undefined);
    nextSeq = 0;
    historyCapture.scope = "test-scope";
    historyCapture.persistedData = undefined;
    historyCapture.result = {
      data: { events: [] },
      isPending: false,
      isFetching: false,
      isError: false,
    };
    contextCapture.current = null;

    window.localStorage.clear();
    useEventStore.setState({
      events: [],
      eventIds: new Set(),
      uiEvents: [],
      loadedConversationId: null,
    });
    useErrorMessageStore.getState().removeErrorMessage();
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useConversationStateStore.getState().reset();
    useConversationStore.setState({
      conversationMode: "code",
      planContent: null,
    });
    useBrowserStore.getState().reset();
    useGoalStore.setState({ statusByConversation: {} });
    useModelStore.getState().clearAll();
    useMetricsStore.setState({
      cost: null,
      max_budget_per_task: null,
      usage: null,
    });
    useFilesTabStore.setState({
      selectedPath: null,
      selectedConversationId: null,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    window.localStorage.clear();
  });

  it.each(["main", "planning"] as const)(
    "confirms a %s message submitted before its draft debounce completes",
    (target) => {
      vi.useFakeTimers();
      renderProvider({
        subConversations: [makeSubConversation()],
        subConversationIds: ["conv-planning"],
      });
      const input = document.createElement("div");
      Object.defineProperty(input, "innerText", {
        get() {
          return this.textContent ?? "";
        },
      });
      const inputRef = { current: input };
      const composer = renderHook(() =>
        useDraftPersistence("conv-main", inputRef),
      );
      input.textContent = "Sent before debounce";
      act(() => composer.result.current.saveDraft());
      const draftRevision = getConversationDraftRevision("conv-main");
      useOptimisticUserMessageStore.getState().enqueuePendingMessage({
        conversationId: "conv-main",
        text: "Sent before debounce",
        draftRevision,
      });

      act(() => vi.advanceTimersByTime(500));
      expect(getConversationState("conv-main").draftMessage).toBe(
        "Sent before debounce",
      );
      const dispatch = target === "main" ? dispatchMain : dispatchPlanning;
      dispatch(makeMessageEvent("50", "user", ["Sent before debounce"]));
      composer.unmount();
      expect(getConversationState("conv-main").draftMessage).toBeNull();
    },
  );

  it.each(["main", "planning"] as const)(
    "clears only the confirmed draft revision on the %s socket",
    (target) => {
      renderProvider({
        subConversations: [makeSubConversation()],
        subConversationIds: ["conv-planning"],
      });
      const dispatch = target === "main" ? dispatchMain : dispatchPlanning;
      const store = useOptimisticUserMessageStore.getState();
      const submit = (text: string) => {
        setConversationState("conv-main", { draftMessage: text });
        store.enqueuePendingMessage({
          conversationId: "conv-main",
          text,
          draftRevision: getConversationDraftRevision("conv-main"),
        });
      };

      // An unchanged submitted draft is cleared on confirmation.
      submit("First request");
      dispatch(makeMessageEvent("51", "user", ["First request"]));
      expect(getConversationState("conv-main").draftMessage).toBeNull();

      // A different saved follow-up belongs to the composer, not that echo.
      submit("Second request");
      setConversationState("conv-main", { draftMessage: "New follow-up" });
      dispatch(makeMessageEvent("52", "user", ["Second request"]));
      expect(getConversationState("conv-main").draftMessage).toBe(
        "New follow-up",
      );

      // Even identical text can be a new edit after submission.
      submit("Repeated request");
      setConversationState("conv-main", { draftMessage: "Repeated request" });
      dispatch(makeMessageEvent("53", "user", ["Repeated request"]));
      expect(getConversationState("conv-main").draftMessage).toBe(
        "Repeated request",
      );

      // Another tab or replay has no local submitted revision to confirm.
      dispatch(makeMessageEvent("54", "user", ["Repeated request"]));
      expect(getConversationState("conv-main").draftMessage).toBe(
        "Repeated request",
      );
      expect(
        useOptimisticUserMessageStore.getState().pendingMessages,
      ).toHaveLength(0);
    },
  );

  it.each(["main", "planning"] as const)(
    "keeps %s replay out of live execution status, including after reconnect",
    async (target) => {
      renderProvider({
        subConversations: [makeSubConversation()],
        subConversationIds: ["conv-planning"],
      });
      const dispatch =
        target === "main" ? dispatchMainFrame : dispatchPlanningFrame;
      const options = target === "main" ? mainOptions : planningOptions;
      const id = target === "main" ? "conv-main" : "conv-planning";
      const status = () =>
        useConversationStateStore.getState().executionStatusByConversation[id];
      act(() =>
        useConversationStateStore
          .getState()
          .setExecutionStatus(id, ExecutionStatus.FINISHED),
      );
      const oldFinished = makeStateEvent(
        "replayed-finished",
        "execution_status",
        "finished",
      );
      act(() => useEventStore.getState().addEvent(oldFinished));

      dispatch({ type: "sync", from_seq: 49, through_seq: 100 });
      dispatch({
        type: "durable",
        seq: 53,
        event: makeStateEvent("old-running", "execution_status", "running"),
      });
      expect(status()).toBe("finished");
      dispatch({
        type: "durable",
        seq: 99,
        event: makeStateEvent("old-snapshot", "full_state", {
          execution_status: "running",
        }),
      });
      dispatch({ type: "durable", seq: 100, event: oldFinished });
      expect(status()).toBe("finished");
      expect(useEventStore.getState().eventIds.has("old-running")).toBe(true);
      expect(useEventStore.getState().eventIds.has("old-snapshot")).toBe(true);

      // The connect snapshot arrives after the replay but was taken before
      // `through_seq`, so the replay's final status stands.
      dispatch({
        type: "transient",
        event: makeStateEvent("current-snapshot", "full_state", {
          execution_status: "running",
        }),
      });
      expect(status()).toBe("finished");
      dispatch({
        type: "durable",
        seq: 101,
        event: makeStateEvent("live-finished", "execution_status", "finished"),
      });
      expect(status()).toBe("finished");

      await act(async () => options().onOpen?.(new Event("open")));
      dispatch({ type: "sync", from_seq: 101, through_seq: 104 });
      dispatch({
        type: "durable",
        seq: 102,
        event: makeStateEvent("offline-running", "execution_status", "running"),
      });
      expect(status()).toBe("finished");
      dispatch({
        type: "transient",
        event: makeStateEvent("reconnected-snapshot", "full_state", {
          execution_status: "finished",
        }),
      });
      dispatch({
        type: "durable",
        seq: 105,
        event: makeStateEvent("new-running", "execution_status", "running"),
      });
      expect(status()).toBe("running");
    },
  );

  it.each(["main", "planning"] as const)(
    "applies the %s replay's final status over the older connect snapshot",
    (target) => {
      renderProvider({
        subConversations: [makeSubConversation()],
        subConversationIds: ["conv-planning"],
      });
      const dispatch =
        target === "main" ? dispatchMainFrame : dispatchPlanningFrame;
      const id = target === "main" ? "conv-main" : "conv-planning";
      const status = () =>
        useConversationStateStore.getState().executionStatusByConversation[id];
      // A run starts (an ACP agent launching its subprocess) after the
      // server took its connect snapshot but before it took `through_seq`.
      dispatch({ type: "sync", from_seq: 1, through_seq: 5 });
      dispatch({
        type: "durable",
        seq: 4,
        event: makeStateEvent("acp-running", "execution_status", "running"),
      });
      expect(status()).toBeUndefined();
      dispatch({
        type: "durable",
        seq: 5,
        event: makeStateEvent("acp-stats", "stats", {}),
      });
      expect(status()).toBe("running");
      // The server sends the snapshot after the replay, although it is older.
      dispatch({
        type: "transient",
        event: makeStateEvent("connect-snapshot", "full_state", {
          execution_status: "idle",
        }),
      });
      expect(status()).toBe("running");
      dispatch({
        type: "durable",
        seq: 6,
        event: makeStateEvent("acp-finished", "execution_status", "finished"),
      });
      expect(status()).toBe("finished");
    },
  );

  it("keeps the main and planning replay boundaries independent", () => {
    renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });
    dispatchMainFrame({ type: "sync", from_seq: -1, through_seq: 100 });
    dispatchPlanningFrame({ type: "sync", from_seq: -1, through_seq: null });
    dispatchPlanningFrame({
      type: "durable",
      seq: 0,
      event: makeStateEvent("planner-running", "execution_status", "running"),
    });
    dispatchMainFrame({
      type: "durable",
      seq: 0,
      event: makeStateEvent("main-old-running", "execution_status", "running"),
    });
    expect(
      useConversationStateStore.getState().executionStatusByConversation,
    ).toEqual({ "conv-planning": "running" });
  });

  it("retains a newer failed identical prompt when old history reloads", () => {
    const oldDeliveredMessage = makeMessageEvent("01", "user", ["continue"]);
    useEventStore.getState().clearEventsForConversation("conv-main");
    useEventStore.getState().addEvent(oldDeliveredMessage);
    const store = useOptimisticUserMessageStore.getState();
    const failedId = store.enqueuePendingMessage({
      conversationId: "conv-main",
      text: "continue",
      timestamp: "2026-09-23T12:00:00.000Z",
    });
    store.markPendingMessageError(failedId, "Request rejected before delivery");
    historyCapture.result.data = { events: [oldDeliveredMessage] };

    renderProvider();

    expect(useOptimisticUserMessageStore.getState().pendingMessages).toEqual([
      expect.objectContaining({ id: failedId, status: "error" }),
    ]);
  });

  it("fails the rejected message at once when the server answers it with an error frame", () => {
    renderProvider();
    const store = useOptimisticUserMessageStore.getState();
    const startTaskId = store.enqueuePendingMessage({
      conversationId: "task-1",
      text: "start task",
    });
    linkPendingTaskMessages("conv-main", "task-1");
    onTestFinished(() => clearPendingTaskMessageLink("conv-main"));
    const rejectedId = store.enqueuePendingMessage({
      conversationId: "conv-main",
      text: "hello",
    });
    const laterId = store.enqueuePendingMessage({
      conversationId: "conv-main",
      text: "follow-up",
    });
    const otherId = store.enqueuePendingMessage({
      conversationId: "conv-other",
      text: "elsewhere",
    });
    const detail = "Invalid JSON in /tmp/plugin/.plugin/plugin.json";

    dispatchMainFrame({ type: "error", code: "ValueError", detail });

    expect(useErrorMessageStore.getState().errorMessage).toBe(detail);
    const statusById = Object.fromEntries(
      useOptimisticUserMessageStore
        .getState()
        .pendingMessages.map((message) => [message.id, message.status]),
    );
    expect(statusById).toEqual({
      [startTaskId]: "sending",
      [rejectedId]: "error",
      [laterId]: "sending",
      [otherId]: "sending",
    });
    expect(
      useOptimisticUserMessageStore
        .getState()
        .pendingMessages.find((message) => message.id === rejectedId)
        ?.errorMessage,
    ).toBe(detail);
  });

  it("leaves pending messages alone when the planning socket sends an error frame", () => {
    renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });
    const pendingId = useOptimisticUserMessageStore
      .getState()
      .enqueuePendingMessage({ conversationId: "conv-main", text: "hello" });

    dispatchPlanningFrame({ type: "error", code: "ValueError", detail: "no" });

    expect(
      useOptimisticUserMessageStore
        .getState()
        .pendingMessages.find((message) => message.id === pendingId)?.status,
    ).toBe("sending");
  });

  it("returns no websocket API outside the provider", () => {
    render(<ContextProbe />);

    expect(contextCapture.current).toBeNull();
  });

  it("hydrates history, consumes matching optimistic messages, and subscribes after the latest event", async () => {
    const first = makeMessageEvent("01", "assistant", ["first"]);
    const latest = makeMessageEvent("02", "user", ["hello", " world"]);
    historyCapture.result.data = { events: [first, latest], afterSeq: 41 };
    const consumeMatchingPendingMessage = vi.spyOn(
      useOptimisticUserMessageStore.getState(),
      "consumeMatchingPendingMessage",
    );
    useOptimisticUserMessageStore.setState({
      pendingMessages: [
        {
          id: "pending-decoy",
          conversationId: "conv-main",
          text: "different message",
          content: "different message",
          status: "sending",
          imageUrls: [],
          fileUrls: [],
          timestamp: "2024-01-01T00:00:00.000Z",
        },
        {
          id: "pending-1",
          conversationId: "conv-main",
          text: "hello world",
          content: "hello world",
          status: "sending",
          imageUrls: [],
          fileUrls: [],
          timestamp: "2024-01-01T00:00:00.000Z",
        },
      ],
    });

    renderProvider({ sessionApiKey: "session-key" });

    await waitFor(() =>
      expect(useEventStore.getState().events).toHaveLength(2),
    );
    expect(useOptimisticUserMessageStore.getState().pendingMessages).toEqual([
      expect.objectContaining({ id: "pending-decoy" }),
    ]);
    expect(consumeMatchingPendingMessage).toHaveBeenCalledOnce();
    expect(consumeMatchingPendingMessage).toHaveBeenCalledWith(
      "conv-main",
      "hello world",
      expect.objectContaining({
        id: expect.any(String),
        timestamp: expect.any(String),
      }),
    );
    expect(socketCapture.mainUrl).toContain("/sockets/session/conv-main");
    // The session key is now passed via the dedicated `sessionApiKey` option
    // rather than folded into the query string.
    // Resumes after the last seq the history page covered, not a timestamp.
    expect(queryParamsOf(mainOptions())).toEqual({ after_seq: "41" });
    expect(mainOptions().sessionApiKey).toBe("session-key");
    // The planner has no REST preload, so it replays its whole log.
    expect(queryParamsOf(planningOptions())).toEqual({ after_seq: "-1" });
    expect(planningOptions().sessionApiKey).toBe("session-key");
    expect(mainOptions().reconnect).toEqual({ enabled: true });
    expect(planningOptions().reconnect).toEqual({ enabled: true });
  });

  it("waits for the first history load before opening the main socket", () => {
    // The socket gate keys on `isPending` (the genuine first load with no
    // cached data) rather than `isFetching`, so background refetches never
    // tear down a live socket. During that first load the URL stays blank.
    historyCapture.result.data = undefined;
    historyCapture.result.isPending = true;

    renderProvider();

    expect(socketCapture.mainUrl).toBe("");
    expect(queryParamsOf(mainOptions())).toEqual({ after_seq: "-1" });
    expect(screen.getByTestId("connection-state")).toHaveTextContent(
      "CONNECTING",
    );
  });

  it("shows first-load history only for a selected conversation", () => {
    historyCapture.result.isPending = true;

    const selected = renderProvider();
    expect(screen.getByTestId("loading-history")).toHaveTextContent("true");
    selected.unmount();

    socketCapture.callIndex = 0;
    renderProvider({ conversationId: undefined });
    expect(screen.getByTestId("loading-history")).toHaveTextContent("false");
  });

  it("falls back to an all-events socket when history loading fails", () => {
    historyCapture.result.isFetching = true;
    historyCapture.result.isError = true;

    renderProvider();

    expect(socketCapture.mainUrl).toContain("/sockets/session/conv-main");
    expect(queryParamsOf(mainOptions())).toEqual({ after_seq: "-1" });
  });

  it("explains a history load that failed on an unreadable event file", () => {
    const reason = "Missing event file: events/event-00552-15c60853.json";
    Object.assign(historyCapture.result, {
      isError: true,
      error: new HttpError(500, "Internal Server Error", {
        detail: "Internal Server Error",
        exception: reason,
      }),
    });

    renderProvider();

    expect(useErrorMessageStore.getState()).toMatchObject({
      errorMessage: reason,
      errorType: "conversation",
    });
  });

  it("leaves other history load failures to socket recovery", () => {
    Object.assign(historyCapture.result, {
      isError: true,
      error: new HttpError(500, "Internal Server Error", {
        detail: "Internal Server Error",
        exception: "disk is full",
      }),
    });

    renderProvider();

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it("waits for contiguous durable replay despite transient and out-of-order frames", () => {
    socketCapture.mainSocket = makeSocket();
    renderProvider();
    queryParamsOf(mainOptions());
    act(() => mainOptions().onOpen?.(new Event("open")));
    dispatchMainFrame({ type: "sync", from_seq: -1, through_seq: 1 });

    dispatchMainFrame({
      type: "transient",
      event: makeStateEvent("connect-snapshot", "execution_status", "idle"),
    });
    expect(contextCapture.current?.isHistoryReady).toBe(false);

    dispatchMainFrame({
      type: "durable",
      seq: 1,
      event: makeMessageEvent("later-message", "assistant", ["second"]),
    });
    expect(contextCapture.current?.isHistoryReady).toBe(false);

    dispatchMainFrame({
      type: "durable",
      seq: 0,
      event: makeMessageEvent("earlier-message", "user", ["first"]),
    });
    expect(contextCapture.current?.isHistoryReady).toBe(true);
  });

  it.each([
    {
      changed: "conversation",
      nextProps: { conversationId: "conv-next" },
    },
    {
      changed: "runtime URL",
      nextProps: { conversationUrl: "https://replacement-runtime.test/api" },
    },
    {
      changed: "session key",
      nextProps: { sessionApiKey: "replacement-key" },
    },
    {
      changed: "backend history scope",
      nextProps: {},
      nextScope: "another-organization",
    },
  ])(
    "requires a new replay before history is ready after changing the $changed",
    ({ nextProps, nextScope }) => {
      const props: ProviderProps = {
        conversationId: "conv-main",
        conversationUrl: "http://localhost:8000/api/conversations/conv-main",
        sessionApiKey: "initial-key",
      };
      socketCapture.mainSocket = makeSocket();
      const view = renderProvider(props);
      queryParamsOf(mainOptions());
      dispatchMainFrame({ type: "sync", from_seq: -1, through_seq: null });
      expect(contextCapture.current?.isHistoryReady).toBe(true);

      historyCapture.scope = nextScope ?? historyCapture.scope;
      view.rerender(
        <QueryClientProvider client={view.queryClient}>
          <ConversationWebSocketProvider {...props} {...nextProps}>
            <ContextProbe />
          </ConversationWebSocketProvider>
        </QueryClientProvider>,
      );

      // The identity change must invalidate readiness before a socket
      // lifecycle callback arrives, even if the previous socket was open.
      expect(contextCapture.current?.isHistoryReady).toBe(false);

      // Returning before either replacement socket opens must not revive the
      // readiness recorded for the first connection with these coordinates.
      historyCapture.scope = "test-scope";
      view.rerender(
        <QueryClientProvider client={view.queryClient}>
          <ConversationWebSocketProvider {...props}>
            <ContextProbe />
          </ConversationWebSocketProvider>
        </QueryClientProvider>,
      );
      expect(contextCapture.current?.isHistoryReady).toBe(false);
      queryParamsOf(mainOptions());
      act(() => mainOptions().onOpen?.(new Event("open")));
      dispatchMainFrame({ type: "sync", from_seq: -1, through_seq: null });
      expect(contextCapture.current?.isHistoryReady).toBe(true);
    },
  );

  it("does not treat an empty persisted Cloud page as completed runtime history", () => {
    onTestFinished(__resetActiveStoreForTests);
    const cloudBackend: Backend = {
      id: "persisted-history-cloud",
      name: "Cloud",
      host: "https://cloud.test",
      apiKey: "cloud-key",
      kind: "cloud",
    };
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-a" });
    historyCapture.persistedData = { events: [], afterSeq: null };
    historyCapture.result.data = undefined;
    historyCapture.result.isPending = true;
    const props: ProviderProps = {
      conversationId: "conv-main",
      conversationUrl: "https://runtime.test/api",
      sessionApiKey: "runtime-key",
    };
    const view = renderProvider(props);

    expect(contextCapture.current?.isLoadingHistory).toBe(false);
    expect(contextCapture.current?.isHistoryReady).toBe(false);
    expect(socketCapture.mainUrl).toBe("");

    historyCapture.result.isPending = false;
    historyCapture.result.isError = true;
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider {...props}>
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    expect(socketCapture.mainUrl).toContain("/sockets/session/conv-main");
    queryParamsOf(mainOptions());
    act(() => mainOptions().onOpen?.(new Event("open")));
    expect(contextCapture.current?.isHistoryReady).toBe(false);

    dispatchMainFrame({ type: "sync", from_seq: -1, through_seq: null });
    expect(contextCapture.current?.isHistoryReady).toBe(true);
  });

  it("does not build socket URLs without complete conversation coordinates", () => {
    const missingBoth = renderProvider({
      conversationId: undefined,
      conversationUrl: null,
    });

    expect(socketCapture.mainUrl).toBe("");
    expect(socketCapture.planningUrl).toBe("");
    expect(useEventStore.getState().loadedConversationId).toBeNull();
    missingBoth.unmount();

    socketCapture.callIndex = 0;
    const missingUrl = renderProvider({ conversationUrl: null });
    expect(socketCapture.mainUrl).toBe("");
    missingUrl.unmount();

    socketCapture.callIndex = 0;
    renderProvider({
      conversationId: undefined,
      conversationUrl: "http://localhost:8000/api/conversations/conv-main",
    });
    expect(socketCapture.mainUrl).toBe("");
  });

  it("accepts absent history and history without a selected conversation", () => {
    const addEvents = vi.spyOn(useEventStore.getState(), "addEvents");
    historyCapture.result.data = {
      events: [],
      nextPageId: null,
      hasMore: false,
    };
    const empty = renderProvider();
    expect(useEventStore.getState().events).toEqual([]);
    expect(useEventStore.getState().historyPagination?.hasMore).toBe(false);
    empty.unmount();
    addEvents.mockClear();

    socketCapture.callIndex = 0;
    historyCapture.result.data = undefined;
    const first = renderProvider();
    expect(queryParamsOf(mainOptions())).toEqual({ after_seq: "-1" });
    expect(addEvents).not.toHaveBeenCalled();
    first.unmount();

    socketCapture.callIndex = 0;
    const consumeMatchingPendingMessage = vi.spyOn(
      useOptimisticUserMessageStore.getState(),
      "consumeMatchingPendingMessage",
    );
    historyCapture.result.data = {
      events: [makeMessageEvent("04", "user", ["unscoped history"])],
    };
    renderProvider({ conversationId: undefined });
    expect(useEventStore.getState().events).toHaveLength(1);
    expect(consumeMatchingPendingMessage).not.toHaveBeenCalled();
    expect(useOptimisticUserMessageStore.getState().pendingMessages).toEqual(
      [],
    );
  });

  it("clears conversation-owned stores once per conversation identity", () => {
    useEventStore
      .getState()
      .addEvent(makeMessageEvent("05", "assistant", ["old conversation"]));
    useEventStore.setState({ loadedConversationId: "conv-old" });
    useBrowserStore.getState().setUrl("https://old.example");

    const first = renderProvider();
    expect(useEventStore.getState()).toMatchObject({
      events: [],
      loadedConversationId: "conv-main",
    });
    expect(useBrowserStore.getState().url).toBe("");
    first.unmount();

    useEventStore
      .getState()
      .addEvent(makeMessageEvent("06", "assistant", ["keep on remount"]));
    useBrowserStore.getState().setUrl("https://current.example");
    socketCapture.callIndex = 0;
    const sameConversation = renderProvider();
    expect(useEventStore.getState().events).toHaveLength(1);
    expect(useBrowserStore.getState().url).toBe("https://current.example");

    sameConversation.rerender(
      <QueryClientProvider client={sameConversation.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-next"
          conversationUrl="http://localhost:8000/api/conversations/conv-next"
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    expect(useEventStore.getState()).toMatchObject({
      events: [],
      loadedConversationId: "conv-next",
    });
    expect(useBrowserStore.getState().url).toBe("");
  });

  it("hydrates and opens the socket when an in-flight history query settles", async () => {
    historyCapture.result.data = undefined;
    historyCapture.result.isPending = true;
    const view = renderProvider();
    expect(socketCapture.mainUrl).toBe("");

    const latest = makeMessageEvent("07", "assistant", ["fresh tail"]);
    historyCapture.result = {
      data: { events: [latest], afterSeq: 6 },
      isPending: false,
      isFetching: false,
      isError: false,
    };
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-main"
          conversationUrl="http://localhost:8000/api/conversations/conv-main"
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );

    await waitFor(() =>
      expect(useEventStore.getState().events).toHaveLength(1),
    );
    expect(socketCapture.mainUrl).toContain("/sockets/session/conv-main");
    expect(queryParamsOf(mainOptions())).toEqual({ after_seq: "6" });
    expect(
      Object.hasOwn(queryParamsOf(mainOptions()) ?? {}, "session_api_key"),
    ).toBe(false);
    expect(
      Object.hasOwn(queryParamsOf(planningOptions()) ?? {}, "session_api_key"),
    ).toBe(false);
  });

  it("ignores incomplete planning conversations and connects complete ones", () => {
    const { rerender, queryClient } = renderProvider({
      subConversations: [makeSubConversation({ conversation_url: null })],
    });
    expect(socketCapture.planningUrl).toBe("");

    rerender(
      <QueryClientProvider client={queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-main"
          conversationUrl="http://localhost:8000/api/conversations/conv-main"
          subConversations={[makeSubConversation()]}
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );

    expect(socketCapture.planningUrl).toContain(
      "/sockets/session/conv-planning",
    );
  });

  it("does not connect the planner while its parent runtime is unavailable", () => {
    renderProvider({
      conversationUrl: null,
      subConversations: [makeSubConversation()],
    });
    expect(socketCapture.planningUrl).toBe("");
  });

  it("safely ignores an empty planning conversation slot", () => {
    expect(() =>
      renderProvider({
        subConversations: [undefined as unknown as AppConversation],
      }),
    ).not.toThrow();
    expect(socketCapture.planningUrl).toBe("");
  });

  it("reports recovery progress separately from conversation errors", () => {
    vi.useFakeTimers();
    renderProvider();

    act(() => mainOptions().onError?.(new Event("error")));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    expect(screen.getByTestId("connection-state")).toHaveTextContent("CLOSED");

    useErrorMessageStore
      .getState()
      .setErrorMessage("old connection error", "connection");
    act(() => mainOptions().onOpen?.(new Event("open")));
    expect(screen.getByTestId("connection-state")).toHaveTextContent("OPEN");
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();

    act(() => mainOptions().onClose?.(new CloseEvent("close")));
    expect(screen.getByTestId("connection-state")).toHaveTextContent("CLOSED");

    act(() => mainOptions().onError?.(new Event("error")));
    act(() => vi.advanceTimersByTime(30000));
    expect(contextCapture.current?.recoveryState).toBe("reconnecting");
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it("shows main recovery in plan mode before a planning connection exists", () => {
    vi.useFakeTimers();
    renderProvider();
    act(() => useConversationStore.setState({ conversationMode: "plan" }));
    act(() => mainOptions().onError?.(new Event("error")));
    act(() => vi.advanceTimersByTime(30000));
    expect(contextCapture.current?.recoveryState).toBe("reconnecting");
  });

  it("merges main and planning connection lifecycles", async () => {
    vi.useFakeTimers();
    vi.spyOn(EventService, "getEventCount").mockResolvedValue(0);
    renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });
    expect(screen.getByTestId("connection-state")).toHaveTextContent(
      "CONNECTING",
    );
    expect(screen.getByTestId("loading-history")).toHaveTextContent("true");

    await act(async () => {
      mainOptions().onOpen?.(new Event("open"));
      await planningOptions().onOpen?.(new Event("open"));
    });
    expect(screen.getByTestId("connection-state")).toHaveTextContent("OPEN");
    expect(screen.getByTestId("loading-history")).toHaveTextContent("false");

    act(() => planningOptions().onClose?.(new CloseEvent("close")));
    expect(screen.getByTestId("connection-state")).toHaveTextContent("CLOSED");

    act(() => mainOptions().onClose?.(new CloseEvent("close")));
    expect(screen.getByTestId("connection-state")).toHaveTextContent("CLOSED");

    act(() => planningOptions().onError?.(new Event("error")));
    act(() => vi.advanceTimersByTime(30000));
    expect(contextCapture.current?.recoveryState).toBe("idle");
    expect(contextCapture.current?.recoveryConversationId).toBe("conv-main");
    act(() => useConversationStore.setState({ conversationMode: "plan" }));
    expect(contextCapture.current?.recoveryConversationId).toBe(
      "conv-planning",
    );
    expect(contextCapture.current?.recoveryState).toBe("reconnecting");
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  for (const [label, readyState, expected] of [
    ["connecting", WebSocket.CONNECTING, "CONNECTING"],
    ["open", WebSocket.OPEN, "OPEN"],
    ["closing", WebSocket.CLOSING, "CLOSING"],
    ["closed", WebSocket.CLOSED, "CLOSED"],
    ["unknown", 99, "CLOSED"],
  ] as const) {
    it(`reflects a ${label} main socket ready state`, async () => {
      socketCapture.mainSocket = makeSocket(readyState);
      renderProvider();

      await waitFor(() =>
        expect(screen.getByTestId("connection-state")).toHaveTextContent(
          expected,
        ),
      );
    });
  }

  it("uses planning socket ready state when both conversations are connected", async () => {
    socketCapture.mainSocket = makeSocket(WebSocket.OPEN);
    socketCapture.planningSocket = makeSocket(WebSocket.CLOSING);
    renderProvider({ subConversations: [makeSubConversation()] });

    await waitFor(() =>
      expect(screen.getByTestId("connection-state")).toHaveTextContent(
        "CLOSING",
      ),
    );
  });

  it("keeps the planning connection in its initial connecting state", async () => {
    socketCapture.mainSocket = makeSocket(WebSocket.OPEN);
    renderProvider({ subConversations: [makeSubConversation()] });

    await waitFor(() =>
      expect(screen.getByTestId("connection-state")).toHaveTextContent(
        "CONNECTING",
      ),
    );
  });

  for (const [label, mainReadyState, planningReadyState, expected] of [
    ["main connecting", WebSocket.CONNECTING, WebSocket.OPEN, "CONNECTING"],
    ["main closed", WebSocket.CLOSED, WebSocket.OPEN, "CLOSED"],
    ["planning closing", WebSocket.CLOSED, WebSocket.CLOSING, "CLOSING"],
    ["main closing", WebSocket.CLOSING, WebSocket.CLOSED, "CLOSING"],
  ] as const) {
    it(`merges ${label} with the other socket`, async () => {
      socketCapture.mainSocket = makeSocket(mainReadyState);
      socketCapture.planningSocket = makeSocket(planningReadyState);
      renderProvider({ subConversations: [makeSubConversation()] });

      await waitFor(() =>
        expect(screen.getByTestId("connection-state")).toHaveTextContent(
          expected,
        ),
      );
    });
  }

  for (const [label, readyState, expected] of [
    ["connecting", WebSocket.CONNECTING, "CONNECTING"],
    ["closed", WebSocket.CLOSED, "CLOSED"],
    ["unknown", 99, "CLOSED"],
  ] as const) {
    it(`reflects a ${label} planning socket ready state`, async () => {
      socketCapture.mainSocket = makeSocket(WebSocket.OPEN);
      socketCapture.planningSocket = makeSocket(readyState);
      renderProvider({ subConversations: [makeSubConversation()] });

      await waitFor(() =>
        expect(screen.getByTestId("connection-state")).toHaveTextContent(
          expected,
        ),
      );
    });
  }

  it("resets connection history and planning loading when identities change", () => {
    const view = renderProvider({ subConversations: [makeSubConversation()] });
    act(() => mainOptions().onOpen?.(new Event("open")));

    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-main"
          conversationUrl="http://localhost:8000/api/conversations/conv-main"
          subConversations={[makeSubConversation()]}
          subConversationIds={["conv-planning"]}
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    expect(screen.getByTestId("loading-history")).toHaveTextContent("true");
    act(() => mainOptions().onError?.(new Event("error")));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();

    act(() => mainOptions().onOpen?.(new Event("open")));
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-next"
          conversationUrl="http://localhost:8000/api/conversations/conv-next"
          subConversations={[makeSubConversation()]}
          subConversationIds={["conv-planning"]}
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    act(() => mainOptions().onError?.(new Event("error")));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it("forgets a successful main connection when the conversation changes", () => {
    const view = renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));

    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-next"
          conversationUrl="http://localhost:8000/api/conversations/conv-next"
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    act(() => mainOptions().onError?.(new Event("error")));

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it("dismisses the error and reconnects the socket for the active mode", () => {
    const { unmount } = renderProvider({
      subConversations: [makeSubConversation()],
    });
    useErrorMessageStore.getState().setErrorMessage("retry me", "connection");
    useConversationStore.setState({ conversationMode: "plan" });

    act(() => contextCapture.current?.reconnect());

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    expect(socketCapture.reconnectPlanning).toHaveBeenCalledOnce();
    expect(socketCapture.reconnectMain).not.toHaveBeenCalled();

    useConversationStore.setState({ conversationMode: "code" });
    act(() => contextCapture.current?.reconnect());
    expect(socketCapture.reconnectMain).toHaveBeenCalledOnce();
    expect(socketCapture.reconnectPlanning).toHaveBeenCalledOnce();

    unmount();
    socketCapture.callIndex = 0;
    socketCapture.reconnectMain.mockClear();
    renderProvider();
    useConversationStore.setState({ conversationMode: "plan" });
    act(() => contextCapture.current?.reconnect());
    expect(socketCapture.reconnectMain).toHaveBeenCalledOnce();
  });

  it("uses sockets and reconnect routing introduced after the first render", async () => {
    const view = renderProvider();
    const mainSocket = makeSocket(WebSocket.OPEN);
    const planningSocket = makeSocket(WebSocket.OPEN);
    socketCapture.mainSocket = mainSocket;
    socketCapture.planningSocket = planningSocket;

    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-main"
          conversationUrl="http://localhost:8000/api/conversations/conv-main"
          subConversations={[makeSubConversation()]}
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );

    await waitFor(() =>
      expect(screen.getByTestId("connection-state")).toHaveTextContent("OPEN"),
    );
    dispatchMainFrame({ type: "sync", from_seq: null, through_seq: null });
    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("new socket")),
    ).resolves.toEqual({ queued: false });
    expect(mainSocket.send).toHaveBeenCalledWith(
      JSON.stringify({ ...makeSendRequest("new socket"), run: true }),
    );
    expect(socketCapture.queueMessage).not.toHaveBeenCalled();

    useConversationStore.setState({ conversationMode: "plan" });
    act(() => contextCapture.current?.reconnect());
    expect(socketCapture.reconnectPlanning).toHaveBeenCalledOnce();
    expect(socketCapture.reconnectMain).not.toHaveBeenCalled();
  });

  it("sends code and plan messages through their open sockets", async () => {
    const mainSocket = makeSocket();
    const planningSocket = makeSocket();
    socketCapture.mainSocket = mainSocket;
    socketCapture.planningSocket = planningSocket;
    renderProvider({ subConversations: [makeSubConversation()] });
    dispatchMainFrame({ type: "sync", from_seq: null, through_seq: null });

    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("code message")),
    ).resolves.toEqual({ queued: false });
    expect(mainSocket.send).toHaveBeenCalledWith(
      JSON.stringify({ ...makeSendRequest("code message"), run: true }),
    );

    useConversationStore.setState({ conversationMode: "plan" });
    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("plan message")),
    ).resolves.toEqual({ queued: false });
    expect(planningSocket.send).toHaveBeenCalledWith(
      JSON.stringify({ ...makeSendRequest("plan message"), run: true }),
    );
  });

  it("delivers over REST while an open socket has not been served yet", async () => {
    const mainSocket = makeSocket();
    socketCapture.mainSocket = mainSocket;
    renderProvider();

    // A running conversation can hold a new session socket unserved; a frame
    // sent into it then is lost if the tab leaves first.
    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("wait, actually")),
    ).resolves.toEqual({ queued: true });
    expect(mainSocket.send).not.toHaveBeenCalled();
    expect(socketCapture.queueMessage).toHaveBeenCalledWith(
      "conv-main",
      { role: "user", content: makeSendRequest("wait, actually").content },
      { run: true },
    );

    dispatchMainFrame({ type: "sync", from_seq: null, through_seq: null });
    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("now live")),
    ).resolves.toEqual({ queued: false });
    expect(mainSocket.send).toHaveBeenCalledTimes(1);
  });

  it("queues messages over REST while the socket is unavailable", async () => {
    renderProvider();

    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("queue me")),
    ).resolves.toEqual({ queued: true });
    expect(socketCapture.queueMessage).toHaveBeenCalledWith(
      "conv-main",
      { role: "user", content: makeSendRequest("queue me").content },
      { run: true },
    );
  });

  it("queues plan messages for the latest planner ID after it changes", async () => {
    const view = renderProvider({ subConversationIds: ["planner-old"] });
    act(() => useConversationStore.setState({ conversationMode: "plan" }));
    await contextCapture.current?.sendMessage(makeSendRequest("old plan"));
    expect(socketCapture.queueMessage).toHaveBeenLastCalledWith(
      "planner-old",
      makeSendRequest("old plan"),
      { run: true },
    );
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-main"
          conversationUrl="http://localhost:8000/api/conversations/conv-main"
          subConversationIds={["planner-new"]}
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    await contextCapture.current?.sendMessage(makeSendRequest("new plan"));
    expect(socketCapture.queueMessage).toHaveBeenLastCalledWith(
      "planner-new",
      makeSendRequest("new plan"),
      { run: true },
    );
  });

  it("reports missing conversations and REST queue failures", async () => {
    renderProvider({ conversationId: undefined });

    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("orphan")),
    ).rejects.toThrow("No conversation ID available");
    expect(useErrorMessageStore.getState().errorMessage).toBe(
      "No conversation ID available",
    );

    socketCapture.callIndex = 0;
    socketCapture.queueMessage.mockRejectedValueOnce(new Error("queue broke"));
    renderProvider();
    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("retry")),
    ).rejects.toThrow("queue broke");
    expect(useErrorMessageStore.getState().errorMessage).toBe("queue broke");
  });

  it("uses a safe error for non-Error queue failures", async () => {
    socketCapture.queueMessage.mockRejectedValueOnce("offline");
    renderProvider();

    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("retry")),
    ).rejects.toBe("offline");
    expect(useErrorMessageStore.getState().errorMessage).toBe(
      "Failed to queue message for delivery",
    );
  });

  it("reports WebSocket send failures", async () => {
    const socket = makeSocket();
    vi.mocked(socket.send).mockImplementationOnce(() => {
      throw new Error("send broke");
    });
    socketCapture.mainSocket = socket;
    renderProvider();
    dispatchMainFrame({ type: "sync", from_seq: null, through_seq: null });

    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("hello")),
    ).rejects.toThrow("send broke");
    expect(useErrorMessageStore.getState().errorMessage).toBe("send broke");

    vi.mocked(socket.send).mockImplementationOnce(() => {
      throw "closed";
    });
    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("again")),
    ).rejects.toBe("closed");
    expect(useErrorMessageStore.getState().errorMessage).toBe(
      "Failed to send message",
    );
  });

  it("routes main-conversation events to their user-visible stores", () => {
    const consumeMatchingPendingMessage = vi.spyOn(
      useOptimisticUserMessageStore.getState(),
      "consumeMatchingPendingMessage",
    );
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { queryClient } = renderProvider();
    const invalidateQueries = vi.spyOn(queryClient, "invalidateQueries");

    useErrorMessageStore.getState().setErrorMessage("temporary", "connection");
    dispatchMain(makeMessageEvent("10", "assistant", ["connected"]));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    expect(consumeMatchingPendingMessage).not.toHaveBeenCalled();
    expect(socketCapture.trackError).not.toHaveBeenCalled();
    expect(warn).not.toHaveBeenCalled();

    dispatchMain({
      ...baseEvent("11"),
      kind: "ConversationErrorEvent",
      code: "BadRequest",
      detail: "Conversation failed",
    });
    expect(useErrorMessageStore.getState()).toMatchObject({
      errorMessage: "Conversation failed",
      errorType: "conversation",
      errorCode: "BadRequest",
    });
    expect(socketCapture.trackError).toHaveBeenCalledWith(
      expect.objectContaining({
        source: "conversation",
        metadata: expect.objectContaining({
          eventId: "11",
          errorCode: "BadRequest",
        }),
      }),
    );
    expect(socketCapture.trackError).toHaveBeenCalledTimes(1);

    dispatchMain(makeMessageEvent("12", "assistant", ["still connected"]));
    expect(useErrorMessageStore.getState().errorMessage).toBe(
      "Conversation failed",
    );

    dispatchMain({
      ...baseEvent("13", "agent"),
      tool_name: "llm",
      tool_call_id: "call-13",
      error: "Model failed",
    });
    expect(socketCapture.trackError).toHaveBeenCalledWith(
      expect.objectContaining({
        source: "agent",
        metadata: expect.objectContaining({
          eventId: "13",
          toolName: "llm",
          toolCallId: "call-13",
        }),
      }),
    );
    expect(socketCapture.trackError).toHaveBeenCalledTimes(2);

    setConversationState("conv-main", { draftMessage: "hello world" });
    useOptimisticUserMessageStore.setState({
      pendingMessages: [
        {
          id: "pending-main",
          draftRevision: getConversationDraftRevision("conv-main"),
          conversationId: "conv-main",
          text: "hello world",
          content: "hello world",
          status: "sending",
          imageUrls: [],
          fileUrls: [],
          timestamp: "2024-01-01T00:00:00.000Z",
        },
      ],
    });
    dispatchMain(makeMessageEvent("14", "user", ["hello", " world"]));
    expect(useOptimisticUserMessageStore.getState().pendingMessages).toEqual(
      [],
    );
    expect(consumeMatchingPendingMessage).toHaveBeenCalledOnce();
    expect(consumeMatchingPendingMessage).toHaveBeenCalledWith(
      "conv-main",
      "hello world",
      expect.objectContaining({
        id: expect.any(String),
        timestamp: expect.any(String),
      }),
    );
    expect(getConversationState("conv-main").draftMessage).toBeNull();

    dispatchMain(
      makeActionEvent("15", {
        kind: "ExecuteBashAction",
        command: "pwd",
        is_input: false,
        timeout: null,
        reset: false,
      }),
    );
    expect(getTerminalCommands(useEventStore.getState().events)).toContainEqual(
      {
        type: "input",
        content: "pwd",
      },
    );
    expect(invalidateQueries).toHaveBeenCalledWith(
      { queryKey: ["file_changes", "conv-main"] },
      { cancelRefetch: false },
    );

    dispatchMain(
      makeStateEvent("16", "full_state", {
        execution_status: "running",
      }),
    );
    // Execution status is now scoped per conversation id.
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-main"
      ],
    ).toBe("running");
    dispatchMain(makeStateEvent("17", "execution_status", "paused"));
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-main"
      ],
    ).toBe("paused");

    dispatchMain(
      makeStateEvent("18-no-metrics", "stats", {
        usage_to_metrics: undefined,
      }),
    );
    dispatchMain(makeStateEvent("18", "stats", { usage_to_metrics: {} }));
    expect(warn).not.toHaveBeenCalled();
    dispatchMain(
      makeStateEvent("19", "stats", {
        usage_to_metrics: {
          agent: {
            accumulated_cost: 1.25,
            max_budget_per_task: undefined,
            accumulated_token_usage: null,
          },
        },
      }),
    );
    expect(useMetricsStore.getState()).toMatchObject({
      cost: 1.25,
      usage: null,
    });
    // A stats update whose budget is absent passes the value through as
    // undefined rather than coercing it to null.
    expect(useMetricsStore.getState().max_budget_per_task).toBeUndefined();
    dispatchMain(
      makeStateEvent("20", "stats", {
        usage_to_metrics: {
          agent: {
            accumulated_cost: 2.5,
            max_budget_per_task: 8,
            accumulated_token_usage: {
              prompt_tokens: 10,
              completion_tokens: 20,
              cache_read_tokens: 3,
              cache_write_tokens: 4,
              context_window: 128000,
              per_turn_token: 30,
            },
          },
        },
      }),
    );
    expect(useMetricsStore.getState()).toMatchObject({
      cost: 2.5,
      max_budget_per_task: 8,
      usage: {
        prompt_tokens: 10,
        completion_tokens: 20,
        cache_read_tokens: 3,
        cache_write_tokens: 4,
        context_window: 128000,
        per_turn_token: 30,
      },
    });
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-main"
      ],
    ).toBe("paused");

    const goalStatus = {
      active: false,
      status: "complete",
      iteration: 2,
      max_iterations: 3,
      objective: "Ship it",
      verdict: { score: 1, complete: true, missing: "" },
    };
    dispatchMain(makeStateEvent("21", "goal", goalStatus));
    expect(useGoalStore.getState().statusByConversation["conv-main"]).toEqual(
      goalStatus,
    );
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-main"
      ],
    ).toBe("paused");

    dispatchMain(
      makeObservationEvent("22", {
        kind: "ExecuteBashObservation",
        content: [
          { type: "text", text: "line one" },
          { type: "image", image_urls: ["ignored"] },
          { type: "text", text: "line two" },
        ],
      }),
    );
    expect(getTerminalCommands(useEventStore.getState().events)).toContainEqual(
      {
        type: "output",
        content: "line one\nline two",
      },
    );

    dispatchMain(
      makeObservationEvent(
        "23",
        { kind: "BrowserObservation", screenshot_data: "raw-image" },
        "browser",
      ),
    );
    expect(useBrowserStore.getState().screenshotSrc).toBe(
      "data:image/png;base64,raw-image",
    );
    dispatchMain(
      makeObservationEvent(
        "24",
        {
          kind: "BrowserObservation",
          screenshot_data: "data:image/webp;base64,ready",
        },
        "browser",
      ),
    );
    expect(useBrowserStore.getState().screenshotSrc).toBe(
      "data:image/webp;base64,ready",
    );
    dispatchMain(
      makeObservationEvent(
        "25",
        { kind: "BrowserObservation", screenshot_data: null },
        "browser",
      ),
    );

    dispatchMain(
      makeActionEvent(
        "26",
        { kind: "BrowserNavigateAction", url: "https://example.com" },
        "browser",
      ),
    );
    expect(useBrowserStore.getState().url).toBe("https://example.com");

    queryClient.setQueryData(["user", "conversation", "conv-main"], {
      id: "conv-main",
      llm_model: "old-model",
    });
    dispatchMain(
      makeObservationEvent(
        "27",
        {
          kind: "SwitchLLMObservation",
          content: [{ type: "text", text: "Switched" }],
          is_error: false,
          profile_name: "fast-profile",
          reason: null,
          active_model: "new-model",
        },
        "switch_llm",
      ),
    );
    expect(
      useModelStore.getState().activeProfileByConversation["conv-main"],
    ).toBe("fast-profile");
    // The live stamp merges only the profile fields over the default
    // repo/branch/provider scaffold; optional fields it doesn't own
    // (selected_workspace, plugins) are left unset rather than nulled.
    expect(getStoredConversationMetadata("conv-main")).toMatchObject({
      selected_repository: null,
      selected_branch: null,
      git_provider: null,
      active_profile: "fast-profile",
    });
    expect(
      queryClient.getQueryData(["user", "conversation", "conv-main"]),
    ).toMatchObject({ llm_model: "new-model" });

    dispatchMain(
      makeObservationEvent(
        "28",
        {
          kind: "SwitchLLMObservation",
          content: [],
          is_error: true,
          profile_name: "failed-profile",
          reason: "unavailable",
          active_model: null,
        },
        "switch_llm",
      ),
    );
    expect(
      useModelStore.getState().activeProfileByConversation["conv-main"],
    ).toBe("fast-profile");

    dispatchMain(
      makeObservationEvent(
        "28-without-model",
        {
          kind: "SwitchLLMObservation",
          content: [{ type: "text", text: "Profile switched" }],
          is_error: false,
          profile_name: "profile-without-model",
          reason: null,
          active_model: null,
        },
        "switch_llm",
      ),
    );
    expect(
      useModelStore.getState().activeProfileByConversation["conv-main"],
    ).toBe("profile-without-model");
    expect(getStoredConversationMetadata("conv-main")).toMatchObject({
      active_profile: "profile-without-model",
    });
    expect(
      queryClient.getQueryData(["user", "conversation", "conv-main"]),
    ).toMatchObject({ llm_model: "new-model" });

    dispatchMain(
      makeActionEvent(
        "29",
        {
          kind: "CanvasUIAction",
          command: "open_tab",
          tab: "terminal",
        },
        "canvas_ui",
      ),
    );
    expect(useConversationStore.getState()).toMatchObject({
      selectedTab: "terminal",
      isRightPanelShown: true,
    });
    expect(warn).not.toHaveBeenCalled();
  });

  it("uses the latest conversation identity for canvas file navigation", () => {
    const view = renderProvider();
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-next"
          conversationUrl="http://localhost:8000/api/conversations/conv-next"
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );

    dispatchMain(
      makeActionEvent(
        "30",
        {
          kind: "CanvasUIAction",
          command: "navigate_to_file",
          path: "/workspace/src/index.ts",
        },
        "canvas_ui",
      ),
    );
    // The canvas navigation handler normalizes the agent path to a
    // workspace-relative one, stripping the `/workspace/<root>/` prefix.
    expect(useFilesTabStore.getState()).toMatchObject({
      selectedPath: "index.ts",
      selectedConversationId: "conv-next",
    });
  });

  it("ignores malformed and non-event messages without disrupting the socket", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    renderProvider();

    act(() => mainOptions().onMessage?.({ data: "not-json" } as MessageEvent));
    dispatchMain({ type: "not-an-event" });

    expect(warn).toHaveBeenCalledWith(
      "Failed to parse WebSocket message as JSON:",
      expect.any(SyntaxError),
    );
    expect(useEventStore.getState().events).toEqual([]);
  });

  it("keeps conversation-scoped effects inactive when no main conversation is selected", () => {
    const consumeMatchingPendingMessage = vi.spyOn(
      useOptimisticUserMessageStore.getState(),
      "consumeMatchingPendingMessage",
    );
    const { queryClient } = renderProvider({ conversationId: undefined });
    const invalidateQueries = vi.spyOn(queryClient, "invalidateQueries");
    useOptimisticUserMessageStore.setState({
      pendingMessages: [
        {
          id: "pending-orphan",
          conversationId: "conv-main",
          text: "orphan",
          content: "orphan",
          status: "sending",
          imageUrls: [],
          fileUrls: [],
          timestamp: "2024-01-01T00:00:00.000Z",
        },
      ],
    });

    dispatchMain(makeMessageEvent("31", "user", ["orphan"]));
    dispatchMain(
      makeActionEvent("32", {
        kind: "ExecuteBashAction",
        command: "echo fallback",
        is_input: false,
        timeout: null,
        reset: false,
      }),
    );
    dispatchMain(
      makeStateEvent("33", "goal", {
        active: true,
        status: "running",
        iteration: 0,
        max_iterations: 2,
        objective: "No owner",
        verdict: null,
      }),
    );
    dispatchMain(
      makeActionEvent(
        "34",
        { kind: "CanvasUIAction", command: "open_tab", tab: "files" },
        "canvas_ui",
      ),
    );

    expect(
      useOptimisticUserMessageStore.getState().pendingMessages,
    ).toHaveLength(1);
    expect(consumeMatchingPendingMessage).not.toHaveBeenCalled();
    expect(useGoalStore.getState().statusByConversation).toEqual({});
    // Without a conversation identity there is nothing to invalidate: the
    // handler is skipped outright rather than aimed at a placeholder key.
    expect(invalidateQueries).not.toHaveBeenCalledWith(
      { queryKey: ["file_changes", "test-conversation-id"] },
      { cancelRefetch: false },
    );
  });

  it("loads the last planning Plan.md after streamed history completes", async () => {
    vi.spyOn(EventService, "getEventCount").mockResolvedValue(2);
    socketCapture.readConversationFile.mockImplementation(
      (_variables, callbacks) => callbacks.onSuccess("# Loaded plan"),
    );
    const view = renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });

    await act(async () => {
      await planningOptions().onOpen?.(new Event("open"));
    });
    expect(screen.getByTestId("loading-history")).toHaveTextContent("true");
    dispatchPlanning(
      makeObservationEvent(
        "35",
        {
          kind: "PlanningFileEditorObservation",
          content: [{ type: "text", text: "history" }],
          is_error: false,
          command: "create",
          path: "/workspace/Plan.md",
          prev_exist: false,
          old_content: null,
          new_content: "history",
        },
        "planning_file_editor",
      ),
    );
    expect(screen.getByTestId("loading-history")).toHaveTextContent("true");
    expect(socketCapture.readConversationFile).not.toHaveBeenCalled();
    dispatchPlanning(makeMessageEvent("36", "assistant", ["planned"]));

    await waitFor(() =>
      expect(screen.getByTestId("loading-history")).toHaveTextContent("false"),
    );
    await waitFor(() =>
      expect(socketCapture.readConversationFile).toHaveBeenCalledWith(
        {
          conversationId: "conv-planning",
          filePath: "/workspace/Plan.md",
        },
        expect.objectContaining({
          onSuccess: expect.any(Function),
          onError: expect.any(Function),
        }),
      ),
    );
    expect(useConversationStore.getState().planContent).toBe("# Loaded plan");
    expect(useEventStore.getState().events).toEqual(
      expect.arrayContaining([
        expect.objectContaining({ id: "35", isFromPlanningAgent: true }),
        expect.objectContaining({ id: "36", isFromPlanningAgent: true }),
      ]),
    );
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-next"
          conversationUrl="http://localhost:8000/api/conversations/conv-next"
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    expect(useConversationStore.getState().planContent).toBeNull();
  });

  it("finishes planning history when the expected count arrives after its events", async () => {
    vi.spyOn(EventService, "getEventCount").mockResolvedValue(2);
    renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });

    dispatchPlanning({ type: "history-envelope" });
    dispatchPlanning({ type: "history-envelope" });
    expect(screen.getByTestId("loading-history")).toHaveTextContent("true");
    expect(useEventStore.getState().events).toEqual([]);

    await act(async () => {
      await planningOptions().onOpen?.(new Event("open"));
    });

    await waitFor(() =>
      expect(screen.getByTestId("loading-history")).toHaveTextContent("false"),
    );
  });

  it("reports a deferred Plan.md read failure after history completes", async () => {
    vi.spyOn(EventService, "getEventCount").mockResolvedValue(1);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    socketCapture.readConversationFile.mockImplementation(
      (_variables, callbacks) =>
        callbacks.onError(new Error("deferred read failed")),
    );
    renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });
    await act(async () => {
      await planningOptions().onOpen?.(new Event("open"));
    });

    dispatchPlanning(
      makeObservationEvent(
        "53",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: "/workspace/PLAN.md",
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );

    await waitFor(() =>
      expect(warn).toHaveBeenCalledWith(
        "Failed to read conversation file:",
        expect.objectContaining({ message: "deferred read failed" }),
      ),
    );
  });

  it("reads live planning files immediately and reports read failures", async () => {
    vi.spyOn(EventService, "getEventCount").mockResolvedValue(0);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    socketCapture.readConversationFile.mockImplementation(
      (_variables, callbacks) => callbacks.onError(new Error("read failed")),
    );
    renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });
    await act(async () => {
      await planningOptions().onOpen?.(new Event("open"));
    });

    dispatchPlanning(
      makeObservationEvent(
        "37",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: "/workspace/PLAN.MD",
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );

    expect(socketCapture.readConversationFile).toHaveBeenCalledWith(
      {
        conversationId: "conv-planning",
        filePath: "/workspace/PLAN.MD",
      },
      expect.objectContaining({
        onSuccess: expect.any(Function),
        onError: expect.any(Function),
      }),
    );
    expect(warn).toHaveBeenCalledWith(
      "Failed to read conversation file:",
      expect.objectContaining({ message: "read failed" }),
    );
    warn.mockClear();

    dispatchPlanning(
      makeObservationEvent(
        "37-not-plan",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: "/workspace/notes.md",
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );
    dispatchPlanning(
      makeObservationEvent(
        "37-null-path",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: null,
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );
    expect(socketCapture.readConversationFile).toHaveBeenCalledOnce();
    expect(warn).not.toHaveBeenCalled();

    socketCapture.readConversationFile.mockImplementation(
      (_variables, callbacks) => callbacks.onSuccess("# Live plan"),
    );
    dispatchPlanning(
      makeObservationEvent(
        "54",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: "/workspace/PLAN.MD",
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );
    expect(useConversationStore.getState().planContent).toBe("# Live plan");
  });

  it("falls through planning history when event counting fails", async () => {
    vi.spyOn(EventService, "getEventCount").mockRejectedValue(
      new Error("count unavailable"),
    );
    renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });

    await act(async () => {
      await planningOptions().onOpen?.(new Event("open"));
    });

    expect(screen.getByTestId("loading-history")).toHaveTextContent("false");
  });

  it("does not request a planning history count without coordinates", async () => {
    const getEventCount = vi
      .spyOn(EventService, "getEventCount")
      .mockResolvedValue(0);
    renderProvider({
      subConversations: [
        makeSubConversation({ id: "", conversation_url: null }),
      ],
    });

    await act(async () => {
      await planningOptions().onOpen?.(new Event("open"));
    });

    expect(getEventCount).not.toHaveBeenCalled();
  });

  it("does not show a planning connection error before its first open", () => {
    renderProvider({ subConversations: [makeSubConversation()] });

    act(() => planningOptions().onError?.(new Event("error")));

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it.each(["main", "planning"])(
    "flushes %s streaming deltas on the next frame and clears connection errors",
    (source) => {
      let frame: FrameRequestCallback | undefined;
      vi.spyOn(window, "requestAnimationFrame").mockImplementation(
        (callback) => {
          frame = callback;
          return 1;
        },
      );
      renderProvider({ subConversations: [makeSubConversation()] });
      useErrorMessageStore
        .getState()
        .setErrorMessage("disconnected", "connection");
      const dispatch =
        source === "main" ? dispatchMainFrame : dispatchPlanningFrame;
      dispatch({ type: "item_started", item_id: "delta", attempt: 1 });
      dispatch({
        type: "delta",
        item_id: "delta",
        attempt: 1,
        order: 0,
        kind: "text",
        content: "Streaming",
      });
      expect(useEventStore.getState().eventIds.has("delta")).toBe(false);
      act(() => {
        if (!frame) throw new Error("Missing scheduled flush");
        frame(0);
      });
      expect(useEventStore.getState().uiEvents).toEqual([
        expect.objectContaining({
          kind: "StreamingDeltaEvent",
          content: "Streaming",
          ...(source === "planning" ? { isFromPlanningAgent: true } : {}),
        }),
      ]);
      expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    },
  );

  it("flushes planning deltas before later events and ignores replayed error side effects", () => {
    vi.spyOn(window, "requestAnimationFrame").mockReturnValue(1);
    const view = renderProvider({ subConversations: [makeSubConversation()] });
    dispatchPlanningFrame({
      type: "item_started",
      item_id: "delta-plan",
      attempt: 1,
    });
    dispatchPlanningFrame({
      type: "delta",
      item_id: "delta-plan",
      attempt: 1,
      order: 0,
      kind: "text",
      content: "Planning",
    });
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-main"
          conversationUrl="http://localhost:8000/api/conversations/conv-main"
          subConversations={[makeSubConversation()]}
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    const classification = {
      kind: "auth",
      retryable: false,
      user_action: "settings",
    };
    const error = {
      ...baseEvent("planning-error"),
      kind: "ConversationErrorEvent",
      code: "Auth",
      detail: "Credentials rejected",
      classification,
    };
    dispatchPlanning(error);
    // requestAnimationFrame never fires here, so the slot only holds the
    // streamed text if the durable frame flushed the buffer before it.
    expect(
      useEventStore
        .getState()
        .uiEvents.find(
          (event) => "kind" in event && event.kind === "StreamingDeltaEvent",
        ),
    ).toMatchObject({
      content: "Planning",
      isFromPlanningAgent: true,
    });
    expect(useErrorMessageStore.getState().errorClassification).toEqual(
      classification,
    );
    expect(socketCapture.trackError).toHaveBeenCalledWith(
      expect.objectContaining({
        classification,
        source: "planning_conversation",
      }),
    );
    dispatchPlanning(error);
    expect(socketCapture.trackError).toHaveBeenCalledTimes(1);
  });

  it("forwards the child-launch action with the parent and tool-call IDs", () => {
    renderProvider();
    const action = {
      kind: "ClientAction_launch_child_conversation",
      target: "local",
      task: "Inspect tests",
    };
    dispatchMain(
      makeActionEvent("launch", action, "launch_child_conversation"),
    );
    expect(socketCapture.launchChild).toHaveBeenCalledWith(
      action,
      "conv-main",
      "call-launch",
    );
  });

  it("does not launch a child for unrelated actions or without a parent ID", () => {
    const view = renderProvider();
    dispatchMain(
      makeActionEvent(
        "think",
        { kind: "ThinkAction", thought: "Review" },
        "think",
      ),
    );
    expect(socketCapture.launchChild).not.toHaveBeenCalled();
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider>
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    dispatchMain(
      makeActionEvent(
        "orphan-launch",
        {
          kind: "ClientAction_launch_child_conversation",
          target: "local",
          task: "Inspect tests",
        },
        "launch_child_conversation",
      ),
    );
    expect(socketCapture.launchChild).not.toHaveBeenCalled();
  });

  it("combines multiple LLM costs and preserves the first non-null budget", () => {
    renderProvider();
    dispatchMain(
      makeStateEvent("multi-metrics", "stats", {
        usage_to_metrics: {
          first: {
            accumulated_cost: 1,
            max_budget_per_task: null,
            accumulated_token_usage: null,
          },
          second: {
            accumulated_cost: 2,
            max_budget_per_task: 10,
            accumulated_token_usage: null,
          },
          third: {
            accumulated_cost: 3,
            max_budget_per_task: 20,
            accumulated_token_usage: null,
          },
        },
      }),
    );
    expect(useMetricsStore.getState()).toMatchObject({
      cost: 6,
      max_budget_per_task: 10,
    });
  });

  it("keeps planning spend separate from the parent budget while parent updates stay live", async () => {
    const parent = makeSubConversation({
      id: "conv-main",
      conversation_url: "http://localhost:8000/api/conversations/conv-main",
    });
    const stats = (cost: number) => ({
      usage_to_metrics: {
        agent: {
          model_name: "test-model",
          accumulated_cost: cost,
          max_budget_per_task: null,
          accumulated_token_usage: null,
          costs: [],
          response_latencies: [],
          token_usages: [],
        },
      },
    });
    vi.spyOn(
      AgentServerConversationService,
      "batchGetAppConversations",
    ).mockResolvedValue([parent]);
    vi.spyOn(
      AgentServerConversationService,
      "getRuntimeConversation",
    ).mockResolvedValue({
      ...parent,
      status: ExecutionStatus.IDLE,
      max_budget_per_run: 5,
      stats: stats(2),
      available_models: [],
    });

    function BudgetProbe() {
      const { cost, maxBudget } = useLiveConversationMetrics();
      return <output>{`${cost}/${maxBudget}`}</output>;
    }

    renderProvider(
      {
        subConversations: [makeSubConversation()],
        subConversationIds: ["conv-planning"],
      },
      <NavigationProvider
        value={{
          conversationId: parent.id,
          currentPath: `/conversations/${parent.id}`,
          isNavigating: false,
          navigate: vi.fn(),
        }}
      >
        <BudgetProbe />
      </NavigationProvider>,
    );
    await screen.findByText("2/5");

    dispatchMain(makeStateEvent("parent-cost", "stats", stats(3)));
    expect(screen.getByText("3/5")).toBeInTheDocument();

    dispatchPlanning(makeStateEvent("planning-cost", "stats", stats(99)));
    expect(screen.getByText("2/5")).toBeInTheDocument();

    dispatchMain(makeStateEvent("parent-overshoot", "stats", stats(6)));
    expect(screen.getByText("6/5")).toBeInTheDocument();
  });

  it("routes planning-agent events to the shared conversation experience", () => {
    const consumeMatchingPendingMessage = vi.spyOn(
      useOptimisticUserMessageStore.getState(),
      "consumeMatchingPendingMessage",
    );
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { queryClient } = renderProvider({
      subConversations: [makeSubConversation()],
      subConversationIds: ["conv-planning"],
    });
    const invalidateQueries = vi.spyOn(queryClient, "invalidateQueries");

    useErrorMessageStore.getState().setErrorMessage("temporary", "connection");
    dispatchPlanning(makeMessageEvent("37-normal", "assistant", ["ready"]));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    expect(consumeMatchingPendingMessage).not.toHaveBeenCalled();
    expect(socketCapture.trackError).not.toHaveBeenCalled();
    expect(warn).not.toHaveBeenCalled();

    dispatchPlanning({
      ...baseEvent("38"),
      kind: "ServerErrorEvent",
      code: "PlannerUnavailable",
      detail: "Planner failed",
    });
    expect(useErrorMessageStore.getState()).toMatchObject({
      errorMessage: "Planner failed",
      errorType: "conversation",
      errorCode: "PlannerUnavailable",
    });
    expect(socketCapture.trackError).toHaveBeenCalledWith(
      expect.objectContaining({
        source: "planning_conversation",
        metadata: expect.objectContaining({
          eventId: "38",
          errorCode: "PlannerUnavailable",
        }),
      }),
    );

    dispatchPlanning({
      ...baseEvent("39", "agent"),
      tool_name: "planner_llm",
      tool_call_id: "call-39",
      error: "Planner model failed",
    });
    expect(socketCapture.trackError).toHaveBeenCalledWith(
      expect.objectContaining({
        source: "planning_agent",
        metadata: expect.objectContaining({
          eventId: "39",
          toolName: "planner_llm",
          toolCallId: "call-39",
        }),
      }),
    );
    expect(socketCapture.trackError).toHaveBeenCalledTimes(2);

    setConversationState("conv-main", { draftMessage: "plan this" });
    useOptimisticUserMessageStore.setState({
      pendingMessages: [
        {
          id: "pending-plan",
          draftRevision: getConversationDraftRevision("conv-main"),
          conversationId: "conv-main",
          text: "plan this",
          content: "plan this",
          status: "sending",
          imageUrls: [],
          fileUrls: [],
          timestamp: "2024-01-01T00:00:00.000Z",
        },
      ],
    });
    dispatchPlanning(makeMessageEvent("40", "user", ["plan this"]));
    expect(useOptimisticUserMessageStore.getState().pendingMessages).toEqual(
      [],
    );
    expect(consumeMatchingPendingMessage).toHaveBeenCalledOnce();
    expect(consumeMatchingPendingMessage).toHaveBeenCalledWith(
      "conv-main",
      "plan this",
      expect.objectContaining({
        id: expect.any(String),
        timestamp: expect.any(String),
      }),
    );
    expect(getConversationState("conv-main").draftMessage).toBeNull();

    dispatchPlanning(
      makeActionEvent("41", {
        kind: "ExecuteBashAction",
        command: "cat PLAN.md",
        is_input: false,
        timeout: null,
        reset: false,
      }),
    );
    expect(getTerminalCommands(useEventStore.getState().events)).toContainEqual(
      {
        type: "input",
        content: "cat PLAN.md",
      },
    );
    expect(invalidateQueries).toHaveBeenCalledWith(
      { queryKey: ["file_changes", "conv-planning"] },
      { cancelRefetch: false },
    );

    dispatchPlanning(
      makeStateEvent("42", "full_state", {
        execution_status: "running",
      }),
    );
    // The planning socket scopes execution status to the planning agent's own
    // conversation id, never the main conversation.
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-planning"
      ],
    ).toBe("running");
    dispatchPlanning(makeStateEvent("43", "execution_status", "finished"));
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-planning"
      ],
    ).toBe("finished");
    dispatchPlanning(
      makeStateEvent("44", "stats", {
        usage_to_metrics: {
          agent: {
            accumulated_cost: 4,
            max_budget_per_task: 10,
            accumulated_token_usage: null,
          },
        },
      }),
    );
    expect(useMetricsStore.getState().cost).toBe(4);
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-planning"
      ],
    ).toBe("finished");

    const planningGoal = {
      active: true,
      status: "running",
      iteration: 1,
      max_iterations: 4,
      objective: "Plan",
      verdict: null,
    };
    dispatchPlanning(makeStateEvent("45", "goal", planningGoal));
    expect(useGoalStore.getState().statusByConversation["conv-main"]).toEqual(
      planningGoal,
    );
    expect(
      useConversationStateStore.getState().executionStatusByConversation[
        "conv-planning"
      ],
    ).toBe("finished");

    dispatchPlanning(
      makeObservationEvent("46", {
        kind: "ExecuteBashObservation",
        content: [
          { type: "text", text: "plan output" },
          { type: "image", image_urls: [] },
          { type: "text", text: "second line" },
        ],
      }),
    );
    expect(getTerminalCommands(useEventStore.getState().events)).toContainEqual(
      {
        type: "output",
        content: "plan output\nsecond line",
      },
    );

    dispatchPlanning(
      makeObservationEvent(
        "47",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: "/workspace/notes.md",
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );
    expect(socketCapture.readConversationFile).not.toHaveBeenCalled();
    expect(warn).not.toHaveBeenCalled();
  });

  it("keeps planning fallbacks safe without conversation identities", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    const { queryClient } = renderProvider({
      conversationId: undefined,
      subConversations: undefined,
      subConversationIds: undefined,
    });
    const invalidateQueries = vi.spyOn(queryClient, "invalidateQueries");

    await act(async () => {
      await planningOptions().onOpen?.(new Event("open"));
    });
    dispatchPlanning(makeMessageEvent("48", "user", ["unscoped"]));
    dispatchPlanning(
      makeActionEvent("49", {
        kind: "ExecuteBashAction",
        command: "echo fallback",
        is_input: false,
        timeout: null,
        reset: false,
      }),
    );
    dispatchPlanning(
      makeStateEvent("50", "goal", {
        active: false,
        status: "interrupted",
        iteration: 1,
        max_iterations: 2,
        objective: "No owner",
        verdict: null,
      }),
    );
    dispatchPlanning(
      makeObservationEvent(
        "51",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: null,
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );
    dispatchPlanning(
      makeObservationEvent(
        "52",
        {
          kind: "PlanningFileEditorObservation",
          content: [],
          is_error: false,
          command: "view",
          path: "/workspace/PLAN.md",
          prev_exist: true,
          old_content: null,
          new_content: null,
        },
        "planning_file_editor",
      ),
    );
    expect(warn).not.toHaveBeenCalled();
    act(() =>
      planningOptions().onMessage?.({ data: "not-json" } as MessageEvent),
    );

    // Without a conversation identity there is nothing to invalidate: the
    // handler is skipped outright rather than aimed at a placeholder key.
    expect(invalidateQueries).not.toHaveBeenCalledWith(
      { queryKey: ["file_changes", "test-conversation-id"] },
      { cancelRefetch: false },
    );
    expect(useGoalStore.getState().statusByConversation).toEqual({});
    expect(socketCapture.readConversationFile).not.toHaveBeenCalled();
    expect(warn).toHaveBeenCalledWith(
      "Failed to parse WebSocket message as JSON:",
      expect.any(SyntaxError),
    );
    expect(warn).toHaveBeenCalledTimes(1);
  });
});

const MOBILE_USER_AGENT =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15";
const DESKTOP_USER_AGENT =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36";

function setUserAgent(userAgent: string) {
  vi.spyOn(window.navigator, "userAgent", "get").mockReturnValue(userAgent);
}

function setVisibility(state: "visible" | "hidden") {
  Object.defineProperty(document, "visibilityState", {
    value: state,
    configurable: true,
  });
  document.dispatchEvent(new Event("visibilitychange"));
}

describe("Conversation websocket — page visibility reconnect (#17894)", () => {
  const originalVisibilityDescriptor = Object.getOwnPropertyDescriptor(
    Document.prototype,
    "visibilityState",
  );

  beforeEach(() => {
    socketCapture.callIndex = 0;
    socketCapture.mainUrl = "";
    socketCapture.planningUrl = "";
    socketCapture.mainOptions = null;
    socketCapture.planningOptions = null;
    socketCapture.mainSocket = null;
    socketCapture.planningSocket = null;
    socketCapture.reconnectMain.mockReset();
    socketCapture.reconnectPlanning.mockReset();
    socketCapture.disconnectMain.mockReset();
    socketCapture.disconnectPlanning.mockReset();
    contextCapture.current = null;
    historyCapture.result = {
      data: { events: [] },
      isPending: false,
      isFetching: false,
      isError: false,
    };
    useConversationStore.setState({
      conversationMode: "code",
      planContent: null,
    });
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    if (originalVisibilityDescriptor) {
      Object.defineProperty(
        document,
        "visibilityState",
        originalVisibilityDescriptor,
      );
    }
  });

  it("disconnects both sockets once the hide debounce elapses on a mobile user agent", () => {
    setUserAgent(MOBILE_USER_AGENT);
    renderProvider({ subConversations: [makeSubConversation()] });

    act(() => setVisibility("hidden"));
    // Still within the grace period: nothing torn down yet.
    expect(socketCapture.disconnectMain).not.toHaveBeenCalled();
    expect(socketCapture.disconnectPlanning).not.toHaveBeenCalled();

    act(() => {
      vi.advanceTimersByTime(3_000);
    });

    expect(socketCapture.disconnectMain).toHaveBeenCalledOnce();
    expect(socketCapture.disconnectPlanning).toHaveBeenCalledOnce();
  });

  it("never tears a socket down for a quick glance away (flap guard)", () => {
    setUserAgent(MOBILE_USER_AGENT);
    renderProvider();

    act(() => {
      setVisibility("hidden");
      vi.advanceTimersByTime(1_000);
      setVisibility("visible");
      vi.advanceTimersByTime(10_000);
    });

    expect(socketCapture.disconnectMain).not.toHaveBeenCalled();
  });

  it("does not disconnect on hide for a desktop user agent", () => {
    setUserAgent(DESKTOP_USER_AGENT);
    renderProvider();

    act(() => {
      setVisibility("hidden");
      vi.advanceTimersByTime(10_000);
    });

    expect(socketCapture.disconnectMain).not.toHaveBeenCalled();
    expect(socketCapture.disconnectPlanning).not.toHaveBeenCalled();
  });

  it("immediately reconnects a stale socket on return to the foreground, regardless of platform", () => {
    setUserAgent(DESKTOP_USER_AGENT);
    renderProvider();
    act(() => mainOptions().onClose?.(new CloseEvent("close")));
    expect(screen.getByTestId("connection-state")).toHaveTextContent("CLOSED");

    act(() => {
      setVisibility("hidden");
      setVisibility("visible");
    });

    // Nothing waits on a backoff timer: the foreground check fires the
    // reconnect synchronously off the visibility event itself.
    expect(socketCapture.reconnectMain).toHaveBeenCalledOnce();
  });

  it("does not reconnect an already-open socket on a foreground health check", () => {
    setUserAgent(DESKTOP_USER_AGENT);
    const mainSocket = makeSocket(WebSocket.OPEN);
    socketCapture.mainSocket = mainSocket;
    renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));
    expect(screen.getByTestId("connection-state")).toHaveTextContent("OPEN");

    act(() => {
      setVisibility("hidden");
      setVisibility("visible");
    });

    expect(socketCapture.reconnectMain).not.toHaveBeenCalled();
  });

  it("reconnects whichever sockets are stale independent of the active conversation mode", () => {
    setUserAgent(DESKTOP_USER_AGENT);
    renderProvider({ subConversations: [makeSubConversation()] });
    useConversationStore.setState({ conversationMode: "plan" });
    act(() => mainOptions().onClose?.(new CloseEvent("close")));
    act(() => planningOptions().onClose?.(new CloseEvent("close")));

    act(() => {
      setVisibility("hidden");
      setVisibility("visible");
    });

    // Unlike the manual `reconnect()` action (mode-gated), the foreground
    // health check always covers both — a mode switch while backgrounded
    // must not leave the other socket stale.
    expect(socketCapture.reconnectMain).toHaveBeenCalledOnce();
    expect(socketCapture.reconnectPlanning).toHaveBeenCalledOnce();
  });

  it("stops reacting to visibility changes after the provider unmounts", () => {
    setUserAgent(MOBILE_USER_AGENT);
    const { unmount } = renderProvider();
    unmount();

    act(() => {
      setVisibility("hidden");
      vi.advanceTimersByTime(10_000);
    });

    expect(socketCapture.disconnectMain).not.toHaveBeenCalled();
  });

  it("does not surface the connection-error banner for a drop that happens while the tab is hidden", () => {
    setUserAgent(MOBILE_USER_AGENT);
    renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));

    act(() => {
      setVisibility("hidden");
      // The OS kills the socket mid-background, ahead of our own debounced
      // disconnect — exactly the race this guards against.
      mainOptions().onError?.(new Event("error"));
    });

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    expect(screen.getByTestId("connection-state")).toHaveTextContent("CLOSED");

    act(() => setVisibility("visible"));
  });

  it("shows neutral recovery feedback for a sustained visible disconnect", () => {
    setUserAgent(MOBILE_USER_AGENT);
    renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));

    act(() => mainOptions().onError?.(new Event("error")));

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    act(() => vi.advanceTimersByTime(30000));
    expect(contextCapture.current?.recoveryState).toBe("reconnecting");
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it.each(["main", "planning"])(
    "keeps a brief %s disconnect quiet",
    async (socket) => {
      vi.spyOn(EventService, "getEventCount").mockResolvedValue(0);
      renderProvider({ subConversations: [makeSubConversation()] });
      const options = socket === "main" ? mainOptions : planningOptions;
      await act(async () => options().onOpen?.(new Event("open")));
      act(() => options().onError?.(new Event("error")));
      expect(useErrorMessageStore.getState().errorMessage).toBeNull();
      act(() => vi.advanceTimersByTime(2000));
      await act(async () => options().onOpen?.(new Event("open")));
      act(() => vi.advanceTimersByTime(5000));
      expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    },
  );

  it("reports a sustained outage without restarting the grace period on each retry", () => {
    renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));
    act(() => mainOptions().onError?.(new Event("error")));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    act(() => vi.advanceTimersByTime(4000));
    act(() => mainOptions().onError?.(new Event("error")));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    act(() => vi.advanceTimersByTime(26000));
    expect(contextCapture.current?.recoveryState).toBe("reconnecting");
    act(() => vi.advanceTimersByTime(30_000));
    expect(contextCapture.current?.recoveryState).toBe("retryable");
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    act(() => mainOptions().onOpen?.(new Event("open")));
    expect(contextCapture.current?.recoveryState).toBe("idle");
  });

  it("cancels a pending disconnect warning when hidden or unmounted", () => {
    const view = renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));
    act(() => mainOptions().onError?.(new Event("error")));
    act(() => setVisibility("hidden"));
    act(() => vi.advanceTimersByTime(6000));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    act(() => setVisibility("visible"));
    act(() => mainOptions().onOpen?.(new Event("open")));
    act(() => mainOptions().onError?.(new Event("error")));
    view.unmount();
    act(() => vi.advanceTimersByTime(6000));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it("cancels the old conversation's warning when navigating to another conversation", () => {
    const view = renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));
    act(() => mainOptions().onError?.(new Event("error")));
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider
          conversationId="conv-next"
          conversationUrl="http://localhost:8000/api/conversations/conv-next"
        >
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );
    act(() => vi.advanceTimersByTime(6000));
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it("does not replace an actionable conversation error with a delayed disconnect warning", () => {
    renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));
    act(() => mainOptions().onError?.(new Event("error")));
    act(() =>
      useErrorMessageStore
        .getState()
        .setErrorMessage("Invalid API key", "conversation"),
    );
    act(() => vi.advanceTimersByTime(6000));
    expect(useErrorMessageStore.getState().errorMessage).toBe(
      "Invalid API key",
    );
  });

  it("does not surface the planning socket's connection-error banner while hidden", async () => {
    vi.spyOn(EventService, "getEventCount").mockResolvedValue(0);
    setUserAgent(MOBILE_USER_AGENT);
    renderProvider({ subConversations: [makeSubConversation()] });
    await act(async () => planningOptions().onOpen?.(new Event("open")));

    act(() => {
      setVisibility("hidden");
      planningOptions().onError?.(new Event("error"));
    });

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();

    // Settle the pending (fake-timer) hide-debounce before the test ends: an
    // un-settled `setTimeout` surviving into `vi.useRealTimers()` in this
    // suite's `afterEach` otherwise leaks past this test.
    act(() => setVisibility("visible"));
  });

  it("clears a stale connection-error banner the instant the tab is foregrounded, ahead of the reconnect actually completing", () => {
    setUserAgent(DESKTOP_USER_AGENT);
    renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));
    act(() => mainOptions().onClose?.(new CloseEvent("close")));
    useErrorMessageStore
      .getState()
      .setErrorMessage(SERVER_CONNECTION_ERROR_MESSAGE, "connection");

    act(() => {
      setVisibility("hidden");
      setVisibility("visible");
    });

    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
    expect(socketCapture.reconnectMain).toHaveBeenCalledOnce();
  });

  it("leaves an unrelated sticky error alone on a foreground reconnect", () => {
    setUserAgent(DESKTOP_USER_AGENT);
    renderProvider();
    act(() => mainOptions().onOpen?.(new Event("open")));
    act(() => mainOptions().onClose?.(new CloseEvent("close")));
    useErrorMessageStore
      .getState()
      .setErrorMessage("Bad API key", "conversation");

    act(() => {
      setVisibility("hidden");
      setVisibility("visible");
    });

    expect(useErrorMessageStore.getState().errorMessage).toBe("Bad API key");
  });

  it("exposes hasConnectedOnce so the UI can tell a reconnect from the first-ever connect", () => {
    setUserAgent(DESKTOP_USER_AGENT);
    renderProvider();
    expect(contextCapture.current?.hasConnectedOnce).toBe(false);

    act(() => mainOptions().onOpen?.(new Event("open")));
    expect(contextCapture.current?.hasConnectedOnce).toBe(true);

    // Staying true through a subsequent drop is the whole point: it's what
    // lets the status badge read "Reconnecting" instead of "Connecting"
    // while the foreground health check is retrying.
    act(() => mainOptions().onClose?.(new CloseEvent("close")));
    expect(contextCapture.current?.hasConnectedOnce).toBe(true);
  });
});

describe("Conversation websocket — cloud runtime without a URL (OHE-3314)", () => {
  const cloudBackend: Backend = {
    id: "cloud-test",
    name: "Cloud",
    host: "https://cloud.test",
    apiKey: "bearer-token",
    kind: "cloud",
  };
  const runtimeUrl = "https://runtime.test/api/conversations/conv-main";

  const rerenderProvider = (
    view: ReturnType<typeof renderProvider>,
    props: Partial<ProviderProps>,
  ) =>
    view.rerender(
      <QueryClientProvider client={view.queryClient}>
        <ConversationWebSocketProvider conversationId="conv-main" {...props}>
          <ContextProbe />
        </ConversationWebSocketProvider>
      </QueryClientProvider>,
    );

  beforeEach(() => {
    socketCapture.callIndex = 0;
    socketCapture.mainOptions = null;
    socketCapture.planningOptions = null;
    socketCapture.mainSocket = null;
    socketCapture.planningSocket = null;
    socketCapture.queueMessage.mockReset().mockResolvedValue(undefined);
    socketCapture.clientOptions.mockReset();
    contextCapture.current = null;
    historyCapture.result = {
      data: { events: [] },
      isPending: false,
      isFetching: false,
      isError: false,
    };
    useErrorMessageStore.getState().removeErrorMessage();
    useOptimisticUserMessageStore.getState().clearPendingMessages();
    useEventStore.setState({
      events: [],
      eventIds: new Set(),
      uiEvents: [],
      loadedConversationId: null,
    });
    useConversationStore.setState({ conversationMode: "code" });
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
  });

  afterEach(() => {
    __resetActiveStoreForTests();
    window.localStorage.clear();
  });

  it("holds a message while the runtime has no URL and sends it once the socket opens", async () => {
    const view = renderProvider({ conversationUrl: null });
    const request = makeSendRequest("hello");

    await expect(contextCapture.current?.sendMessage(request)).resolves.toEqual(
      { queued: true },
    );
    // A second submit of the same text while still held is coalesced.
    await contextCapture.current?.sendMessage(request);

    expect(socketCapture.queueMessage).not.toHaveBeenCalled();
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();

    socketCapture.mainSocket = makeSocket();
    rerenderProvider(view, { conversationUrl: runtimeUrl, sessionApiKey: "k" });
    act(() => socketCapture.mainOptions?.onOpen?.(new Event("open")));

    await waitFor(() =>
      expect(socketCapture.mainSocket?.send).toHaveBeenCalledTimes(1),
    );
    expect(socketCapture.mainSocket?.send).toHaveBeenCalledWith(
      JSON.stringify({ ...request, run: true }),
    );
    expect(socketCapture.queueMessage).not.toHaveBeenCalled();
  });

  it("withdraws a held message whose pending bubble was stopped before the socket opened", async () => {
    const view = renderProvider({ conversationUrl: null });
    const pendingId = useOptimisticUserMessageStore
      .getState()
      .enqueuePendingMessage({ conversationId: "conv-main", text: "hello" });

    await expect(
      contextCapture.current?.sendMessage(makeSendRequest("hello")),
    ).resolves.toEqual({ queued: true });
    useOptimisticUserMessageStore.getState().removePendingMessage(pendingId);

    socketCapture.mainSocket = makeSocket();
    rerenderProvider(view, { conversationUrl: runtimeUrl });
    await act(async () => {
      socketCapture.mainOptions?.onOpen?.(new Event("open"));
    });

    expect(socketCapture.mainSocket?.send).not.toHaveBeenCalled();
  });

  it("posts to a reachable runtime with its coordinates while the socket is closed", async () => {
    renderProvider({
      conversationUrl: runtimeUrl,
      sessionApiKey: "session-key",
    });
    const request = makeSendRequest("now");

    await expect(contextCapture.current?.sendMessage(request)).resolves.toEqual(
      { queued: true },
    );

    expect(socketCapture.clientOptions).toHaveBeenCalledWith({
      conversationUrl: runtimeUrl,
      sessionApiKey: "session-key",
    });
    expect(socketCapture.queueMessage).toHaveBeenCalledWith(
      "conv-main",
      { role: "user", content: request.content },
      { run: true },
    );
  });
});

describe("useDraftPersistence — restoring a saved draft (#18202)", () => {
  afterEach(() => {
    window.localStorage.clear();
    window.sessionStorage.clear();
  });

  it("replays an input event so a restored draft enables the Send control", () => {
    // Arrange — a saved draft for the conversation, and an empty composer.
    setConversationState("conv-restore", { draftMessage: "QA branch check" });
    const input = document.createElement("div");
    Object.defineProperty(input, "innerText", {
      configurable: true,
      get() {
        return this.textContent ?? "";
      },
    });
    // Like the composer's `onInput` -> `syncCanSubmit`, Send follows the
    // text the event sees.
    let sendEnabled = false;
    input.addEventListener("input", () => {
      sendEnabled = (input.innerText ?? "").trim().length > 0;
    });
    const inputRef = { current: input };

    // Act
    const { unmount } = renderHook(() =>
      useDraftPersistence("conv-restore", inputRef),
    );

    // Assert — the restored text leaves Send enabled without the user having
    // typed a character.
    expect(input.textContent).toBe("QA branch check");
    expect(sendEnabled).toBe(true);
    unmount();
  });

  it("does not replay an input event when there is no draft to restore", () => {
    // Arrange — an empty composer with no saved draft.
    const input = document.createElement("div");
    const onInput = vi.fn();
    input.addEventListener("input", onInput);
    const inputRef = { current: input };

    // Act
    const { unmount } = renderHook(() =>
      useDraftPersistence("conv-empty", inputRef),
    );

    // Assert
    expect(onInput).not.toHaveBeenCalled();
    unmount();
  });
});
