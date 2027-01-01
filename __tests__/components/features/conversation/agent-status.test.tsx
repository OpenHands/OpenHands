import type { SVGProps } from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NavigationProvider } from "#/context/navigation-context";
import { ChatProgressContext } from "#/context/chat-progress-context";
import { AgentStatus } from "#/components/features/controls/agent-status";
import { AgentState } from "#/types/agent-state";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import type { WebSocketConnectionState } from "#/contexts/conversation-websocket-context";
import type { AppConversationStartTaskStatus } from "#/api/conversation-service/agent-server-conversation-service.types";
import { I18nKey } from "#/i18n/declaration";

const agentStatusMocks = vi.hoisted(() => ({
  useActiveConversation: vi.fn(),
  useAgentNotification: vi.fn(),
  useAgentState: vi.fn(),
  useConversationStore: vi.fn(),
  useSubConversationTaskPolling: vi.fn(),
  useTaskPolling: vi.fn(),
  useUnifiedWebSocketStatus: vi.fn(),
  useHasConnectedOnceWebSocket: vi.fn(),
}));

vi.mock("react-i18next", () => ({
  useTranslation: (namespace?: string) => ({
    t: (key: string) =>
      namespace === "openhands" ? key : `missing-namespace:${key}`,
  }),
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: agentStatusMocks.useActiveConversation,
}));

vi.mock("#/hooks/use-agent-notification", () => ({
  useAgentNotification: agentStatusMocks.useAgentNotification,
}));

vi.mock("#/hooks/use-agent-state", () => ({
  useAgentState: agentStatusMocks.useAgentState,
}));

vi.mock("#/stores/conversation-store", () => ({
  useConversationStore: agentStatusMocks.useConversationStore,
}));

vi.mock("#/hooks/query/use-sub-conversation-task-polling", () => ({
  useSubConversationTaskPolling: agentStatusMocks.useSubConversationTaskPolling,
}));

vi.mock("#/hooks/query/use-task-polling", () => ({
  useTaskPolling: agentStatusMocks.useTaskPolling,
}));

vi.mock("#/hooks/use-unified-websocket-status", () => ({
  useUnifiedWebSocketStatus: agentStatusMocks.useUnifiedWebSocketStatus,
  useHasConnectedOnceWebSocket: agentStatusMocks.useHasConnectedOnceWebSocket,
}));

vi.mock("#/icons/u-clock-three.svg?react", () => ({
  default: (props: SVGProps<SVGSVGElement>) => (
    <svg data-testid="clock-icon" {...props} />
  ),
}));

interface AgentStatusScenario {
  routeConversationId?: string;
  progressInChat?: boolean;
  agentState?: AgentState;
  className?: string;
  conversationId?: string | null;
  disabled?: boolean;
  executionStatus?: ExecutionStatus | null;
  isPausing?: boolean;
  isResuming?: boolean;
  subConversationTaskId?: string | null;
  subConversationTaskStatus?: AppConversationStartTaskStatus;
  taskStatus?: AppConversationStartTaskStatus;
  webSocketStatus?: WebSocketConnectionState;
  hasConnectedOnce?: boolean;
  compact?: boolean;
}

function renderAgentStatus({
  routeConversationId,
  progressInChat = false,
  agentState = AgentState.AWAITING_USER_CONFIRMATION,
  className,
  conversationId = "conversation-1",
  disabled,
  executionStatus = ExecutionStatus.WAITING_FOR_CONFIRMATION,
  isPausing,
  isResuming,
  subConversationTaskId = "sub-task-1",
  subConversationTaskStatus,
  taskStatus,
  webSocketStatus = "OPEN",
  hasConnectedOnce = false,
  compact,
}: AgentStatusScenario = {}) {
  const handleResumeAgent = vi.fn();
  const handleRetryAgent = vi.fn();
  const handleStop = vi.fn();
  const setShouldShownAgentLoading = vi.fn();

  agentStatusMocks.useActiveConversation.mockReturnValue({
    data: conversationId ? { id: conversationId } : undefined,
  });
  agentStatusMocks.useAgentState.mockReturnValue({
    curAgentState: agentState,
    executionStatus,
  });
  agentStatusMocks.useConversationStore.mockReturnValue({
    setShouldShownAgentLoading,
    subConversationTaskId,
  });
  agentStatusMocks.useSubConversationTaskPolling.mockReturnValue({
    taskStatus: subConversationTaskStatus,
  });
  agentStatusMocks.useTaskPolling.mockReturnValue({ taskStatus });
  agentStatusMocks.useUnifiedWebSocketStatus.mockReturnValue(webSocketStatus);
  agentStatusMocks.useHasConnectedOnceWebSocket.mockReturnValue(
    hasConnectedOnce,
  );

  const view = render(
    <NavigationProvider
      value={{
        conversationId: routeConversationId ?? null,
        currentPath: "/",
        isNavigating: false,
        navigate: vi.fn(),
      }}
    >
      <ChatProgressContext.Provider value={progressInChat}>
        <AgentStatus
          className={className}
          disabled={disabled}
          handleResumeAgent={handleResumeAgent}
          handleRetryAgent={handleRetryAgent}
          handleStop={handleStop}
          isPausing={isPausing}
          isResuming={isResuming}
          compact={compact}
        />
      </ChatProgressContext.Provider>
    </NavigationProvider>,
  );

  return {
    ...view,
    handleResumeAgent,
    handleRetryAgent,
    handleStop,
    setShouldShownAgentLoading,
  };
}

afterEach(() => {
  vi.clearAllMocks();
  vi.useRealTimers();
});

describe("AgentStatus", () => {
  it.each([AgentState.RUNNING, AgentState.STOPPED])(
    "does not control the previous agent while a new conversation launches from %s",
    (agentState) => {
      renderAgentStatus({
        routeConversationId: "launch-new-conversation",
        progressInChat: true,
        agentState,
        executionStatus: ExecutionStatus.RUNNING,
      });

      expect(screen.getByTestId("agent-loading-spinner")).toBeInTheDocument();
      expect(screen.queryByTestId("stop-button")).not.toBeInTheDocument();
      expect(screen.queryByTestId("play-button")).not.toBeInTheDocument();
    },
  );

  it("keeps Stop usable and the label for screen readers when compact", () => {
    const { container, handleStop } = renderAgentStatus({
      compact: true,
      agentState: AgentState.RUNNING,
      executionStatus: ExecutionStatus.RUNNING,
    });

    const stop = screen.getByRole("button", { name: I18nKey.BUTTON$STOP });
    expect(container.querySelector("span[title]")).toHaveClass("sr-only");
    fireEvent.click(stop);

    expect(handleStop).toHaveBeenCalledOnce();
  });

  it("keeps Stop accessible when the conversation owns progress text", () => {
    const { handleStop } = renderAgentStatus({
      progressInChat: true,
      agentState: AgentState.RUNNING,
      executionStatus: ExecutionStatus.RUNNING,
    });

    fireEvent.click(screen.getByRole("button", { name: I18nKey.BUTTON$STOP }));

    expect(handleStop).toHaveBeenCalledOnce();
  });

  it.each([
    {
      label: "the runtime is initializing",
      scenario: {
        agentState: AgentState.INIT,
        conversationId: null,
        executionStatus: null,
      },
    },
    {
      label: "the runtime is loading",
      scenario: {
        agentState: AgentState.LOADING,
        executionStatus: null,
      },
    },
    {
      label: "the websocket is connecting",
      scenario: { webSocketStatus: "CONNECTING" as const },
    },
    {
      label: "the parent conversation task is polling",
      scenario: { taskStatus: "WORKING" as const },
    },
    {
      label: "the sub-conversation task is polling",
      scenario: {
        subConversationTaskStatus: "WORKING" as const,
        taskStatus: "READY" as const,
      },
    },
  ])("shows loading while $label", ({ scenario }) => {
    const { setShouldShownAgentLoading } = renderAgentStatus(scenario);

    expect(screen.getByTestId("agent-loading-spinner")).toBeInTheDocument();
    expect(setShouldShownAgentLoading).toHaveBeenCalledWith(true);
  });

  it("labels a first-ever connect as Connecting", () => {
    renderAgentStatus({
      webSocketStatus: "CONNECTING",
      hasConnectedOnce: false,
    });

    expect(
      screen.getByText(I18nKey.CHAT_INTERFACE$CONNECTING),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$RECONNECTING),
    ).not.toBeInTheDocument();
  });

  it("labels a reconnect after a prior successful connection as Reconnecting", () => {
    renderAgentStatus({
      webSocketStatus: "CONNECTING",
      hasConnectedOnce: true,
    });

    expect(
      screen.getByText(I18nKey.CHAT_INTERFACE$RECONNECTING),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$CONNECTING),
    ).not.toBeInTheDocument();
  });

  it("shows local pause progress without reporting the agent as loading", () => {
    const { setShouldShownAgentLoading } = renderAgentStatus({
      isPausing: true,
    });

    expect(screen.getByTestId("agent-loading-spinner")).toBeInTheDocument();
    expect(setShouldShownAgentLoading).toHaveBeenCalledWith(false);
  });

  it("reports loading changes after the component rerenders", () => {
    const {
      handleResumeAgent,
      handleRetryAgent,
      handleStop,
      rerender,
      setShouldShownAgentLoading,
    } = renderAgentStatus();
    expect(setShouldShownAgentLoading).toHaveBeenLastCalledWith(false);
    setShouldShownAgentLoading.mockClear();
    agentStatusMocks.useAgentState.mockReturnValue({
      curAgentState: AgentState.LOADING,
      executionStatus: null,
    });

    rerender(
      <AgentStatus
        handleResumeAgent={handleResumeAgent}
        handleRetryAgent={handleRetryAgent}
        handleStop={handleStop}
      />,
    );

    expect(setShouldShownAgentLoading).toHaveBeenCalledWith(true);
  });

  it("clears its loading report when it unmounts so the phone panel page does not keep a stale loading overlay", () => {
    const { setShouldShownAgentLoading, unmount } = renderAgentStatus({
      agentState: AgentState.LOADING,
      executionStatus: null,
    });
    expect(setShouldShownAgentLoading).toHaveBeenLastCalledWith(true);

    unmount();

    expect(setShouldShownAgentLoading).toHaveBeenLastCalledWith(false);
  });

  it("forwards the active conversation to sub-conversation polling", () => {
    const { handleResumeAgent, handleRetryAgent, handleStop, rerender } =
      renderAgentStatus({
        conversationId: "conversation-42",
        subConversationTaskId: "sub-task-42",
      });
    expect(
      agentStatusMocks.useSubConversationTaskPolling,
    ).toHaveBeenLastCalledWith("sub-task-42", "conversation-42");
    agentStatusMocks.useActiveConversation.mockReturnValue({ data: undefined });

    rerender(
      <AgentStatus
        handleResumeAgent={handleResumeAgent}
        handleRetryAgent={handleRetryAgent}
        handleStop={handleStop}
      />,
    );

    expect(
      agentStatusMocks.useSubConversationTaskPolling,
    ).toHaveBeenLastCalledWith("sub-task-42", null);
  });

  it("stops a running agent from an interactive status control", () => {
    const { container, handleStop, setShouldShownAgentLoading } =
      renderAgentStatus({
        agentState: AgentState.RUNNING,
        className: "custom-status-class",
        executionStatus: ExecutionStatus.RUNNING,
      });

    const label = screen.getByText(I18nKey.AGENT_STATUS$RUNNING_TASK);
    const stopButton = screen.getByTestId("stop-button");
    expect(stopButton).toHaveAccessibleName(I18nKey.BUTTON$STOP);
    expect(label).toHaveAttribute("title", I18nKey.AGENT_STATUS$RUNNING_TASK);
    expect(label.parentElement).toHaveClass("custom-status-class");
    expect(stopButton.parentElement).toHaveClass("cursor-pointer");
    expect(screen.queryByTestId("circle-error-icon")).not.toBeInTheDocument();
    expect(screen.queryByTestId("clock-icon")).not.toBeInTheDocument();
    expect(
      container.querySelector(".lucide-circle-check"),
    ).not.toBeInTheDocument();

    fireEvent.click(stopButton);

    expect(handleStop).toHaveBeenCalledTimes(1);
    expect(setShouldShownAgentLoading).toHaveBeenCalledWith(false);
  });

  it("resumes a stopped agent", () => {
    const { handleResumeAgent, handleRetryAgent } = renderAgentStatus({
      agentState: AgentState.STOPPED,
      executionStatus: ExecutionStatus.PAUSED,
    });

    const playButton = screen.getByTestId("play-button");
    expect(playButton).toHaveAccessibleName(I18nKey.AGENT$RESUME_TASK);
    expect(playButton).toBeEnabled();
    expect(playButton.parentElement).toHaveClass("cursor-pointer");

    fireEvent.click(playButton);

    expect(handleResumeAgent).toHaveBeenCalledTimes(1);
    expect(handleRetryAgent).not.toHaveBeenCalled();
  });

  it("keeps a paused agent disabled when resuming is unavailable", () => {
    const { handleResumeAgent, handleRetryAgent } = renderAgentStatus({
      agentState: AgentState.PAUSED,
      disabled: true,
      executionStatus: ExecutionStatus.PAUSED,
    });

    const playButton = screen.getByTestId("play-button");
    expect(playButton).toBeDisabled();

    fireEvent.click(playButton);

    expect(handleResumeAgent).not.toHaveBeenCalled();
    expect(handleRetryAgent).not.toHaveBeenCalled();
  });

  it.each([
    {
      label: "rate limiting",
      scenario: { agentState: AgentState.RATE_LIMITED },
    },
    {
      label: "a closed websocket",
      scenario: { webSocketStatus: "CLOSED" as const },
    },
    {
      label: "a failed conversation task",
      scenario: {
        taskStatus: "ERROR" as const,
        webSocketStatus: "CONNECTING" as const,
      },
    },
  ])("shows an error indicator for $label", ({ scenario }) => {
    renderAgentStatus(scenario);

    expect(screen.getByTestId("circle-error-icon")).toBeInTheDocument();
    expect(
      screen.queryByTestId("agent-loading-spinner"),
    ).not.toBeInTheDocument();
    expect(screen.queryByTestId("stop-button")).not.toBeInTheDocument();
    expect(screen.queryByTestId("play-button")).not.toBeInTheDocument();
    expect(screen.queryByTestId("retry-button")).not.toBeInTheDocument();
  });

  it("retries a mid-turn execution error without re-sending the message", () => {
    const { handleResumeAgent, handleRetryAgent } = renderAgentStatus({
      agentState: AgentState.ERROR,
      executionStatus: ExecutionStatus.ERROR,
    });

    const retryButton = screen.getByTestId("retry-button");
    expect(retryButton).toHaveAccessibleName(
      I18nKey.CHAT_INTERFACE$MESSAGE_RETRY,
    );
    expect(retryButton).toBeEnabled();
    expect(retryButton.parentElement).toHaveClass("cursor-pointer");
    expect(
      screen.getByText(I18nKey.AGENT_STATUS$ERROR_OCCURRED),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("circle-error-icon")).not.toBeInTheDocument();

    fireEvent.click(retryButton);

    expect(handleRetryAgent).toHaveBeenCalledTimes(1);
    expect(handleResumeAgent).not.toHaveBeenCalled();
  });

  it("does not offer a retry for a stuck run", () => {
    renderAgentStatus({
      agentState: AgentState.ERROR,
      executionStatus: ExecutionStatus.STUCK,
    });

    expect(screen.getByTestId("circle-error-icon")).toBeInTheDocument();
    expect(screen.queryByTestId("retry-button")).not.toBeInTheDocument();
  });

  it("disables the mid-turn retry while a resume is in flight", () => {
    const { handleRetryAgent } = renderAgentStatus({
      agentState: AgentState.ERROR,
      executionStatus: ExecutionStatus.ERROR,
      isResuming: true,
    });

    const retryButton = screen.getByTestId("retry-button");
    expect(retryButton).toBeDisabled();

    fireEvent.click(retryButton);

    expect(handleRetryAgent).not.toHaveBeenCalled();
  });

  it("shows a non-interactive waiting indicator for user confirmation", () => {
    renderAgentStatus();

    const clockIcon = screen.getByTestId("clock-icon");
    const label = screen.getByText(
      I18nKey.AGENT_STATUS$WAITING_FOR_USER_CONFIRMATION,
    );
    expect(label.parentElement).toHaveClass(
      "flex",
      "items-center",
      "gap-1",
      "min-w-0",
    );
    expect(label.parentElement?.className).not.toContain("Stryker");
    expect(clockIcon.parentElement).toHaveClass(
      "cursor-default",
      "size-6",
      "transition-all",
    );
    expect(screen.queryByTestId("circle-error-icon")).not.toBeInTheDocument();
  });

  it("keeps persistent statuses rendered without confirmation timers", async () => {
    vi.useFakeTimers();
    renderAgentStatus();

    await act(async () => {
      await Promise.resolve();
    });

    expect(
      screen.getByText(I18nKey.AGENT_STATUS$WAITING_FOR_USER_CONFIRMATION),
    ).toBeInTheDocument();
    expect(vi.getTimerCount()).toBe(0);
  });

  it("renders a finished confirmation on the initial server pass", () => {
    const setShouldShownAgentLoading = vi.fn();
    agentStatusMocks.useActiveConversation.mockReturnValue({
      data: { id: "conversation-1" },
    });
    agentStatusMocks.useAgentState.mockReturnValue({
      curAgentState: AgentState.FINISHED,
      executionStatus: ExecutionStatus.FINISHED,
    });
    agentStatusMocks.useConversationStore.mockReturnValue({
      setShouldShownAgentLoading,
      subConversationTaskId: null,
    });
    agentStatusMocks.useSubConversationTaskPolling.mockReturnValue({
      taskStatus: undefined,
    });
    agentStatusMocks.useTaskPolling.mockReturnValue({ taskStatus: undefined });
    agentStatusMocks.useUnifiedWebSocketStatus.mockReturnValue("OPEN");

    const markup = renderToStaticMarkup(
      <AgentStatus
        handleResumeAgent={vi.fn()}
        handleRetryAgent={vi.fn()}
        handleStop={vi.fn()}
      />,
    );

    expect(markup).toContain(I18nKey.CHAT_INTERFACE$AGENT_FINISHED_MESSAGE);
    expect(markup).not.toContain("opacity-0");
  });

  it("fades and hides a finished status after its brief confirmation", () => {
    vi.useFakeTimers();
    const { container } = renderAgentStatus({
      agentState: AgentState.FINISHED,
      executionStatus: ExecutionStatus.FINISHED,
    });

    const label = screen.getByText(
      I18nKey.CHAT_INTERFACE$AGENT_FINISHED_MESSAGE,
    );
    const status = label.parentElement;
    expect(status).toHaveClass("transition-opacity", "duration-500");
    expect(status).not.toHaveClass("opacity-0");
    expect(container.querySelector(".lucide-circle-check")).toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(1000);
    });
    expect(status).toHaveClass("opacity-0");

    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$AGENT_FINISHED_MESSAGE),
    ).not.toBeInTheDocument();
  });

  it("cancels a ready-status timeout when the status unmounts", () => {
    vi.useFakeTimers();
    const { container, unmount } = renderAgentStatus({
      agentState: AgentState.AWAITING_USER_INPUT,
      executionStatus: ExecutionStatus.IDLE,
    });

    expect(
      screen.getByText(I18nKey.AGENT_STATUS$WAITING_FOR_TASK),
    ).toBeInTheDocument();
    expect(container.querySelector(".lucide-circle-check")).toBeInTheDocument();
    expect(vi.getTimerCount()).toBe(2);

    unmount();

    expect(vi.getTimerCount()).toBe(0);
  });

  it("keeps a non-transient status visible after a finished status expires", () => {
    vi.useFakeTimers();
    const {
      container,
      handleResumeAgent,
      handleRetryAgent,
      handleStop,
      rerender,
    } = renderAgentStatus({
      agentState: AgentState.FINISHED,
      executionStatus: ExecutionStatus.FINISHED,
    });

    act(() => {
      vi.advanceTimersByTime(1500);
    });
    expect(
      screen.queryByText(I18nKey.CHAT_INTERFACE$AGENT_FINISHED_MESSAGE),
    ).not.toBeInTheDocument();

    agentStatusMocks.useAgentState.mockReturnValue({
      curAgentState: AgentState.AWAITING_USER_CONFIRMATION,
      executionStatus: ExecutionStatus.WAITING_FOR_CONFIRMATION,
    });
    rerender(
      <AgentStatus
        handleResumeAgent={handleResumeAgent}
        handleRetryAgent={handleRetryAgent}
        handleStop={handleStop}
      />,
    );

    const waitingLabel = screen.getByText(
      I18nKey.AGENT_STATUS$WAITING_FOR_USER_CONFIRMATION,
    );
    expect(waitingLabel.parentElement).not.toHaveClass("opacity-0");

    act(() => {
      vi.advanceTimersByTime(2000);
    });
    expect(
      screen.getByText(I18nKey.AGENT_STATUS$WAITING_FOR_USER_CONFIRMATION),
    ).toBeInTheDocument();

    const persistentStatusNode = container.firstElementChild;
    agentStatusMocks.useAgentState.mockReturnValue({
      curAgentState: AgentState.FINISHED,
      executionStatus: ExecutionStatus.FINISHED,
    });
    rerender(
      <AgentStatus
        handleResumeAgent={handleResumeAgent}
        handleRetryAgent={handleRetryAgent}
        handleStop={handleStop}
      />,
    );

    expect(
      screen.getByText(I18nKey.CHAT_INTERFACE$AGENT_FINISHED_MESSAGE),
    ).toBeInTheDocument();
    expect(container.firstElementChild).toBe(persistentStatusNode);
  });
});
