import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import {
  CONVERSATION_LAUNCH_PREFIX,
  useConversationLaunchStore,
} from "#/stores/conversation-launch-store";
import { useChatProgress } from "#/context/chat-progress-context";
import { useTranslation } from "react-i18next";
import { useEffect, useState } from "react";
import { CircleCheck } from "lucide-react";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { getStatusCode } from "#/utils/status";
import { ChatStopButton } from "../chat/chat-stop-button";
import { AgentState } from "#/types/agent-state";
import ClockIcon from "#/icons/u-clock-three.svg?react";
import { ChatResumeAgentButton } from "../chat/chat-play-button";
import { ChatRetryAgentButton } from "../chat/chat-retry-button";
import { cn, isTaskPolling } from "#/utils/utils";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { AgentLoading } from "./agent-loading";
import { useConversationStore } from "#/stores/conversation-store";
import CircleErrorIcon from "#/icons/circle-error.svg?react";
import { useAgentState } from "#/hooks/use-agent-state";
import {
  useHasConnectedOnceWebSocket,
  useUnifiedWebSocketStatus,
} from "#/hooks/use-unified-websocket-status";
import { useTaskPolling } from "#/hooks/query/use-task-polling";
import { useSubConversationTaskPolling } from "#/hooks/query/use-sub-conversation-task-polling";
import { useAgentNotification } from "#/hooks/use-agent-notification";
import { I18nKey } from "#/i18n/declaration";

export interface AgentStatusProps {
  className?: string;
  handleStop: () => void;
  handleResumeAgent: () => void;
  handleRetryAgent: () => void;
  disabled?: boolean;
  isPausing?: boolean;
  /** Disable resume/retry while a resume request is in flight. */
  isResuming?: boolean;
  /** Keep only the status control; the label stays for screen readers. */
  compact?: boolean;
}

export function AgentStatus({
  className = "",
  handleStop,
  handleResumeAgent,
  handleRetryAgent,
  disabled = false,
  isPausing = false,
  isResuming = false,
  compact = false,
}: AgentStatusProps) {
  const { t } = useTranslation("openhands");
  const progressInChat = useChatProgress();
  const { conversationId } = useOptionalConversationId();
  const isLaunching = !!conversationId?.startsWith(CONVERSATION_LAUNCH_PREFIX);
  const launchError = useConversationLaunchStore((state) =>
    conversationId ? state.launches[conversationId]?.error : undefined,
  );
  const { setShouldShownAgentLoading } = useConversationStore();
  const { curAgentState, executionStatus } = useAgentState();

  // Trigger browser tab flash and notification sound on state changes
  useAgentNotification(curAgentState);
  const webSocketStatus = useUnifiedWebSocketStatus();
  const hasConnectedOnce = useHasConnectedOnceWebSocket();
  const { data: conversation } = useActiveConversation();
  const { taskStatus } = useTaskPolling();

  const { subConversationTaskId } = useConversationStore();

  // Poll sub-conversation task to track its loading state
  const { taskStatus: subConversationTaskStatus } =
    useSubConversationTaskPolling(
      subConversationTaskId,
      conversation?.id || null,
    );

  const statusCode = isLaunching
    ? launchError
      ? I18nKey.COMMON$ERROR
      : I18nKey.HOME$CREATING_CONVERSATION
    : getStatusCode(
        webSocketStatus,
        executionStatus ?? null,
        taskStatus,
        subConversationTaskStatus,
        hasConnectedOnce,
      );

  const shouldShownAgentLoading =
    curAgentState === AgentState.INIT ||
    curAgentState === AgentState.LOADING ||
    (webSocketStatus === "CONNECTING" && taskStatus !== "ERROR") ||
    isTaskPolling(taskStatus) ||
    isTaskPolling(subConversationTaskStatus);

  // For UI rendering - includes pause state
  const isLoading = isLaunching
    ? !launchError
    : shouldShownAgentLoading || isPausing;

  const shouldShownAgentError = isLaunching
    ? !!launchError
    : curAgentState === AgentState.ERROR ||
      curAgentState === AgentState.RATE_LIMITED ||
      webSocketStatus === "CLOSED" ||
      taskStatus === "ERROR";

  const shouldShownAgentStop =
    !isLaunching &&
    !shouldShownAgentError &&
    curAgentState === AgentState.RUNNING;

  const shouldShownAgentResume =
    !isLaunching &&
    !shouldShownAgentError &&
    (curAgentState === AgentState.STOPPED ||
      curAgentState === AgentState.PAUSED);
  // A mid-turn ConversationErrorEvent consumes the queued user message without
  // answering it. Resume re-steps the existing event stream via POST /run, so
  // the retry affordance reuses it instead of asking the user to re-send.
  // STUCK also maps to AgentState.ERROR, so gate on executionStatus rather than
  // agentState; closed sockets and failed start tasks have their own recovery
  // paths and must not offer a retry here.
  const isMidTurnExecutionError =
    !isLaunching &&
    executionStatus === ExecutionStatus.ERROR &&
    webSocketStatus !== "CLOSED" &&
    taskStatus !== "ERROR" &&
    subConversationTaskStatus !== "ERROR";
  const shouldShownAgentRetry = !isLoading && isMidTurnExecutionError;
  const isInteractive =
    !isLoading &&
    (shouldShownAgentStop || shouldShownAgentResume || shouldShownAgentRetry);
  const compactStatus =
    compact || (progressInChat && (isLoading || shouldShownAgentStop));
  const isDoneStatus =
    statusCode === I18nKey.CHAT_INTERFACE$AGENT_FINISHED_MESSAGE;
  const isReadyStatus = statusCode === I18nKey.AGENT_STATUS$WAITING_FOR_TASK;
  const isTransientCheckStatus = isDoneStatus || isReadyStatus;
  const [shouldRenderDoneStatus, setShouldRenderDoneStatus] = useState(true);
  const [shouldFadeDoneStatus, setShouldFadeDoneStatus] = useState(false);

  // Update global state when agent loading condition changes
  useEffect(() => {
    setShouldShownAgentLoading(!!shouldShownAgentLoading);
  }, [shouldShownAgentLoading, setShouldShownAgentLoading]);

  // This status is the flag's only writer, and the phone panel page renders
  // the drawer without it. Clear the flag on unmount so a value captured while
  // the chat was still connecting cannot cover the panel's tab content.
  useEffect(
    () => () => setShouldShownAgentLoading(false),
    [setShouldShownAgentLoading],
  );

  useEffect(() => {
    if (!isTransientCheckStatus) {
      setShouldRenderDoneStatus(true);
      setShouldFadeDoneStatus(false);
      return;
    }

    setShouldRenderDoneStatus(true);
    setShouldFadeDoneStatus(false);

    const fadeTimer = window.setTimeout(() => {
      setShouldFadeDoneStatus(true);
    }, 1000);

    const hideTimer = window.setTimeout(() => {
      setShouldRenderDoneStatus(false);
    }, 1500);

    return () => {
      window.clearTimeout(fadeTimer);
      window.clearTimeout(hideTimer);
    };
  }, [isTransientCheckStatus]);

  if (isTransientCheckStatus && !shouldRenderDoneStatus) {
    return null;
  }

  return (
    <div
      className={cn(
        "flex items-center gap-1 min-w-0",
        isTransientCheckStatus && "transition-opacity duration-500",
        shouldFadeDoneStatus && "opacity-0",
        className,
      )}
    >
      <span
        className={cn(
          "text-2xs text-muted font-normal leading-5 min-w-0 max-w-full truncate",
          compactStatus && "sr-only",
        )}
        title={t(statusCode)}
      >
        {t(statusCode)}
      </span>
      <div
        title={compactStatus ? t(statusCode) : undefined}
        className={cn(
          "box-border content-stretch flex flex-row gap-0.75 items-center justify-center overflow-clip px-0.5 py-1 relative rounded-pill shrink-0 size-6 transition-all duration-200 active:scale-95 bg-transparent text-muted hover:bg-contrast/10 hover:text-contrast",
          isInteractive ? "cursor-pointer" : "cursor-default",
          isLoading && "text-warning",
          !isLoading && shouldShownAgentError && "text-status-error",
          !isLoading && isTransientCheckStatus && "text-status-success",
        )}
      >
        {isLoading && <AgentLoading />}
        {!isLoading && shouldShownAgentStop && (
          <ChatStopButton handleStop={handleStop} />
        )}
        {!isLoading && shouldShownAgentResume && (
          <ChatResumeAgentButton
            onAgentResumed={handleResumeAgent}
            disabled={disabled || isResuming}
          />
        )}
        {!isLoading && shouldShownAgentRetry && (
          <ChatRetryAgentButton
            onRetry={handleRetryAgent}
            disabled={disabled || isResuming}
          />
        )}
        {!isLoading && shouldShownAgentError && !shouldShownAgentRetry && (
          <CircleErrorIcon
            className="w-4 h-4 text-current"
            data-testid="circle-error-icon"
          />
        )}
        {!isLoading &&
          !shouldShownAgentStop &&
          !shouldShownAgentResume &&
          !shouldShownAgentError &&
          (isTransientCheckStatus ? (
            <CircleCheck className="w-4 h-4 text-current" />
          ) : (
            <ClockIcon className="w-4 h-4 text-current" />
          ))}
      </div>
    </div>
  );
}

export default AgentStatus;
