import React from "react";
import { useConversationLaunchStore } from "#/stores/conversation-launch-store";
import { OH_STATUS_ERROR_COLOR } from "#/constants/status-colors";
import { useTranslation } from "react-i18next";
import { useAgentState } from "#/hooks/use-agent-state";
import { useTaskPolling } from "#/hooks/query/use-task-polling";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useUnifiedPauseConversation } from "#/hooks/mutation/use-unified-stop-conversation";
import { useUnifiedResumeConversation } from "#/hooks/mutation/use-unified-start-conversation";
import { useConversationId } from "#/hooks/use-conversation-id";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { useUserProviders } from "#/hooks/use-user-providers";
import { getStatusColor, cn } from "#/utils/utils";
import { AgentState } from "#/types/agent-state";
import DebugStackframeDot from "#/icons/debug-stackframe-dot.svg?react";
import { ServerStatusContextMenu } from "../controls/server-status-context-menu";
import { ConversationName } from "./conversation-name";
import { ConversationGitActionsToggle } from "./conversation-git-actions-toggle";
import { ConversationOverviewToggle } from "./conversation-overview-toggle";
import { RightPanelToggle } from "./right-panel-toggle";
import {
  canStopRuntime,
  isExecutionErrored,
  isExecutionPaused,
} from "#/utils/status";
import { I18nKey } from "#/i18n/declaration";
import { isMissingSandboxStatus } from "#/utils/conversation-archive-status";
import { ConversationStatusDot } from "../conversation-panel/conversation-status-dot";

const STATUS_ICON_CLASS_NAME =
  "conversation-status-dot-inset w-6 h-6 cursor-pointer";

export function ConversationNameWithStatus() {
  const { t } = useTranslation("openhands");
  const { conversationId } = useConversationId();
  const launchError = useConversationLaunchStore((state) =>
    conversationId ? state.launches[conversationId]?.error : undefined,
  );
  const { data: conversation } = useActiveConversation();
  const { curAgentState } = useAgentState();
  const { isTask, taskStatus } = useTaskPolling();
  const { mutate: pauseConversation } = useUnifiedPauseConversation();
  const { mutate: resumeConversation } = useUnifiedResumeConversation();
  const { providers } = useUserProviders();
  const [menuOpen, setMenuOpen] = React.useState(false);
  const [hoveredOpen, setHoveredOpen] = React.useState(false);
  const triggerRef = React.useRef<HTMLButtonElement>(null);

  const executionStatus = conversation?.execution_status ?? null;
  // A missing, non-resumable runtime reads as archived, like the sidebar row
  // and the read-only banner. Its execution status is stale (often `idle`),
  // so it must not drive a "Running" dot or a Stop/Start request that 404s.
  const isRuntimeMissing = isMissingSandboxStatus(conversation?.sandbox_status);
  const isStartingStatus =
    !conversation ||
    curAgentState === AgentState.LOADING ||
    curAgentState === AgentState.INIT;
  const isStopStatus = isExecutionErrored(executionStatus);

  const statusColor = launchError
    ? OH_STATUS_ERROR_COLOR
    : getStatusColor({
        isPausing: false,
        isTask,
        taskStatus,
        isStartingStatus,
        isStopStatus,
        curAgentState,
      });

  const isMenuVisible = menuOpen || hoveredOpen;

  const closeMenu = () => {
    setMenuOpen(false);
    setHoveredOpen(false);
  };

  // A menu opened by click or Enter returns focus to the dot; one opened by
  // hover closes without moving focus.
  useCloseOnEscape(isMenuVisible, closeMenu, menuOpen ? triggerRef : undefined);

  const handleStopServer = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (conversationId) {
      pauseConversation({ conversationId });
    }
    closeMenu();
  };

  const handleStartServer = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (conversationId) {
      resumeConversation({ conversationId, providers });
    }
    closeMenu();
  };

  const handleStatusClick = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    // Click toggles for touch; on desktop it also dismisses a hover-opened menu
    // instead of "pinning" it open under the cursor.
    if (isMenuVisible) {
      closeMenu();
      return;
    }
    setMenuOpen(true);
  };

  return (
    <div className="flex items-center justify-between w-full">
      <div className="flex items-center min-w-0">
        <div
          className="relative shrink-0"
          onPointerEnter={(event) => {
            // Gate on this event's pointer, not device-primary matchMedia — hybrid
            // laptops can emit compatibility mouseenter for touchscreen taps.
            if (event.pointerType === "mouse") {
              setHoveredOpen(true);
            }
          }}
          onPointerLeave={(event) => {
            if (event.pointerType === "mouse") {
              setHoveredOpen(false);
            }
          }}
        >
          <button
            ref={triggerRef}
            type="button"
            data-testid="server-status-menu-trigger"
            aria-label={t(I18nKey.COMMON$SERVER_STATUS)}
            aria-expanded={isMenuVisible}
            aria-haspopup="menu"
            onClick={handleStatusClick}
            className={cn(
              "flex items-center justify-center rounded-md",
              "text-muted hover:bg-contrast/10",
            )}
          >
            {isRuntimeMissing ? (
              <span
                className={cn(
                  STATUS_ICON_CLASS_NAME,
                  "flex items-center justify-center",
                )}
              >
                <ConversationStatusDot
                  executionStatus={executionStatus}
                  isArchived
                  showTooltip={false}
                />
              </span>
            ) : (
              <DebugStackframeDot
                className={STATUS_ICON_CLASS_NAME}
                color={statusColor}
                aria-hidden
              />
            )}
          </button>
          {isMenuVisible ? (
            <ServerStatusContextMenu
              onClose={closeMenu}
              ignoreOutsideClickRef={triggerRef}
              onStopServer={
                canStopRuntime(executionStatus, conversation?.sandbox_status)
                  ? handleStopServer
                  : undefined
              }
              onStartServer={
                // A running sandbox needs no start; the composer resumes the agent.
                isExecutionPaused(executionStatus) &&
                conversation?.sandbox_status !== "RUNNING"
                  ? handleStartServer
                  : undefined
              }
              executionStatus={executionStatus}
              isArchived={isRuntimeMissing}
              position="bottom"
              className="bottom-full left-0 mt-0 min-h-fit"
              isPausing={false}
            />
          ) : null}
        </div>
        <ConversationName />
      </div>
      <div className="mr-2 flex shrink-0 items-center gap-1">
        <ConversationGitActionsToggle />
        <ConversationOverviewToggle />
        <RightPanelToggle />
      </div>
    </div>
  );
}
