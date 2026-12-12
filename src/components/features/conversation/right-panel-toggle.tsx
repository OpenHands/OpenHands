import { useNavigate } from "react-router";
import { useTranslation } from "react-i18next";
import { useConversationStore } from "#/stores/conversation-store";
import {
  getConversationState,
  setConversationState,
} from "#/utils/conversation-local-storage";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { mobileTopBarIconButtonClassName } from "#/utils/mobile-top-bar-icon-button-classes";
import BlockDrawerLeftIcon from "#/icons/block-drawer-left.svg?react";
import { ChatActionTooltip } from "../chat/chat-action-tooltip";
import { useBreakpoint } from "#/hooks/use-breakpoint";
import { useConversationId } from "#/hooks/use-conversation-id";
import { useIsArchivedConversation } from "#/hooks/use-is-archived-conversation";
import { useConversationProjectId } from "#/hooks/query/use-conversation-project";
import { isTabHiddenInProject } from "./conversation-tabs/conversation-tab-ids";

interface RightPanelToggleProps {
  className?: string;
}

/**
 * Toggle button for showing/hiding the right panel.
 *
 * Placed in the chat header so users can always restore the panel,
 * even when it's hidden. The open/closed state lives in the in-memory
 * Zustand store; each toggle is also mirrored into the conversation's
 * localStorage blob (`rightPanelShown`) so other drawer surfaces can
 * coordinate with it.
 */
export function RightPanelToggle({ className }: RightPanelToggleProps) {
  const { t } = useTranslation("openhands");
  const isMobile = useBreakpoint();
  const isArchivedConversation = useIsArchivedConversation();
  const navigate = useNavigate();
  const { conversationId } = useConversationId();
  const {
    isRightPanelShown,
    setHasRightPanelToggled,
    setIsRightPanelShown,
    setSelectedTab,
  } = useConversationStore();
  const projectId = useConversationProjectId();

  // The drawer opens on the last tab used, else Files. A project
  // conversation opens on its Project tab instead of a tab it hides; a link
  // in the chat can still open one of those, but the toggle does not.
  const chooseOpeningTab = () => {
    const { selectedTab } = useConversationStore.getState();
    if (projectId && conversationId) {
      const tab =
        selectedTab ?? getConversationState(conversationId).selectedTab;
      if (!tab || isTabHiddenInProject(tab, projectId)) {
        setSelectedTab("project");
        setConversationState(conversationId, { selectedTab: "project" });
      }
      return;
    }
    if (!selectedTab) {
      setSelectedTab("files");
    }
  };

  const handleToggle = () => {
    if (isArchivedConversation) {
      return;
    }

    if (isMobile) {
      if (!conversationId) return;
      setHasRightPanelToggled(true);
      setIsRightPanelShown(true);
      setConversationState(conversationId, { rightPanelShown: true });
      chooseOpeningTab();
      navigate(`/conversations/${conversationId}/panel`);
      return;
    }

    const newState = !isRightPanelShown;
    setHasRightPanelToggled(newState);
    setIsRightPanelShown(newState);
    if (conversationId) {
      setConversationState(conversationId, { rightPanelShown: newState });
    }

    if (newState) {
      chooseOpeningTab();
    }
  };

  const tooltipText = isArchivedConversation
    ? t(I18nKey.CONVERSATION$UNAVAILABLE_FOR_ARCHIVES)
    : isMobile
      ? t(I18nKey.COMMON$SHOW_PANEL)
      : isRightPanelShown
        ? t(I18nKey.COMMON$HIDE_PANEL)
        : t(I18nKey.COMMON$SHOW_PANEL);

  const ariaPressed = isMobile ? false : isRightPanelShown;

  return (
    <ChatActionTooltip tooltip={tooltipText} ariaLabel={tooltipText}>
      <button
        type="button"
        onClick={handleToggle}
        disabled={isArchivedConversation}
        className={cn(
          mobileTopBarIconButtonClassName,
          "size-7 self-center",
          isArchivedConversation &&
            "cursor-not-allowed opacity-50 hover:bg-transparent hover:text-muted",
          className,
        )}
        aria-label={tooltipText}
        aria-pressed={ariaPressed}
        aria-disabled={isArchivedConversation}
        data-testid="right-panel-toggle"
      >
        <BlockDrawerLeftIcon className="size-5 -scale-x-100" />
      </button>
    </ChatActionTooltip>
  );
}
