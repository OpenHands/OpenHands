import React from "react";
import { useTranslation } from "react-i18next";
import { Cpu } from "lucide-react";
import { AgentStatus } from "#/components/features/controls/agent-status";
import { ChangeAgentButton } from "../change-agent-button";
import { ChatInputAgentProfilePicker } from "./chat-input-profile-picker";
import { ChatInputModel, ChatInputModelMenuContent } from "./chat-input-model";
import {
  ChatInputLlmProfilePicker,
  ChatInputLlmProfileMenuContent,
  ChatInputHomeProfilesMenuContent,
} from "./chat-input-llm-profile-picker";
import { resolvePickerKind } from "./resolve-picker-kind";
import { ChatAddFileButton } from "../chat-add-file-button";
import { ChatSendButton } from "../chat-send-button";
import { ChatDictationButton } from "../chat-dictation-button";
import { ContextWindowMeter } from "./context-window-meter";
import CarretRightFillIcon from "#/icons/carret-right-fill.svg?react";
import LessonPlanIcon from "#/icons/lesson-plan.svg?react";
import ThreeDotsVerticalIcon from "#/icons/three-dots-vertical.svg?react";
import { CodePillIcon } from "#/icons/code-pill";
import { useUnifiedPauseConversation } from "#/hooks/mutation/use-unified-stop-conversation";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useIsArchivedConversation } from "#/hooks/use-is-archived-conversation";
import {
  useConversationConfigurationCapability,
  useConversationLlmCapabilities,
} from "#/hooks/query/use-conversation-configuration-capability";
import type { ConversationConfigurationSection } from "../conversation-configuration-modal";
import { usePauseConversation } from "#/hooks/mutation/use-pause-conversation";
import { useResumeConversation } from "#/hooks/mutation/use-resume-conversation";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
import { useChatInputModelState } from "#/hooks/use-chat-input-model-state";
import { useChatInputLlmProfileState } from "#/hooks/use-chat-input-llm-profile-state";
import { getLockedCloudHost } from "#/api/agent-server-config";
import { useConversationStore } from "#/stores/conversation-store";
import { useAgentState } from "#/hooks/use-agent-state";
import { AgentState } from "#/types/agent-state";
import { useUnifiedWebSocketStatus } from "#/hooks/use-unified-websocket-status";
import { useHandlePlanClick } from "#/hooks/use-handle-plan-click";
import { I18nKey } from "#/i18n/declaration";
import { ToolsContextMenuIconText } from "../../controls/tools-context-menu-icon-text";
import { ContextMenuListItem } from "../../context-menu/context-menu-list-item";
import { ContextMenu } from "#/ui/context-menu";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { cn } from "#/utils/utils";
import { useComposerDockedMinimal } from "#/context/composer-docked-context";
import {
  chatInputIconButtonClassName,
  formControlTransitionClassName,
} from "#/utils/form-control-classes";
import { AppearancePortal } from "#/components/shared/appearance-portal";

const ConversationConfigurationModal = React.lazy(() =>
  import("../conversation-configuration-modal").then((module) => ({
    default: module.ConversationConfigurationModal,
  })),
);

interface ChatInputActionsProps {
  disabled: boolean;
  canSubmit?: boolean;
  hasStartedConversation?: boolean;
  onAddFileClick?: () => void;
  showButton?: boolean;
  showModelSelector?: boolean;
  buttonClassName?: string;
  handleSubmit?: () => void;
  onDictationTranscript?: (text: string) => void;
  /** Tracks the text field's editability, not submit availability. */
  isDictationDisabled?: boolean;
}

export function ChatInputActions({
  disabled,
  canSubmit = true,
  hasStartedConversation,
  onAddFileClick = () => {},
  showButton = true,
  showModelSelector = true,
  buttonClassName = "",
  handleSubmit = () => {},
  onDictationTranscript,
  isDictationDisabled = false,
}: ChatInputActionsProps) {
  const { t } = useTranslation("openhands");
  const isComposerDockedMinimal = useComposerDockedMinimal();
  const unifiedPauseMutation = useUnifiedPauseConversation();
  const pauseConversationMutation = usePauseConversation();
  const resumeConversationMutation = useResumeConversation();
  const { conversationId } = useOptionalConversationId();
  const { data: conversation } = useActiveConversation();
  const { backend } = useActiveBackend();
  const isArchived = useIsArchivedConversation();
  const isCloud = backend.kind === "cloud";
  const modelState = useChatInputModelState();
  const llmProfileState = useChatInputLlmProfileState();
  const isPreStart = !conversationId || hasStartedConversation === false;
  const agentProfilesForStart = useAgentProfiles({ enabled: isPreStart });
  const agentProfilesAvailable = useAgentProfileAvailability();
  const showAgentProfileSwitch =
    isPreStart &&
    agentProfilesAvailable &&
    !(conversationId?.startsWith("task-") ?? false) &&
    (agentProfilesForStart.data?.profiles?.length ?? 0) > 0;
  // Code/Plan mode switching is a cloud OpenHands feature — it doesn't apply
  // to ACP conversations (which have no "plan" mode), so hide it when ACP.
  const showChangeAgentButton = isCloud && !modelState.isAcpContext;
  const webSocketStatus = useUnifiedWebSocketStatus();
  const { curAgentState } = useAgentState();
  const { conversationMode, setConversationMode } = useConversationStore();
  const { handlePlanClick, isCreatingConversation } = useHandlePlanClick();

  const actionsRowRef = React.useRef<HTMLDivElement>(null);
  const rightSectionRef = React.useRef<HTMLDivElement>(null);
  const addFileRef = React.useRef<HTMLDivElement>(null);
  const codeRef = React.useRef<HTMLDivElement>(null);
  const modelRef = React.useRef<HTMLDivElement>(null);
  const agentProfileRef = React.useRef<HTMLDivElement>(null);
  const overflowTriggerRef = React.useRef<HTMLButtonElement>(null);
  const [actionsRowWidth, setActionsRowWidth] = React.useState<number>(
    Number.POSITIVE_INFINITY,
  );
  const [rightSectionWidth, setRightSectionWidth] = React.useState(0);
  const [addFileWidth, setAddFileWidth] = React.useState(32);
  const [codeWidth, setCodeWidth] = React.useState(96);
  const [modelWidth, setModelWidth] = React.useState(120);
  const [agentProfileWidth, setAgentProfileWidth] = React.useState(110);
  const [isOverflowOpen, setIsOverflowOpen] = React.useState(false);
  const [activeSubmenu, setActiveSubmenu] = React.useState<
    "agent" | "model" | null
  >(null);
  const [overflowPortalPosition, setOverflowPortalPosition] = React.useState<{
    top: number;
    left: number;
  }>();
  const [configurationSection, setConfigurationSection] =
    React.useState<ConversationConfigurationSection | null>(null);

  const canAddConfiguration =
    !!conversationId &&
    conversation?.id === conversationId &&
    !disabled &&
    !isArchived;
  const conversationRuntime = React.useMemo(
    () => ({
      conversationUrl: conversation?.conversation_url,
      sessionApiKey: conversation?.session_api_key,
      sandboxStatus: conversation?.sandbox_status,
    }),
    [
      conversation?.conversation_url,
      conversation?.session_api_key,
      conversation?.sandbox_status,
    ],
  );
  const { data: canConfigureConversation } =
    useConversationConfigurationCapability(
      canAddConfiguration,
      conversationRuntime,
    );
  const { canRoute: canConfigureLlmRoutes } = useConversationLlmCapabilities(
    canAddConfiguration,
    conversationRuntime,
  );
  const canAddProfileToConversation = Boolean(
    canConfigureConversation &&
    canConfigureLlmRoutes &&
    conversation?.agent_kind !== "acp",
  );
  const openAddProfileToConversation = React.useCallback(() => {
    setConfigurationSection("models");
  }, []);

  React.useEffect(() => {
    const rowEl = actionsRowRef.current;
    const rightEl = rightSectionRef.current;
    const addEl = addFileRef.current;
    const codeEl = codeRef.current;
    const modelEl = modelRef.current;
    const agentProfileEl = agentProfileRef.current;

    if (
      !rowEl ||
      !rightEl ||
      !addEl ||
      (showModelSelector && !modelEl) ||
      (showChangeAgentButton && !codeEl) ||
      typeof ResizeObserver === "undefined"
    ) {
      return;
    }

    const syncWidths = () => {
      const nextRowWidth = rowEl.getBoundingClientRect().width;
      const nextRightWidth = rightEl.getBoundingClientRect().width;
      const nextAddWidth = addEl.getBoundingClientRect().width;
      if (nextRowWidth > 0) setActionsRowWidth(nextRowWidth);
      if (nextRightWidth > 0) setRightSectionWidth(nextRightWidth);
      if (nextAddWidth > 0) setAddFileWidth(nextAddWidth);
      if (modelEl) {
        const nextModelWidth = modelEl.getBoundingClientRect().width;
        if (nextModelWidth > 0) setModelWidth(nextModelWidth);
      }

      if (codeEl) {
        const nextCodeWidth = codeEl.getBoundingClientRect().width;
        if (nextCodeWidth > 0) setCodeWidth(nextCodeWidth);
      }
      if (agentProfileEl) {
        const nextAgentWidth = agentProfileEl.getBoundingClientRect().width;
        if (nextAgentWidth > 0) setAgentProfileWidth(nextAgentWidth);
      }
    };

    const observer = new ResizeObserver(() => {
      syncWidths();
    });

    observer.observe(rowEl);
    observer.observe(rightEl);
    observer.observe(addEl);
    if (modelEl) {
      observer.observe(modelEl);
    }
    if (codeEl) {
      observer.observe(codeEl);
    }
    if (agentProfileEl) {
      observer.observe(agentProfileEl);
    }

    syncWidths();

    return () => observer.disconnect();
  }, [showChangeAgentButton, showAgentProfileSwitch, showModelSelector]);

  const handlePauseAgent = () => {
    if (!conversationId) return;
    pauseConversationMutation.mutate({ conversationId });
  };

  const handleResumeAgentClick = () => {
    if (!conversationId) return;
    resumeConversationMutation.mutate({ conversationId });
  };

  const isPausing =
    unifiedPauseMutation.isPending || pauseConversationMutation.isPending;

  const OVERFLOW_BUTTON_WIDTH = 28;
  const INLINE_GAP = 12;
  const ROOT_GAP = 8;

  const fitOptionalItems = React.useCallback(
    (availableWidth: number) => {
      let remaining = availableWidth;
      const next = {
        showCodeInline: false,
        showModelInline: false,
        showAgentProfileInline: false,
      };

      if (showChangeAgentButton && remaining >= codeWidth) {
        next.showCodeInline = true;
        remaining -= codeWidth + INLINE_GAP;
      }

      if (showModelSelector && remaining >= modelWidth) {
        next.showModelInline = true;
        remaining -= modelWidth + INLINE_GAP;
      }

      if (showAgentProfileSwitch && remaining >= agentProfileWidth) {
        next.showAgentProfileInline = true;
      }

      return next;
    },
    [
      showChangeAgentButton,
      codeWidth,
      showModelSelector,
      modelWidth,
      showAgentProfileSwitch,
      agentProfileWidth,
    ],
  );

  const leftBaseWidth =
    actionsRowWidth - rightSectionWidth - ROOT_GAP - addFileWidth - INLINE_GAP;

  const fitWithoutOverflow = fitOptionalItems(leftBaseWidth);
  const allOptionalFit =
    (!showChangeAgentButton || fitWithoutOverflow.showCodeInline) &&
    (!showModelSelector || fitWithoutOverflow.showModelInline);

  const fitWithOverflow = allOptionalFit
    ? fitWithoutOverflow
    : fitOptionalItems(leftBaseWidth - OVERFLOW_BUTTON_WIDTH - INLINE_GAP);

  const showCodeInline = !showChangeAgentButton
    ? false
    : fitWithOverflow.showCodeInline;
  const showModelInline = fitWithOverflow.showModelInline;
  const showAgentProfileInline =
    fitWithOverflow.showAgentProfileInline &&
    !(showModelSelector && !conversationId);
  const showAddFileInline = true;
  // Below this width the status label is visually hidden, but the status
  // control itself (Stop, Resume, progress) always stays in the row.
  const showAgentStatusLabel = actionsRowWidth >= 360;

  // Which chat-input LLM picker to show — the constrained ACP model picker or
  // the LLM-profile picker (unit-tested in `resolve-picker-kind.test.ts`).
  const pickerKind = resolvePickerKind({ isAcp: modelState.isAcpContext });

  // Locked-to-Cloud drops the settings link from the Model menu (OHE-3457),
  // so the overflow entry stays only while the menu still has rows — the same
  // conditions ChatInputModelMenuContent / ChatInputLlmProfileMenuContent use.
  const hasModelMenuRows =
    pickerKind === "model"
      ? modelState.showAcpPicker || Boolean(modelState.displayModel)
      : Boolean(canAddProfileToConversation) ||
        (llmProfileState.canSwitchProfile &&
          llmProfileState.profiles.length > 0) ||
        (!llmProfileState.canSwitchProfile &&
          Boolean(llmProfileState.currentProfileName));
  const showOverflowModel =
    showModelSelector &&
    !showModelInline &&
    (getLockedCloudHost() === null || hasModelMenuRows);
  const showHomeCombinedProfilesMenu =
    pickerKind !== "model" && agentProfilesAvailable && !conversationId;

  const hasOverflowItems =
    !showAddFileInline ||
    (showChangeAgentButton && !showCodeInline) ||
    showOverflowModel;

  React.useEffect(() => {
    if (!hasOverflowItems) {
      setIsOverflowOpen(false);
      setActiveSubmenu(null);
    }
  }, [hasOverflowItems]);

  // The trigger toggles the menu itself. The app hydrates on `document`, so
  // its stopPropagation() can't keep the click from this document listener;
  // without the ignore ref, the opening click immediately closes the menu.
  const overflowMenuRef = useClickOutsideElement<HTMLUListElement>(() => {
    setIsOverflowOpen(false);
    setActiveSubmenu(null);
  }, overflowTriggerRef);
  useCloseOnEscape(
    isOverflowOpen,
    () => {
      setIsOverflowOpen(false);
      setActiveSubmenu(null);
    },
    overflowTriggerRef,
  );

  const isAgentSwitcherDisabled =
    curAgentState === AgentState.RUNNING ||
    isCreatingConversation ||
    webSocketStatus !== "OPEN";

  const closeOverflowMenus = () => {
    setActiveSubmenu(null);
    setIsOverflowOpen(false);
  };

  // Shared styling for the settings link inside the overflow submenu content.
  const overflowSettingsLinkClassName = cn(
    "group",
    formControlTransitionClassName,
  );
  const overflowSettingsIconClassName = cn(
    "text-muted group-hover:text-foreground",
    formControlTransitionClassName,
  );

  React.useLayoutEffect(() => {
    if (!isOverflowOpen || !overflowTriggerRef.current) {
      return;
    }

    const trigger = overflowTriggerRef.current;

    const updatePosition = () => {
      const rect = trigger.getBoundingClientRect();
      const GAP = 8;
      setOverflowPortalPosition({
        top: rect.top - GAP,
        left: rect.left,
      });
    };

    updatePosition();
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);

    return () => {
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [isOverflowOpen]);

  const overflowMenu = (
    <ContextMenu
      ref={overflowMenuRef}
      testId="chat-input-overflow-menu"
      position="top"
      alignment="left"
      className="!static !top-auto !bottom-auto !left-auto !right-auto !mt-0 overflow-visible min-w-50"
    >
      {showChangeAgentButton && !showCodeInline && (
        <div className="relative group/overflow-agent">
          <ContextMenuListItem
            testId="overflow-agent-button"
            onClick={() =>
              setActiveSubmenu((current) =>
                current === "agent" ? null : "agent",
              )
            }
            isDisabled={isAgentSwitcherDisabled}
          >
            <ToolsContextMenuIconText
              icon={<CodePillIcon className="h-2.75 w-2.75" />}
              text={
                conversationMode === "code"
                  ? t(I18nKey.COMMON$CODE)
                  : t(I18nKey.COMMON$PLAN)
              }
              rightIcon={<CarretRightFillIcon width={10} height={10} />}
            />
          </ContextMenuListItem>
          {!isAgentSwitcherDisabled && (
            <div
              className={cn(
                "absolute left-full tools-submenu-offset z-60 opacity-0 invisible pointer-events-none transition-all duration-200 ml-px",
                "group-hover/overflow-agent:opacity-100 group-hover/overflow-agent:visible group-hover/overflow-agent:pointer-events-auto",
                "hover:opacity-100 hover:visible hover:pointer-events-auto",
                activeSubmenu === "agent" &&
                  "opacity-100 visible pointer-events-auto",
              )}
            >
              <ContextMenu
                testId="overflow-agent-submenu"
                className="overflow-visible min-w-48.75"
              >
                <ContextMenuListItem
                  testId="overflow-agent-code"
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    setConversationMode("code");
                    closeOverflowMenus();
                  }}
                >
                  <ToolsContextMenuIconText
                    icon={<CodePillIcon className="h-2.75 w-2.75" />}
                    text={t(I18nKey.COMMON$CODE)}
                  />
                </ContextMenuListItem>
                <ContextMenuListItem
                  testId="overflow-agent-plan"
                  onClick={(event) => {
                    handlePlanClick(event);
                    closeOverflowMenus();
                  }}
                >
                  <ToolsContextMenuIconText
                    icon={
                      <LessonPlanIcon
                        width={16}
                        height={16}
                        color="currentColor"
                      />
                    }
                    text={t(I18nKey.COMMON$PLAN)}
                  />
                </ContextMenuListItem>
              </ContextMenu>
            </div>
          )}
        </div>
      )}
      {showOverflowModel && (
        <div className="relative group/overflow-model">
          <ContextMenuListItem
            testId="overflow-model-button"
            onClick={() =>
              setActiveSubmenu((current) =>
                current === "model" ? null : "model",
              )
            }
          >
            <ToolsContextMenuIconText
              icon={<Cpu width={16} height={16} strokeWidth={2} aria-hidden />}
              text={t(I18nKey.SETTINGS$AGENT_MODEL)}
              rightIcon={<CarretRightFillIcon width={10} height={10} />}
            />
          </ContextMenuListItem>
          <div
            className={cn(
              "absolute left-full tools-submenu-offset z-60 opacity-0 invisible pointer-events-none transition-all duration-200 ml-px",
              "group-hover/overflow-model:opacity-100 group-hover/overflow-model:visible group-hover/overflow-model:pointer-events-auto",
              "hover:opacity-100 hover:visible hover:pointer-events-auto",
              activeSubmenu === "model" &&
                "opacity-100 visible pointer-events-auto",
            )}
          >
            {/* Non-home model/profile lists scroll within the menu. The home
                combined picker owns its two-column width and clips to it. */}
            <ContextMenu
              testId="overflow-model-submenu"
              className={cn(
                "gap-0",
                showHomeCombinedProfilesMenu
                  ? "overflow-hidden"
                  : "min-w-55 max-w-80 dialog-scroll-height overflow-y-auto",
              )}
            >
              {pickerKind === "model" ? (
                <ChatInputModelMenuContent
                  model={modelState}
                  onClose={closeOverflowMenus}
                  dividerInset="menu"
                  settingsLinkClassName={overflowSettingsLinkClassName}
                  settingsIconClassName={overflowSettingsIconClassName}
                />
              ) : showHomeCombinedProfilesMenu ? (
                <ChatInputHomeProfilesMenuContent
                  llmProfiles={llmProfileState.profiles}
                  currentLlmProfileName={llmProfileState.currentProfileName}
                  currentLlmProfileModel={llmProfileState.currentProfileModel}
                  selectLlmProfile={llmProfileState.selectProfile}
                  onClose={closeOverflowMenus}
                />
              ) : (
                <ChatInputLlmProfileMenuContent
                  onClose={closeOverflowMenus}
                  dividerInset="menu"
                  settingsLinkClassName={overflowSettingsLinkClassName}
                  settingsIconClassName={overflowSettingsIconClassName}
                  onAddProfileToConversation={
                    canAddProfileToConversation
                      ? openAddProfileToConversation
                      : undefined
                  }
                />
              )}
            </ContextMenu>
          </div>
        </div>
      )}
    </ContextMenu>
  );

  if (isComposerDockedMinimal) {
    return (
      <div
        data-testid="chat-input-actions-minimal"
        className="w-full min-w-0 flex items-center justify-end gap-2"
      >
        {showButton ? (
          <ChatSendButton
            buttonClassName={buttonClassName}
            handleSubmit={handleSubmit}
            disabled={disabled || !canSubmit}
          />
        ) : null}
      </div>
    );
  }

  return (
    <div
      ref={actionsRowRef}
      className="w-full min-w-0 flex items-center justify-between gap-2"
    >
      <div className="flex min-w-0 items-center gap-1">
        <div className="flex min-w-0 items-center gap-3">
          <div ref={addFileRef} className={cn(!showAddFileInline && "hidden")}>
            <ChatAddFileButton
              disabled={disabled}
              handleFileIconClick={onAddFileClick}
              showAgentProfileSwitch={showAgentProfileSwitch}
            />
          </div>
          {showChangeAgentButton && (
            <div ref={codeRef} className={cn(!showCodeInline && "hidden")}>
              <ChangeAgentButton />
            </div>
          )}
          {showAgentProfileSwitch && (
            <div
              ref={agentProfileRef}
              className={cn(!showAgentProfileInline && "hidden")}
            >
              <ChatInputAgentProfilePicker />
            </div>
          )}
          {showModelSelector && (
            <div ref={modelRef} className={cn(!showModelInline && "hidden")}>
              {pickerKind === "model" ? (
                <ChatInputModel />
              ) : (
                <ChatInputLlmProfilePicker
                  onAddProfileToConversation={
                    canAddProfileToConversation
                      ? openAddProfileToConversation
                      : undefined
                  }
                />
              )}
            </div>
          )}

          {hasOverflowItems && (
            <div className="relative shrink-0">
              <button
                ref={overflowTriggerRef}
                type="button"
                className={cn(chatInputIconButtonClassName, "size-6")}
                aria-label={t(I18nKey.CHAT_INTERFACE$MORE_INPUT_ACTIONS)}
                aria-expanded={isOverflowOpen}
                aria-haspopup="menu"
                onClick={(event) => {
                  event.preventDefault();
                  event.stopPropagation();
                  setIsOverflowOpen((open) => !open);
                }}
              >
                <ThreeDotsVerticalIcon
                  width={16}
                  height={16}
                  color="currentColor"
                />
              </button>

              {isOverflowOpen &&
                typeof document !== "undefined" &&
                overflowPortalPosition && (
                  <AppearancePortal>
                    <div
                      className="fixed z-9999 composer-overflow-anchor top-(--composer-menu-top) left-(--composer-menu-left)"
                      style={
                        {
                          "--composer-menu-top": `${overflowPortalPosition.top}px`,
                          "--composer-menu-left": `${overflowPortalPosition.left}px`,
                        } as React.CSSProperties
                      }
                    >
                      {overflowMenu}
                    </div>
                  </AppearancePortal>
                )}
            </div>
          )}
        </div>
      </div>
      <div
        ref={rightSectionRef}
        className="ml-auto flex shrink-0 items-center gap-2"
      >
        {conversationId && (
          <AgentStatus
            compact={!showAgentStatusLabel}
            handleStop={handlePauseAgent}
            handleResumeAgent={handleResumeAgentClick}
            disabled={disabled}
            isPausing={isPausing}
          />
        )}
        <ContextWindowMeter />
        {onDictationTranscript && (
          <ChatDictationButton
            onTranscript={onDictationTranscript}
            disabled={isDictationDisabled}
          />
        )}
        {showButton && (
          <ChatSendButton
            buttonClassName={buttonClassName}
            handleSubmit={handleSubmit}
            disabled={disabled || !canSubmit}
          />
        )}
      </div>
      {configurationSection &&
        canConfigureConversation &&
        conversationId === conversation?.id && (
          <React.Suspense fallback={null}>
            <ConversationConfigurationModal
              key={`${conversationId}:${configurationSection}`}
              conversationId={conversationId}
              section={configurationSection}
              onClose={() => setConfigurationSection(null)}
            />
          </React.Suspense>
        )}
    </div>
  );
}
