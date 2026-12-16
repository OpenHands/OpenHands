import React from "react";
import {
  FolderOpen,
  KeyRound,
  Paperclip,
  Plus,
  Puzzle,
  Sparkles,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { chatInputIconButtonClassName } from "#/utils/form-control-classes";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { useConversationNameContextMenu } from "#/hooks/use-conversation-name-context-menu";
import { ToolsContextMenu } from "#/components/features/controls/tools-context-menu";
import { ToolsContextMenuIconText } from "#/components/features/controls/tools-context-menu-icon-text";
import { ContextMenuListItem } from "#/components/features/context-menu/context-menu-list-item";
import { ContextMenu } from "#/ui/context-menu";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { SystemMessageModal } from "#/components/features/conversation-panel/system-message-modal";
import { SkillsModal } from "#/components/features/conversation-panel/skills-modal";
import { PluginsModal } from "#/components/features/conversation-panel/plugins-modal";
import { HooksModal } from "#/components/features/conversation-panel/hooks-modal";
import { ProjectFilePicker } from "#/components/features/projects/project-file-picker";
import { useConversationProjectId } from "#/hooks/query/use-conversation-project";
import { useIsArchivedConversation } from "#/hooks/use-is-archived-conversation";
import {
  useConversationConfigurationCapability,
  useConversationLlmCapabilities,
  useConversationMcpCapabilities,
} from "#/hooks/query/use-conversation-configuration-capability";
import type { ConversationConfigurationSection } from "./conversation-configuration-modal";
import { useBranchConversation } from "#/hooks/use-branch-conversation";
import { useBranchPickStore } from "#/stores/branch-pick-store";
import { useEventStore } from "#/stores/use-event-store";
import {
  isConversationStateUpdateEvent,
  isSystemPromptEvent,
} from "#/types/agent-server/type-guards";
import { getConversationState } from "#/utils/conversation-local-storage";

const ConversationConfigurationModal = React.lazy(() =>
  import("./conversation-configuration-modal").then((module) => ({
    default: module.ConversationConfigurationModal,
  })),
);

export type ChatPlusMenuAction = NonNullable<
  React.ComponentProps<typeof ToolsContextMenu>["footerActions"]
>[number];

/**
 * The + menu while the composer is disabled: only the caller's actions, since
 * file, macro and conversation items would act on a composer that can't send.
 */
function ExtraActionsMenu({
  actions,
  onClose,
  triggerRef,
}: {
  actions: ChatPlusMenuAction[];
  onClose: () => void;
  triggerRef: React.RefObject<HTMLButtonElement | null>;
}) {
  const ref = useClickOutsideElement<HTMLUListElement>(onClose, triggerRef);
  return (
    <ContextMenu
      ref={ref}
      testId="tools-context-menu"
      position="top"
      alignment="left"
      className="tools-menu-offset mb-2 bottom-full overflow-visible min-w-50"
    >
      {actions.map((action) => (
        <ContextMenuListItem
          key={action.testId}
          testId={action.testId}
          onClick={(event) => {
            event.preventDefault();
            event.stopPropagation();
            action.onClick();
            onClose();
          }}
        >
          <ToolsContextMenuIconText icon={action.icon} text={action.label} />
        </ContextMenuListItem>
      ))}
    </ContextMenu>
  );
}

export interface ChatAddFileButtonProps {
  handleFileIconClick: () => void;
  disabled?: boolean;
  /**
   * Offer the "Switch agent profile" submenu. Computed by ChatInputActions:
   * only while starting a new conversation (home or a blank conversation) and
   * only when the backend has agent profiles (OSS-5735 — once a conversation
   * starts, the agent profile is locked).
   */
  showAgentProfileSwitch?: boolean;
  /**
   * Caller-owned actions appended to the menu's footer (e.g. Home's Plugins).
   * They stay reachable while `disabled`; the caller gates them itself.
   */
  extraActions?: ChatPlusMenuAction[];
}

export function ChatAddFileButton({
  handleFileIconClick,
  disabled = false,
  showAgentProfileSwitch = false,
  extraActions = [],
}: ChatAddFileButtonProps) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useOptionalConversationId();
  const { data: conversation } = useActiveConversation();
  const isArchived = useIsArchivedConversation();
  const canAdd =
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
  const { data: canConfigure } = useConversationConfigurationCapability(
    canAdd,
    conversationRuntime,
  );
  const { canInstall } = useConversationMcpCapabilities(
    canAdd,
    conversationRuntime,
  );
  const { canRoute } = useConversationLlmCapabilities(
    canAdd,
    conversationRuntime,
  );
  const [configurationSection, setConfigurationSection] =
    React.useState<ConversationConfigurationSection | null>(null);
  const [menuOpen, setMenuOpen] = React.useState(false);
  const [pickingProjectFile, setPickingProjectFile] = React.useState(false);
  // Only a conversation in a project offers that project's files.
  const projectId = useConversationProjectId();
  const triggerRef = React.useRef<HTMLButtonElement>(null);
  useCloseOnEscape(menuOpen, () => setMenuOpen(false), triggerRef);

  const { canBranch, branch } = useBranchConversation(conversationId);
  const startPicking = useBranchPickStore((state) => state.startPicking);
  // A conversation holding only its system prompt and state updates has
  // nothing a branch could carry.
  const hasHistory = useEventStore((state) =>
    state.events.some(
      (event) =>
        !isSystemPromptEvent(event) && !isConversationStateUpdateEvent(event),
    ),
  );
  const branchMenu =
    canBranch && canAdd && conversationId
      ? {
          isDisabled: !hasHistory,
          onBranchFromLatest: () =>
            branch({
              draftText: getConversationState(conversationId).draftMessage,
            }),
          onPickMessage: () => startPicking(conversationId),
        }
      : undefined;

  const {
    handleShowAgentTools,
    handleShowSkills,
    handleShowPlugins,
    handleShowHooks,
    systemModalVisible,
    setSystemModalVisible,
    skillsModalVisible,
    setSkillsModalVisible,
    pluginsModalVisible,
    setPluginsModalVisible,
    hooksModalVisible,
    setHooksModalVisible,
    systemMessage,
    shouldShowAgentTools,
    shouldShowHooks,
    shouldShowPlugins,
  } = useConversationNameContextMenu({
    conversationId: conversationId ?? undefined,
    executionStatus: conversation?.execution_status,
    showOptions: true,
    onContextMenuToggle: setMenuOpen,
  });

  // A disabled composer still opens the menu for caller-owned actions.
  const onlyExtraActions = disabled && extraActions.length > 0;
  const triggerDisabled = disabled && !onlyExtraActions;

  const handleClick = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (triggerDisabled) return;
    setMenuOpen((open) => !open);
  };

  return (
    <div className="relative">
      <button
        ref={triggerRef}
        type="button"
        className={cn(
          chatInputIconButtonClassName,
          "relative shrink-0 size-7",
          triggerDisabled ? "cursor-not-allowed text-text-subtle" : undefined,
          menuOpen && !triggerDisabled && "text-contrast bg-contrast/10",
        )}
        aria-label={t(I18nKey.CHAT_INTERFACE$PLUS_MENU)}
        aria-expanded={menuOpen}
        aria-haspopup="menu"
        data-testid="chat-plus-button"
        onClick={handleClick}
        disabled={triggerDisabled}
      >
        <span className="flex h-full w-full items-center justify-center">
          <Plus className="size-4 shrink-0" strokeWidth={2} />
        </span>
      </button>

      {menuOpen && onlyExtraActions && (
        <ExtraActionsMenu
          actions={extraActions}
          onClose={() => setMenuOpen(false)}
          triggerRef={triggerRef}
        />
      )}

      {menuOpen && !onlyExtraActions && (
        <ToolsContextMenu
          onClose={() => setMenuOpen(false)}
          showAgentProfileSwitch={showAgentProfileSwitch}
          onShowSkills={handleShowSkills}
          onShowPlugins={handleShowPlugins}
          onShowHooks={handleShowHooks}
          onShowAgentTools={handleShowAgentTools}
          shouldShowAgentTools={shouldShowAgentTools}
          shouldShowHooks={shouldShowHooks}
          shouldShowPlugins={shouldShowPlugins}
          branch={branchMenu}
          footerActions={[
            ...(canConfigure
              ? [
                  {
                    testId: "conversation-add-secret-button",
                    icon: <KeyRound className="size-4" aria-hidden />,
                    label: t(I18nKey.SECRETS$ADD_SECRET),
                    onClick: () => setConfigurationSection("secrets" as const),
                  },
                ]
              : []),
            ...(canConfigure && canInstall && conversation?.agent_kind !== "acp"
              ? [
                  {
                    testId: "conversation-add-mcp-button",
                    icon: <Puzzle className="size-4" aria-hidden />,
                    label: t(I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_MCP),
                    onClick: () => setConfigurationSection("mcp" as const),
                  },
                ]
              : []),
            ...(canConfigure && canRoute && conversation?.agent_kind !== "acp"
              ? [
                  {
                    testId: "conversation-add-llm-button",
                    icon: <Sparkles className="size-4" aria-hidden />,
                    label: t(I18nKey.SETTINGS$ADD_LLM_PROFILE),
                    onClick: () => setConfigurationSection("models" as const),
                  },
                ]
              : []),
            {
              testId: "add-files-and-images-button",
              icon: (
                <Paperclip
                  className="h-4 w-4 shrink-0"
                  strokeWidth={2}
                  aria-hidden
                />
              ),
              label: t(I18nKey.CHAT_INTERFACE$ADD_FILES_AND_IMAGES),
              onClick: handleFileIconClick,
            },
            ...(projectId
              ? [
                  {
                    testId: "add-project-file-button",
                    icon: (
                      <FolderOpen
                        className="h-4 w-4 shrink-0"
                        strokeWidth={2}
                        aria-hidden
                      />
                    ),
                    label: t(I18nKey.PROJECTS$ATTACH_FILE),
                    onClick: () => setPickingProjectFile(true),
                  },
                ]
              : []),
            ...extraActions,
          ]}
        />
      )}

      {configurationSection &&
        canConfigure &&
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

      <SystemMessageModal
        isOpen={systemModalVisible}
        onClose={() => setSystemModalVisible(false)}
        systemMessage={systemMessage || null}
      />
      {skillsModalVisible && (
        <SkillsModal onClose={() => setSkillsModalVisible(false)} />
      )}
      {pluginsModalVisible && (
        <PluginsModal onClose={() => setPluginsModalVisible(false)} />
      )}
      {pickingProjectFile && projectId ? (
        <ProjectFilePicker
          projectId={projectId}
          onClose={() => setPickingProjectFile(false)}
        />
      ) : null}
      {hooksModalVisible && (
        <HooksModal onClose={() => setHooksModalVisible(false)} />
      )}
    </div>
  );
}
