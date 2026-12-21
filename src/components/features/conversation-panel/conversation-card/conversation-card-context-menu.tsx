import React, { useCallback, useState } from "react";
import { useTranslation } from "react-i18next";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { ContextMenu } from "#/ui/context-menu";
import { cn } from "#/utils/utils";
import type { SandboxWorkspace } from "#/api/conversation-service/agent-server-conversation-service.types";
import { ContextMenuListItem } from "../../context-menu/context-menu-list-item";
import { ContextMenuIconTextWithDescription } from "../../context-menu/context-menu-icon-text-with-description";
import { ToolsContextMenuIconText } from "../../controls/tools-context-menu-icon-text";
import { I18nKey } from "#/i18n/declaration";
import { ConversationNameContextMenuIconText } from "../../conversation/conversation-name-context-menu-icon-text";

import {
  Archive,
  ArchiveRestore,
  FolderKanban,
  FolderOpen,
  FolderPlus,
  Gauge,
  Share2,
  SquarePlus,
  Tags,
} from "lucide-react";
import { ToggleSwitchVisual } from "#/ui/toggle-switch";
import EditIcon from "#/icons/u-edit.svg?react";
import SkillsIcon from "#/icons/skills.svg?react";
import ToolsIcon from "#/icons/u-tools.svg?react";
import DownloadIcon from "#/icons/u-download.svg?react";
import CloseIcon from "#/icons/u-close.svg?react";
import DeleteIcon from "#/icons/u-delete.svg?react";
import CarretRightFillIcon from "#/icons/carret-right-fill.svg?react";
import { Divider } from "#/ui/divider";
import {
  turnIntoProjectLabel,
  type TurnIntoProjectAction,
} from "#/hooks/mutation/use-turn-into-project";

interface ConversationCardContextMenuProps {
  onClose: () => void;
  onDelete?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onArchive?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onUnarchive?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onStop?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onNewConversationInSandbox?: (
    event: React.MouseEvent<HTMLButtonElement>,
    sandboxWorkspace: SandboxWorkspace,
  ) => void;
  onEdit?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onEditTags?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  /** Turn into project (or Open project); set only while Projects is on. */
  onTurnIntoProject?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  turnIntoProjectAction?: TurnIntoProjectAction;
  onDisplayCost?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onShowAgentTools?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onShowSkills?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onDownloadViaVSCode?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  onDownloadConversation?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  /** Whether the conversation is shared with the org; drives the share switch. */
  isShared?: boolean;
  onToggleShared?: (event: React.MouseEvent<HTMLButtonElement>) => void;
  position?: "top" | "bottom";
  /**
   * Fixed coordinates for a portaled menu (conversation list overflow
   * stacking). When set, theme/position switch to non-absolute layout.
   */
  floatingPosition?: { top: number; right: number };
  ignoreOutsideClickRef?: React.RefObject<HTMLElement | null>;
}

export function ConversationCardContextMenu({
  onClose,
  onDelete,
  onArchive,
  onUnarchive,
  onStop,
  onNewConversationInSandbox,
  onEdit,
  onEditTags,
  onTurnIntoProject,
  turnIntoProjectAction = "turn",
  onDisplayCost,
  onShowAgentTools,
  onShowSkills,
  onDownloadViaVSCode,
  onDownloadConversation,
  isShared = false,
  onToggleShared,
  position = "bottom",
  floatingPosition,
  ignoreOutsideClickRef,
}: ConversationCardContextMenuProps) {
  const { t } = useTranslation("openhands");
  const { backend } = useActiveBackend();
  const ref = useClickOutsideElement<HTMLUListElement>(
    onClose,
    ignoreOutsideClickRef,
  );
  const stopLabelKey =
    backend.kind === "cloud"
      ? I18nKey.COMMON$STOP_SANDBOX
      : I18nKey.COMMON$STOP_CONVERSATION;
  // Hover opens the New Conversation options; this keeps them open after a
  // click, for touch screens.
  const [newConversationOpen, setNewConversationOpen] = useState(false);

  const generateSection = useCallback(
    (items: React.ReactNode[], sectionKey: string, isLast?: boolean) => {
      const filteredItems = items.filter((i) => i != null);

      if (filteredItems.length > 0) {
        return !isLast ? (
          <React.Fragment key={sectionKey}>
            {filteredItems}
            <Divider inset="menu" />
          </React.Fragment>
        ) : (
          <React.Fragment key={sectionKey}>{filteredItems}</React.Fragment>
        );
      }
      return null;
    },
    [],
  );

  const isPortaled = floatingPosition != null;

  return (
    <ContextMenu
      ref={ref}
      testId="context-menu"
      style={
        floatingPosition
          ? ({
              "--conversation-card-menu-top": `${floatingPosition.top}px`,
              "--conversation-card-menu-right": `${floatingPosition.right}px`,
            } as React.CSSProperties)
          : undefined
      }
      theme={isPortaled ? "popover" : "default"}
      position={isPortaled ? "none" : position}
      alignment={isPortaled ? "none" : "right"}
      spacing={isPortaled ? "none" : "default"}
      className={cn(
        // Visible overflow lets the New Conversation options open beside it.
        "overflow-visible",
        isPortaled
          ? "fixed top-(--conversation-card-menu-top) right-(--conversation-card-menu-right) z-100000 mt-0 min-w-50 w-max conversation-card-menu-width"
          : "z-200 mt-0",
      )}
    >
      {generateSection(
        [
          onEdit && (
            <ContextMenuListItem
              key="edit-button"
              testId="edit-button"
              onClick={onEdit}
            >
              <ConversationNameContextMenuIconText
                icon={<EditIcon width={16} height={16} />}
                text={t(I18nKey.BUTTON$RENAME)}
              />
            </ContextMenuListItem>
          ),
          onEditTags && (
            <ContextMenuListItem
              key="edit-tags-button"
              testId="edit-tags-button"
              onClick={onEditTags}
            >
              <ConversationNameContextMenuIconText
                icon={<Tags className="h-4 w-4" aria-hidden />}
                text={t(I18nKey.CONVERSATION$EDIT_TAGS)}
              />
            </ContextMenuListItem>
          ),
        ],
        // eslint-disable-next-line i18next/no-literal-string -- internal section id, not user-facing
        "edit-section",
      )}
      {generateSection(
        [
          onTurnIntoProject && (
            <ContextMenuListItem
              key="turn-into-project-button"
              testId="turn-into-project-button"
              onClick={onTurnIntoProject}
            >
              <ConversationNameContextMenuIconText
                icon={<FolderKanban className="h-4 w-4" aria-hidden />}
                text={t(turnIntoProjectLabel(turnIntoProjectAction))}
              />
            </ContextMenuListItem>
          ),
        ],
        // eslint-disable-next-line i18next/no-literal-string -- internal section id, not user-facing
        "project-section",
      )}
      {generateSection(
        [
          onShowAgentTools && (
            <ContextMenuListItem
              key="show-agent-tools-button"
              testId="show-agent-tools-button"
              onClick={onShowAgentTools}
            >
              <ConversationNameContextMenuIconText
                icon={<ToolsIcon width={16} height={16} />}
                text={t(I18nKey.BUTTON$SHOW_AGENT_TOOLS_AND_METADATA)}
              />
            </ContextMenuListItem>
          ),
          onShowSkills && (
            <ContextMenuListItem
              key="show-skills-button"
              testId="show-skills-button"
              onClick={onShowSkills}
            >
              <ConversationNameContextMenuIconText
                icon={
                  <SkillsIcon
                    width={16}
                    height={16}
                    className="context-menu-icon-stroke"
                    aria-hidden
                  />
                }
                text={t(I18nKey.CONVERSATION$SHOW_SKILLS)}
              />
            </ContextMenuListItem>
          ),
        ],
        // eslint-disable-next-line i18next/no-literal-string -- internal section id, not user-facing
        "tools-section",
      )}
      {generateSection(
        [
          onNewConversationInSandbox && (
            <div key="new-conversation" className="relative group/new">
              <ContextMenuListItem
                testId="new-conversation-button"
                onClick={(event) => {
                  event.preventDefault();
                  event.stopPropagation();
                  setNewConversationOpen((open) => !open);
                }}
              >
                <ToolsContextMenuIconText
                  icon={<SquarePlus className="h-4 w-4" aria-hidden />}
                  text={t(I18nKey.CONVERSATION$NEW_CONVERSATION)}
                  rightIcon={<CarretRightFillIcon width={10} height={10} />}
                />
              </ContextMenuListItem>
              {/* Beside the row; on phone widths below it and as wide as the
                  menu, which already reaches the edge of the drawer. */}
              <div
                className={cn(
                  "absolute inset-x-0 top-full z-60 mt-1 opacity-0 invisible pointer-events-none transition-all duration-200",
                  "md:right-auto md:left-full md:-top-1 md:mt-0 md:ml-px md:w-70",
                  "group-hover/new:opacity-100 group-hover/new:visible group-hover/new:pointer-events-auto",
                  "hover:opacity-100 hover:visible hover:pointer-events-auto",
                  newConversationOpen &&
                    "opacity-100 visible pointer-events-auto",
                )}
              >
                <ContextMenu
                  testId="new-conversation-submenu"
                  theme="popover"
                  spacing="none"
                  className="w-full"
                >
                  <ContextMenuListItem
                    testId="new-conversation-new-workspace-button"
                    className="text-wrap"
                    onClick={(event) =>
                      onNewConversationInSandbox(event, "new")
                    }
                  >
                    <ContextMenuIconTextWithDescription
                      icon={FolderPlus}
                      title={t(I18nKey.CONVERSATION$NEW_WORKSPACE_IN_SANDBOX)}
                      description={t(
                        I18nKey.CONVERSATION$NEW_WORKSPACE_IN_SANDBOX_DESCRIPTION,
                      )}
                    />
                  </ContextMenuListItem>
                  <ContextMenuListItem
                    testId="new-conversation-same-workspace-button"
                    className="text-wrap"
                    onClick={(event) =>
                      onNewConversationInSandbox(event, "same")
                    }
                  >
                    <ContextMenuIconTextWithDescription
                      icon={FolderOpen}
                      title={t(I18nKey.CONVERSATION$SAME_WORKSPACE)}
                      description={t(
                        I18nKey.CONVERSATION$SAME_WORKSPACE_DESCRIPTION,
                      )}
                    />
                  </ContextMenuListItem>
                </ContextMenu>
              </div>
            </div>
          ),
          onStop && (
            <ContextMenuListItem
              key="stop-button"
              testId="stop-button"
              onClick={onStop}
            >
              <ConversationNameContextMenuIconText
                icon={<CloseIcon width={16} height={16} />}
                text={t(stopLabelKey)}
              />
            </ContextMenuListItem>
          ),
          onDownloadViaVSCode && (
            <ContextMenuListItem
              key="download-vscode-button"
              testId="download-vscode-button"
              onClick={onDownloadViaVSCode}
            >
              <ConversationNameContextMenuIconText
                icon={<DownloadIcon width={16} height={16} />}
                text={t(I18nKey.BUTTON$DOWNLOAD_VIA_VSCODE)}
              />
            </ContextMenuListItem>
          ),
          onDownloadConversation && (
            <ContextMenuListItem
              key="download-trajectory-button"
              testId="download-trajectory-button"
              onClick={onDownloadConversation}
            >
              <ConversationNameContextMenuIconText
                icon={<DownloadIcon width={16} height={16} />}
                text={t(I18nKey.BUTTON$DOWNLOAD_CONVERSATION_DATA)}
              />
            </ContextMenuListItem>
          ),
        ],
        // eslint-disable-next-line i18next/no-literal-string -- internal section id, not user-facing
        "control-section",
      )}
      {generateSection(
        [
          onDisplayCost && (
            <ContextMenuListItem
              key="display-cost-button"
              testId="display-cost-button"
              onClick={onDisplayCost}
            >
              <ConversationNameContextMenuIconText
                icon={<Gauge size={16} />}
                text={t(I18nKey.BUTTON$DISPLAY_COST)}
              />
            </ContextMenuListItem>
          ),
          onToggleShared && (
            <ContextMenuListItem
              key="toggle-shared-button"
              testId="toggle-shared-button"
              onClick={onToggleShared}
            >
              <ConversationNameContextMenuIconText
                icon={<Share2 size={16} />}
                text={t(I18nKey.CONVERSATION$SHARE_WITH_ORG_USERS)}
              />
              <ToggleSwitchVisual enabled={isShared} size="sm" />
            </ContextMenuListItem>
          ),
          onArchive && (
            <ContextMenuListItem
              key="archive-button"
              testId="archive-button"
              onClick={onArchive}
            >
              <ConversationNameContextMenuIconText
                icon={<Archive className="h-4 w-4" aria-hidden />}
                text={t(I18nKey.COMMON$ARCHIVE_CONVERSATION)}
              />
            </ContextMenuListItem>
          ),
          onUnarchive && (
            <ContextMenuListItem
              key="unarchive-button"
              testId="unarchive-button"
              onClick={onUnarchive}
            >
              <ConversationNameContextMenuIconText
                icon={<ArchiveRestore className="h-4 w-4" aria-hidden />}
                text={t(I18nKey.COMMON$UNARCHIVE_CONVERSATION)}
              />
            </ContextMenuListItem>
          ),
          onDelete && (
            <ContextMenuListItem
              key="delete-button"
              testId="delete-button"
              onClick={onDelete}
            >
              <ConversationNameContextMenuIconText
                icon={<DeleteIcon width={16} height={16} />}
                text={t(I18nKey.COMMON$DELETE_CONVERSATION)}
              />
            </ContextMenuListItem>
          ),
        ],
        // eslint-disable-next-line i18next/no-literal-string -- internal section id, not user-facing
        "info-section",
        true,
      )}
    </ContextMenu>
  );
}
