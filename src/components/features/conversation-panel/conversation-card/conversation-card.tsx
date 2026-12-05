import React from "react";
import { Pin } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { ACPModelOption } from "#/constants/acp-providers";
import { useTracking } from "#/hooks/use-tracking";
import { cn } from "#/utils/utils";
import { I18nKey } from "#/i18n/declaration";
import { transformVSCodeUrl } from "#/utils/vscode-url-helper";
import ConversationService from "#/api/conversation-service/conversation-service.api";
import { getDisplayConversationTags } from "#/api/agent-server-adapter";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { SandboxStatus } from "#/api/conversation-service/agent-server-conversation-service.types";
import { RepositorySelection } from "#/api/open-hands.types";
import { formatTimeDelta } from "#/utils/format-time-delta";
import {
  hoverRevealActionClassName,
  hoverRevealPinnedTimestampClassName,
  hoverRevealReserveClassName,
  hoverRevealYieldClassName,
} from "#/utils/hover-reveal-classes";
import { ConversationCardHeader } from "./conversation-card-header";
import { ConversationCardActions } from "./conversation-card-actions";
import { ConversationCardFooter } from "./conversation-card-footer";
import { ConversationStatusBadges } from "./conversation-status-badges";
import { isMissingSandboxStatus } from "#/utils/conversation-archive-status";
import { useDownloadConversation } from "#/hooks/use-download-conversation";
import { useConversationReadStateStore } from "#/stores/conversation-read-state-store";

interface ConversationCardProps {
  onClick?: () => void;
  onDelete?: () => void;
  onArchive?: () => void;
  /**
   * Restores an archived conversation. The panel passes this instead of
   * `onArchive` for rows that are already archived, so the menu offers exactly
   * one of the two directions.
   */
  onUnarchive?: () => void;
  onStop?: () => void;
  /**
   * Starts a new conversation in this conversation's sandbox. The panel
   * passes it only for Cloud rows whose sandbox can still be used, so the
   * menu item disappears on Local backends and on missing/errored sandboxes.
   */
  onNewConversationInSandbox?: () => void;
  onChangeTitle?: (title: string) => void;
  /**
   * Opens the tag editor for this conversation. Local agent-server backends
   * only — Cloud conversations don't carry server-side tags, so the panel
   * leaves this undefined there and the menu item disappears.
   */
  onEditTags?: () => void;
  showOptions?: boolean;
  title: string;
  titlePending?: boolean;
  selectedRepository: RepositorySelection | null;
  lastUpdatedAt: string;
  timestampLabel?: string;
  createdAt?: string;
  executionStatus?: ExecutionStatus | null;
  isStarting?: boolean;
  sandboxStatus?: SandboxStatus | null;
  conversationId?: string;
  contextMenuOpen?: boolean;
  onContextMenuToggle?: (isOpen: boolean) => void;
  isActive?: boolean;
  workspaceWorkingDir?: string | null;
  showRepositoryMetadata?: boolean;
  llmModel?: string | null;
  showLlmProfiles?: boolean;
  agentKind?: "openhands" | "acp" | null;
  acpServer?: string | null;
  acpModels?: readonly ACPModelOption[] | null;
  tags?: Record<string, string> | null;
  /** Gates the tag-chip row; wired to the panel's "Tags" metadata toggle. */
  showTags?: boolean;
  /**
   * The row's effective archived state. Leave undefined to let the card infer
   * it from `sandboxStatus` (a missing, non-resumable runtime); pass it
   * explicitly when the panel also knows about an explicit archive so the
   * chip, dot, and dimmed title stay in agreement.
   */
  isArchived?: boolean;
  isPinned?: boolean;
  onTogglePin?: () => void;
  /** When true and pinned, keep the pin icon visible without hovering. */
  alwaysShowPinIcon?: boolean;
  /** Whether the conversation is shared with the org. */
  isShared?: boolean;
  /** Adds a "Share with Org users" switch to the menu; receives the new state. */
  onToggleShared?: (isShared: boolean) => void;
}

export function ConversationCard({
  onClick,
  onDelete,
  onArchive,
  onUnarchive,
  onStop,
  onNewConversationInSandbox,
  onChangeTitle,
  onEditTags,
  showOptions,
  title,
  titlePending,
  selectedRepository,
  lastUpdatedAt,
  timestampLabel,
  createdAt,
  conversationId,
  executionStatus,
  isStarting,
  sandboxStatus,
  contextMenuOpen = false,
  onContextMenuToggle,
  isActive = false,
  workspaceWorkingDir,
  showRepositoryMetadata = true,
  llmModel = null,
  showLlmProfiles = false,
  agentKind = null,
  acpServer = null,
  acpModels = null,
  tags = null,
  showTags = false,
  isArchived,
  isPinned = false,
  onTogglePin,
  alwaysShowPinIcon = false,
  isShared = false,
  onToggleShared,
}: ConversationCardProps) {
  const { t } = useTranslation("openhands");
  const { trackDownloadVsCodeButtonClicked } = useTracking();
  const [titleMode, setTitleMode] = React.useState<"view" | "edit">("view");
  const { mutateAsync: downloadConversation } = useDownloadConversation();

  const displayTags = getDisplayConversationTags(tags);
  const hasDisplayTags = displayTags.length > 0;
  const showTagChipRow = showTags && hasDisplayTags;

  const isUnread = useConversationReadStateStore((state) =>
    conversationId
      ? state.isConversationUnread({
          conversationId,
          lastUpdatedAt,
          executionStatus,
          isCurrent: isActive,
        })
      : false,
  );
  const markAsRead = useConversationReadStateStore((state) => state.markAsRead);
  const markAsUnread = useConversationReadStateStore(
    (state) => state.markAsUnread,
  );

  React.useEffect(() => {
    if (isActive && conversationId) {
      markAsRead(conversationId);
    }
  }, [isActive, conversationId, markAsRead]);

  // Effective archived state: an explicit prop (the panel passes the user's
  // archive plus the missing-runtime inference), or the missing-runtime
  // fallback for standalone callers that only pass `sandboxStatus`.
  const effectiveArchived = isArchived ?? isMissingSandboxStatus(sandboxStatus);

  const onTitleSave = (newTitle: string) => {
    if (newTitle !== "" && newTitle !== title) {
      onChangeTitle?.(newTitle);
    }
    setTitleMode("view");
  };

  const handleDelete = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    onDelete?.();
    onContextMenuToggle?.(false);
  };

  const handleArchive = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    onArchive?.();
    onContextMenuToggle?.(false);
  };

  const handleUnarchive = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    onUnarchive?.();
    onContextMenuToggle?.(false);
  };

  const handleStop = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    onStop?.();
    onContextMenuToggle?.(false);
  };

  const handleNewConversationInSandbox = (
    event: React.MouseEvent<HTMLButtonElement>,
  ) => {
    event.preventDefault();
    event.stopPropagation();
    onNewConversationInSandbox?.();
    onContextMenuToggle?.(false);
  };

  const handleEdit = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    setTitleMode("edit");
    onContextMenuToggle?.(false);
  };

  const handleEditTags = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    onEditTags?.();
    onContextMenuToggle?.(false);
  };

  const handleDownloadViaVSCode = async (
    event: React.MouseEvent<HTMLButtonElement>,
  ) => {
    event.preventDefault();
    event.stopPropagation();
    trackDownloadVsCodeButtonClicked();

    // Fetch the VS Code URL from the API
    if (conversationId) {
      try {
        const data = await ConversationService.getVSCodeUrl(conversationId);
        if (data.vscode_url) {
          const transformedUrl = transformVSCodeUrl(data.vscode_url);
          if (transformedUrl) {
            window.open(transformedUrl, "_blank", "noopener,noreferrer");
          }
        }
        // VS Code URL not available
      } catch {
        // Failed to fetch VS Code URL
      }
    }

    onContextMenuToggle?.(false);
  };

  const handleDownloadConversation = async (
    event: React.MouseEvent<HTMLButtonElement>,
  ) => {
    event.preventDefault();
    event.stopPropagation();

    if (conversationId) {
      try {
        await downloadConversation(conversationId);
      } catch {
        // useDownloadConversation already showed the error toast; close the
        // menu as on success instead of leaking the rejection.
      }
    }
    onContextMenuToggle?.(false);
  };

  const handleToggleShared = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    onToggleShared?.(!isShared);
    onContextMenuToggle?.(false);
  };

  const handleTogglePin = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    onTogglePin?.();
  };

  const handleCardClick = () => {
    if (conversationId) {
      markAsRead(conversationId);
    }
    onClick?.();
  };

  const handleMarkAsRead = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (conversationId) {
      markAsRead(conversationId);
    }
    onContextMenuToggle?.(false);
  };

  const handleMarkAsUnread = (event: React.MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    if (conversationId) {
      markAsUnread(conversationId);
    }
    onContextMenuToggle?.(false);
  };

  const renderPinButton = () => (
    <button
      type="button"
      data-testid={
        conversationId
          ? `conversation-pin-toggle-${conversationId}`
          : "conversation-pin-toggle"
      }
      aria-pressed={isPinned}
      aria-label={
        isPinned
          ? t(I18nKey.CONVERSATION_PANEL$UNPIN_CONVERSATION)
          : t(I18nKey.CONVERSATION_PANEL$PIN_CONVERSATION)
      }
      onClick={handleTogglePin}
      className={cn(
        "flex shrink-0 cursor-pointer items-center justify-center rounded-md p-1",
        "text-muted hover:bg-contrast/10 hover:text-contrast",
      )}
    >
      <Pin
        className={cn("h-3.5 w-3.5", isPinned && "fill-current")}
        aria-hidden
      />
    </button>
  );

  const hasContextMenu = !!(
    onDelete ||
    onArchive ||
    onUnarchive ||
    onChangeTitle ||
    onEditTags ||
    onToggleShared ||
    showOptions ||
    conversationId
  );
  const hasHoverActions = hasContextMenu || !!onTogglePin;
  const showPersistentPinIcon = alwaysShowPinIcon && isPinned && !!onTogglePin;
  const shouldRenderFooter =
    showRepositoryMetadata ||
    effectiveArchived ||
    (showLlmProfiles && (agentKind === "acp" || !!llmModel)) ||
    (showTagChipRow && displayTags.length > 0);

  return (
    <div
      data-testid="conversation-card"
      data-context-menu-open={contextMenuOpen.toString()}
      data-active={isActive ? "true" : "false"}
      onClick={handleCardClick}
      className={cn(
        "group relative h-auto w-full cursor-pointer rounded-md py-1 pl-2 pr-1 transition-colors max-md:flex max-md:min-h-12 max-md:flex-col max-md:justify-center",
        !contextMenuOpen && "hover:bg-surface",
        (isActive || contextMenuOpen) && "bg-surface",
      )}
    >
      <div className="flex items-center w-full min-w-0">
        <div className="flex items-center gap-2 flex-1 min-w-0 overflow-hidden">
          <ConversationCardHeader
            title={title}
            titlePending={titlePending}
            titleMode={titleMode}
            onTitleSave={onTitleSave}
            executionStatus={executionStatus}
            isStarting={isStarting}
            sandboxStatus={sandboxStatus}
            isArchived={effectiveArchived}
            isUnread={isUnread}
          />
          {sandboxStatus === "ERROR" && !effectiveArchived && (
            <ConversationStatusBadges />
          )}
        </div>

        <div
          data-testid="conversation-card-trailing-slot"
          className={cn(
            "relative ml-auto pl-2 flex items-center justify-end shrink-0",
            // The hover action overlay (pin + ellipsis) is absolutely
            // positioned, so reserve its width so the flex-1 title truncates
            // instead of colliding with the buttons. Pinned cards keep the pin
            // visible at rest, so reserve the width always for those. Touch /
            // coarse-pointer devices also keep the reserve so the ellipsis stays
            // clickable without a hover pass.
            showPersistentPinIcon
              ? "min-w-15"
              : hasHoverActions && hoverRevealReserveClassName(contextMenuOpen),
          )}
        >
          {!showPersistentPinIcon && (createdAt ?? lastUpdatedAt) && (
            <p
              className={cn(
                "text-xs text-muted text-right whitespace-nowrap transition-opacity -translate-x-1.5",
                hasHoverActions && hoverRevealYieldClassName(contextMenuOpen),
              )}
            >
              <time>
                {timestampLabel ?? formatTimeDelta(lastUpdatedAt ?? createdAt)}
              </time>
            </p>
          )}

          {hasHoverActions ? (
            <div
              data-testid="conversation-card-hover-actions"
              className={cn(
                "absolute right-0 top-1/2 flex -translate-y-1/2 items-center gap-0.5 transition-opacity",
                showPersistentPinIcon
                  ? "pointer-events-auto visible opacity-100"
                  : hoverRevealActionClassName(contextMenuOpen),
              )}
            >
              {onTogglePin ? renderPinButton() : null}
              {showPersistentPinIcon &&
              (createdAt ?? lastUpdatedAt) &&
              hasContextMenu ? (
                <div className="relative shrink-0">
                  <div className={hoverRevealActionClassName(contextMenuOpen)}>
                    <ConversationCardActions
                      contextMenuOpen={contextMenuOpen}
                      onContextMenuToggle={onContextMenuToggle || (() => {})}
                      onDelete={onDelete && handleDelete}
                      onArchive={onArchive && handleArchive}
                      onUnarchive={onUnarchive && handleUnarchive}
                      onStop={onStop && handleStop}
                      onNewConversationInSandbox={
                        onNewConversationInSandbox &&
                        handleNewConversationInSandbox
                      }
                      onEdit={onChangeTitle && handleEdit}
                      onEditTags={onEditTags && handleEditTags}
                      onDownloadViaVSCode={handleDownloadViaVSCode}
                      onDownloadConversation={handleDownloadConversation}
                      isUnread={isUnread}
                      onMarkAsRead={
                        conversationId ? handleMarkAsRead : undefined
                      }
                      onMarkAsUnread={
                        conversationId ? handleMarkAsUnread : undefined
                      }
                      isShared={isShared}
                      onToggleShared={onToggleShared && handleToggleShared}
                      executionStatus={executionStatus}
                      sandboxStatus={sandboxStatus}
                      conversationId={conversationId}
                      showOptions={showOptions}
                    />
                  </div>
                  <p
                    className={cn(
                      "pointer-events-none absolute inset-0 items-center justify-end",
                      "text-xs text-muted whitespace-nowrap -translate-x-1.5",
                      hoverRevealPinnedTimestampClassName(contextMenuOpen),
                    )}
                  >
                    <time>
                      {timestampLabel ??
                        formatTimeDelta(lastUpdatedAt ?? createdAt)}
                    </time>
                  </p>
                </div>
              ) : null}
              {!showPersistentPinIcon && hasContextMenu ? (
                <ConversationCardActions
                  contextMenuOpen={contextMenuOpen}
                  onContextMenuToggle={onContextMenuToggle || (() => {})}
                  onDelete={onDelete && handleDelete}
                  onArchive={onArchive && handleArchive}
                  onUnarchive={onUnarchive && handleUnarchive}
                  onStop={onStop && handleStop}
                  onNewConversationInSandbox={
                    onNewConversationInSandbox && handleNewConversationInSandbox
                  }
                  onEdit={onChangeTitle && handleEdit}
                  onEditTags={onEditTags && handleEditTags}
                  onDownloadViaVSCode={handleDownloadViaVSCode}
                  onDownloadConversation={handleDownloadConversation}
                  isUnread={isUnread}
                  onMarkAsRead={conversationId ? handleMarkAsRead : undefined}
                  onMarkAsUnread={
                    conversationId ? handleMarkAsUnread : undefined
                  }
                  isShared={isShared}
                  onToggleShared={onToggleShared && handleToggleShared}
                  executionStatus={executionStatus}
                  sandboxStatus={sandboxStatus}
                  conversationId={conversationId}
                  showOptions={showOptions}
                />
              ) : null}
            </div>
          ) : null}
        </div>
      </div>

      {shouldRenderFooter && (
        <ConversationCardFooter
          selectedRepository={selectedRepository}
          lastUpdatedAt={lastUpdatedAt}
          createdAt={createdAt}
          executionStatus={executionStatus}
          workspaceWorkingDir={workspaceWorkingDir}
          showRepositoryMetadata={showRepositoryMetadata}
          showTimestamp={false}
          llmModel={llmModel}
          showAgentChip={showLlmProfiles}
          agentKind={agentKind}
          acpServer={acpServer}
          acpModels={acpModels}
          tags={tags}
          showTags={showTagChipRow}
          isArchived={effectiveArchived}
        />
      )}
    </div>
  );
}
