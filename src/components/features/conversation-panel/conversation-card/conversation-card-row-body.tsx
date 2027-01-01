import React from "react";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { SandboxStatus } from "#/api/conversation-service/agent-server-conversation-service.types";
import { formatTimeDelta } from "#/utils/format-time-delta";
import {
  hoverRevealReserveClassName,
  hoverRevealYieldClassName,
} from "#/utils/hover-reveal-classes";
import { cn } from "#/utils/utils";
import { ConversationCardHeader } from "./conversation-card-header";
import { ConversationStatusBadges } from "./conversation-status-badges";

interface ConversationCardRowBodyProps {
  title: string;
  titlePending?: boolean;
  titleMode?: "view" | "edit";
  onTitleSave?: (title: string) => void;
  executionStatus?: ExecutionStatus | null;
  isStarting?: boolean;
  sandboxStatus?: SandboxStatus | null;
  isArchived?: boolean;
  lastUpdatedAt?: string;
  timestampLabel?: string;
  createdAt?: string;
  showPersistentPinIcon?: boolean;
  hasHoverActions?: boolean;
  contextMenuOpen?: boolean;
  hoverActions?: React.ReactNode;
}

export function ConversationCardRowBody({
  title,
  titlePending,
  titleMode = "view",
  onTitleSave = () => {},
  executionStatus,
  isStarting,
  sandboxStatus,
  isArchived,
  lastUpdatedAt,
  timestampLabel,
  createdAt,
  showPersistentPinIcon = false,
  hasHoverActions = false,
  contextMenuOpen = false,
  hoverActions,
}: ConversationCardRowBodyProps) {
  const timestampText =
    timestampLabel ??
    (lastUpdatedAt || createdAt
      ? formatTimeDelta(lastUpdatedAt ?? createdAt!)
      : null);

  return (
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
          isArchived={isArchived}
        />
        {sandboxStatus === "ERROR" && !isArchived && (
          <ConversationStatusBadges />
        )}
      </div>

      <div
        data-testid="conversation-card-trailing-slot"
        className={cn(
          "relative ml-auto pl-2 flex items-center justify-end shrink-0",
          showPersistentPinIcon
            ? "min-w-15"
            : hasHoverActions && hoverRevealReserveClassName(contextMenuOpen),
        )}
      >
        {!showPersistentPinIcon && timestampText && (
          <p
            className={cn(
              "text-xs text-muted text-right whitespace-nowrap transition-opacity -translate-x-1.5",
              hasHoverActions && hoverRevealYieldClassName(contextMenuOpen),
            )}
          >
            <time>{timestampText}</time>
          </p>
        )}

        {hoverActions}
      </div>
    </div>
  );
}
