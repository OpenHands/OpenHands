import React from "react";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { SandboxStatus } from "#/api/conversation-service/agent-server-conversation-service.types";
import { formatTimeDelta } from "#/utils/format-time-delta";
import { cn } from "#/utils/utils";
import { ConversationCardHeader } from "./conversation-card-header";
import type { ConversationCardTitleMode } from "./conversation-card-title";

export interface ConversationRowBodyProps {
  title: string;
  titlePending?: boolean;
  titleMode?: ConversationCardTitleMode;
  onTitleSave?: (title: string) => void;
  executionStatus?: ExecutionStatus | null;
  isStarting?: boolean;
  sandboxStatus?: SandboxStatus | null;
  isArchived?: boolean;
  lastUpdatedAt?: string;
  createdAt?: string;
  timestampLabel?: string;
  /** Hide the resting timestamp when another overlay renders it (e.g. persistent pin slot). */
  showTimestamp?: boolean;
  /** Extra status badges rendered beside the title inside the flex-1 header slot. */
  headerTrailing?: React.ReactNode;
  /** Hover or context actions rendered inside the trailing slot. */
  trailingActions?: React.ReactNode;
  trailingSlotClassName?: string;
  timestampClassName?: string;
}

const NOOP = () => {};

/**
 * Shared single-line conversation row: status dot, title, and relative time.
 * Used by both the sidebar `ConversationCard` and the Factory Overview
 * `ConversationsCard` so the two row treatments cannot drift.
 */
export function ConversationRowBody({
  title,
  titlePending,
  titleMode = "view",
  onTitleSave = NOOP,
  executionStatus,
  isStarting,
  sandboxStatus,
  isArchived,
  lastUpdatedAt,
  createdAt,
  timestampLabel,
  showTimestamp = true,
  headerTrailing,
  trailingActions,
  trailingSlotClassName,
  timestampClassName,
}: ConversationRowBodyProps) {
  const timestampSource = lastUpdatedAt || createdAt;
  const formattedTimestamp =
    timestampLabel ??
    (timestampSource ? formatTimeDelta(timestampSource) : null);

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
        {headerTrailing}
      </div>

      <div
        data-testid="conversation-card-trailing-slot"
        className={cn(
          "relative ml-auto pl-2 flex items-center justify-end shrink-0",
          trailingSlotClassName,
        )}
      >
        {showTimestamp && formattedTimestamp && (
          <p
            className={cn(
              "text-xs text-muted text-right whitespace-nowrap transition-opacity",
              timestampClassName,
            )}
          >
            <time>{formattedTimestamp}</time>
          </p>
        )}
        {trailingActions}
      </div>
    </div>
  );
}
