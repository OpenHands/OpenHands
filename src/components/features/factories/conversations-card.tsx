import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { ConversationRowBody } from "#/components/features/conversation-panel/conversation-card/conversation-row-body";
import { HeadlineLoading } from "#/components/features/factories/metric-card/headline-row";
import { useRowsThatFit } from "#/components/features/factories/use-rows-that-fit";
import { useFactoryConversations } from "#/hooks/query/use-factory-conversations";
import { useBackendScopedPath } from "#/hooks/use-backend-scoped-path";
import { I18nKey } from "#/i18n/declaration";
import type { CardSize } from "#/types/factory-cards";
import { isEffectivelyArchivedConversation } from "#/utils/conversation-archive-status";
import {
  ARCHIVED_CONVERSATION_TAG_KEY,
  hasConversationTagFlag,
} from "#/utils/conversation-tag-flags";
import { parseDateAsUTC } from "#/utils/format-time-delta";

export interface ConversationsCardProps {
  conversations: readonly AppConversation[];
  size: CardSize;
  isLoading?: boolean;
  testId?: string;
}

function updatedAtMs(conversation: AppConversation): number {
  const raw = conversation.updated_at || conversation.created_at;
  if (!raw) return 0;
  const parsed = parseDateAsUTC(raw).getTime();
  return Number.isFinite(parsed) ? parsed : 0;
}

/**
 * Factory Overview card listing conversations with sidebar-style rows (status
 * dot, title, relative timestamp). Sees only `AppConversation[]` so the backing
 * transport can evolve independently of the card UI.
 */
export function ConversationsCard({
  conversations,
  size,
  isLoading = false,
  testId,
}: ConversationsCardProps) {
  const { t, i18n } = useTranslation("openhands");
  const backendScopedPath = useBackendScopedPath();

  const ordered = useMemo(
    () => [...conversations].sort((a, b) => updatedAtMs(b) - updatedAtMs(a)),
    [conversations],
  );

  const { boxRef, fit } = useRowsThatFit(ordered.length, {
    rowSelector: "li",
    enabled: size !== "small",
  });

  if (isLoading) {
    return <HeadlineLoading testId={testId} />;
  }

  if (size === "small") {
    return (
      <div
        data-testid="conversations-card-count"
        className="mt-auto flex min-w-0 flex-col gap-1"
      >
        <p data-testid={testId} className="text-3xl font-semibold text-content">
          {ordered.length.toLocaleString(i18n.language)}
        </p>
      </div>
    );
  }

  if (ordered.length === 0) {
    return (
      <div className="flex min-h-0 flex-1 items-center justify-center text-center">
        <p
          data-testid="conversations-card-empty"
          className="text-xs text-muted"
        >
          {t(I18nKey.FACTORY_CARDS$CONVERSATIONS_EMPTY)}
        </p>
      </div>
    );
  }

  const visibleRows = ordered.slice(
    0,
    fit === null ? ordered.length : Math.min(ordered.length, fit),
  );

  return (
    <div ref={boxRef} className="mt-3 min-h-0 flex-1 overflow-hidden">
      <ul data-testid="conversations-card-list" className="flex flex-col">
        {visibleRows.map((conversation) => {
          const isArchived = isEffectivelyArchivedConversation(
            conversation.sandbox_status,
            hasConversationTagFlag(
              conversation.tags,
              ARCHIVED_CONVERSATION_TAG_KEY,
            ),
          );
          return (
            <li
              key={conversation.id}
              data-testid={`conversations-card-row-${conversation.id}`}
            >
              <Link
                to={backendScopedPath(`/conversations/${conversation.id}`)}
                className="block rounded-md py-1 pl-2 pr-1 text-content transition-colors hover:bg-surface focus:outline-none focus-visible:ring-1 focus-visible:ring-focus"
              >
                <ConversationRowBody
                  title={
                    conversation.title?.trim() ||
                    t(I18nKey.CONVERSATION$UNTITLED)
                  }
                  executionStatus={conversation.execution_status}
                  sandboxStatus={conversation.sandbox_status}
                  isArchived={isArchived}
                  lastUpdatedAt={conversation.updated_at}
                  createdAt={conversation.created_at}
                />
              </Link>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

/** Factory Overview placement wrapper connecting `useFactoryConversations` to `ConversationsCard`. */
export function FactoryConversationsCard({
  factoryId,
  automationIds,
  isAutomationsLoading,
  size,
  testId,
}: {
  factoryId: string;
  automationIds: readonly string[];
  isAutomationsLoading: boolean;
  size: CardSize;
  testId?: string;
}) {
  const { conversations, isLoading } = useFactoryConversations(
    factoryId,
    null,
    { automationIds, isAutomationsLoading },
  );

  return (
    <ConversationsCard
      conversations={conversations}
      size={size}
      isLoading={isLoading}
      testId={testId}
    />
  );
}
