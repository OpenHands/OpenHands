import { useTranslation } from "react-i18next";
import { Link } from "react-router";
import { ConversationCardRowBody } from "#/components/features/conversation-panel/conversation-card/conversation-card-row-body";
import { useFactoryConversations } from "#/hooks/query/use-factory-conversations";
import { useBackendScopedPath } from "#/hooks/use-backend-scoped-path";
import { useRowsThatFit } from "#/hooks/use-rows-that-fit";
import { I18nKey } from "#/i18n/declaration";
import type { CardSize } from "#/types/factory-cards";
import { isMissingSandboxStatus } from "#/utils/conversation-archive-status";

export function FactoryConversationsCard({
  automationIds,
  isAutomationsLoading = false,
  size,
  testId,
}: {
  automationIds: readonly string[];
  isAutomationsLoading?: boolean;
  size: CardSize;
  testId?: string;
}) {
  const { t, i18n } = useTranslation("openhands");
  const backendScopedPath = useBackendScopedPath();
  const { conversations, totalCount, isLoading, isError } =
    useFactoryConversations(automationIds);

  const { boxRef, fit } = useRowsThatFit(conversations.length, {
    rowSelector: "[data-testid='factory-conversation-row']",
  });

  if (isAutomationsLoading || isLoading) {
    return (
      <p
        data-testid={testId}
        className="mt-auto text-3xl font-semibold text-content"
      >
        …
      </p>
    );
  }

  if (isError && conversations.length === 0) {
    if (size === "small") {
      return (
        <div className="mt-auto flex flex-col gap-1">
          <p
            data-testid={testId}
            className="text-3xl font-semibold text-text-dim"
          >
            {"\u2014"}
          </p>
          <p
            data-testid="factory-conversations-error"
            className="truncate text-xs text-muted"
          >
            {t(I18nKey.FACTORIES$CONVERSATIONS_ERROR)}
          </p>
        </div>
      );
    }
    return (
      <div className="flex flex-1 items-center justify-center">
        <p
          data-testid="factory-conversations-error"
          className="text-center text-xs text-muted"
        >
          {t(I18nKey.FACTORIES$CONVERSATIONS_ERROR)}
        </p>
      </div>
    );
  }

  if (size === "small") {
    return (
      <div className="mt-auto flex min-w-0 flex-col gap-1">
        <p className="flex min-w-0 items-baseline gap-2">
          <span
            data-testid={testId}
            className="shrink-0 text-3xl font-semibold text-content"
          >
            {totalCount.toLocaleString(i18n.language)}
          </span>
        </p>
        <p
          data-testid="factory-conversations-card-count"
          className="truncate text-xs text-muted"
        >
          {t(I18nKey.FACTORIES$CONVERSATIONS_COUNT, {
            total: totalCount.toLocaleString(i18n.language),
          })}
        </p>
      </div>
    );
  }

  if (conversations.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <p
          data-testid="factory-conversations-empty"
          className="text-center text-xs text-muted"
        >
          {t(I18nKey.FACTORIES$CONVERSATIONS_EMPTY)}
        </p>
      </div>
    );
  }

  const visibleConversations = conversations.slice(
    0,
    Math.min(conversations.length, fit ?? conversations.length),
  );

  return (
    <div ref={boxRef} className="mt-2 min-h-0 flex-1 overflow-hidden">
      <ul data-testid="factory-conversations-list" className="flex flex-col">
        {visibleConversations.map((conversation) => {
          const isArchived = isMissingSandboxStatus(
            conversation.sandbox_status,
          );
          return (
            <li
              key={conversation.id}
              data-testid="factory-conversation-row"
              className="pb-0.5"
            >
              <Link
                to={backendScopedPath(`/conversations/${conversation.id}`)}
                data-testid={`factory-conversation-link-${conversation.id}`}
                className="block w-full rounded-md py-1 pl-2 pr-1 transition-colors hover:bg-surface"
              >
                <ConversationCardRowBody
                  title={conversation.title ?? conversation.id}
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
