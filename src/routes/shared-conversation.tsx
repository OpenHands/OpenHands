import React from "react";
import { useParams } from "react-router";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { useSharedConversation } from "#/hooks/query/use-shared-conversation";
import { useSharedConversationEvents } from "#/hooks/query/use-shared-conversation-events";
import { useCloudOrgMember } from "#/hooks/query/use-cloud-org-member";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { Messages } from "#/components/conversation-events/chat/messages";
import { shouldRenderEvent } from "#/components/conversation-events/chat/event-content-helpers/should-render-event";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { handleEventForUI } from "#/utils/handle-event-for-ui";
import { OpenHandsEvent } from "#/types/agent-server/core";
import { useInfiniteScroll } from "#/hooks/use-infinite-scroll";
import {
  CHAT_BODY_CLASS_NAME,
  CHAT_COMPOSER_CLASS_NAME,
  CHAT_SCROLL_BOTTOM_PADDING_CLASS_NAME,
  CHAT_SCROLL_CLASS_NAME,
  CHAT_THREAD_CLASS_NAME,
} from "#/components/features/chat/chat-layout";
import { cn } from "#/utils/utils";

/**
 * Resolve the creator's email through the active cloud org, following the
 * "Automation Runs As" precedent on the automation detail page. Falls back to
 * the raw user id when the member lookup cannot resolve it (for example when
 * the conversation belongs to another org the viewer is a member of).
 */
function SharedConversationCreator({ userId }: { userId: string }) {
  const { data: creator, isFetching } = useCloudOrgMember(userId);
  if (creator?.email) return <>{creator.email}</>;
  return isFetching ? null : <>{userId}</>;
}

export default function SharedConversation() {
  const { t } = useTranslation("openhands");
  const { conversationId } = useParams<{ conversationId: string }>();
  const active = useActiveBackend();

  const {
    data: conversation,
    isLoading: isLoadingConversation,
    error: conversationError,
  } = useSharedConversation(conversationId);
  const {
    data: eventsData,
    isLoading: isLoadingEvents,
    error: eventsError,
    hasNextPage,
    fetchNextPage,
    isFetchingNextPage,
  } = useSharedConversationEvents(conversationId);

  const isLoading = isLoadingConversation || isLoadingEvents;
  const error = conversationError || eventsError;

  // Flatten all pages of events into a single array
  const conversationEvents = React.useMemo(() => {
    if (!eventsData?.pages) return [];
    return eventsData.pages.flatMap((page) => page.items);
  }, [eventsData?.pages]);

  // Reconstruct the same UI event stream used in live conversations so
  // completed tool calls render as a single action/observation unit.
  const renderableEvents = React.useMemo(
    () =>
      conversationEvents
        .reduce<OpenHandsEvent[]>(
          (uiEvents, event) => handleEventForUI(event, uiEvents),
          [],
        )
        .filter(shouldRenderEvent),
    [conversationEvents],
  );

  // Set up infinite scroll to load more events when user scrolls to bottom
  const scrollContainerRef = useInfiniteScroll({
    hasNextPage: !!hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
  });

  if (isLoading) {
    return (
      <div className="flex h-full items-center justify-center bg-canvas-base">
        <LoadingSpinner size="large" />
      </div>
    );
  }

  if (error || !conversation) {
    return (
      <div className="flex h-full items-center justify-center bg-canvas-base">
        <div className="text-contrast">{t(I18nKey.CONVERSATION$NOT_FOUND)}</div>
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-0 flex-col bg-canvas-base text-contrast">
      {/* Same header row as the live chat, holding only the title */}
      <div className="flex h-10 min-h-10 shrink-0 items-center px-3">
        <h1 className="min-w-0 truncate text-base font-normal leading-5">
          {conversation.title || t(I18nKey.CONVERSATION$SHARED_CONVERSATION)}
        </h1>
      </div>

      <div className="flex min-h-0 flex-1 justify-center overflow-hidden">
        <div className={CHAT_THREAD_CLASS_NAME}>
          <div className={CHAT_BODY_CLASS_NAME}>
            <div
              ref={scrollContainerRef}
              className={cn(
                CHAT_SCROLL_CLASS_NAME,
                CHAT_SCROLL_BOTTOM_PADDING_CLASS_NAME,
              )}
            >
              {renderableEvents.length > 0 ? (
                <Messages
                  messages={renderableEvents}
                  allEvents={conversationEvents}
                  readOnly
                />
              ) : (
                <div className="py-8 text-center text-muted">
                  {t(I18nKey.CONVERSATION$NO_HISTORY_AVAILABLE)}
                </div>
              )}
              {isFetchingNextPage && (
                <div className="flex justify-center py-4">
                  <LoadingSpinner size="small" />
                </div>
              )}
            </div>

            {/* A viewer cannot send: a read-only notice takes the place of the
                chat input, as it does for an archived conversation. */}
            <div className={CHAT_COMPOSER_CLASS_NAME}>
              <div className="mx-1 flex flex-col gap-0.5 rounded-lg border border-border-subtle bg-surface px-4 py-3">
                <p className="text-xs font-semibold text-foreground">
                  {t(I18nKey.CONVERSATION$SHARED_CONVERSATION)}
                </p>
                {conversation.selected_branch && (
                  <p className="text-xs text-muted">
                    {t(I18nKey.CONVERSATION$BRANCH)}:{" "}
                    {conversation.selected_branch}
                  </p>
                )}
                {conversation.selected_repository && (
                  <p className="text-xs text-muted">
                    {t(I18nKey.CONVERSATION$REPOSITORY)}:{" "}
                    {conversation.selected_repository}
                  </p>
                )}
                {conversation.llm_model && (
                  <p className="text-xs text-muted">
                    {t(I18nKey.LLM$MODEL)}: {conversation.llm_model}
                  </p>
                )}
                {conversation.created_by_user_id && (
                  <p className="text-xs text-muted">
                    {t(I18nKey.CONVERSATION$CREATED_BY)}:{" "}
                    {active.backend.kind === "cloud" ? (
                      <SharedConversationCreator
                        userId={conversation.created_by_user_id}
                      />
                    ) : (
                      conversation.created_by_user_id
                    )}
                  </p>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
