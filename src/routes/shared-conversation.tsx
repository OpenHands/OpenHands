import React from "react";
import { Link, useParams } from "react-router";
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
import OpenHandsLogo from "#/assets/branding/openhands-logo.svg?react";
import { useInfiniteScroll } from "#/hooks/use-infinite-scroll";
import { useAllHandsState } from "#/hooks/query/use-all-hands";
import { useSendAllHandsMessage } from "#/hooks/mutation/use-send-all-hands-message";
import { AllHandsAuthorsContext } from "#/components/features/all-hands/all-hands-authors-context";
import { AllHandsViewers } from "#/components/features/all-hands/all-hands-viewers";
import { AllHandsComposer } from "#/components/features/all-hands/all-hands-composer";
import { AllHandsAuditPanel } from "#/components/features/all-hands/all-hands-audit-panel";
import {
  AllHandsPendingMessages,
  type AllHandsPendingMessage,
} from "#/components/features/all-hands/all-hands-pending-messages";
import type {
  AllHandsMessage,
  AllHandsState,
} from "#/api/cloud/all-hands-service.api";

// Events reach the cloud backend in batches, so a shorter interval shows
// nothing sooner.
const ALL_HANDS_EVENTS_REFETCH_INTERVAL_MS = 5_000;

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

interface SharedConversationPageProps {
  /**
   * Set for a conversation that an automation running as a service account
   * started. With All Hands Mode on, org members follow up on it from here.
   */
  allHands?: AllHandsState;
  /** Queues a follow-up message; given whenever `allHands` is. */
  sendAllHandsMessage?: (text: string) => Promise<AllHandsMessage>;
  isSendingAllHandsMessage?: boolean;
}

function SharedConversationPage({
  allHands,
  sendAllHandsMessage,
  isSendingAllHandsMessage = false,
}: SharedConversationPageProps) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useParams<{ conversationId: string }>();
  const active = useActiveBackend();

  const allHandsEnabled = allHands?.enabled === true;
  const allHandsMessages = allHands?.messages;
  // The text of the follow-ups sent from this page, by message id: the
  // backend keeps a message's text only while it is queued.
  const [sentTexts, setSentTexts] = React.useState<Record<string, string>>({});
  const [isAuditLogOpen, setIsAuditLogOpen] = React.useState(false);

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
  } = useSharedConversationEvents(
    conversationId,
    allHandsEnabled ? ALL_HANDS_EVENTS_REFETCH_INTERVAL_MS : undefined,
  );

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

  // Who sent each user message. Shown once members can follow up here, or
  // ever did; any other conversation renders as it always has.
  const authorOf = React.useMemo(() => {
    if (!allHandsMessages) return null;
    if (!allHandsEnabled && allHandsMessages.length === 0) return null;
    const authors = new Map(
      allHandsMessages.flatMap((message) =>
        message.event_id
          ? [[message.event_id, message.email ?? message.user_id] as const]
          : [],
      ),
    );
    const automation = t(I18nKey.WORKLOGS$AUTHOR_AUTOMATION);
    return (eventId: string) => authors.get(eventId) ?? automation;
  }, [allHandsMessages, allHandsEnabled, t]);

  // The follow-ups the conversation does not show yet.
  const pendingMessages = React.useMemo<AllHandsPendingMessage[]>(() => {
    const shownEventIds = new Set(conversationEvents.map((event) => event.id));
    return (allHandsMessages ?? []).flatMap((message) => {
      // A started message is in the conversation once its event arrives.
      if (
        message.status === "started" &&
        (!message.event_id || shownEventIds.has(message.event_id))
      ) {
        return [];
      }
      const text = message.content ?? sentTexts[message.id];
      if (!text) return [];
      return [
        {
          id: message.id,
          author: message.email ?? message.user_id,
          text,
          failed: message.status === "failed",
        },
      ];
    });
  }, [allHandsMessages, conversationEvents, sentTexts]);
  // `Messages` re-renders only when this node changes identity.
  const pendingMessagesNode = React.useMemo(
    () => <AllHandsPendingMessages messages={pendingMessages} />,
    [pendingMessages],
  );

  // Set up infinite scroll to load more events when user scrolls to bottom
  const scrollContainerRef = useInfiniteScroll({
    hasNextPage: !!hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
  });

  if (isLoading) {
    return (
      <div className="flex h-dvh items-center justify-center bg-canvas-base app-shell-safe-area">
        <LoadingSpinner size="large" />
      </div>
    );
  }

  if (error || !conversation) {
    return (
      <div className="flex h-dvh items-center justify-center bg-canvas-base app-shell-safe-area">
        <div className="text-contrast">{t(I18nKey.CONVERSATION$NOT_FOUND)}</div>
      </div>
    );
  }

  return (
    <div className="h-dvh bg-canvas-base text-contrast flex flex-col app-shell-safe-area">
      {/* Header with logo, conversation title and branch info */}
      <div className="border-b border-border-subtle p-4 flex-shrink-0">
        <div className="max-w-4xl mx-auto flex items-start gap-4">
          <Link
            to="/conversations"
            className="flex-shrink-0"
            aria-label={t(I18nKey.BRANDING$OPENHANDS_LOGO)}
          >
            <OpenHandsLogo
              width={46}
              height={30}
              className="text-contrast [&_path:not([fill=transparent])]:fill-current"
            />
          </Link>
          <div className="flex-1 min-w-0">
            <h1 className="text-xl font-medium mb-2">
              {conversation?.title ||
                t(I18nKey.CONVERSATION$SHARED_CONVERSATION)}
            </h1>
            {conversation?.selected_branch && (
              <div className="text-sm text-muted">
                {t(I18nKey.CONVERSATION$BRANCH)}: {conversation.selected_branch}
              </div>
            )}
            {conversation?.selected_repository && (
              <div className="text-sm text-muted">
                {t(I18nKey.CONVERSATION$REPOSITORY)}:{" "}
                {conversation.selected_repository}
              </div>
            )}
            {conversation?.llm_model && (
              <div className="text-sm text-muted">
                {t(I18nKey.LLM$MODEL)}: {conversation.llm_model}
              </div>
            )}
            {conversation?.created_by_user_id && (
              <div className="text-sm text-muted">
                {t(I18nKey.CONVERSATION$CREATED_BY)}:{" "}
                {active.backend.kind === "cloud" ? (
                  <SharedConversationCreator
                    userId={conversation.created_by_user_id}
                  />
                ) : (
                  conversation.created_by_user_id
                )}
              </div>
            )}
            {allHandsEnabled && allHands ? (
              <AllHandsViewers viewers={allHands.viewers} />
            ) : null}
          </div>
          {allHands?.can_view_audit ? (
            <button
              type="button"
              data-testid="all-hands-audit-toggle"
              aria-expanded={isAuditLogOpen}
              onClick={() => setIsAuditLogOpen((open) => !open)}
              className="flex-shrink-0 cursor-pointer rounded-md border border-border px-2 py-1 text-sm text-contrast hover:bg-interactive-hover"
            >
              {t(I18nKey.ALL_HANDS$AUDIT_LOG)}
            </button>
          ) : null}
        </div>
      </div>

      <div className="flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          {/* Chat panel - read-only */}
          <div
            ref={scrollContainerRef}
            className="flex-1 overflow-y-auto custom-scrollbar-always px-4 pt-4 gap-2"
          >
            <div className="max-w-4xl mx-auto p-4 pb-8 border border-border-subtle rounded">
              {renderableEvents.length > 0 ? (
                <AllHandsAuthorsContext.Provider value={authorOf}>
                  <Messages
                    messages={renderableEvents}
                    allEvents={conversationEvents}
                    pendingMessages={pendingMessagesNode}
                    readOnly
                  />
                </AllHandsAuthorsContext.Provider>
              ) : (
                <div className="flex items-center justify-center h-full">
                  <div className="text-center text-muted py-8">
                    {t(I18nKey.CONVERSATION$NO_HISTORY_AVAILABLE)}
                  </div>
                </div>
              )}
              {isFetchingNextPage && (
                <div className="flex justify-center py-4">
                  <LoadingSpinner size="small" />
                </div>
              )}
            </div>
          </div>
          {allHands &&
          sendAllHandsMessage &&
          allHands.blocked_reason !== "disabled" ? (
            <AllHandsComposer
              blockedReason={allHands.blocked_reason}
              isSending={isSendingAllHandsMessage}
              onSend={(text) =>
                sendAllHandsMessage(text).then((message) => {
                  setSentTexts((previous) => ({
                    ...previous,
                    [message.id]: text,
                  }));
                })
              }
            />
          ) : null}
        </div>
        {isAuditLogOpen && allHands?.can_view_audit && conversationId ? (
          <AllHandsAuditPanel
            conversationId={conversationId}
            onClose={() => setIsAuditLogOpen(false)}
          />
        ) : null}
      </div>
    </div>
  );
}

/** All Hands Mode is a cloud backend feature: its state is fetched only there. */
function CloudSharedConversation() {
  const { conversationId } = useParams<{ conversationId: string }>();
  const { data: allHands } = useAllHandsState(conversationId);
  const sendAllHandsMessage = useSendAllHandsMessage(conversationId);

  return (
    <SharedConversationPage
      allHands={allHands}
      sendAllHandsMessage={sendAllHandsMessage.mutateAsync}
      isSendingAllHandsMessage={sendAllHandsMessage.isPending}
    />
  );
}

export default function SharedConversation() {
  const active = useActiveBackend();
  return active.backend.kind === "cloud" ? (
    <CloudSharedConversation />
  ) : (
    <SharedConversationPage />
  );
}
