import { useSessionActivities } from "#/hooks/use-session-activities";
import { useSessionActivityStore } from "#/stores/session-activity-store";
import { ChatProgressContext } from "#/context/chat-progress-context";
import {
  CHAT_BODY_CLASS_NAME,
  CHAT_SCROLL_CLASS_NAME,
  CHAT_SCROLL_BOTTOM_PADDING_CLASS_NAME,
  CHAT_COMPOSER_CLASS_NAME,
} from "./chat-layout";
import { TaskStartupProgress } from "./task-startup-progress";
import React from "react";
import { AppearancePortal } from "#/components/shared/appearance-portal";
import { useTracking } from "#/hooks/use-tracking";
import { useTranslation } from "react-i18next";
import { convertImageToBase64 } from "#/utils/convert-image-to-base-64";
import { createChatMessage } from "#/services/chat-service";
import { BtwMessages } from "./btw-messages";
import { QueuedMessages } from "./queued-messages";
import { GoalStatusBanner } from "./goal-status-banner";
import { ModelMessages } from "./model-messages";
import { useModelStore } from "#/stores/model-store";
import { useGoalStore } from "#/stores/goal-store";
import { useMessageDeliveryStore } from "#/stores/message-delivery-store";
import { addQueuedDraft, type QueuedDraft } from "#/utils/queued-drafts";
import {
  useSendQueuedMessages,
  type QueuedDeliveryResult,
} from "#/hooks/chat/use-send-queued-messages";
import { InteractiveChatBox } from "./interactive-chat-box";
import { AgentState } from "#/types/agent-state";
import { useFilteredEvents } from "#/hooks/use-filtered-events";
import { useScrollToBottom } from "#/hooks/use-scroll-to-bottom";
import { useIsRevealingStreamedText } from "#/hooks/use-streamed-text";
import { useLoadOlderEvents } from "#/hooks/use-load-older-events";
import { useClampDragSelection } from "#/hooks/chat/use-clamp-drag-selection";
import {
  type ScrollAnchor,
  captureScrollAnchor,
  scrollAnchorOffset,
  virtualAnchorOffset,
} from "./scroll-anchor";
import { useAutoRefreshFilesOnEdit } from "#/hooks/use-auto-refresh-files-on-edit";
import { WorkspaceFilesForChatProvider } from "./chat-markdown-path-code";
import { ChatSuggestions } from "./chat-suggestions";
import { ScrollProvider } from "#/context/scroll-context";
import { useSendMessage } from "#/hooks/use-send-message";
import { useAgentState } from "#/hooks/use-agent-state";
import { useIsArchivedConversation } from "#/hooks/use-is-archived-conversation";
import { useHandleBuildPlanClick } from "#/hooks/use-handle-build-plan-click";

import { ScrollToBottomButton } from "#/components/shared/buttons/scroll-to-bottom-button";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { ChatMessagesSkeleton } from "./chat-messages-skeleton";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { useErrorMessageStore } from "#/stores/error-message-store";
import { useOptimisticUserMessageStore } from "#/stores/optimistic-user-message-store";
import { SERVER_CONNECTION_ERROR_MESSAGE } from "#/constants/server-connection-error";
import { ErrorMessageBanner } from "./error-message-banner";
import { ConnectionRecoveryNotice } from "./connection-recovery-notice";
import { SkillInstallRestartBanner } from "./skill-install-restart-banner";
import { ResolvedConversationBanner } from "./resolved-conversation-banner";
import { LlmNotConfiguredBanner } from "#/components/features/home/llm-not-configured-banner";
import { useLlmConfigured } from "#/hooks/use-llm-configured";
import { useBudgetLimitError } from "#/hooks/use-budget-limit-error";
import { useAcpReauthAction } from "#/hooks/use-acp-reauth-action";
import {
  Messages,
  type MessagesHandle,
} from "#/components/conversation-events/chat/messages";
import { PendingUserMessages } from "./pending-user-messages";
import { useUnifiedUploadFiles } from "#/hooks/mutation/use-unified-upload-files";
import { useResumeConversation } from "#/hooks/mutation/use-resume-conversation";
import { validateFiles } from "#/utils/file-validation";
import { useConversationStore } from "#/stores/conversation-store";
import ConfirmationModeEnabled from "./confirmation-mode-enabled";
import { useTaskPolling } from "#/hooks/query/use-task-polling";
import { matchesPendingConversationId } from "#/utils/pending-task-message-link";
import { useConversationWebSocket } from "#/contexts/conversation-websocket-context";
import ChatStatusIndicator from "./chat-status-indicator";
import { getStatusColor, getStatusText, cn } from "#/utils/utils";
import { useNewConversationCommand } from "#/hooks/mutation/use-new-conversation-command";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import {
  getConversationDraftRevision,
  setConversationState,
} from "#/utils/conversation-local-storage";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { I18nKey } from "#/i18n/declaration";
import { hasConversationStarted } from "./components/resolve-picker-kind";
import { ComposerDockedProvider } from "#/context/composer-docked-context";
import { isContentEmpty } from "./utils/chat-input.utils";

// Ctrl/Cmd+Enter in a text field that holds text belongs to that field (the
// composer sends it); an empty field or any other target builds the plan.
function isTextFieldWithText(target: EventTarget | null): boolean {
  if (
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement
  ) {
    return target.value.trim() !== "";
  }
  if (target instanceof HTMLElement) {
    const editable = target.closest<HTMLDivElement>("[contenteditable='true']");
    return editable !== null && !isContentEmpty(editable);
  }
  return false;
}

export function ChatInterface({
  showGitControlBar = true,
  showEmptyStateSuggestions = true,
  composerDockTarget = null,
  onDockedComposerSubmit,
  minimalComposer = false,
  composerPlaceholder,
}: {
  showGitControlBar?: boolean;
  showEmptyStateSuggestions?: boolean;
  composerDockTarget?: HTMLElement | null;
  onDockedComposerSubmit?: () => void;
  minimalComposer?: boolean;
  composerPlaceholder?: string;
} = {}) {
  useAutoRefreshFilesOnEdit();
  const composerInputRef = React.useRef<HTMLDivElement>(null);

  const { trackInitialQuerySubmitted, trackUserMessageSent } = useTracking();
  const { setMessageToSend, conversationMode, planContent } =
    useConversationStore();
  const {
    errorMessage,
    errorType,
    errorCode,
    errorClassification,
    removeErrorMessage,
    setErrorMessage,
  } = useErrorMessageStore();
  const budgetLimitError = useBudgetLimitError(errorMessage);
  const acpReauth = useAcpReauthAction(errorCode);
  const { isTask, taskStatus, taskDetail } = useTaskPolling();
  // Hide empty-state chrome for the entire `/conversations/task-{uuid}` route,
  // including the brief READY window before redirect completes.
  const isProvisioningTask = isTask;
  const conversationWebSocket = useConversationWebSocket();
  const { send } = useSendMessage();
  const {
    renderableEvents,
    allConversationEvents,
    totalEvents,
    hasSubstantiveAgentActions,
    userEventsExist,
  } = useFilteredEvents();
  const enqueuePendingMessage = useOptimisticUserMessageStore(
    (state) => state.enqueuePendingMessage,
  );
  const markPendingMessageError = useOptimisticUserMessageStore(
    (state) => state.markPendingMessageError,
  );
  const removePendingMessage = useOptimisticUserMessageStore(
    (state) => state.removePendingMessage,
  );
  const pendingMessages = useOptimisticUserMessageStore(
    (state) => state.pendingMessages,
  );
  const { t } = useTranslation("openhands");
  const scrollRef = React.useRef<HTMLDivElement>(null);
  useClampDragSelection(scrollRef);
  // The message list virtualizes against this element, so it needs the DOM
  // node itself (a ref owned here would never re-render `Messages` once
  // populated). The callback is stable so React attaches it once per mount
  // instead of detaching and re-attaching it on every render.
  const [scrollElement, setScrollElement] =
    React.useState<HTMLDivElement | null>(null);
  const setScrollNode = React.useCallback((node: HTMLDivElement | null) => {
    scrollRef.current = node;
    setScrollElement(node);
  }, []);
  // The list's imperative handle: the "load older" anchor restore uses it to
  // drop a scroll correction still buffered from the prepended rows'
  // measurement, which would otherwise apply the same shift a second time.
  const messagesRef = React.useRef<MessagesHandle>(null);
  // A streamed reply grows inside one event as it is revealed, so follow it
  // frame by frame while it does.
  const isRevealingStreamedText = useIsRevealingStreamedText();
  const {
    scrollDomToBottom,
    onChatBodyScroll,
    hitBottom,
    autoScroll,
    setAutoScroll,
    setHitBottom,
  } = useScrollToBottom(scrollRef, isRevealingStreamedText);
  const {
    mutate: newConversationCommand,
    isPending: isNewConversationPending,
  } = useNewConversationCommand();

  const { curAgentState } = useAgentState();
  const { curAgentState: recoveryAgentState } = useAgentState(
    conversationWebSocket?.recoveryConversationId,
  );
  const { handleBuildPlanClick } = useHandleBuildPlanClick();

  // Cloud conversations whose sandbox is MISSING or ERROR are read-only:
  // the sandbox is gone and cannot be resumed, so we hide the chat input
  // and show an explanatory banner. For local backends sandbox_status is
  // always null, so this is effectively a no-op for non-cloud use.
  const { data: activeConversation } = useActiveConversation();
  const sandboxStatus = activeConversation?.sandbox_status ?? null;
  const isArchivedConversation = useIsArchivedConversation();

  // Block sending in a resumed conversation that has no usable LLM, and show
  // the same setup banner as the home screen so the dead end is explained.
  const { isConfigured: isLlmConfigured, isLoading: isLlmConfigLoading } =
    useLlmConfigured();
  const llmBlocked = !isLlmConfigLoading && !isLlmConfigured;

  // Disable Build button while agent is running (streaming)
  const isAgentRunning =
    curAgentState === AgentState.RUNNING ||
    curAgentState === AgentState.LOADING;

  // Global keyboard shortcut for Build button (Cmd+Enter / Ctrl+Enter)
  // This is placed here instead of PlanPreview to avoid duplicate listeners
  // when multiple PlanPreview components exist in the chat.
  // Gated on the same conditions as the Build button
  // (ConversationPlannerBuildBar's `isBuildDisabled`) so it cannot fire
  // outside the plan flow. While an action awaits confirmation the same keys
  // confirm it, so the build shortcut stands aside.
  React.useEffect(() => {
    if (
      isAgentRunning ||
      curAgentState === AgentState.AWAITING_USER_CONFIRMATION ||
      conversationMode !== "plan" ||
      !planContent
    ) {
      return undefined;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      // Check for Cmd+Enter (Mac) or Ctrl+Enter (Windows/Linux)
      if (
        (event.metaKey || event.ctrlKey) &&
        event.key === "Enter" &&
        !isTextFieldWithText(event.target)
      ) {
        event.preventDefault();
        event.stopPropagation();
        handleBuildPlanClick(event);
        scrollDomToBottom();
      }
    };

    // Capture phase, so this runs before React's own `document` listeners
    // hand the key to the focused composer: the re-render its handler commits
    // between listeners re-subscribes this effect, and the browser skips a
    // listener removed or added mid-dispatch.
    document.addEventListener("keydown", handleKeyDown, true);

    return () => {
      document.removeEventListener("keydown", handleKeyDown, true);
    };
  }, [
    isAgentRunning,
    curAgentState,
    conversationMode,
    planContent,
    handleBuildPlanClick,
    scrollDomToBottom,
  ]);

  const { conversationId } = useOptionalConversationId();

  // The live goal banner renders in the scroll stream but advances via store
  // updates (in-progress goal events are filtered out of `renderableEvents`),
  // so the bottom-following effect would not react to it. This key changes as
  // an active loop appears and advances each round; feeding it into that effect
  // keeps the banner in view when the user is pinned to the bottom.
  const activeGoalScrollKey = useGoalStore((s) => {
    const goal = conversationId
      ? s.statusByConversation[conversationId]
      : undefined;
    return goal?.active ? `${goal.iteration}:${goal.status}` : null;
  });
  const { mutateAsync: uploadFiles } = useUnifiedUploadFiles();
  const resumeConversationMutation = useResumeConversation();

  const handleRetryTurn = React.useCallback(() => {
    if (!conversationId) return;
    resumeConversationMutation.mutate(
      { conversationId },
      {
        onSuccess: () => {
          removeErrorMessage();
        },
      },
    );
  }, [conversationId, removeErrorMessage, resumeConversationMutation]);

  // Lazy "scroll up to load older events" backfill. Initial REST fetch only
  // returns the most recent page; this hook paginates older events into the
  // store on demand so the chat doesn't load (potentially) thousands of
  // events on first render.
  const {
    isLoading: isLoadingOlderEvents,
    hasMore: hasMoreOlderEvents,
    loadOlder,
  } = useLoadOlderEvents(conversationId);

  // Trigger `loadOlder` and preserve the visual scroll position once the
  // older page is merged in (otherwise prepending events would jump the
  // chat far down). We fire from three places to cover the cases the
  // browser's scroll event misses:
  //
  //   - `onScroll`: normal "user scrolled near the top" path.
  //   - `onWheel`:  user is already pinned at scrollTop=0 and tries to
  //                 wheel further up — no scroll event fires past 0.
  //   - effect:     content is shorter than the viewport (no scrollbar
  //                 at all), so the user has nothing to scroll. Re-runs
  //                 as more pages arrive until there's overflow or the
  //                 server runs out of older events.
  const SCROLL_TOP_THRESHOLD_PX = 80;
  // Frames the "load older" restore may spend scrolling to an anchored row that
  // is outside the virtual window before giving up (see `restoreScrollAnchor`).
  const MAX_ANCHOR_RESTORE_ATTEMPTS = 3;
  const preserveScrollPosition = React.useRef<{
    scrollHeight: number;
    scrollTop: number;
  } | null>(null);
  // Row anchor captured with the height delta. The height delta is exact only
  // while the list is plain; once it virtualizes, the prepended rows are still
  // at the estimate in the commit that applies it, so the reader lands off by
  // the rows' (measured - estimate) sum. A second pass puts the anchored row
  // back once the rows have settled (see the effect below).
  const preserveScrollAnchor = React.useRef<ScrollAnchor | null>(null);
  // The oldest event id when a load started. The older page is known to have
  // landed once this changes; an event arriving mid-fetch leaves it untouched,
  // so the restore is not run (and its anchor not cleared) against the position
  // captured before the page, which would leave the page with no second pass.
  const oldestEventIdRef = React.useRef<string | undefined>(undefined);
  oldestEventIdRef.current = allConversationEvents[0]?.id;
  const oldestEventIdAtLoadRef = React.useRef<string | undefined>(undefined);
  // A follow-up frame of the restore below, scheduled when the anchored row was
  // outside the virtual window. Cancelled when a new load starts, on a
  // conversation switch and on unmount.
  const anchorRetryFrameRef = React.useRef<number | null>(null);
  const cancelAnchorRetry = React.useCallback(() => {
    if (anchorRetryFrameRef.current === null) return;
    cancelAnimationFrame(anchorRetryFrameRef.current);
    anchorRetryFrameRef.current = null;
  }, []);
  const restoreScrollAnchor = React.useCallback(() => {
    const anchor = preserveScrollAnchor.current;
    const element = scrollRef.current;
    preserveScrollAnchor.current = null;
    if (!anchor || !element) return;
    const run = (attempt: number) => {
      anchorRetryFrameRef.current = null;
      const next = scrollAnchorOffset(element, anchor);
      if (next !== null) {
        element.scrollTop = next;
        // The anchor restore already accounts for the prepended rows' real
        // heights. A correction still buffered from measuring those same rows
        // describes the very shift just undone, so applying it on the next
        // frame would move the reader a second time. The restore is
        // authoritative.
        messagesRef.current?.clearPendingScrollCorrection();
        return;
      }
      // No candidate is mounted: the prepended rows came out taller than the
      // estimate by more than the window, pushing the anchored row out of it.
      // Scroll to where the virtualizer places the row, which mounts it, and
      // restore it exactly from the DOM on the next frame.
      if (attempt >= MAX_ANCHOR_RESTORE_ATTEMPTS) return;
      const virtualNext = virtualAnchorOffset(
        anchor,
        (key) => messagesRef.current?.getRowScrollStart(key) ?? null,
      );
      if (virtualNext === null) return;
      element.scrollTop = virtualNext;
      messagesRef.current?.clearPendingScrollCorrection();
      anchorRetryFrameRef.current = requestAnimationFrame(() =>
        run(attempt + 1),
      );
    };
    run(0);
  }, []);

  React.useEffect(() => {
    // A pending history load may be discarded during a conversation switch.
    // Do not let the previous conversation's saved scroll geometry affect the
    // next conversation's scroll restoration.
    preserveScrollPosition.current = null;
    preserveScrollAnchor.current = null;
    cancelAnchorRetry();
  }, [conversationId, cancelAnchorRetry]);
  React.useEffect(() => cancelAnchorRetry, [cancelAnchorRetry]);

  const maybeLoadOlder = React.useCallback(
    (target: HTMLElement) => {
      if (isProvisioningTask || isLoadingOlderEvents || !hasMoreOlderEvents) {
        return;
      }

      const atTop = target.scrollTop <= SCROLL_TOP_THRESHOLD_PX;
      const noOverflow =
        target.scrollHeight <= target.clientHeight + SCROLL_TOP_THRESHOLD_PX;
      if (!atTop && !noOverflow) return;

      preserveScrollPosition.current = {
        scrollHeight: target.scrollHeight,
        scrollTop: target.scrollTop,
      };
      // Captured for both list shapes: the plain path restores from the height
      // delta, the virtualized path also uses it for the settling second pass.
      cancelAnchorRetry();
      preserveScrollAnchor.current = captureScrollAnchor(target);
      oldestEventIdAtLoadRef.current = oldestEventIdRef.current;
      loadOlder().catch((error) => {
        preserveScrollPosition.current = null;
        preserveScrollAnchor.current = null;
        const message =
          error instanceof Error && error.message
            ? error.message
            : t(I18nKey.ERROR$GENERIC);
        setErrorMessage(message);
      });
    },
    [
      cancelAnchorRetry,
      hasMoreOlderEvents,
      isLoadingOlderEvents,
      isProvisioningTask,
      loadOlder,
      setErrorMessage,
      t,
    ],
  );

  const handleWheelForPagination = React.useCallback(
    (e: React.WheelEvent<HTMLDivElement>) => {
      // Browsers don't dispatch a scroll event when scrollTop is already
      // 0 and the user wheels upward, so onScroll alone misses this case.
      if (e.deltaY < 0 && e.currentTarget.scrollTop <= 0) {
        maybeLoadOlder(e.currentTarget);
      }
    },
    [maybeLoadOlder],
  );

  const hasPendingUserMessages = React.useMemo(
    () =>
      conversationId
        ? pendingMessages.some((message) =>
            matchesPendingConversationId(
              conversationId,
              message.conversationId,
            ),
          )
        : false,
    [pendingMessages, conversationId],
  );

  const { key: sessionKey, sessions } = useSessionActivities(conversationId);
  const session = sessions.at(-1);
  const isSessionStarting =
    session?.phase === "pending" || session?.phase === "connecting";
  // An open socket can still be replaying saved messages after a failed REST
  // preload. Every tab must wait for replay completion before declaring the
  // chat empty, including tabs without a local session activity group.
  const sessionHistoryKnown =
    conversationWebSocket === null ||
    (!isSessionStarting &&
      conversationWebSocket.connectionState === "OPEN" &&
      conversationWebSocket.isHistoryReady &&
      !conversationWebSocket.isLoadingHistory);
  const hasSendingMessages = pendingMessages.some(
    (message) =>
      message.status === "sending" &&
      conversationId &&
      matchesPendingConversationId(conversationId, message.conversationId),
  );
  React.useLayoutEffect(() => {
    if (
      session?.phase === "connecting" &&
      conversationWebSocket?.connectionState === "OPEN" &&
      !hasSendingMessages
    ) {
      useSessionActivityStore.getState().complete(sessionKey, session.id);
    }
  }, [
    sessionKey,
    session?.id,
    session?.phase,
    conversationWebSocket?.connectionState,
    hasSendingMessages,
  ]);

  let pendingMessageLabel: string | undefined;
  if (activeConversation?.id === conversationId) {
    if (sandboxStatus === "PAUSED" || sandboxStatus === "STARTING") {
      pendingMessageLabel = t(I18nKey.CHAT_INTERFACE$RESUMING_SANDBOX);
    } else if (
      sandboxStatus === "RUNNING" &&
      conversationWebSocket &&
      conversationWebSocket.connectionState !== "OPEN"
    ) {
      pendingMessageLabel = t(I18nKey.CHAT_INTERFACE$CONNECTING);
    }
  }
  const hideConnectionError =
    pendingMessageLabel !== undefined &&
    errorType === "connection" &&
    !errorCode &&
    errorMessage === SERVER_CONNECTION_ERROR_MESSAGE &&
    pendingMessages.some(
      (message) =>
        message.conversationId === conversationId &&
        message.status === "sending",
    );

  const hasModelEntries = useModelStore((s) =>
    conversationId
      ? (s.entriesByConversation[conversationId]?.length ?? 0) > 0
      : false,
  );
  const hasStartedConversation = hasConversationStarted({
    isLoadingHistory: conversationWebSocket?.isLoadingHistory === true,
    hasUserEvents: userEventsExist,
    hasPendingUserMessages,
    hasSubstantiveAgentActions,
    hasModelEntries,
  });

  // Show V1 messages immediately if events exist in store (e.g., remount),
  // if the user already has a locally-tracked pending bubble (home-page cloud
  // submit while history/WS catch up), or once loading completes. This
  // replaces the old transition-observation pattern (useState + useEffect
  // watching loading→loaded) which always showed skeleton on remount because
  // local state initialized to false.
  const showConversationMessages =
    allConversationEvents.length > 0 ||
    hasPendingUserMessages ||
    !conversationWebSocket?.isLoadingHistory;

  const isReturningToConversation = !!conversationId;
  // Only show loading skeleton when genuinely loading AND no events in store yet.
  // If events exist (e.g., remount after data was already fetched), skip skeleton.
  const isHistoryLoading = !showConversationMessages;
  const isChatLoading = isHistoryLoading && !isTask;

  const handleSendMessage = async (
    content: string,
    originalImages: File[],
    originalFiles: File[],
  ) => {
    // Read before the first await: the composer clears it right after submit.
    const { queueNext } = useMessageDeliveryStore.getState();
    // Handle /new command for V1 conversations
    if (content.trim() === "/new") {
      if (!conversationId) {
        displayErrorToast(t(I18nKey.CONVERSATION$CLEAR_NO_ID));
        return;
      }
      // The command never reaches the agent, so no echo clears its saved
      // draft; clear it here so the cleared composer stays empty.
      setConversationState(conversationId, { draftMessage: null });
      if (totalEvents === 0) {
        displayErrorToast(t(I18nKey.CONVERSATION$CLEAR_EMPTY));
        return;
      }
      if (isNewConversationPending) {
        return;
      }
      newConversationCommand();
      return;
    }

    // Capture before attachment conversion/upload can yield to a new edit.
    const draftRevision = conversationId
      ? getConversationDraftRevision(conversationId)
      : undefined;

    // Create mutable copies of the arrays
    const images = [...originalImages];
    const files = [...originalFiles];
    if (totalEvents === 0) {
      trackInitialQuerySubmitted({
        entryPoint: "direct",
        queryCharacterLength: content.length,
      });
    } else {
      trackUserMessageSent({
        sessionMessageCount: totalEvents,
        currentMessageLength: content.length,
      });
    }

    // Validate file sizes before any processing
    const allFiles = [...images, ...files];
    const validation = validateFiles(allFiles);

    if (!validation.isValid) {
      displayErrorToast(`Error: ${validation.errorMessage}`);
      return; // Stop processing if validation fails
    }

    const promises = images.map((image) => convertImageToBase64(image));
    const imageUrls = await Promise.all(promises);

    const { skipped_files: skippedFiles, uploaded_files: uploadedFiles } =
      files.length > 0
        ? await uploadFiles({ conversationId: conversationId!, files })
        : { skipped_files: [], uploaded_files: [] };

    if (skippedFiles.length && errorCode === STARTUP_UPLOAD_ERROR_CODE) {
      const composer = useConversationStore.getState();
      composer.addImages(originalImages);
      composer.addFiles(originalFiles);
      composer.setMessageToSend(content, "conversation");
      return;
    }
    skippedFiles.forEach((f) => displayErrorToast(f.reason));

    const filePrompt = `${t(I18nKey.CHAT_INTERFACE$AUGMENTED_PROMPT_FILES_TITLE)}: ${uploadedFiles.join("\n\n")}`;
    const prompt =
      uploadedFiles.length > 0 ? `${content}\n\n${filePrompt}` : content;

    if (queueNext && isAgentRunning && conversationId) {
      // Held in this browser until the agent finishes its turn; the queue
      // above the composer shows it, and useSendQueuedMessages sends it.
      const queued = addQueuedDraft(conversationId, {
        text: content,
        prompt,
        imageUrls,
        fileUrls: uploadedFiles,
      });
      if (!queued) {
        // Not stored: give the message back to the composer.
        const composer = useConversationStore.getState();
        composer.addImages(originalImages);
        composer.addFiles(originalFiles);
        composer.setMessageToSend(content, "conversation");
        displayErrorToast(t(I18nKey.CHAT_INTERFACE$QUEUE_SAVE_FAILED));
        return;
      }
      // Uploads may have taken a while: clear the composer and its saved
      // draft only if they still hold what was submitted, not a newer draft.
      if (getConversationDraftRevision(conversationId) === draftRevision) {
        setConversationState(
          conversationId,
          { draftMessage: null },
          draftRevision ?? undefined,
        );
        setMessageToSend("");
      }
      return;
    }

    await deliverMessage({
      text: content,
      prompt,
      imageUrls,
      fileUrls: uploadedFiles,
      draftRevision,
    });
  };

  /**
   * Send a prepared message: a "sending" bubble at once, then the request.
   * Used for messages sent now and for queued ones whose turn has come. A
   * queued one leaves the composer alone (the user may be typing) and, when
   * the request fails, drops its bubble: the queue keeps it and shows why.
   */
  const deliverMessage = async ({
    text,
    prompt,
    imageUrls,
    fileUrls,
    draftRevision,
    fromQueue = false,
  }: {
    text: string;
    prompt: string;
    imageUrls: string[];
    fileUrls: string[];
    draftRevision?: string | null;
    fromQueue?: boolean;
  }): Promise<QueuedDeliveryResult> => {
    const timestamp = new Date().toISOString();
    // Enqueue the message into the local pending queue with status "sending"
    // so the user immediately sees it in the chat with a faded treatment. The
    // entry is removed when the WebSocket echoes back the corresponding
    // `UserMessageEvent`. If the API call to send the message fails, the entry
    // is flipped to "error" with a retry link.
    const pendingId = enqueuePendingMessage({
      conversationId: conversationId!,
      // `text` is what the user sees in the bubble; `content` is what we
      // actually hand to the server (the prompt may include an appended
      // "Files uploaded: …" block) and is what the echo will be matched
      // against. They're different when there are file attachments.
      text,
      content: prompt,
      draftRevision,
      imageUrls,
      fileUrls,
      timestamp,
    });
    // Submitting a new prompt should always pull the chat back to the
    // latest message even if the user had scrolled up. This also re-arms
    // autoScroll so the streamed agent reply auto-follows.
    scrollDomToBottom();
    if (!fromQueue) setMessageToSend("");

    try {
      const result = await send(
        createChatMessage(prompt, imageUrls, fileUrls, timestamp),
      );
      const errors = useErrorMessageStore.getState();
      if (errors.errorCode === STARTUP_UPLOAD_ERROR_CODE)
        errors.removeErrorMessage();
      return { ok: true, held: result.queued };
    } catch (sendError) {
      const sendErrorMessage =
        sendError instanceof Error
          ? sendError.message
          : t(I18nKey.CHAT_INTERFACE$FAILED_TO_SEND_MESSAGE);
      if (fromQueue) removePendingMessage(pendingId);
      else markPendingMessageError(pendingId, sendErrorMessage);
      return { ok: false, error: sendErrorMessage };
    }
  };

  const deliverQueuedDraft = (draft: QueuedDraft) =>
    deliverMessage({ ...draft, fromQueue: true });

  useSendQueuedMessages(conversationId, deliverQueuedDraft);

  // Auto-scroll to bottom when new messages arrive — but only if the user is
  // already pinned to the bottom. Scrolling up to load older events also
  // grows `renderableEvents`, and we don't want to yank the user back to the
  // bottom in that case.
  React.useEffect(() => {
    // If a "load older" was just triggered, restore the scroll position so
    // the conversation appears to extend upward instead of jumping. Gate on the
    // older page having landed (the oldest id changed): an event arriving during
    // the fetch must not consume the restore against the pre-page position, or
    // the page then lands with nothing left to run the second pass.
    if (
      preserveScrollPosition.current &&
      scrollRef.current &&
      oldestEventIdRef.current !== oldestEventIdAtLoadRef.current
    ) {
      const { scrollHeight: prevHeight, scrollTop: prevTop } =
        preserveScrollPosition.current;
      const dom = scrollRef.current;
      const delta = dom.scrollHeight - prevHeight;
      if (delta > 0) {
        dom.scrollTop = prevTop + delta;
      }
      preserveScrollPosition.current = null;
      return;
    }

    if (autoScroll) {
      scrollDomToBottom();
    }
    // Note: We intentionally exclude autoScroll from deps because we only want
    // to scroll when message content changes, not when autoScroll state changes.
  }, [
    renderableEvents.length,
    hasPendingUserMessages,
    activeGoalScrollKey,
    scrollDomToBottom,
  ]);

  // Second pass for the "load older" restore above. The height delta it applies
  // is exact only while the list is plain; once it virtualizes the prepended
  // rows are still at the estimate in that commit, so the reader lands off by
  // their (measured - estimate) sum. Once the prepended rows have reported
  // their sizes (the virtualizer's total height settles), put the anchored row
  // back at its recorded offset. Gated on the older page having landed, and
  // `restoreScrollAnchor` clears the anchor on the first run, so this fires once
  // per load. The anchor is captured for both list shapes, but the plain path
  // already restored from the height delta and holds no drift, so re-applying it
  // is a no-op.
  React.useLayoutEffect(() => {
    if (!preserveScrollAnchor.current) return;
    if (oldestEventIdRef.current === oldestEventIdAtLoadRef.current) return;
    const id = requestAnimationFrame(restoreScrollAnchor);
    return () => cancelAnimationFrame(id);
  }, [renderableEvents.length, hasPendingUserMessages, restoreScrollAnchor]);

  // Auto-load older events when the chat content doesn't overflow the
  // scroll area (no scrollbar to drag, no wheel events past 0). We
  // re-run only when the rendered list grows or `hasMore` flips, NOT
  // when `maybeLoadOlder` re-creates: the underlying hook's `loadOlder`
  // ref changes whenever its internal `isLoading` toggles, so depending
  // on `maybeLoadOlder` would re-fire the effect on every failed page
  // and tight-loop until the server recovered. Driving off
  // `renderableEvents.length` instead means a successful page (events
  // grow) chains the next request, while a failed page (events
  // unchanged) waits for the user to retry.
  const maybeLoadOlderRef = React.useRef(maybeLoadOlder);
  React.useEffect(() => {
    maybeLoadOlderRef.current = maybeLoadOlder;
  });
  React.useEffect(() => {
    const target = scrollRef.current;
    if (!target || allConversationEvents.length === 0) return;
    // Initial scrolling is scheduled for the next frame, so scrollTop may still be zero.
    if (target.scrollHeight > target.clientHeight + SCROLL_TOP_THRESHOLD_PX)
      return;
    maybeLoadOlderRef.current(target);
  }, [
    allConversationEvents.length,
    renderableEvents.length,
    hasMoreOlderEvents,
  ]);

  // Create a ScrollProvider with the scroll hook values
  const scrollProviderValue = {
    scrollRef,
    autoScroll,
    setAutoScroll,
    scrollDomToBottom,
    hitBottom,
    setHitBottom,
    onChatBodyScroll,
  };

  // Get server status indicator props
  const isStartingStatus =
    curAgentState === AgentState.LOADING || curAgentState === AgentState.INIT;
  const isStopStatus = curAgentState === AgentState.STOPPED;
  const isPausing = curAgentState === AgentState.PAUSED;
  const serverStatusColor = getStatusColor({
    isPausing,
    isTask,
    taskStatus,
    isStartingStatus,
    isStopStatus,
    curAgentState,
  });
  const serverStatusText = getStatusText({
    isPausing,
    isTask,
    taskStatus,
    taskDetail,
    isStartingStatus,
    isStopStatus,
    curAgentState,
    errorMessage,
    t,
  });

  const pendingUserMessages = React.useMemo(
    () => (
      <PendingUserMessages
        pendingLabel={pendingMessageLabel}
        showPendingStatus={!isSessionStarting}
      />
    ),
    [pendingMessageLabel, isSessionStarting],
  );
  const isComposerDocked = Boolean(composerDockTarget);
  const isMinimalComposer = isComposerDocked || minimalComposer;
  const composer = (
    <ChatProgressContext.Provider
      value={
        isTask || hasPendingUserMessages || curAgentState === AgentState.RUNNING
      }
    >
      <ComposerDockedProvider
        enabled={isComposerDocked}
        minimal={isMinimalComposer}
      >
        <InteractiveChatBox
          inputRef={composerInputRef}
          onSubmit={(content, images, files) => {
            if (isComposerDocked) onDockedComposerSubmit?.();
            return handleSendMessage(content, images, files);
          }}
          disabled={isTask || isNewConversationPending || llmBlocked}
          hasStartedConversation={hasStartedConversation}
          showGitControlBar={showGitControlBar}
          placeholder={
            isMinimalComposer
              ? t(I18nKey.AUTOMATION_SETUP$DOCKED_COMPOSER_PLACEHOLDER)
              : composerPlaceholder
          }
        />
      </ComposerDockedProvider>
    </ChatProgressContext.Provider>
  );
  const dockedOrInlineComposer = composerDockTarget ? (
    <AppearancePortal container={composerDockTarget}>
      {composer}
    </AppearancePortal>
  ) : (
    composer
  );

  return (
    <WorkspaceFilesForChatProvider>
      <ScrollProvider value={scrollProviderValue}>
        <div className={CHAT_BODY_CLASS_NAME} data-testid="chat-interface">
          {sessionHistoryKnown &&
            !hasSubstantiveAgentActions &&
            !hasPendingUserMessages &&
            !userEventsExist &&
            !hasModelEntries &&
            !isChatLoading &&
            !isProvisioningTask &&
            totalEvents === 0 &&
            !isArchivedConversation &&
            // With no usable LLM the suggestions can't be acted on (the input is
            // disabled). Their chips would also
            // sit over the LlmNotConfiguredBanner below and swallow clicks on its
            // setup button — so hide them and let the banner be the lone CTA.
            !llmBlocked &&
            showEmptyStateSuggestions && (
              <ChatSuggestions
                onSuggestionsClick={(message) => setMessageToSend(message)}
              />
            )}
          {/* Note: We only hide chat suggestions when there's a user message */}

          <div
            ref={setScrollNode}
            data-testid="chat-scroll-container"
            onScroll={(e) => {
              onChatBodyScroll(e.currentTarget);
              maybeLoadOlder(e.currentTarget);
            }}
            onWheel={handleWheelForPagination}
            className={cn(
              CHAT_SCROLL_CLASS_NAME,
              CHAT_SCROLL_BOTTOM_PADDING_CLASS_NAME,
            )}
          >
            {isChatLoading && isReturningToConversation && (
              <ChatMessagesSkeleton />
            )}

            {isChatLoading && !isReturningToConversation && (
              <div
                className="flex justify-center"
                data-testid="loading-spinner"
              >
                <LoadingSpinner size="small" />
              </div>
            )}

            {isLoadingOlderEvents && (
              <div
                className="flex items-center justify-center gap-2 py-3 text-sm text-text-tertiary"
                data-testid="loading-older-events"
              >
                <LoadingSpinner size="small" />
                <span>{t(I18nKey.CHAT_INTERFACE$FETCHING_OLDER_MESSAGES)}</span>
              </div>
            )}

            {/*
             * Render whenever there's anything to display. Previously this
             * was gated on `conversationUserEventsExist`, but with the lazy
             * "50 most recent" REST fetch the initial window may not include
             * any `source: "user"` events (long agent runs between user
             * turns). That left the chat blank, leaving the user nothing to
             * scroll — which is why "scroll up to load older" appeared
             * broken. The empty-state ChatSuggestions block above still
             * keeps its own gate (`!userEventsExist && !hasSubstantiveAgentActions`)
             * so brand-new conversations show suggestions, not an empty chat.
             */}
            {/* /model entries created before any event is rendered are
              anchored to `null` and live above the message list. */}
            <ModelMessages
              conversationId={conversationId}
              anchorEventId={null}
            />

            {!isTask && showConversationMessages && (
              <Messages
                ref={messagesRef}
                hasOlderEvents={hasMoreOlderEvents}
                messages={renderableEvents}
                allEvents={allConversationEvents}
                pendingMessages={pendingUserMessages}
                pendingSessionId={isSessionStarting ? session?.id : undefined}
                scrollParent={scrollElement}
              />
            )}
            {isTask && (
              <>
                {pendingUserMessages}
                <TaskStartupProgress />
              </>
            )}

            {/* Goal-loop status sits at the end of the message flow — above the
              composer and its typing indicator — so progress stays in view. */}
            <GoalStatusBanner conversationId={conversationId} />
          </div>

          <div className={CHAT_COMPOSER_CLASS_NAME}>
            <SkillInstallRestartBanner conversationId={conversationId} />
            <BtwMessages conversationId={conversationId} />
            {!isArchivedConversation && (
              <QueuedMessages
                conversationId={conversationId}
                inputRef={composerInputRef}
                onSendNow={deliverQueuedDraft}
              />
            )}
            {recoveryAgentState === AgentState.RUNNING &&
              !errorMessage &&
              !isArchivedConversation &&
              !(pendingMessageLabel && hasPendingUserMessages) &&
              conversationWebSocket && (
                <ConnectionRecoveryNotice
                  state={conversationWebSocket.recoveryState}
                  onRetry={conversationWebSocket.reconnect}
                />
              )}
            {errorMessage && !hideConnectionError && (
              <ErrorMessageBanner
                message={
                  budgetLimitError?.message ??
                  (acpReauth.hint
                    ? `${errorMessage}\n${acpReauth.hint}`
                    : errorMessage)
                }
                link={budgetLimitError?.link ?? acpReauth.link}
                code={errorCode}
                classification={errorClassification}
                onDismiss={removeErrorMessage}
                onRetry={
                  errorMessage === SERVER_CONNECTION_ERROR_MESSAGE
                    ? () => conversationWebSocket?.reconnect()
                    : !isArchivedConversation &&
                        (errorClassification
                          ? errorClassification.retryable === true ||
                            errorClassification.user_action === "retry"
                          : !isAcpAuthErrorCode(errorCode)) &&
                        (curAgentState === AgentState.ERROR ||
                          curAgentState === AgentState.RATE_LIMITED ||
                          errorType === "conversation") &&
                        conversationId
                      ? handleRetryTurn
                      : undefined
                }
                onReauth={acpReauth.onReauth}
              />
            )}

            {llmBlocked && !isArchivedConversation && (
              <LlmNotConfiguredBanner />
            )}

            {!isArchivedConversation && <ResolvedConversationBanner />}

            {isArchivedConversation ? (
              // Archived / sandbox-error: show a read-only notice in place of
              // the chat input. The conversation history above is still visible.
              <div
                data-testid="archived-conversation-banner"
                className="mx-1 px-4 py-3 rounded-lg bg-surface border border-border-subtle"
              >
                <p className="text-xs font-semibold text-foreground">
                  {sandboxStatus === "ERROR"
                    ? t(I18nKey.CHAT_INTERFACE$ERROR_SANDBOX_TITLE)
                    : t(I18nKey.CHAT_INTERFACE$ARCHIVED_SANDBOX_TITLE)}
                </p>
                <p className="text-xs text-muted mt-0.5">
                  {sandboxStatus === "ERROR"
                    ? t(I18nKey.CHAT_INTERFACE$ERROR_SANDBOX_DESCRIPTION)
                    : t(I18nKey.CHAT_INTERFACE$ARCHIVED_SANDBOX_DESCRIPTION)}
                </p>
              </div>
            ) : (
              <div className="relative">
                <div className="pointer-events-none absolute inset-x-0 bottom-full mb-1 z-20">
                  <div className="flex justify-between relative">
                    <div className="flex items-end gap-1 pointer-events-auto">
                      <ConfirmationModeEnabled />
                      {isStartingStatus &&
                        !isTask &&
                        !hasPendingUserMessages && (
                          <ChatStatusIndicator
                            statusColor={serverStatusColor}
                            status={serverStatusText}
                          />
                        )}
                    </div>

                    {!hitBottom ? (
                      <div className="absolute left-1/2 transform -translate-x-1/2 bottom-0 pointer-events-auto">
                        <ScrollToBottomButton onClick={scrollDomToBottom} />
                      </div>
                    ) : null}
                  </div>
                </div>

                {dockedOrInlineComposer}
              </div>
            )}
          </div>
        </div>
      </ScrollProvider>
    </WorkspaceFilesForChatProvider>
  );
}
import { STARTUP_UPLOAD_ERROR_CODE } from "#/utils/restore-startup-attachment-draft";
