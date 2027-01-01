import React from "react";
import { LoaderCircle } from "lucide-react";
import { useTranslation } from "react-i18next";
import { cn } from "#/utils/utils";
import { CopyToClipboardButton } from "#/components/shared/buttons/copy-to-clipboard-button";
import type { SourceType } from "#/types/agent-server/core/base/common";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { I18nKey } from "#/i18n/declaration";
import { TextShimmer } from "#/components/shared/text-shimmer";
import { MessageTimestamp } from "./message-timestamp";
import { LiveElapsedClock } from "./live-elapsed-clock";
import { MarkdownRenderer } from "../markdown/markdown-renderer";
import { PendingStopIcon } from "./pending-stop-icon";
import { useEventExpansionKey } from "./row-expansion-context";
import { usePersistentExpansion } from "#/stores/message-expansion-store";
import {
  UserMessageBody,
  chatBubbleMarkdownComponents,
  USER_MESSAGE_LINE_HEIGHT_PX,
} from "./user-message-body";
import { copyToClipboard } from "#/utils/copy-to-clipboard";
import { formatDurationMs } from "#/utils/format-duration";
import { displayErrorToast } from "#/utils/custom-toast-handlers";

export type ChatMessagePendingStatus = "sending" | "error";

interface ChatMessageProps {
  type: SourceType;
  message: string;
  actions?: Array<{
    icon: React.ReactNode;
    onClick: () => void;
    tooltip?: string;
  }>;
  isFromPlanningAgent?: boolean;
  pendingStatus?: ChatMessagePendingStatus;
  pendingLabel?: string;
  showPendingStatus?: boolean;
  onRetry?: () => void;
  onDismiss?: () => void;
  onStop?: () => void;
  timestamp?: string;
  /** How long this reply took to process, in milliseconds (agent replies only). */
  processingTimeMs?: number;
  /** Start time for the live elapsed timer shown while the reply streams. */
  liveStartTimestamp?: string;
  /** Whether to show the timestamp by default (e.g. a time gap or new day). */
  showTimestamp?: boolean;
  /** The message is a reply still being streamed in. */
  isStreaming?: boolean;
}

export function ChatMessage({
  type,
  message,
  children,
  actions,
  isFromPlanningAgent = false,
  pendingStatus,
  pendingLabel,
  showPendingStatus = true,
  onRetry,
  onDismiss,
  onStop,
  timestamp,
  processingTimeMs,
  liveStartTimestamp,
  showTimestamp,
  isStreaming = false,
}: React.PropsWithChildren<ChatMessageProps>) {
  const { t } = useTranslation("openhands");
  const [isHovering, setIsHovering] = React.useState(false);
  const [isCopy, setIsCopy] = React.useState(false);
  // A long user prompt's "view more" expansion survives a virtualized row
  // unmounting and remounting, like the other row controls.
  const truncationKey = useEventExpansionKey("truncation");
  const [isExpanded, , setExpanded, clearExpanded] = usePersistentExpansion(
    truncationKey,
    false,
  );
  const [isTruncatable, setIsTruncatable] = React.useState(false);
  const [isSingleLinePendingMessage, setIsSingleLinePendingMessage] =
    React.useState(true);
  const pendingMessageContentRef = React.useRef<HTMLDivElement>(null);

  // Collapse again only when the text itself changes (a streaming reply growing
  // in place). Resetting on mount would clobber the state a remounted row just
  // restored from the store, defeating the persistence above.
  //
  // `clear`, not `setExpanded(false)`: in the virtualized list this runs on
  // every streaming tick, and writing `false` would create a store entry for a
  // message nobody expanded (and notify every subscriber each tick). Clearing
  // is a no-op until there is an entry to drop.
  const previousMessageRef = React.useRef(message);
  React.useEffect(() => {
    if (previousMessageRef.current === message) return;
    previousMessageRef.current = message;
    clearExpanded();
  }, [message, clearExpanded]);

  const handleCopyToClipboard = async () => {
    if (await copyToClipboard(message)) {
      setIsCopy(true);
    } else {
      displayErrorToast(t(I18nKey.CHAT_INTERFACE$CHAT_MESSAGE_COPY_FAILED));
    }
  };

  React.useEffect(() => {
    let timeout: NodeJS.Timeout;

    if (isCopy) {
      timeout = setTimeout(() => {
        setIsCopy(false);
      }, 2000);
    }

    return () => {
      clearTimeout(timeout);
    };
  }, [isCopy]);

  const isPendingUserMessage =
    type === "user" &&
    (pendingStatus === "error" || pendingStatus === "sending");
  const canStopPendingMessage = pendingStatus === "sending" && onStop != null;
  const showStopButton = canStopPendingMessage && isHovering;
  const useTruncatedUserBody = type === "user";
  const isCollapsed = useTruncatedUserBody && isTruncatable && !isExpanded;
  const hasBubbleChildren = React.Children.count(children) > 0;

  React.useLayoutEffect(() => {
    if (!canStopPendingMessage) {
      return undefined;
    }

    const content = pendingMessageContentRef.current;
    if (!content) {
      return undefined;
    }

    const measure = () => {
      const lineHeight = Number.parseFloat(
        getComputedStyle(content).lineHeight,
      );
      const linePx =
        Number.isFinite(lineHeight) && lineHeight > 0
          ? lineHeight
          : USER_MESSAGE_LINE_HEIGHT_PX;

      setIsSingleLinePendingMessage(content.scrollHeight <= linePx + 1);
    };

    measure();

    const observer = new ResizeObserver(measure);
    observer.observe(content);

    return () => observer.disconnect();
  }, [message, canStopPendingMessage, useTruncatedUserBody]);

  const messageContent = useTruncatedUserBody ? (
    <div ref={pendingMessageContentRef} className="min-w-0">
      <UserMessageBody
        message={message}
        isHovering={isHovering}
        isExpanded={isExpanded}
        onTruncatableChange={setIsTruncatable}
      />
    </div>
  ) : (
    <div
      ref={pendingMessageContentRef}
      className="min-w-0 text-sm leading-6 whitespace-normal message-word-break"
    >
      <MarkdownRenderer
        includeStandard
        includeHeadings
        allowHtml
        components={chatBubbleMarkdownComponents}
        streaming={isStreaming}
      >
        {message}
      </MarkdownRenderer>
    </div>
  );

  const renderedMessageContent = messageContent;

  const messageBubble = (
    <article
      data-testid={`${type}-message`}
      data-pending-status={pendingStatus}
      onMouseEnter={() => {
        setIsHovering(true);
      }}
      onMouseLeave={() => {
        setIsHovering(false);
      }}
      className={cn(
        "rounded-xl relative w-fit max-w-full flex flex-col",
        hasBubbleChildren && "gap-2",
        type === "user" &&
          "mt-6 bg-tertiary scroll-fade-tertiary self-end px-4 py-2.5",
        type === "agent" && "mt-6 w-full max-w-full bg-transparent",
        isFromPlanningAgent &&
          type === "agent" &&
          "border border-planning-accent bg-tertiary scroll-fade-tertiary p-4 mt-2",
        pendingStatus === "error" && "border border-status-error/40",
      )}
    >
      <div
        data-testid="chat-message-actions"
        className={cn(
          // Below md the chat column has no side padding (CHAT_SCROLL_CLASS_NAME's
          // px-0), so an overhang past the bubble's right edge is clipped by the
          // scroll container's overflow-x-hidden. Keep the bar inside the bubble
          // there; md:px-4 leaves room for the overhang on wider screens.
          "absolute -top-2.5 right-0 md:-right-2.5 z-10",
          !isHovering || pendingStatus === "sending" ? "hidden" : "flex",
          "items-center gap-1",
        )}
        onClick={(event) => event.stopPropagation()}
      >
        {actions?.map((action, index) =>
          action.tooltip ? (
            <StyledTooltip key={index} content={action.tooltip} placement="top">
              <button
                type="button"
                onClick={action.onClick}
                className="button-base p-1 cursor-pointer"
                aria-label={action.tooltip}
              >
                {action.icon}
              </button>
            </StyledTooltip>
          ) : (
            <button
              key={index}
              type="button"
              onClick={action.onClick}
              className="button-base p-1 cursor-pointer"
              aria-label={`Action ${index + 1}`}
            >
              {action.icon}
            </button>
          ),
        )}

        <CopyToClipboardButton
          isHidden={!isHovering}
          isDisabled={isCopy}
          onClick={handleCopyToClipboard}
          mode={isCopy ? "copied" : "copy"}
        />
      </div>

      {renderedMessageContent}

      {canStopPendingMessage ? (
        <button
          type="button"
          onClick={(event) => {
            event.stopPropagation();
            onStop?.();
          }}
          data-testid="chat-message-stop"
          aria-label={t(I18nKey.BUTTON$STOP)}
          aria-hidden={!showStopButton}
          tabIndex={showStopButton ? 0 : -1}
          className={cn(
            "group absolute z-10 inline-flex h-7 w-7 cursor-pointer items-center justify-center rounded-full bg-tertiary text-foreground transition-opacity duration-150",
            isSingleLinePendingMessage
              ? "right-3 top-1/2 -translate-y-1/2"
              : "right-3 bottom-2.5",
            showStopButton ? "opacity-100" : "pointer-events-none opacity-0",
          )}
        >
          <PendingStopIcon className="block h-7 w-7 max-w-none" />
        </button>
      ) : null}

      {isCollapsed ? (
        <button
          type="button"
          data-testid="chat-message-expand"
          aria-expanded={false}
          aria-label={t(I18nKey.COMMON$VIEW_MORE)}
          className="absolute inset-0 z-1 cursor-pointer rounded-xl border-0 bg-transparent p-0"
          onClick={() => setExpanded(true)}
        />
      ) : null}

      {children}
      {isStreaming && liveStartTimestamp ? (
        <LiveElapsedClock
          startTimestamp={liveStartTimestamp}
          align={type === "user" ? "right" : "left"}
        />
      ) : (
        timestamp &&
        !isPendingUserMessage && (
          <MessageTimestamp
            timestamp={timestamp}
            active={isHovering}
            showAlways={showTimestamp}
            align={type === "user" ? "right" : "left"}
            suffix={
              type === "agent" && processingTimeMs != null
                ? t(I18nKey.CHAT_INTERFACE$TOOK, {
                    time: formatDurationMs(processingTimeMs),
                  })
                : undefined
            }
            suffixAlwaysVisible={type === "agent" && processingTimeMs != null}
          />
        )
      )}
    </article>
  );

  if (type === "user" && pendingStatus === "error") {
    return (
      <div className="flex w-fit max-w-full flex-col items-end gap-1.5 self-end">
        {messageBubble}
        <div
          role="alert"
          data-testid="chat-message-error"
          className="flex items-center gap-2 text-xs text-status-error"
        >
          <span>{t(I18nKey.CHAT_INTERFACE$MESSAGE_SEND_FAILED)}</span>
          {onRetry ? (
            <button
              type="button"
              onClick={onRetry}
              className="cursor-pointer rounded-md border border-border px-2 py-1 text-xs font-normal text-foreground hover:bg-interactive-hover"
              data-testid="chat-message-retry"
            >
              {t(I18nKey.CHAT_INTERFACE$MESSAGE_RETRY)}
            </button>
          ) : null}
          {onDismiss ? (
            <button
              type="button"
              onClick={onDismiss}
              className="cursor-pointer rounded-md border border-border px-2 py-1 text-xs font-normal text-foreground hover:bg-interactive-hover"
              data-testid="chat-message-dismiss"
            >
              {t(I18nKey.CHAT_INTERFACE$MESSAGE_DISMISS)}
            </button>
          ) : null}
        </div>
      </div>
    );
  }

  if (type === "user" && pendingStatus === "sending" && showPendingStatus) {
    return (
      <div className="flex w-full max-w-full flex-col">
        {messageBubble}
        <div className="mt-4 w-full py-1 text-sm">
          {pendingLabel ? (
            <div
              role="status"
              aria-live="polite"
              className="flex items-center gap-2 text-muted"
            >
              <span>{pendingLabel}</span>
              <LoaderCircle
                aria-hidden="true"
                className="h-3.5 w-3.5 shrink-0 animate-spin motion-reduce:animate-none"
              />
            </div>
          ) : (
            <TextShimmer
              as="p"
              role="status"
              aria-live="polite"
              data-testid="chat-message-sending"
              className="block w-full text-sm font-normal"
              duration={1}
              spread={2}
            >
              {t(I18nKey.CHAT_INTERFACE$MESSAGE_SENDING)}
            </TextShimmer>
          )}
        </div>
      </div>
    );
  }

  return messageBubble;
}
