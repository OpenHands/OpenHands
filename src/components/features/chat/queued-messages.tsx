import React from "react";
import { useTranslation } from "react-i18next";
import { ArrowUp, ListEnd, Pencil, X } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { useConversationStore } from "#/stores/conversation-store";
import { useAgentState } from "#/hooks/use-agent-state";
import { AgentState } from "#/types/agent-state";
import { displayWarningToast } from "#/utils/custom-toast-handlers";
import { useIsExperimentalFeatureEnabled } from "#/hooks/query/use-experimental-features";
import { MESSAGE_QUEUE_FEATURE_KEY } from "#/hooks/use-message-queue-available";
import {
  sendQueuedDraftNow,
  type DeliverQueuedDraft,
} from "#/hooks/chat/use-send-queued-messages";
import {
  takeQueuedDraft,
  useQueuedDrafts,
  type QueuedDraft,
} from "#/utils/queued-drafts";
import { base64ToBytes } from "#/utils/base64";
import { validateFiles } from "#/utils/file-validation";
import { focusContentEditableAtEnd } from "./utils/chat-input.utils";

export interface QueuedMessagesProps {
  inputRef: React.RefObject<HTMLDivElement | null>;
  conversationId: string | null | undefined;
  /** Send a queued message now, into the running turn (steer). */
  onSendNow: DeliverQueuedDraft;
}

// Edit puts the text and images back into the composer. Files were already
// uploaded when the message was queued, and the composer cannot hold an
// uploaded path, so a message with files can only be sent or removed.
function composerImages(draft: QueuedDraft): File[] | null {
  if (draft.fileUrls.length) return null;
  const images: File[] = [];
  for (const url of draft.imageUrls) {
    const match = /^data:(image\/[a-z0-9.+-]+);base64,([a-z0-9+/=]+)$/i.exec(
      url,
    );
    if (!match) return null;
    const [, mime, encoded] = match;
    const name = `queued-image-${images.length + 1}.${mime.slice(6)}`;
    images.push(new File([base64ToBytes(encoded)], name, { type: mime }));
  }
  return validateFiles(images).isValid ? images : null;
}

/**
 * Messages waiting for the agent's turn to end, oldest first, above the
 * composer. They are held in this browser only. Each can be edited (back
 * into the composer), sent now into the running turn, or removed, except
 * while it is being sent. When the agent stopped without finishing (paused,
 * error, a question for the user), a send failed, or the switch is off, they
 * wait, and the header says so. The stack shows even with the switch off, so
 * messages queued before it was turned off can still be sent or removed.
 */
export function QueuedMessages({
  conversationId,
  inputRef,
  onSendNow,
}: QueuedMessagesProps) {
  const { t } = useTranslation("openhands");
  const queue = useQueuedDrafts(conversationId);
  const { curAgentState } = useAgentState();
  const enabled = useIsExperimentalFeatureEnabled(MESSAGE_QUEUE_FEATURE_KEY);

  if (!conversationId || queue.length === 0) return null;

  const isWorking = curAgentState === AgentState.RUNNING;

  const remove = (queued: QueuedDraft) =>
    takeQueuedDraft(conversationId, queued.id);

  const sendNow = (queued: QueuedDraft) =>
    void sendQueuedDraftNow(conversationId, queued.id, onSendNow);

  const failed = queue.find((q) => q.failed && !q.sending)?.failed;
  const inTransit = (q: QueuedDraft) => !!q.sending && !q.sending.lost;
  let status = t(I18nKey.CHAT_INTERFACE$QUEUED_HELD);
  if (!enabled) status = t(I18nKey.CHAT_INTERFACE$QUEUED_SWITCH_OFF);
  else if (queue.some((q) => q.sending?.lost))
    status = t(I18nKey.CHAT_INTERFACE$QUEUED_UNCONFIRMED);
  else if (failed)
    status = t(I18nKey.CHAT_INTERFACE$QUEUED_FAILED, { error: failed });
  else if (isWorking || queue.some(inTransit))
    status = t(I18nKey.CHAT_INTERFACE$QUEUED_TITLE);

  const edit = (queued: QueuedDraft) => {
    const input = inputRef.current;
    const store = useConversationStore.getState();
    if (
      input?.getAttribute("contenteditable") !== "true" ||
      input.innerText ||
      input.textContent ||
      store.images.length ||
      store.files.length ||
      store.loadingImages.length ||
      store.loadingFiles.length ||
      store.messageToSend?.text ||
      store.messageRestoreIfEmpty?.text ||
      store.submittedMessage ||
      store.conversationMode === "plan"
    ) {
      displayWarningToast(
        t(I18nKey.CHAT_INTERFACE$QUEUE_EDIT_NEEDS_EMPTY_INPUT),
      );
      return;
    }

    let images: File[] | null = null;
    try {
      images = composerImages(queued);
    } catch {
      // A malformed embedded image cannot be restored into the file picker.
    }
    if (!images) {
      displayWarningToast(t(I18nKey.CHAT_INTERFACE$QUEUE_EDIT_UNSUPPORTED));
      return;
    }
    // Another tab may have sent or removed it meanwhile.
    if (!takeQueuedDraft(conversationId, queued.id)) return;

    input.textContent = queued.text;
    if (images.length) store.addImages(images);
    input.dispatchEvent(new InputEvent("input", { bubbles: true }));
    focusContentEditableAtEnd(input);
  };

  const iconButton = cn(
    "flex size-6 shrink-0 items-center justify-center rounded-md text-muted",
    "hover:bg-contrast/10 hover:text-foreground disabled:opacity-40",
    "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60",
  );

  return (
    <section
      data-testid="queued-messages"
      aria-label={t(I18nKey.CHAT_INTERFACE$QUEUED_TITLE)}
      className="mx-1 mb-2 rounded-lg border border-border-subtle bg-surface px-3 py-2"
    >
      <p
        data-testid="queued-messages-status"
        className="mb-1 flex items-center gap-1.5 text-xs text-muted"
      >
        <ListEnd className="size-3.5 shrink-0" aria-hidden />
        {status}
      </p>
      <ol className="flex max-h-40 flex-col gap-0.5 overflow-y-auto">
        {queue.map((queued) => (
          <li
            key={queued.id}
            data-testid="queued-message"
            data-sending={inTransit(queued) ? "true" : undefined}
            className="group flex items-center gap-2 rounded-md py-0.5"
          >
            <span
              className={cn(
                "min-w-0 flex-1 truncate text-sm text-foreground",
                inTransit(queued) && "opacity-60",
              )}
            >
              {queued.text}
            </span>
            {inTransit(queued) && (
              <span className="shrink-0 text-xs text-muted">
                {t(I18nKey.CHAT_INTERFACE$MESSAGE_SENDING)}
              </span>
            )}
            <button
              type="button"
              className={iconButton}
              data-testid="queued-message-edit"
              disabled={inTransit(queued)}
              aria-label={t(I18nKey.CHAT_INTERFACE$QUEUED_EDIT)}
              title={t(I18nKey.CHAT_INTERFACE$QUEUED_EDIT)}
              onClick={() => edit(queued)}
            >
              <Pencil className="size-3.5" aria-hidden />
            </button>
            <button
              type="button"
              className={iconButton}
              data-testid="queued-message-send-now"
              disabled={inTransit(queued)}
              aria-label={t(I18nKey.CHAT_INTERFACE$QUEUED_SEND_NOW)}
              title={t(I18nKey.CHAT_INTERFACE$QUEUED_SEND_NOW)}
              onClick={() => sendNow(queued)}
            >
              <ArrowUp className="size-3.5" aria-hidden />
            </button>
            <button
              type="button"
              className={iconButton}
              data-testid="queued-message-remove"
              disabled={inTransit(queued)}
              aria-label={t(I18nKey.CHAT_INTERFACE$QUEUED_REMOVE)}
              title={t(I18nKey.CHAT_INTERFACE$QUEUED_REMOVE)}
              onClick={() => remove(queued)}
            >
              <X className="size-3.5" aria-hidden />
            </button>
          </li>
        ))}
      </ol>
    </section>
  );
}
