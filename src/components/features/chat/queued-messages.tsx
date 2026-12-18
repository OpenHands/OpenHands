import React from "react";
import { useTranslation } from "react-i18next";
import { ArrowUp, ListEnd, Pencil, X } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { useQueuedMessages } from "#/stores/queued-messages-store";
import { useConversationStore } from "#/stores/conversation-store";
import { useAgentState } from "#/hooks/use-agent-state";
import { AgentState } from "#/types/agent-state";
import {
  removeQueuedMessage,
  sendQueuedMessageNow,
} from "#/hooks/mutation/conversation-mutation-utils";
import {
  displayErrorToast,
  displayWarningToast,
} from "#/utils/custom-toast-handlers";
import type { QueuedMessage } from "#/types/agent-server/core/events/conversation-state-event";
import { base64ToBytes } from "#/utils/base64";
import { validateFiles } from "#/utils/file-validation";
import { focusContentEditableAtEnd } from "./utils/chat-input.utils";

export interface QueuedMessagesProps {
  inputRef: React.RefObject<HTMLDivElement | null>;
  conversationId: string | null | undefined;
}

const queuedText = (queued: QueuedMessage) =>
  queued.message.content
    .map((part) => (part.type === "text" ? (part.text ?? "") : ""))
    .join("")
    .trim();

// The composer sends a text block (including uploaded file paths), followed
// by embedded images. Other clients may enqueue content it cannot round-trip.
function composerDraft(queued: QueuedMessage) {
  const {
    role,
    content,
    thinking_blocks: thinking,
    tool_calls: calls,
    ...metadata
  } = queued.message;
  const [text, ...parts] = content;
  if (
    queued.sender != null ||
    role !== "user" ||
    thinking?.length ||
    calls?.length ||
    Object.values(metadata).some((v) => v != null) ||
    text?.type !== "text" ||
    !text.text?.trim() ||
    text.cache_prompt
  ) {
    return null;
  }

  const images: File[] = [];
  for (const part of parts) {
    if (part.type !== "image" || !part.image_urls?.length || part.cache_prompt)
      return null;
    for (const url of part.image_urls) {
      const match = /^data:(image\/[a-z0-9.+-]+);base64,([a-z0-9+/=]+)$/i.exec(
        url,
      );
      if (!match) return null;
      const [, mime, encoded] = match;
      const name = `queued-image-${images.length + 1}.${mime.slice(6)}`;
      images.push(new File([base64ToBytes(encoded)], name, { type: mime }));
    }
  }
  return validateFiles(images).isValid ? { text: text.text, images } : null;
}

/**
 * Messages waiting for the agent's turn to end, oldest first, above the
 * composer. Each can be edited (back into the composer), sent now into the
 * running turn, or removed. When the agent stopped without finishing (paused,
 * error, a question for the user) they wait, and the header says so.
 */
export function QueuedMessages({
  conversationId,
  inputRef,
}: QueuedMessagesProps) {
  const { t } = useTranslation("openhands");
  const queue = useQueuedMessages(conversationId ?? undefined);
  const { curAgentState } = useAgentState();
  const [busyId, setBusyId] = React.useState<string | null>(null);

  if (!conversationId || queue.length === 0) return null;

  const isWorking = curAgentState === AgentState.RUNNING;

  const act = async (
    queuedId: string,
    action: (conversationId: string, queuedId: string) => Promise<void>,
  ) => {
    setBusyId(queuedId);
    try {
      await action(conversationId, queuedId);
    } catch (error) {
      displayErrorToast(error instanceof Error ? error.message : String(error));
    } finally {
      setBusyId(null);
    }
  };

  const edit = (queued: QueuedMessage) => {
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

    let draft;
    try {
      draft = composerDraft(queued);
    } catch {
      // A malformed embedded image cannot be restored into the file picker.
    }
    if (!draft) {
      displayWarningToast(t(I18nKey.CHAT_INTERFACE$QUEUE_EDIT_UNSUPPORTED));
      return;
    }

    // Take over the empty input before the request can yield to typing or
    // navigation. A late response must never write into a newer draft.
    input.textContent = draft.text;
    if (draft.images.length) store.addImages(draft.images);
    input.dispatchEvent(new InputEvent("input", { bubbles: true }));
    focusContentEditableAtEnd(input);
    void act(queued.id, removeQueuedMessage);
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
        {isWorking
          ? t(I18nKey.CHAT_INTERFACE$QUEUED_TITLE)
          : t(I18nKey.CHAT_INTERFACE$QUEUED_HELD)}
      </p>
      <ol className="flex max-h-40 flex-col gap-0.5 overflow-y-auto">
        {queue.map((queued) => {
          const busy = busyId === queued.id;
          return (
            <li
              key={queued.id}
              data-testid="queued-message"
              className="group flex items-center gap-2 rounded-md py-0.5"
            >
              <span className="min-w-0 flex-1 truncate text-sm text-foreground">
                {queuedText(queued)}
              </span>
              <button
                type="button"
                className={iconButton}
                data-testid="queued-message-edit"
                aria-label={t(I18nKey.CHAT_INTERFACE$QUEUED_EDIT)}
                title={t(I18nKey.CHAT_INTERFACE$QUEUED_EDIT)}
                disabled={busy}
                onClick={() => edit(queued)}
              >
                <Pencil className="size-3.5" aria-hidden />
              </button>
              <button
                type="button"
                className={iconButton}
                data-testid="queued-message-send-now"
                aria-label={t(I18nKey.CHAT_INTERFACE$QUEUED_SEND_NOW)}
                title={t(I18nKey.CHAT_INTERFACE$QUEUED_SEND_NOW)}
                disabled={busy}
                onClick={() => act(queued.id, sendQueuedMessageNow)}
              >
                <ArrowUp className="size-3.5" aria-hidden />
              </button>
              <button
                type="button"
                className={iconButton}
                data-testid="queued-message-remove"
                aria-label={t(I18nKey.CHAT_INTERFACE$QUEUED_REMOVE)}
                title={t(I18nKey.CHAT_INTERFACE$QUEUED_REMOVE)}
                disabled={busy}
                onClick={() => act(queued.id, removeQueuedMessage)}
              >
                <X className="size-3.5" aria-hidden />
              </button>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
