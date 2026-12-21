import {
  getConversationState,
  setConversationState,
  useConversationLocalStorageState,
  type QueuedDraft,
} from "#/utils/conversation-local-storage";

export type { QueuedDraft };

const EMPTY: QueuedDraft[] = [];

// Queue ids need uniqueness, not cryptographic randomness (Canvas may be
// served over HTTP, where crypto.randomUUID is missing).
const newQueuedDraftId = (): string =>
  `queued-${Date.now()}-${Math.random().toString(36).slice(2)}`;

const queuedDrafts = (conversationId: string): QueuedDraft[] =>
  getConversationState(conversationId).queuedMessages ?? EMPTY;

/** Hold a message until the agent finishes its turn. */
export function addQueuedDraft(
  conversationId: string,
  draft: Omit<QueuedDraft, "id">,
): QueuedDraft {
  const queued = { ...draft, id: newQueuedDraftId() };
  setConversationState(conversationId, {
    queuedMessages: [...queuedDrafts(conversationId), queued],
  });
  return queued;
}

/**
 * Take a queued message out of the queue (the oldest one without `id`).
 * Reads and writes the stored queue in one go, so a message taken in one tab
 * is gone for the others.
 */
export function takeQueuedDraft(
  conversationId: string,
  id?: string,
): QueuedDraft | undefined {
  const queue = queuedDrafts(conversationId);
  const taken = id === undefined ? queue[0] : queue.find((q) => q.id === id);
  if (taken) {
    setConversationState(conversationId, {
      queuedMessages: queue.filter((q) => q !== taken),
    });
  }
  return taken;
}

/** Put a message whose send failed back at the head of the queue. */
export function requeueDraft(conversationId: string, draft: QueuedDraft) {
  setConversationState(conversationId, {
    queuedMessages: [draft, ...queuedDrafts(conversationId)],
  });
}

/** A conversation's queued messages, oldest first; updates when they change. */
export function useQueuedDrafts(
  conversationId: string | null | undefined,
): QueuedDraft[] {
  const { state } = useConversationLocalStorageState(conversationId ?? "");
  return conversationId ? (state.queuedMessages ?? EMPTY) : EMPTY;
}
