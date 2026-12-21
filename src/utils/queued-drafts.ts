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

const writeQueue = (conversationId: string, queue: QueuedDraft[]): boolean =>
  setConversationState(conversationId, { queuedMessages: queue });

/**
 * Hold a message until the agent finishes its turn. Returns undefined when
 * the browser refused to store it (for example, storage is full).
 */
export function addQueuedDraft(
  conversationId: string,
  draft: Omit<QueuedDraft, "id" | "sending" | "failed">,
): QueuedDraft | undefined {
  const queued: QueuedDraft = { ...draft, id: newQueuedDraftId() };
  const stored = writeQueue(conversationId, [
    ...queuedDrafts(conversationId),
    queued,
  ]);
  return stored ? queued : undefined;
}

/**
 * Mark a queued message as being sent, so no other tab sends it or the next
 * one meanwhile. Without `id`, claims the oldest message, and only when no
 * message is being sent and the oldest has not failed. Reads and writes the
 * stored queue in one go; returns the claimed message, or undefined.
 */
export function claimQueuedDraft(
  conversationId: string,
  after: string | null,
  id?: string,
): QueuedDraft | undefined {
  const queue = queuedDrafts(conversationId);
  let target: QueuedDraft | undefined;
  if (id === undefined) {
    if (queue.some((q) => q.sending)) return undefined;
    [target] = queue;
    if (target?.failed) return undefined;
  } else {
    target = queue.find((q) => q.id === id && !q.sending);
  }
  if (!target) return undefined;
  const claimed: QueuedDraft = {
    ...target,
    failed: undefined,
    sending: { at: Date.now(), after },
  };
  const stored = writeQueue(
    conversationId,
    queue.map((q) => (q.id === target.id ? claimed : q)),
  );
  return stored ? claimed : undefined;
}

/**
 * Put a message whose send did not arrive back in the queue, where it waits
 * for Send now when `failed` says why, else goes out with the next turn.
 */
export function releaseQueuedDraft(
  conversationId: string,
  id: string,
  failed?: string,
) {
  const queue = queuedDrafts(conversationId);
  if (!queue.some((q) => q.id === id)) return;
  writeQueue(
    conversationId,
    queue.map((q) => (q.id === id ? { ...q, sending: undefined, failed } : q)),
  );
}

/**
 * Take a waiting message out of the queue and return it (Edit, Remove).
 * A message being sent stays: another tab may have claimed it meanwhile.
 */
export function takeQueuedDraft(
  conversationId: string,
  id: string,
): QueuedDraft | undefined {
  const queue = queuedDrafts(conversationId);
  const taken = queue.find((q) => q.id === id && !q.sending);
  if (
    taken &&
    writeQueue(
      conversationId,
      queue.filter((q) => q !== taken),
    )
  ) {
    return taken;
  }
  return undefined;
}

/** Drop a sent message once the agent has taken it up. */
export function dropSentDraft(conversationId: string, id: string) {
  const queue = queuedDrafts(conversationId);
  if (queue.some((q) => q.id === id)) {
    writeQueue(
      conversationId,
      queue.filter((q) => q.id !== id),
    );
  }
}

/** A conversation's queued messages, oldest first; updates when they change. */
export function useQueuedDrafts(
  conversationId: string | null | undefined,
): QueuedDraft[] {
  const { state } = useConversationLocalStorageState(conversationId ?? "");
  return conversationId ? (state.queuedMessages ?? EMPTY) : EMPTY;
}

type LockManagerLike = {
  request: <T>(
    name: string,
    options: { ifAvailable?: boolean },
    callback: (lock: unknown) => Promise<T> | T,
  ) => Promise<T>;
};

/**
 * Run `claim` while holding the conversation's queue lock, so two tabs never
 * claim at once. Browsers without Web Locks (Canvas over plain HTTP) run it
 * directly; the stored `sending` mark still keeps a later tab from sending.
 */
export async function withQueueLock<T>(
  conversationId: string,
  claim: () => T,
): Promise<T | undefined> {
  const locks = (
    globalThis.navigator as { locks?: LockManagerLike } | undefined
  )?.locks;
  if (!locks?.request) return claim();
  return locks.request(
    `openhands-message-queue-${conversationId}`,
    { ifAvailable: true },
    (lock) => (lock ? claim() : undefined),
  );
}
