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

// Waiting, or sent without a confirmed arrival: the user may act on it.
const isClaimable = (q: QueuedDraft): boolean =>
  q.sending ? q.sending.lost === true : true;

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

// Identifies this tab's claims in the shared queue.
const TAB_ID = newQueuedDraftId();

/**
 * Mark a queued message as being sent by this tab, so no other tab sends it
 * or the next one meanwhile. Without `id`, claims the oldest message, and
 * only when no message is being sent and the oldest has not failed. With
 * `id` (Send now), also takes over a send whose delivery is unconfirmed.
 * Returns the claimed message, or undefined. Use `claimExclusively` to make
 * sure no other tab claimed at the same moment.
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
    target = queue.find((q) => q.id === id && isClaimable(q));
  }
  if (!target) return undefined;
  const claimed: QueuedDraft = {
    ...target,
    failed: undefined,
    sending: { at: Date.now(), after, by: TAB_ID },
  };
  const stored = writeQueue(
    conversationId,
    queue.map((q) => (q.id === target.id ? claimed : q)),
  );
  return stored ? claimed : undefined;
}

/** Whether this tab's claim on a message still stands in the stored queue. */
function claimStands(conversationId: string, claimed: QueuedDraft): boolean {
  const stored = queuedDrafts(conversationId).find((q) => q.id === claimed.id);
  return (
    stored?.sending?.by === TAB_ID && stored.sending.at === claimed.sending?.at
  );
}

/**
 * Mark a sent message whose echo did not come in time as unconfirmed: it
 * stays, and keeps blocking the queue, until its echo arrives or the user
 * sends it again or removes it.
 */
export function markSendLost(conversationId: string, id: string) {
  const queue = queuedDrafts(conversationId);
  writeQueue(
    conversationId,
    queue.map((q) =>
      q.id === id && q.sending
        ? { ...q, sending: { ...q.sending, lost: true } }
        : q,
    ),
  );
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
 * Take a waiting or unconfirmed message out of the queue and return it
 * (Edit, Remove). A message being sent stays: another tab may have claimed
 * it meanwhile.
 */
export function takeQueuedDraft(
  conversationId: string,
  id: string,
): QueuedDraft | undefined {
  const queue = queuedDrafts(conversationId);
  const taken = queue.find((q) => q.id === id && isClaimable(q));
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
 * How long a tab waits after writing a claim before trusting it. Two tabs
 * that claim at the same moment both write; the later write wins, and after
 * this wait both read the same winner, so only one of them sends.
 */
export const CLAIM_SETTLE_MS = 250;

/**
 * Claim a message for this tab alone. Holds the conversation's Web Lock
 * where the browser has one, so tabs claim one at a time; then, with or
 * without the lock, waits briefly and gives the claim up if another tab's
 * claim replaced it.
 */
export async function claimExclusively(
  conversationId: string,
  claim: () => QueuedDraft | undefined,
): Promise<QueuedDraft | undefined> {
  const locks = (
    globalThis.navigator as { locks?: LockManagerLike } | undefined
  )?.locks;
  const claimed = locks?.request
    ? await locks.request(
        `openhands-message-queue-${conversationId}`,
        { ifAvailable: true },
        (lock) => (lock ? claim() : undefined),
      )
    : claim();
  if (!claimed) return undefined;
  await new Promise((resolve) => {
    setTimeout(resolve, CLAIM_SETTLE_MS);
  });
  return claimStands(conversationId, claimed) ? claimed : undefined;
}
