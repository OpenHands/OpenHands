import { useEffect, useRef, useState } from "react";
import { useConversationWebSocket } from "#/contexts/conversation-websocket-context";
import { useIsExperimentalFeatureEnabled } from "#/hooks/query/use-experimental-features";
import { MESSAGE_QUEUE_FEATURE_KEY } from "#/hooks/use-message-queue-available";
import { useConversationStateStore } from "#/stores/conversation-state-store";
import { useConversationStore } from "#/stores/conversation-store";
import { useEventStore, type OHEvent } from "#/stores/use-event-store";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { isMessageEvent } from "#/types/agent-server/type-guards";
import { hasOpenQuestion } from "#/utils/decision-closures";
import {
  claimQueuedDraft,
  releaseQueuedDraft,
  dropSentDraft,
  useQueuedDrafts,
  claimExclusively,
  markSendLost,
  type QueuedDraft,
} from "#/utils/queued-drafts";

/** Statuses in which the agent's turn is over and the next message may start one. */
const TURN_OVER = new Set<ExecutionStatus>([
  ExecutionStatus.FINISHED,
  ExecutionStatus.IDLE,
]);

/**
 * How long a send may go without its message appearing in the conversation
 * before Canvas stops waiting for it (the tab that sent it closed or reloaded
 * mid-request). It may still arrive late, and the server cannot tell a second
 * copy from the first, so Canvas never sends it again on its own: it holds
 * the queue and asks the user to send it now or remove it.
 */
export const QUEUED_SEND_ARRIVAL_MS = 30_000;

/**
 * How long after its message arrived a sent entry waits for the agent to take
 * it up before Canvas lets the queue move on anyway.
 */
export const QUEUED_SEND_SETTLE_MS = 60_000;

/** How a send went: delivered, held by the socket for later, or failed. */
export type QueuedDeliveryResult =
  { ok: true; held?: boolean } | { ok: false; error: string };

export type DeliverQueuedDraft = (
  draft: QueuedDraft,
) => Promise<QueuedDeliveryResult>;

// Sends this tab has started and not yet seen settle. A message the socket
// holds for later stays here until its echo arrives.
const inFlight = new Set<string>();

const newestEventId = (events: readonly OHEvent[]): string | null => {
  const last = events[events.length - 1];
  return last && "id" in last && typeof last.id === "string" ? last.id : null;
};

const userText = (event: OHEvent): string | undefined => {
  if (!isMessageEvent(event) || event.source !== "user" || event.sender) {
    return undefined;
  }
  const { content } = event.llm_message;
  const first = Array.isArray(content)
    ? content.find((c) => c.type === "text")
    : undefined;
  return first?.text;
};

/**
 * Where a sent message stands in the conversation: not there yet, there, or
 * there and taken up by the agent (it acted after it, or the run started).
 */
function sentProgress(
  draft: QueuedDraft,
  events: readonly OHEvent[],
  status: ExecutionStatus | undefined,
): "missing" | "arrived" | "taken" {
  const { after } = draft.sending!;
  const start =
    after === null ? 0 : events.findIndex((e) => "id" in e && e.id === after);
  for (let index = Math.max(start, 0); index < events.length; index += 1) {
    if (userText(events[index]) === draft.prompt) {
      const agentActed = events
        .slice(index + 1)
        .some((e) => "source" in e && e.source === "agent");
      const runStarted = !!status && !TURN_OVER.has(status);
      return agentActed || runStarted ? "taken" : "arrived";
    }
  }
  return "missing";
}

async function sendClaimed(
  conversationId: string,
  claimed: QueuedDraft,
  deliver: DeliverQueuedDraft,
) {
  inFlight.add(claimed.id);
  let result: QueuedDeliveryResult;
  try {
    result = await deliver(claimed);
  } catch (error) {
    result = {
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    };
  }
  if (!result.ok) {
    inFlight.delete(claimed.id);
    releaseQueuedDraft(conversationId, claimed.id, result.error);
  } else if (!result.held) {
    inFlight.delete(claimed.id);
  }
}

/** Send one queued message now (the queue's Send now), whatever the turn. */
export async function sendQueuedDraftNow(
  conversationId: string,
  id: string,
  deliver: DeliverQueuedDraft,
) {
  const after = newestEventId(useEventStore.getState().events);
  const claimed = await claimExclusively(conversationId, () =>
    claimQueuedDraft(conversationId, after, id),
  );
  if (claimed) await sendClaimed(conversationId, claimed, deliver);
}

/**
 * Send the conversation's queued messages, one per turn: when the agent
 * finishes its turn, the oldest queued message goes out and starts the next.
 *
 * A message stays in the stored queue, marked as sending, until the
 * conversation shows that it arrived and the agent took it up; that mark is
 * what keeps other tabs (and this one after a reload) from sending it twice
 * or sending the next one early. A send whose arrival cannot be confirmed in
 * time, and one that failed, wait for Send now or Remove.
 *
 * Messages stay held while the switch is off, the agent is paused, failed,
 * waits for approval or for an answer to its question, while Canvas has no
 * live status for the conversation, and in plan mode. Only this browser
 * holds the queue, so nothing is sent while no tab of the conversation is
 * open.
 */
export function useSendQueuedMessages(
  conversationId: string | null | undefined,
  deliver: DeliverQueuedDraft,
) {
  const enabled = useIsExperimentalFeatureEnabled(MESSAGE_QUEUE_FEATURE_KEY);
  const queue = useQueuedDrafts(conversationId);
  const events = useEventStore((s) => s.events);
  const status = useConversationStateStore((s) =>
    conversationId
      ? s.executionStatusByConversation[conversationId]
      : undefined,
  );
  const isHistoryReady = useConversationWebSocket()?.isHistoryReady ?? false;
  const planMode = useConversationStore((s) => s.conversationMode === "plan");
  const deliverRef = useRef(deliver);
  deliverRef.current = deliver;
  // Re-checks sends that wait on a deadline (arrival, settling).
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!conversationId || !isHistoryReady) return undefined;

    // Settle sent messages first: they block the next one until settled.
    let nextDeadline: number | undefined;
    const now = Date.now();
    for (const draft of queue) {
      if (draft.sending) {
        const progress = sentProgress(draft, events, status);
        const age = now - draft.sending.at;
        if (
          progress === "taken" ||
          (progress === "arrived" && age >= QUEUED_SEND_SETTLE_MS)
        ) {
          inFlight.delete(draft.id);
          dropSentDraft(conversationId, draft.id);
          return undefined;
        }
        if (
          progress === "missing" &&
          !draft.sending.lost &&
          !inFlight.has(draft.id)
        ) {
          if (age >= QUEUED_SEND_ARRIVAL_MS) {
            markSendLost(conversationId, draft.id);
            return undefined;
          }
          const due = draft.sending.at + QUEUED_SEND_ARRIVAL_MS;
          nextDeadline = Math.min(nextDeadline ?? due, due);
        } else if (progress === "arrived") {
          const due = draft.sending.at + QUEUED_SEND_SETTLE_MS;
          nextDeadline = Math.min(nextDeadline ?? due, due);
        }
      }
    }
    if (nextDeadline !== undefined) {
      const timer = setTimeout(
        () => setTick((t) => t + 1),
        Math.max(nextDeadline - now, 0) + 50,
      );
      return () => clearTimeout(timer);
    }

    if (
      !enabled ||
      queue.length === 0 ||
      queue.some((q) => q.sending) ||
      !status ||
      !TURN_OVER.has(status) ||
      planMode ||
      hasOpenQuestion(events)
    ) {
      return undefined;
    }
    const after = newestEventId(events);
    void claimExclusively(conversationId, () =>
      claimQueuedDraft(conversationId, after),
    ).then((claimed) => {
      if (claimed) {
        void sendClaimed(conversationId, claimed, deliverRef.current);
      }
    });
    return undefined;
  }, [
    conversationId,
    enabled,
    queue,
    events,
    status,
    isHistoryReady,
    planMode,
    tick,
  ]);
}
