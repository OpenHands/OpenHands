import { useEffect, useRef } from "react";
import { useConversationWebSocket } from "#/contexts/conversation-websocket-context";
import { useConversationStateStore } from "#/stores/conversation-state-store";
import { useConversationStore } from "#/stores/conversation-store";
import { useEventStore } from "#/stores/use-event-store";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { hasOpenQuestion } from "#/utils/decision-closures";
import {
  takeQueuedDraft,
  useQueuedDrafts,
  type QueuedDraft,
} from "#/utils/queued-drafts";

/** Statuses in which the agent's turn is over and the next message may start one. */
const TURN_OVER = new Set<ExecutionStatus>([
  ExecutionStatus.FINISHED,
  ExecutionStatus.IDLE,
]);

/**
 * Send the conversation's queued messages, one per turn: when the agent
 * finishes its turn, the oldest queued message goes out and starts the next.
 *
 * Messages stay held while the agent is paused, failed, waits for approval
 * or for an answer to its question, while Canvas has no live status for the
 * conversation, and in plan mode. Only this browser holds the queue, so
 * nothing is sent while no tab of the conversation is open.
 */
export function useSendQueuedMessages(
  conversationId: string | null | undefined,
  deliver: (draft: QueuedDraft) => Promise<void>,
) {
  const queue = useQueuedDrafts(conversationId);
  const status = useConversationStateStore((s) =>
    conversationId
      ? s.executionStatusByConversation[conversationId]
      : undefined,
  );
  const isHistoryReady = useConversationWebSocket()?.isHistoryReady ?? false;
  const planMode = useConversationStore((s) => s.conversationMode === "plan");
  // After a send, wait for the run it starts before sending the next one:
  // until the status leaves FINISHED/IDLE it still describes the old turn.
  const awaitingRun = useRef(false);
  const deliverRef = useRef(deliver);
  deliverRef.current = deliver;

  useEffect(() => {
    if (status && !TURN_OVER.has(status)) awaitingRun.current = false;
  }, [status]);

  useEffect(() => {
    if (
      !conversationId ||
      queue.length === 0 ||
      !status ||
      !TURN_OVER.has(status) ||
      !isHistoryReady ||
      planMode ||
      awaitingRun.current ||
      hasOpenQuestion(useEventStore.getState().events)
    ) {
      return;
    }
    const next = takeQueuedDraft(conversationId);
    if (!next) return;
    awaitingRun.current = true;
    void deliverRef.current(next);
  }, [conversationId, queue, status, isHistoryReady, planMode]);
}
