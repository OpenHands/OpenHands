import { OpenHandsEvent } from "#/types/agent-server/core";
import {
  isMessageEvent,
  isUserMessageEvent,
} from "#/types/agent-server/type-guards";
import { parseDateAsUTC } from "#/utils/format-time-delta";

const toTimestampMs = (timestamp?: string): number | null => {
  if (!timestamp) return null;
  const ms = parseDateAsUTC(timestamp).getTime();
  return Number.isFinite(ms) ? ms : null;
};

/**
 * Maps the LAST assistant message of each run to how long that run took: the
 * elapsed time (ms) between the run's start (the user message that kicked it
 * off) and the final reply. A user message sent while the agent is already
 * running is a follow-up and does not reset the clock, so the "took" label
 * stays in sync with the live timer. Intermediate assistant messages receive
 * no entry, and a reply with no preceding user message is skipped.
 */
export const computeAssistantProcessingTimes = (
  events: OpenHandsEvent[],
  isAgentRunning = false,
  runStartTimestamp?: string,
): Map<string, number> => {
  const processingTimes = new Map<string, number>();
  let turnStartMs: number | null = null;
  let lastReplyId: string | null = null;
  let lastReplyMs: number | null = null;

  const finalizeTurn = () => {
    if (turnStartMs !== null && lastReplyId !== null && lastReplyMs !== null) {
      processingTimes.set(lastReplyId, Math.max(0, lastReplyMs - turnStartMs));
    }
  };

  // The start of the current/latest run. A user message that arrives after
  // this moment is a mid-run follow-up, not the start of a new turn.
  const runStartMs = runStartTimestamp
    ? toTimestampMs(runStartTimestamp)
    : null;

  for (const event of events) {
    if (isUserMessageEvent(event)) {
      const eventMs = toTimestampMs(event.timestamp);
      const isFollowUp =
        runStartMs !== null && eventMs !== null && eventMs > runStartMs;
      if (!isFollowUp) {
        finalizeTurn();
        turnStartMs = eventMs;
        lastReplyId = null;
        lastReplyMs = null;
      }
      continue;
    }

    if (
      isMessageEvent(event) &&
      event.source === "agent" &&
      turnStartMs !== null
    ) {
      const replyMs = toTimestampMs(event.timestamp);
      if (replyMs !== null) {
        lastReplyId = event.id;
        lastReplyMs = replyMs;
      }
    }
  }

  // A turn that is still running is not finished yet, so leave its final reply
  // unlabelled until the agent stops.
  if (!isAgentRunning) {
    finalizeTurn();
  }

  return processingTimes;
};
