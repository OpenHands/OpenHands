import type { ExecutionStatus } from "#/types/agent-server/core/base/common";
import {
  isAgentStatusConversationStateUpdateEvent,
  isConversationStateUpdateEvent,
  isFullStateConversationStateUpdateEvent,
} from "#/types/agent-server/type-guards";

/** The execution status a state update reports, if it reports one. */
export const reportedExecutionStatus = (
  event: Parameters<typeof isFullStateConversationStateUpdateEvent>[0],
): ExecutionStatus | null => {
  if (isFullStateConversationStateUpdateEvent(event)) {
    return event.value.execution_status;
  }
  if (isAgentStatusConversationStateUpdateEvent(event)) {
    return event.value;
  }
  return null;
};

/**
 * Follow the execution status through a replay: returns the newest status seen
 * so far, and the status to apply when this frame is the replay boundary
 * (`through_seq`). Runs for every replayed frame, including ones already in
 * the store.
 */
export const trackReplayStatus = (
  event: { seq?: number } & Parameters<
    typeof isConversationStateUpdateEvent
  >[0],
  throughSeq: number | null,
  pending: ExecutionStatus | null,
): { pending: ExecutionStatus | null; apply: ExecutionStatus | null } => {
  const newest =
    (isConversationStateUpdateEvent(event)
      ? reportedExecutionStatus(event)
      : null) ?? pending;
  if (event.seq === undefined || event.seq !== throughSeq) {
    return { pending: newest, apply: null };
  }
  return { pending: null, apply: newest };
};
