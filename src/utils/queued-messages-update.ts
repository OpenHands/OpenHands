import {
  isFullStateConversationStateUpdateEvent,
  isQueuedMessagesConversationStateUpdateEvent,
} from "#/types/agent-server/type-guards";
import type {
  ConversationStateUpdateEvent,
  QueuedMessage,
} from "#/types/agent-server/core/events/conversation-state-event";

/**
 * The queue a state update reports: its `queued_messages` update, or the
 * field of a full state snapshot. `undefined` when the update says nothing
 * about the queue (an older agent server leaves the field out).
 */
export const queueFromStateUpdate = (
  event: ConversationStateUpdateEvent,
): QueuedMessage[] | undefined => {
  if (isQueuedMessagesConversationStateUpdateEvent(event)) return event.value;
  if (isFullStateConversationStateUpdateEvent(event)) {
    return event.value.queued_messages;
  }
  return undefined;
};
