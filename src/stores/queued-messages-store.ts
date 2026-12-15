import { create } from "zustand";
import { devtools } from "zustand/middleware";
import type { QueuedMessage } from "#/types/agent-server/core/events/conversation-state-event";

interface QueuedMessagesState {
  /** Messages waiting for the turn to end, per conversation, oldest first. */
  byConversation: Record<string, QueuedMessage[]>;
}

interface QueuedMessagesActions {
  /** Replace a conversation's queue with what the agent server reported. */
  setQueue: (conversationId: string, queue: QueuedMessage[]) => void;
}

type QueuedMessagesStore = QueuedMessagesState & QueuedMessagesActions;

export const useQueuedMessagesStore = create<QueuedMessagesStore>()(
  devtools(
    (set) => ({
      byConversation: {},
      setQueue: (conversationId, queue) =>
        set((s) => ({
          byConversation: { ...s.byConversation, [conversationId]: queue },
        })),
    }),
    { name: "QueuedMessagesStore" },
  ),
);

const EMPTY: QueuedMessage[] = [];

/** A conversation's queued messages, oldest first. */
export const useQueuedMessages = (conversationId: string | undefined) =>
  useQueuedMessagesStore((s) =>
    conversationId ? (s.byConversation[conversationId] ?? EMPTY) : EMPTY,
  );
