import { create } from "zustand";

interface MessageDeliveryStore {
  /**
   * Whether the message being submitted right now waits for the agent to
   * finish its turn. The composer sets it just before it submits (Alt+Enter,
   * or "Send when it finishes" in the Send menu) and clears it right after;
   * the send handler reads it before its first await.
   */
  queueNext: boolean;
  setQueueNext: (queueNext: boolean) => void;
}

export const useMessageDeliveryStore = create<MessageDeliveryStore>()(
  (set) => ({
    queueNext: false,
    setQueueNext: (queueNext) => set({ queueNext }),
  }),
);

/** Submit once, holding the message until the agent finishes its turn. */
export const submitQueued = (submit: () => void) => {
  const { setQueueNext } = useMessageDeliveryStore.getState();
  setQueueNext(true);
  try {
    submit();
  } finally {
    setQueueNext(false);
  }
};
