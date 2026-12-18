import { create } from "zustand";
import type { MessageDelivery } from "#/api/conversation-service/agent-server-conversation-service.types";

interface MessageDeliveryStore {
  /**
   * How the message being submitted right now should be delivered. The
   * composer sets it just before it submits (Alt+Enter, or a choice in the
   * Send menu) and clears it right after; the send handler reads it before
   * its first await. `null` means the default, steer.
   */
  next: MessageDelivery | null;
  setNext: (delivery: MessageDelivery | null) => void;
}

export const useMessageDeliveryStore = create<MessageDeliveryStore>()(
  (set) => ({
    next: null,
    setNext: (next) => set({ next }),
  }),
);

/** Submit once with a delivery other than the default. */
export const submitWithDelivery = (
  delivery: MessageDelivery,
  submit: () => void,
) => {
  const { setNext } = useMessageDeliveryStore.getState();
  setNext(delivery);
  try {
    submit();
  } finally {
    setNext(null);
  }
};
