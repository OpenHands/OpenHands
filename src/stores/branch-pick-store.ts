import { create } from "zustand";
import { devtools } from "zustand/middleware";

interface BranchPickState {
  /**
   * The conversation whose messages are waiting to be picked as a branch
   * point, or null when no pick is under way. Holding the id (not a boolean)
   * keeps a pick started in one conversation from leaking into another.
   */
  pickingConversationId: string | null;
}

interface BranchPickActions {
  startPicking: (conversationId: string) => void;
  stopPicking: () => void;
}

type BranchPickStore = BranchPickState & BranchPickActions;

/**
 * Owner of the plus menu's "Branch from a message…" pick mode. The plus menu
 * starts it; the pick bar, Escape and a picked message end it.
 */
export const useBranchPickStore = create<BranchPickStore>()(
  devtools(
    (set) => ({
      pickingConversationId: null,
      startPicking: (conversationId) =>
        set({ pickingConversationId: conversationId }),
      stopPicking: () => set({ pickingConversationId: null }),
    }),
    { name: "BranchPickStore" },
  ),
);

/** Whether a branch pick is under way in `conversationId`. */
export const useIsPickingBranch = (conversationId: string | null | undefined) =>
  useBranchPickStore(
    (state) =>
      !!conversationId && state.pickingConversationId === conversationId,
  );
