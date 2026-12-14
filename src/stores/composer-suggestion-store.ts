import { create } from "zustand";

/**
 * The helper model's suggested next message for the open conversation,
 * shown as ghost text in the empty composer (Intelligent interface).
 */
interface ComposerSuggestionStore {
  suggestion: string | null;
  setSuggestion: (suggestion: string | null) => void;
}

export const useComposerSuggestionStore = create<ComposerSuggestionStore>(
  (set) => ({
    suggestion: null,
    setSuggestion: (suggestion) => set({ suggestion }),
  }),
);
