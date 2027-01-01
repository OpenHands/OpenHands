import { create } from "zustand";
import {
  getConversationState,
  setConversationState,
} from "#/utils/conversation-local-storage";

interface FilesTabState {
  selectedPath: string | null;
  // The conversation a selection belongs to. A file picked in one
  // conversation must not leak into another (it usually doesn't exist in the
  // other conversation's workspace, see issue #1350), so every selection is
  // tagged with its conversation and the files tab ignores a path owned by a
  // different conversation.
  selectedConversationId: string | null;
  /**
   * Ordered list of files the user or agent has opened in the current
   * conversation. The quick-row tab strip renders only these paths.
   */
  openPaths: string[];
  setSelectedPath: (
    path: string | null,
    conversationId?: string | null,
  ) => void;
  /** Remove a path from the open-tab strip; selects a neighbor when needed. */
  closeOpenPath: (path: string) => void;
  /**
   * Replace in-memory open-tab state for a conversation (used when mounting
   * / switching conversations so a refresh can restore localStorage).
   * Does not write back to localStorage.
   */
  hydrateForConversation: (
    conversationId: string,
    openPaths: string[],
    selectedPath: string | null,
  ) => void;
}

function withOpenedPath(openPaths: string[], path: string): string[] {
  if (openPaths.includes(path)) return openPaths;
  return [...openPaths, path];
}

function openPathsForConversation(
  state: Pick<FilesTabState, "openPaths" | "selectedConversationId">,
  conversationId: string | null,
): string[] {
  if (state.selectedConversationId === conversationId) {
    return state.openPaths;
  }
  // A different conversation (or an unhydrated store) must start from that
  // conversation's persisted tabs. Using in-memory paths would leak the
  // previous conversation, and ignoring localStorage would overwrite saved
  // tabs when a file is opened before FilesTab mounts.
  if (!conversationId) return [];
  return getConversationState(conversationId).filesTabOpenPaths ?? [];
}

function selectNeighborAfterClose(
  openPaths: string[],
  closedPath: string,
  selectedPath: string | null,
): string | null {
  if (selectedPath !== closedPath) return selectedPath;
  const closedIndex = openPaths.indexOf(closedPath);
  const remaining = openPaths.filter((path) => path !== closedPath);
  if (remaining.length === 0) return null;
  // Prefer the tab that slides into the closed slot (right neighbor), else left.
  return remaining[Math.min(closedIndex, remaining.length - 1)] ?? null;
}

function resolveSelectedPath(
  openPaths: string[],
  selectedPath: string | null,
): string | null {
  if (selectedPath && openPaths.includes(selectedPath)) return selectedPath;
  return null;
}

function persistOpenState(
  conversationId: string | null | undefined,
  openPaths: string[],
  selectedPath: string | null,
) {
  if (!conversationId) return;
  setConversationState(conversationId, {
    filesTabOpenPaths: openPaths,
    filesTabSelectedPath: selectedPath,
  });
}

// Hoisted out of files-tab.tsx local state so non-React callers (e.g. the
// canvas_ui tool dispatcher in the WebSocket context) can drive selection.
export const useFilesTabStore = create<FilesTabState>((set) => ({
  selectedPath: null,
  selectedConversationId: null,
  openPaths: [],
  setSelectedPath: (selectedPath, conversationId = null) =>
    set((state) => {
      const baseOpenPaths = openPathsForConversation(state, conversationId);

      if (selectedPath === null) {
        const next = {
          selectedPath: null as string | null,
          selectedConversationId: conversationId,
          // Keep this conversation's open tabs, including persisted ones
          // when the store has not hydrated yet. Callers that switch
          // conversations should prefer `hydrateForConversation`.
          openPaths: baseOpenPaths,
        };
        persistOpenState(conversationId, next.openPaths, next.selectedPath);
        return next;
      }

      const next = {
        selectedPath,
        selectedConversationId: conversationId,
        openPaths: withOpenedPath(baseOpenPaths, selectedPath),
      };
      persistOpenState(conversationId, next.openPaths, next.selectedPath);
      return next;
    }),
  closeOpenPath: (path) =>
    set((state) => {
      if (!state.openPaths.includes(path)) return state;
      const selectedPath = selectNeighborAfterClose(
        state.openPaths,
        path,
        state.selectedPath,
      );
      const next = {
        openPaths: state.openPaths.filter((openPath) => openPath !== path),
        selectedPath,
      };
      persistOpenState(
        state.selectedConversationId,
        next.openPaths,
        next.selectedPath,
      );
      return next;
    }),
  hydrateForConversation: (conversationId, openPaths, selectedPath) =>
    set({
      selectedConversationId: conversationId,
      openPaths,
      selectedPath: resolveSelectedPath(openPaths, selectedPath),
    }),
}));
