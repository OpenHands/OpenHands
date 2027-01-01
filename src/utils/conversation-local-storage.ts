import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type {
  ConversationTab,
  ConversationMode,
} from "#/stores/conversation-store";
import type { ViewMode } from "#/components/features/files-tab/view-mode";
import {
  DEFAULT_UNPINNED_OVERVIEW_GIT_PARTS,
  DEFAULT_UNPINNED_OVERVIEW_SECTIONS,
  VALID_CONVERSATION_OVERVIEW_GIT_PARTS,
  VALID_CONVERSATION_OVERVIEW_SECTIONS,
} from "#/components/features/conversation/conversation-overview-sections";
import { isAppConversationTab } from "#/components/features/conversation/conversation-tabs/conversation-tab-ids";

export const LOCAL_STORAGE_KEYS = {
  CONVERSATION_STATE: "conversation-state",
  PENDING_TASK_DRAFT: "pending-task-draft",
  CONVERSATION_DRAFT_REVISION: "conversation-draft-revision",
} as const;

const CONVERSATION_STATE_UPDATED_EVENT = "conversation-state-updated";

export type ConversationStateKey = keyof ConversationState;

type ConversationStateUpdatedDetail = {
  conversationId: string;
  changedKeys?: readonly ConversationStateKey[];
};

/**
 * Consolidated conversation state stored in a single localStorage key.
 *
 * NOTE: the right-drawer open/closed state is intentionally *not* persisted
 * here. Users expect the drawer to start closed every time the app is
 * (re)loaded and only stay open when they opened it themselves during the
 * current session. That state lives in the in-memory Zustand
 * `useConversationStore` (`isRightPanelShown` / `hasRightPanelToggled`)
 * which survives in-app navigation but resets on full reloads. Older
 * builds wrote a `rightPanelShown` field into this blob; we accept and
 * silently ignore that field on read so we don't churn old localStorage.
 */
/** A message held in the browser until the agent finishes its turn. */
export interface QueuedDraft {
  id: string;
  /** What the user typed, shown in the queue and restored by Edit. */
  text: string;
  /** What reaches the agent: `text` plus the paths of uploaded files. */
  prompt: string;
  /** Attached images as data URLs. */
  imageUrls: string[];
  /** Paths of files already uploaded to the workspace. */
  fileUrls: string[];
  /**
   * Set while a tab sends it: the message stays queued, and blocks the next
   * one, until the conversation shows it arrived and the agent took it up.
   */
  sending?: QueuedDraftSending;
  /** Why the last send failed; a failed message waits for Send now. */
  failed?: string;
}

export interface QueuedDraftSending {
  /** When the send started (epoch ms). */
  at: number;
  /** The newest event Canvas had when the send started; the echo comes after it. */
  after: string | null;
  /** The tab that claimed it; a claim another tab overwrote is given up. */
  by?: string;
  /**
   * No echo by the deadline, and the tab that sent it is gone. It may still
   * arrive, so it is not sent again on its own: it waits for Send now or
   * Remove, and leaves the queue if its echo turns up.
   */
  lost?: boolean;
}

export interface ConversationState {
  selectedTab: ConversationTab | null;
  unpinnedTabs: string[];
  unpinnedOverviewSections?: string[];
  unpinnedOverviewGitParts?: string[];
  conversationMode: ConversationMode;
  subConversationTaskId: string | null;
  draftMessage: string | null;
  /**
   * Messages the user queued to send once the agent finishes its turn
   * (experimental `message_queue`), oldest first. They live only in this
   * browser, like the draft.
   */
  queuedMessages?: QueuedDraft[];
  rightPanelShown?: boolean;
  /**
   * Legacy Files-tab Diff/Files toggle preference. Kept for blob
   * compatibility; the Files surface no longer hosts Diff/Commits
   * (those live in the sibling Commits conversation tab).
   */
  filesTabDiffView: boolean | null;
  /** User's persisted choice for the Files tab Rich/Plain content toggle. */
  filesTabContentViewMode: ViewMode;
  /** Whether the left-hand file tree is visible in the Files tab. */
  filesTabTreeVisible?: boolean;
  /** Open file tabs in the Files quick-row (basenames, closable). */
  filesTabOpenPaths?: string[];
  /** Currently selected path among `filesTabOpenPaths`, if any. */
  filesTabSelectedPath?: string | null;
}

const DEFAULT_CONVERSATION_STATE: ConversationState = {
  selectedTab: "files",
  unpinnedTabs: [],
  unpinnedOverviewSections: [...DEFAULT_UNPINNED_OVERVIEW_SECTIONS],
  unpinnedOverviewGitParts: [...DEFAULT_UNPINNED_OVERVIEW_GIT_PARTS],
  conversationMode: "code",
  subConversationTaskId: null,
  draftMessage: null,
  queuedMessages: [],
  rightPanelShown: false,
  filesTabDiffView: null,
  filesTabContentViewMode: "rich",
  filesTabTreeVisible: true,
  filesTabOpenPaths: [],
  filesTabSelectedPath: null,
};

const VALID_CONVERSATION_TABS: ReadonlySet<ConversationTab> = new Set([
  "files",
  "commits",
  "browser",
  "terminal",
  "planner",
  "tasklist",
  "usage",
  "project",
]);

// Tab keys that *used to* exist and were removed during the Files tab
// refactor. We strip these out of any persisted state on read so that
// returning users don't keep ghost entries (in `selectedTab` or
// `unpinnedTabs`) forever — the UI has no way to surface them again to
// be re-pinned or re-selected. We deliberately use an explicit denylist
// here rather than a strict "whitelist against VALID_CONVERSATION_TABS"
// filter because `unpinnedTabs` is typed `string[]` and other parts of
// the app legitimately store arbitrary tab keys in it (sub-conversation
// tab ids etc.).
const REMOVED_CONVERSATION_TABS: ReadonlySet<string> = new Set([
  "editor",
  "served",
  "app",
  "vscode",
]);

const VALID_VIEW_MODES: ReadonlySet<ViewMode> = new Set(["rich", "plain"]);

const isStringArray = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((item) => typeof item === "string");

const isSending = (value: unknown): value is QueuedDraftSending => {
  if (typeof value !== "object" || value === null) return false;
  const sending = value as Record<string, unknown>;
  return (
    typeof sending.at === "number" &&
    (sending.after === null || typeof sending.after === "string") &&
    (sending.by === undefined || typeof sending.by === "string") &&
    (sending.lost === undefined || typeof sending.lost === "boolean")
  );
};

const isQueuedDraft = (value: unknown): value is QueuedDraft => {
  if (typeof value !== "object" || value === null) return false;
  const draft = value as Record<string, unknown>;
  return (
    typeof draft.id === "string" &&
    typeof draft.text === "string" &&
    typeof draft.prompt === "string" &&
    isStringArray(draft.imageUrls) &&
    isStringArray(draft.fileUrls) &&
    (draft.failed === undefined || typeof draft.failed === "string") &&
    (draft.sending === undefined || isSending(draft.sending))
  );
};

function sanitizeStoredState(
  stored: Record<string, unknown>,
): Partial<ConversationState> {
  let result: Partial<ConversationState> = stored as Partial<ConversationState>;

  if (
    result.selectedTab != null &&
    (REMOVED_CONVERSATION_TABS.has(result.selectedTab) ||
      (result.selectedTab as string) === "changes" ||
      !(
        VALID_CONVERSATION_TABS.has(result.selectedTab as ConversationTab) ||
        isAppConversationTab(result.selectedTab)
      ))
  ) {
    const selectedTab = result.selectedTab as string;
    result = { ...result };
    if (selectedTab === "changes") {
      result.selectedTab = "commits";
    } else {
      delete result.selectedTab;
    }
  }

  if (result.unpinnedTabs) {
    const filtered = result.unpinnedTabs.filter(
      (tab) => tab !== "changes" && !REMOVED_CONVERSATION_TABS.has(tab),
    );
    if (filtered.length !== result.unpinnedTabs.length) {
      result = { ...result, unpinnedTabs: filtered };
    }
  }

  if (result.unpinnedOverviewSections) {
    const filtered = result.unpinnedOverviewSections.filter((section) =>
      VALID_CONVERSATION_OVERVIEW_SECTIONS.has(section),
    );
    if (filtered.length !== result.unpinnedOverviewSections.length) {
      result = { ...result, unpinnedOverviewSections: filtered };
    }
  }

  if (result.unpinnedOverviewGitParts) {
    const filtered = result.unpinnedOverviewGitParts.filter((part) =>
      VALID_CONVERSATION_OVERVIEW_GIT_PARTS.has(part),
    );
    if (filtered.length !== result.unpinnedOverviewGitParts.length) {
      result = { ...result, unpinnedOverviewGitParts: filtered };
    }
  }

  // Drop a corrupt/manually-edited `filesTabContentViewMode` so it falls
  // back to the typed default ("rich") instead of leaking a junk string
  // into ViewMode-typed consumers. TypeScript can't help us here — the
  // value comes from `JSON.parse(localStorage.getItem(...))` which is
  // unknown at runtime.
  if (
    result.filesTabContentViewMode != null &&
    !VALID_VIEW_MODES.has(result.filesTabContentViewMode)
  ) {
    result = { ...result };
    delete result.filesTabContentViewMode;
  }

  if (
    result.rightPanelShown != null &&
    typeof result.rightPanelShown !== "boolean"
  ) {
    result = { ...result };
    delete result.rightPanelShown;
  }

  if (
    result.filesTabTreeVisible != null &&
    typeof result.filesTabTreeVisible !== "boolean"
  ) {
    result = { ...result };
    delete result.filesTabTreeVisible;
  }

  if (result.filesTabOpenPaths != null) {
    if (!Array.isArray(result.filesTabOpenPaths)) {
      result = { ...result };
      delete result.filesTabOpenPaths;
    } else {
      const filtered = result.filesTabOpenPaths.filter(
        (path): path is string => typeof path === "string" && path.length > 0,
      );
      if (filtered.length !== result.filesTabOpenPaths.length) {
        result = { ...result, filesTabOpenPaths: filtered };
      }
    }
  }

  if (
    result.filesTabSelectedPath != null &&
    typeof result.filesTabSelectedPath !== "string"
  ) {
    result = { ...result };
    delete result.filesTabSelectedPath;
  }

  if (result.queuedMessages !== undefined) {
    const queued: unknown = result.queuedMessages;
    const valid = Array.isArray(queued) ? queued.filter(isQueuedDraft) : [];
    if (!Array.isArray(queued) || valid.length !== queued.length) {
      result = { ...result, queuedMessages: valid };
    }
  }

  return result;
}

/**
 * Check if a conversation ID is a temporary task ID that should not be persisted.
 * Task IDs have the format "task-{uuid}" and are used during V1 conversation initialization.
 */
export function isTaskConversationId(conversationId: string): boolean {
  return conversationId.startsWith("task-");
}

/**
 * Whether persistence should be skipped for this conversation id.
 *
 * Skips:
 *  - empty string ids (callers outside of a conversation route, e.g.
 *    rendered inside a unit test without a NavigationProvider)
 *  - "task-..." ids used as placeholders during V1 conversation
 *    initialization
 */
function shouldSkipPersistence(conversationId: string): boolean {
  return conversationId === "" || isTaskConversationId(conversationId);
}

/**
 * Get the full conversation state from localStorage.
 */
export function getConversationState(
  conversationId: string,
): ConversationState {
  if (shouldSkipPersistence(conversationId)) {
    return DEFAULT_CONVERSATION_STATE;
  }
  try {
    const key = `${LOCAL_STORAGE_KEYS.CONVERSATION_STATE}-${conversationId}`;
    const item = localStorage.getItem(key);
    if (item !== null) {
      return {
        ...DEFAULT_CONVERSATION_STATE,
        ...sanitizeStoredState(JSON.parse(item)),
      };
    }
    return DEFAULT_CONVERSATION_STATE;
  } catch {
    return DEFAULT_CONVERSATION_STATE;
  }
}

// Draft identities need uniqueness, not cryptographic randomness. Keep drafts
// available when Canvas is hosted over HTTP without randomUUID support.
const createDraftRevision = (): string =>
  `${Date.now()}-${Math.random().toString(36).slice(2)}`;

const getDraftRevisionKey = (conversationId: string): string =>
  `${LOCAL_STORAGE_KEYS.CONVERSATION_DRAFT_REVISION}-${conversationId}`;

export function getConversationDraftRevision(
  conversationId: string,
): string | null {
  if (shouldSkipPersistence(conversationId)) return null;
  try {
    return localStorage.getItem(getDraftRevisionKey(conversationId));
  } catch {
    return null;
  }
}

/** Invalidate confirmations immediately without serializing the debounced text. */
export function markConversationDraftEdited(conversationId: string): string {
  const revision = createDraftRevision();
  if (!shouldSkipPersistence(conversationId)) {
    try {
      localStorage.setItem(getDraftRevisionKey(conversationId), revision);
    } catch {
      // Draft persistence is best effort when storage is unavailable.
    }
  }
  return revision;
}

const ALL_CONVERSATION_STATE_KEYS = Object.keys(
  DEFAULT_CONVERSATION_STATE,
) as ConversationStateKey[];

function areFieldValuesEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    return (
      a.length === b.length &&
      a.every((item, index) => Object.is(item, b[index]))
    );
  }
  return false;
}

function getChangedConversationStateKeys(
  previous: ConversationState,
  next: ConversationState,
): ConversationStateKey[] {
  return ALL_CONVERSATION_STATE_KEYS.filter(
    (key) => !areFieldValuesEqual(previous[key], next[key]),
  );
}

function areWatchedConversationStateKeysEqual(
  previous: ConversationState,
  next: ConversationState,
  watchedKeys?: readonly ConversationStateKey[],
): boolean {
  const keys = watchedKeys ?? ALL_CONVERSATION_STATE_KEYS;
  return keys.every((key) => areFieldValuesEqual(previous[key], next[key]));
}

/**
 * Set the conversation state in localStorage, merging with existing state.
 * Returns whether the update was stored (false when storage refused it, for
 * example over its quota, or the update was skipped).
 */
export function setConversationState(
  conversationId: string,
  updates: Partial<ConversationState>,
  draftRevision?: string,
): boolean {
  if (shouldSkipPersistence(conversationId)) {
    return false;
  }
  try {
    // An older debounce/flush must not overwrite a newer edit or a confirmed clear.
    if (
      "draftMessage" in updates &&
      draftRevision !== undefined &&
      getConversationDraftRevision(conversationId) !== draftRevision
    )
      return false;
    const key = `${LOCAL_STORAGE_KEYS.CONVERSATION_STATE}-${conversationId}`;
    const existingRaw = localStorage.getItem(key);
    const currentState = getConversationState(conversationId);
    const newState = { ...currentState, ...updates };
    if ("draftMessage" in updates && draftRevision === undefined) {
      markConversationDraftEdited(conversationId);
    }
    const changedKeys = getChangedConversationStateKeys(currentState, newState);
    if (existingRaw === null || changedKeys.length > 0) {
      localStorage.setItem(key, JSON.stringify(newState));
    }
    if (changedKeys.length > 0 && typeof window !== "undefined") {
      window.dispatchEvent(
        new CustomEvent<ConversationStateUpdatedDetail>(
          CONVERSATION_STATE_UPDATED_EVENT,
          { detail: { conversationId, changedKeys } },
        ),
      );
    }
    return true;
  } catch (err) {
    console.warn("Failed to set conversation localStorage", err);
    return false;
  }
}

/** Clear only the submitted edit confirmed by a locally tracked message. */
export function clearConfirmedConversationDraft(
  conversationId: string,
  confirmed: { text: string; draftRevision?: string | null } | null,
): void {
  if (confirmed?.draftRevision === undefined) return;
  const current = getConversationState(conversationId);
  if (
    getConversationDraftRevision(conversationId) === confirmed.draftRevision &&
    current.draftMessage === confirmed.text.trim()
  ) {
    setConversationState(conversationId, { draftMessage: null });
  }
}

function getPendingTaskDraftKey(taskId: string): string {
  return `${LOCAL_STORAGE_KEYS.PENDING_TASK_DRAFT}-${taskId}`;
}

export function setPendingTaskDraft(
  taskId: string | null | undefined,
  draftMessage: string,
): void {
  if (!taskId) return;
  try {
    localStorage.setItem(getPendingTaskDraftKey(taskId), draftMessage);
  } catch (err) {
    console.warn("Failed to store pending task draft", err);
  }
}

export function consumePendingTaskDraft(
  taskId: string | null | undefined,
): string | null {
  if (!taskId) return null;
  try {
    const key = getPendingTaskDraftKey(taskId);
    const draft = localStorage.getItem(key);
    localStorage.removeItem(key);
    return draft;
  } catch (err) {
    console.warn("Failed to consume pending task draft", err);
    return null;
  }
}

export function clearConversationLocalStorage(conversationId: string) {
  try {
    const key = `${LOCAL_STORAGE_KEYS.CONVERSATION_STATE}-${conversationId}`;
    localStorage.removeItem(key);
    localStorage.removeItem(getDraftRevisionKey(conversationId));
    if (typeof window !== "undefined") {
      window.dispatchEvent(
        new CustomEvent<ConversationStateUpdatedDetail>(
          CONVERSATION_STATE_UPDATED_EVENT,
          { detail: { conversationId } },
        ),
      );
    }
  } catch (err) {
    console.warn(
      "Failed to clear conversation localStorage",
      conversationId,
      err,
    );
  }
}

/**
 * React hook for conversation-scoped localStorage state.
 * Returns the full state and individual setters for each property.
 *
 * The right-drawer open state is deliberately not represented here —
 * see the note on `ConversationState` for the rationale.
 */
export function useConversationLocalStorageState(
  conversationId: string,
  watchedKeys?: readonly ConversationStateKey[],
): {
  state: ConversationState;
  setSelectedTab: (tab: ConversationTab | null) => void;
  setUnpinnedTabs: (tabs: string[]) => void;
  setUnpinnedOverviewSections?: (sections: string[]) => void;
  setUnpinnedOverviewGitParts?: (parts: string[]) => void;
  setConversationMode: (mode: ConversationMode) => void;
  setDraftMessage: (message: string | null, draftRevision?: string) => void;
  setRightPanelShown?: (shown: boolean) => void;
  setFilesTabDiffView: (diffView: boolean | null) => void;
  setFilesTabContentViewMode: (mode: ViewMode) => void;
  setFilesTabTreeVisible?: (visible: boolean) => void;
  setFilesTabOpenState?: (
    openPaths: string[],
    selectedPath: string | null,
  ) => void;
} {
  const [state, setState] = useState<ConversationState>(() =>
    getConversationState(conversationId),
  );
  const watchedKeysRef = useRef(watchedKeys);
  watchedKeysRef.current = watchedKeys;

  useEffect(() => {
    if (typeof window === "undefined") {
      return undefined;
    }

    const key = `${LOCAL_STORAGE_KEYS.CONVERSATION_STATE}-${conversationId}`;

    const syncState = () => {
      const next = getConversationState(conversationId);
      setState((prev) =>
        areWatchedConversationStateKeysEqual(prev, next, watchedKeysRef.current)
          ? prev
          : next,
      );
    };

    const handleStorage = (event: StorageEvent) => {
      if (event.key === key) {
        syncState();
      }
    };

    const handleConversationStateUpdated = (event: Event) => {
      const customEvent = event as CustomEvent<ConversationStateUpdatedDetail>;
      if (customEvent.detail?.conversationId !== conversationId) {
        return;
      }
      const { changedKeys } = customEvent.detail;
      const watched = watchedKeysRef.current;
      if (
        watched &&
        changedKeys &&
        !changedKeys.some((changedKey) => watched.includes(changedKey))
      ) {
        return;
      }
      syncState();
    };

    // Ensure this hook reflects latest state for the current conversation ID.
    syncState();

    window.addEventListener("storage", handleStorage);
    window.addEventListener(
      CONVERSATION_STATE_UPDATED_EVENT,
      handleConversationStateUpdated,
    );

    return () => {
      window.removeEventListener("storage", handleStorage);
      window.removeEventListener(
        CONVERSATION_STATE_UPDATED_EVENT,
        handleConversationStateUpdated,
      );
    };
  }, [conversationId]);

  const updateState = useCallback(
    (updates: Partial<ConversationState>, draftRevision?: string) => {
      if (shouldSkipPersistence(conversationId)) {
        // No durable storage for this id (empty / task placeholder), but the
        // hook is still useful as ephemeral in-memory state — update the
        // local React mirror directly so toggles in the UI behave normally
        // until a real conversation id arrives.
        setState((prev) => ({ ...prev, ...updates }));
        return;
      }
      setConversationState(conversationId, updates, draftRevision);
    },
    [conversationId],
  );

  const setters = useMemo(
    () => ({
      setSelectedTab: (tab: ConversationTab | null) =>
        updateState({ selectedTab: tab }),
      setUnpinnedTabs: (tabs: string[]) => updateState({ unpinnedTabs: tabs }),
      setUnpinnedOverviewSections: (sections: string[]) =>
        updateState({ unpinnedOverviewSections: sections }),
      setUnpinnedOverviewGitParts: (parts: string[]) =>
        updateState({ unpinnedOverviewGitParts: parts }),
      setConversationMode: (mode: ConversationMode) =>
        updateState({ conversationMode: mode }),
      setDraftMessage: (message: string | null, draftRevision?: string) =>
        updateState({ draftMessage: message }, draftRevision),
      setRightPanelShown: (shown: boolean) =>
        updateState({ rightPanelShown: shown }),
      setFilesTabDiffView: (diffView: boolean | null) =>
        updateState({ filesTabDiffView: diffView }),
      setFilesTabContentViewMode: (mode: ViewMode) =>
        updateState({ filesTabContentViewMode: mode }),
      setFilesTabTreeVisible: (visible: boolean) =>
        updateState({ filesTabTreeVisible: visible }),
      setFilesTabOpenState: (
        openPaths: string[],
        selectedPath: string | null,
      ) =>
        updateState({
          filesTabOpenPaths: openPaths,
          filesTabSelectedPath: selectedPath,
        }),
    }),
    [updateState],
  );

  return {
    state,
    ...setters,
  };
}
