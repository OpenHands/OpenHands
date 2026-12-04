import { useCallback, useEffect, useRef, useSyncExternalStore } from "react";
import { useQueryClient, type QueryClient } from "@tanstack/react-query";

import { useEventStore, type OHEvent } from "#/stores/use-event-store";
import { useWorkspaceMutationCounter } from "#/stores/use-workspace-mutation-counter";

const REFRESH_THROTTLE_MS = 2000;

// `kind` values we treat as a file-mutation observation.
const FILE_EDIT_OBSERVATION_KINDS = new Set([
  "FileEditorObservation",
  "StrReplaceEditorObservation",
  "PlanningFileEditorObservation",
]);

// Commands on the str-replace-editor family that don't change anything on
// disk. We don't want to invalidate caches for those.
const READ_ONLY_COMMANDS = new Set(["view"]);

// Bash observations are how `git commit` / `git push` (and any file edit
// done through the shell) arrive, so they must refresh the Diff view too.
// Legacy agent-servers emit `ExecuteBashObservation`; the current SDK
// emits `TerminalObservation`.
const BASH_OBSERVATION_KINDS = new Set([
  "ExecuteBashObservation",
  "TerminalObservation",
]);

function isFileMutationObservation(event: OHEvent): boolean {
  // ObservationEvents have `source: "environment"` and an `observation`
  // field — narrow to that shape without pulling in the whole event union.
  const obs = (event as { observation?: { kind?: string; command?: string } })
    .observation;
  if (!obs || typeof obs.kind !== "string") return false;
  if (!FILE_EDIT_OBSERVATION_KINDS.has(obs.kind)) return false;
  if (obs.command && READ_ONLY_COMMANDS.has(obs.command)) return false;
  return true;
}

// Note: `READ_ONLY_COMMANDS` intentionally doesn't apply here — for bash
// observations `command` is the whole shell command line, not a
// file-editor sub-command.
function isBashObservation(event: OHEvent): boolean {
  const obs = (event as { observation?: { kind?: string } }).observation;
  return (
    !!obs &&
    typeof obs.kind === "string" &&
    BASH_OBSERVATION_KINDS.has(obs.kind)
  );
}

interface ClientAutoRefreshState {
  ownerOrder: symbol[];
  listeners: Set<() => void>;
  // Track which events we've already reacted to. Two parallel stores:
  //
  // 1. `processedIds` — keys events that *have* an id. The event store
  //    re-sorts on insert when out-of-order events arrive (an older event
  //    can land *between* two newer ones already in the array), so we
  //    cannot use a `slice(processedCount)` trick — it would miss a
  //    late-arriving older event because the array length grew but the
  //    tail we just diffed didn't contain it. Type matches the event
  //    store's own dedup set (`Set<string | number>` in `use-event-store.ts`)
  //    so a stray numeric id can't sneak past.
  //
  // 2. `processedEvents` — keys events that have NO id. Keying by object
  //    reference (via a WeakSet) processes each id-less event exactly once
  //    without collapsing distinct id-less arrivals onto `undefined`.
  processedIds: Set<string | number>;
  processedEvents: WeakSet<OHEvent>;
  pending: { fileEdits: boolean; bashCommands: boolean };
  lastRefreshAt: number;
  refreshTimer: ReturnType<typeof setTimeout> | null;
}

// Share one active leader and dedup/throttle state per QueryClient so
// mounting this hook in both ChatInterface and FilesTab (desktop split view)
// never double-scans events, double-invalidates queries, or re-renders
// non-leader callers on streaming events — while standalone mounts (mobile
// /panel route or embedded ChatPanel) remain self-sufficient.
const clientStates = new WeakMap<QueryClient, ClientAutoRefreshState>();

function getOrCreateClientState(
  queryClient: QueryClient,
): ClientAutoRefreshState {
  let state = clientStates.get(queryClient);
  if (!state) {
    state = {
      ownerOrder: [],
      listeners: new Set(),
      processedIds: new Set(),
      processedEvents: new WeakSet(),
      pending: { fileEdits: false, bashCommands: false },
      lastRefreshAt: Number.NEGATIVE_INFINITY,
      refreshTimer: null,
    };
    clientStates.set(queryClient, state);
  }
  return state;
}

function notifyOwnerChange(state: ClientAutoRefreshState) {
  for (const listener of state.listeners) {
    listener();
  }
}

const selectEvents = (state: { events: OHEvent[] }) => state.events;
const selectNoEvents = (): OHEvent[] | null => null;

/**
 * Watches the conversation event stream and invalidates the workspace file
 * queries whenever the agent commits a file-editor mutation (create / edit /
 * insert / undo_edit). This keeps the Files tab's list, content view and
 * diff view in sync with what the agent has actually written to disk,
 * without requiring the user to click refresh manually.
 *
 * Bash observations also refresh the git-diff queries (`file_changes` /
 * `file_diff`) and the workspace file tree. A `git commit` or `git push`
 * changes what the Diff view should display, and shell commands can create,
 * delete, or rename workspace files. They deliberately do NOT touch the
 * workspace file-content queries or the workspace mutation counter: bumping
 * the counter reloads canvas iframes, and doing that for every shell command
 * the agent runs would cause constant flicker. Invalidation only refetches
 * actively-mounted queries, so the cost is limited to when the Files tab is
 * open.
 *
 * Multiple mounts against the same `QueryClient` (for example desktop
 * `ChatInterface` + `FilesTab`) elect a single active leader; standby mounts
 * do not subscribe to `useEventStore.events`, preventing redundant scans,
 * re-renders, and duplicate query invalidations.
 */
export function useAutoRefreshFilesOnEdit(): void {
  const queryClient = useQueryClient();
  const instanceIdRef = useRef<symbol | null>(null);
  if (instanceIdRef.current === null) {
    instanceIdRef.current = Symbol("auto-refresh-files-on-edit");
  }
  const instanceId = instanceIdRef.current;

  const subscribeLeader = useCallback(
    (onStoreChange: () => void) => {
      const state = getOrCreateClientState(queryClient);
      state.listeners.add(onStoreChange);
      return () => {
        state.listeners.delete(onStoreChange);
      };
    },
    [queryClient],
  );

  const getLeaderSnapshot = useCallback(() => {
    const state = clientStates.get(queryClient);
    return state?.ownerOrder[0] === instanceId;
  }, [queryClient, instanceId]);

  const isLeader = useSyncExternalStore(
    subscribeLeader,
    getLeaderSnapshot,
    getLeaderSnapshot,
  );

  useEffect(() => {
    const state = getOrCreateClientState(queryClient);
    const previousLeader = state.ownerOrder[0];
    state.ownerOrder.push(instanceId);
    if (state.ownerOrder[0] !== previousLeader) {
      notifyOwnerChange(state);
    }

    return () => {
      const currentState = clientStates.get(queryClient);
      if (!currentState) return;
      const prevLeader = currentState.ownerOrder[0];
      const idx = currentState.ownerOrder.indexOf(instanceId);
      if (idx !== -1) {
        currentState.ownerOrder.splice(idx, 1);
      }
      if (currentState.ownerOrder.length === 0) {
        if (currentState.refreshTimer !== null) {
          clearTimeout(currentState.refreshTimer);
          currentState.refreshTimer = null;
        }
        clientStates.delete(queryClient);
      } else if (currentState.ownerOrder[0] !== prevLeader) {
        notifyOwnerChange(currentState);
      }
    };
  }, [queryClient, instanceId]);

  const events = useEventStore(isLeader ? selectEvents : selectNoEvents);

  const refresh = useCallback(() => {
    const state = clientStates.get(queryClient);
    if (!state) return;
    state.refreshTimer = null;
    state.lastRefreshAt = Date.now();
    const { fileEdits, bashCommands } = state.pending;
    state.pending = { fileEdits: false, bashCommands: false };

    // Editor and bash mutations both change what the git Diff view shows —
    // including the per-file diff content of an already-expanded file.
    // The commits list refreshes too (a `git commit` arrives as a bash
    // observation); per-commit queries (`commit_changes` /
    // `commit_file_diff`) are sha-addressed and immutable, so they are
    // deliberately NOT invalidated.
    queryClient.invalidateQueries({ queryKey: ["file_changes"] });
    queryClient.invalidateQueries({ queryKey: ["file_diff"] });
    queryClient.invalidateQueries({ queryKey: ["git_commits"] });

    if (fileEdits || bashCommands) {
      queryClient.invalidateQueries({ queryKey: ["workspace-files"] });
    }

    if (fileEdits) {
      queryClient.invalidateQueries({ queryKey: ["workspace-file-content"] });
      // Force iframes / <img> tags pointing at the static workspace
      // fileserver to re-fetch. Without this they happily keep showing the
      // stale (browser-cached) bytes even after the agent has rewritten the
      // file on disk — e.g. tweaking style.css would silently have no
      // visible effect on the rendered index.html until the user reloaded
      // the whole canvas.
      useWorkspaceMutationCounter.getState().bump();
    }
  }, [queryClient]);

  useEffect(() => {
    if (!isLeader || !events) return;
    const state = clientStates.get(queryClient);
    if (!state) return;

    if (events.length === 0) {
      state.processedIds.clear();
      return;
    }

    let hasNewFileEdits = false;
    let hasNewBashCommands = false;
    for (const event of events) {
      const id: string | number | undefined =
        "id" in event ? event.id : undefined;
      const alreadyProcessed =
        id !== undefined
          ? state.processedIds.has(id)
          : state.processedEvents.has(event);
      // Inverted predicate so we avoid `continue` (banned by repo lint).
      if (!alreadyProcessed) {
        if (id !== undefined) {
          state.processedIds.add(id);
        } else {
          state.processedEvents.add(event);
        }
        if (isFileMutationObservation(event)) hasNewFileEdits = true;
        else if (isBashObservation(event)) hasNewBashCommands = true;
      }
    }

    if (!hasNewFileEdits && !hasNewBashCommands) return;

    state.pending.fileEdits ||= hasNewFileEdits;
    state.pending.bashCommands ||= hasNewBashCommands;
    if (state.refreshTimer !== null) return;

    const wait = state.lastRefreshAt + REFRESH_THROTTLE_MS - Date.now();
    if (wait <= 0) {
      refresh();
    } else {
      state.refreshTimer = setTimeout(refresh, wait);
    }
  }, [isLeader, events, queryClient, refresh]);
}
