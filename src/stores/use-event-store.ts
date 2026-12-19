import { create } from "zustand";
import {
  abortStreamingSlot,
  appendStreamingDeltas,
  clearStreamingSlots,
  handleEventForUI,
  openStreamingSlot,
  type StreamingSlotMeta,
  type UIEvent,
} from "#/utils/handle-event-for-ui";
import {
  isActionEvent,
  isObservationEvent,
  isUserRejectObservation,
} from "#/types/agent-server/type-guards";
import type {
  DeltaFrame,
  ItemStartedFrame,
} from "#/types/agent-server/session-frames";

export type OHEvent = UIEvent;

const getEventId = (event: OHEvent): string | number | undefined =>
  "id" in event ? event.id : undefined;

const getEventTimestamp = (event: OHEvent): string | undefined =>
  "timestamp" in event ? event.timestamp : undefined;

/**
 * Compare two events by timestamp for sorting.
 * Events without timestamps are placed at the end.
 */
const compareEventsByTimestamp = (a: OHEvent, b: OHEvent): number => {
  const timestampA = getEventTimestamp(a);
  const timestampB = getEventTimestamp(b);

  // Events without timestamps go to the end
  if (!timestampA && !timestampB) return 0;
  if (!timestampA) return 1;
  if (!timestampB) return -1;

  // Compare ISO timestamp strings (lexicographic comparison works for ISO format)
  return timestampA.localeCompare(timestampB);
};

/**
 * Check if the new event needs sorting (i.e., it's out of order).
 * Returns true if the new event's timestamp is earlier than the last event's timestamp.
 */
const needsSorting = (events: OHEvent[], newEvent: OHEvent): boolean => {
  if (events.length === 0) return false;

  const lastEvent = events[events.length - 1];
  const lastTimestamp = getEventTimestamp(lastEvent);
  const newTimestamp = getEventTimestamp(newEvent);

  // If either event doesn't have a timestamp, don't sort
  if (!lastTimestamp || !newTimestamp) return false;

  // Sort needed if new event's timestamp is earlier than last event's timestamp
  return newTimestamp < lastTimestamp;
};

interface HistoryPage {
  nextPageId: string | null;
  hasMore: boolean;
  /** Older pages precede the loaded tail, including equal-timestamp events. */
  prepend?: boolean;
}

export interface EventState {
  events: OHEvent[];
  eventIds: Set<string | number>;
  uiEvents: OHEvent[];
  /**
   * The conversation whose events currently populate the store. The store is
   * global (not keyed by conversation), so the conversation route uses this to
   * tell a genuine conversation switch apart from a remount of the *same*
   * conversation (e.g. navigating to Settings and back) — only the former
   * should clear the accumulated events.
   */
  loadedConversationId: string | null;
  loadedConversationScope: string | null;
  /** Main conversation REST continuation; live/planning events never change it. */
  historyPagination: {
    nextPageId: string | null;
    hasMore: boolean;
    hasLoadedOlder: boolean;
  } | null;
  addEvent: (event: OHEvent) => void;
  /**
   * Bulk-insert events. Used for the initial REST history load and for
   * "scroll up to load older" pagination. Newly-added events are de-duped
   * against the existing store and the combined list is re-sorted by
   * timestamp so older pages drop into the correct position.
   */
  addEvents: (events: OHEvent[], history?: HistoryPage) => void;
  /**
   * Clear all events. Also resets `loadedConversationId` to `null` so the
   * store never claims to hold a conversation whose events have been wiped —
   * the invariant (`loadedConversationId` reflects the conversation whose
   * events are in the arrays) holds even for a standalone clear.
   */
  clearEvents: () => void;
  /**
   * Atomically clear all events and record which conversation is now loaded.
   * Collapsing the reset and the bookkeeping into a single `set` keeps the
   * store invariant enforced at the boundary, rather than relying on every
   * call-site to invoke a clear and a `loadedConversationId` setter in the
   * right order.
   */
  clearEventsForConversation: (
    conversationId: string | null,
    scope?: string | null,
  ) => void;
  /**
   * Streaming slots. They live only in `uiEvents`: nothing reads `events` for
   * provisional text, and keeping them out means their id — which is the id
   * the durable event will carry — can never be mistaken for one already seen
   * and dedupe the real message away.
   */
  openStreamingSlot: (
    frame: ItemStartedFrame,
    meta?: StreamingSlotMeta,
  ) => void;
  appendStreamingDeltas: (
    frames: DeltaFrame[],
    meta?: StreamingSlotMeta,
  ) => void;
  abortStreamingSlot: (itemId: string, attempt?: number) => void;
  /** Discard every open slot for one socket (on connect and disconnect). */
  clearStreamingSlots: (isFromPlanningAgent?: boolean) => void;
}

const appendEvent = (state: EventState, event: OHEvent): EventState => {
  const eventId = getEventId(event);

  // Deduplicate: skip if event with same id already exists (O(1) lookup)
  if (eventId !== undefined && state.eventIds.has(eventId)) {
    return state;
  }

  const newEventIds =
    eventId !== undefined
      ? new Set(state.eventIds).add(eventId)
      : state.eventIds;

  return {
    ...state,
    events: [...state.events, event],
    eventIds: newEventIds,
    uiEvents: handleEventForUI(event, state.uiEvents),
  };
};

/**
 * Pages are projected in arrival order, so a page boundary can land an
 * observation before the action it answers; `handleEventForUI` then cannot
 * replace anything and the later action appends a second card. Once an older
 * page merges, re-apply the replacement rule over the projected list so each
 * observation sits where its action was. The list is already in display order,
 * so this only settles which row survives, not where it goes.
 */
const replayActionReplacements = (uiEvents: OHEvent[]): OHEvent[] => {
  const byId = new Map<string | number, OHEvent>();
  for (const event of uiEvents) {
    const id = getEventId(event);
    if (id !== undefined) byId.set(id, event);
  }

  const answeredActionIds = new Set<string | number>();
  for (const event of uiEvents) {
    if (!isObservationEvent(event) && !isUserRejectObservation(event)) continue;
    const action = byId.get(event.action_id);
    if (!action || !isActionEvent(action)) continue;
    const kind = action.action.kind;
    if (kind === "ThinkAction" || kind === "FinishAction") continue;
    answeredActionIds.add(event.action_id);
  }

  if (answeredActionIds.size === 0) return uiEvents;
  return uiEvents.filter((event) => {
    const id = getEventId(event);
    return !(
      id !== undefined &&
      isActionEvent(event) &&
      answeredActionIds.has(id)
    );
  });
};

const sortEventState = (
  state: EventState,
  compare = compareEventsByTimestamp,
): EventState => ({
  ...state,
  events: [...state.events].sort(compare),
  uiEvents: [...state.uiEvents].sort(compare),
});

const applyAddEvent = (state: EventState, event: OHEvent): EventState => {
  const next = appendEvent(state, event);
  if (next === state) {
    return state;
  }

  if (
    !needsSorting(state.events, event) &&
    !needsSorting(state.uiEvents, event)
  ) {
    return next;
  }

  return sortEventState(next);
};

export const useEventStore = create<EventState>()((set) => ({
  events: [],
  eventIds: new Set(),
  uiEvents: [],
  loadedConversationId: null,
  loadedConversationScope: null,
  historyPagination: null,
  addEvent: (event: OHEvent) => set((state) => applyAddEvent(state, event)),
  addEvents: (incoming: OHEvent[], history?: HistoryPage) =>
    set((state) => {
      // A refreshed tail can update the initial frontier (including Cloud's
      // early persisted page). Once backfilling starts, keep its continuation
      // across tail refetches and remounts until this conversation is cleared.
      const historyPagination =
        history && (history.prepend || !state.historyPagination?.hasLoadedOlder)
          ? {
              nextPageId: history.nextPageId,
              hasMore: history.hasMore,
              hasLoadedOlder: !!history.prepend,
            }
          : state.historyPagination;
      if (incoming.length === 0) {
        return historyPagination === state.historyPagination
          ? state
          : { ...state, historyPagination };
      }

      const eventIds = new Set(state.eventIds);
      const events = [...state.events];
      let uiEvents = [...state.uiEvents];
      const incomingOrder = new Map<OHEvent, number>();

      for (const event of incoming) {
        const eventId = getEventId(event);
        const isDuplicate = eventId !== undefined && eventIds.has(eventId);

        if (!isDuplicate) {
          incomingOrder.set(event, incomingOrder.size);
          if (eventId !== undefined) {
            eventIds.add(eventId);
          }
          events.push(event);
          uiEvents = handleEventForUI(event, uiEvents);
        }
      }

      if (incomingOrder.size === 0) {
        return historyPagination === state.historyPagination
          ? state
          : { ...state, historyPagination };
      }

      // Stable timestamp sorting alone appends older boundary ties after the
      // loaded tail. Rank only newly inserted page rows ahead of existing ties;
      // existing rows and provisional slots retain their relative positions.
      const compare = history?.prepend
        ? (a: OHEvent, b: OHEvent) =>
            compareEventsByTimestamp(a, b) ||
            (incomingOrder.get(a) ?? incomingOrder.size) -
              (incomingOrder.get(b) ?? incomingOrder.size)
        : compareEventsByTimestamp;
      const next = sortEventState(
        { ...state, events, eventIds, uiEvents, historyPagination },
        compare,
      );
      return history?.prepend
        ? { ...next, uiEvents: replayActionReplacements(next.uiEvents) }
        : next;
    }),
  clearEvents: () =>
    set(() => ({
      events: [],
      eventIds: new Set(),
      uiEvents: [],
      loadedConversationId: null,
      loadedConversationScope: null,
      historyPagination: null,
    })),
  clearEventsForConversation: (conversationId: string | null, scope = null) =>
    set(() => ({
      events: [],
      eventIds: new Set(),
      uiEvents: [],
      loadedConversationId: conversationId,
      loadedConversationScope: scope,
      historyPagination: null,
    })),
  openStreamingSlot: (frame: ItemStartedFrame, meta: StreamingSlotMeta = {}) =>
    set((state) => {
      // Symmetric with `appendStreamingDeltas`: the durable event being in
      // the store means the stream is over, and a slot opened now could never
      // be retired — `appendEvent` dedupes the durable frame before
      // `handleEventForUI` could replace it.
      if (state.eventIds.has(frame.item_id)) {
        return state;
      }
      const uiEvents = openStreamingSlot(frame, state.uiEvents, meta);
      return uiEvents === state.uiEvents ? state : { ...state, uiEvents };
    }),
  appendStreamingDeltas: (frames: DeltaFrame[], meta: StreamingSlotMeta = {}) =>
    set((state) => {
      const uiEvents = appendStreamingDeltas(frames, state.uiEvents, {
        ...meta,
        // The durable event carries the item's id, so seeing it means the
        // stream is over and a straggling delta must not reopen it.
        isFinished: (itemId) => state.eventIds.has(itemId),
      });
      return uiEvents === state.uiEvents ? state : { ...state, uiEvents };
    }),
  abortStreamingSlot: (itemId: string, attempt?: number) =>
    set((state) => {
      const uiEvents = abortStreamingSlot(itemId, state.uiEvents, attempt);
      return uiEvents === state.uiEvents ? state : { ...state, uiEvents };
    }),
  clearStreamingSlots: (isFromPlanningAgent = false) =>
    set((state) => {
      const uiEvents = clearStreamingSlots(state.uiEvents, isFromPlanningAgent);
      return uiEvents === state.uiEvents ? state : { ...state, uiEvents };
    }),
}));

// In dev builds, expose the store on `window` so that fixture/preview
// scripts (e.g. .pr/issue-132 demo capture) can inject synthetic events
// without round-tripping through the agent-server. Tree-shaken in
// production builds via `import.meta.env.DEV`.
if (
  typeof window !== "undefined" &&
  typeof import.meta !== "undefined" &&
  (import.meta as { env?: { DEV?: boolean } }).env?.DEV
) {
  (
    window as unknown as { __OH_EVENT_STORE__?: typeof useEventStore }
  ).__OH_EVENT_STORE__ = useEventStore;
}
