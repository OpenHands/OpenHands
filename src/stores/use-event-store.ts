import { create } from "zustand";
import { isStreamingDeltaEvent } from "#/types/agent-server/type-guards";
import {
  abortStreamingSlot,
  appendStreamingDeltas,
  clearStreamingSlots,
  handleEventForUI,
  openStreamingSlot,
  type StreamingSlotMeta,
  type UIEvent,
} from "#/utils/handle-event-for-ui";
import type {
  DeltaFrame,
  ItemStartedFrame,
} from "#/types/agent-server/session-frames";

export type OHEvent = UIEvent;

/**
 * Cap on the events a conversation keeps in memory. The store grows with
 * every live event of a long-running session, so oldest events are evicted
 * beyond this window. `eventIds` is never trimmed — it is the dedupe set
 * that keeps socket replays from re-running non-idempotent side effects —
 * and `historyPagination` (the server-side scroll-up cursor) is untouched,
 * so "load older" keeps paging the server correctly. Pages the user
 * explicitly loaded (history prepends) are protected from live-growth
 * eviction and are held under a separate budget
 * (`MAX_PREPENDED_EVENTS_PER_CONVERSATION`); the oldest prepended pages are
 * evicted only when that budget is exceeded. The store therefore stays
 * bounded overall at MAX_EVENTS_PER_CONVERSATION +
 * MAX_PREPENDED_EVENTS_PER_CONVERSATION durable events.
 */
export const MAX_EVENTS_PER_CONVERSATION = 2000;

/**
 * Separate budget for pages the user explicitly loaded via "load older"
 * (history prepends). Prepended events are protected from live-growth
 * eviction; they are evicted, oldest first, only when this budget is
 * exceeded — so the store stays bounded overall at
 * MAX_EVENTS_PER_CONVERSATION + MAX_PREPENDED_EVENTS_PER_CONVERSATION
 * durable events (plus transient streaming slots).
 */
export const MAX_PREPENDED_EVENTS_PER_CONVERSATION = 1000;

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

/**
 * A `seq` interval the resume cursor stepped over because the server
 * skipped those events as unreadable. Recorded instead of silently
 * dropped: refetching cannot restore them (the server never resends
 * them), so the conversation carries an explicit record that the UI can
 * surface.
 */
export interface SkippedEventRange {
  from: number;
  to: number;
}

/**
 * Evict the oldest events once a live append pushes the store past its
 * budgets. Pages the user loaded (history prepends) and live events are
 * bounded separately: the prepend budget is drained first, then live growth
 * consumes the oldest *live* events — which sit right after the prepended
 * segment — so the user's loaded pages survive live traffic. Ordering is
 * preserved (head-trim of chronologically sorted lists), and `eventIds`
 * deliberately keeps every id.
 */
const trimToCap = (state: EventState): EventState => {
  const isPrepended = (event: OHEvent): boolean => {
    const eventId = getEventId(event);
    return eventId !== undefined && state.prependedEventIds.has(eventId);
  };

  let prependedCount = 0;
  let liveCount = 0;
  for (const event of state.events) {
    if (isPrepended(event)) prependedCount += 1;
    else liveCount += 1;
  }

  let prependedToEvict = prependedCount - MAX_PREPENDED_EVENTS_PER_CONVERSATION;
  let liveToEvict = liveCount - MAX_EVENTS_PER_CONVERSATION;
  if (prependedToEvict <= 0 && liveToEvict <= 0) return state;

  const events: OHEvent[] = [];
  const evictedEvents = new Set<OHEvent>();
  const evictedIds = new Set<string | number>();
  for (const event of state.events) {
    const prepended = isPrepended(event);
    if (prepended && prependedToEvict > 0) {
      prependedToEvict -= 1;
    } else if (!prepended && liveToEvict > 0) {
      liveToEvict -= 1;
    } else {
      events.push(event);
      continue;
    }
    evictedEvents.add(event);
    const eventId = getEventId(event);
    if (eventId !== undefined) evictedIds.add(eventId);
  }

  // Only the prepend budget removes ids from `prependedEventIds`; `eventIds`
  // is never trimmed.
  const prependedEventIds =
    state.prependedEventIds.size === 0 || evictedIds.size === 0
      ? state.prependedEventIds
      : new Set(
          [...state.prependedEventIds].filter((id) => !evictedIds.has(id)),
        );

  // `uiEvents` must evict exactly the durable events `events` evicted, or the
  // two lists drift apart once prepends are protected. Streaming slots always
  // survive eviction: dropping an open one would orphan an in-flight bubble.
  const uiEvents = state.uiEvents.filter((event) => {
    if (isStreamingDeltaEvent(event)) return true;
    if (evictedEvents.has(event)) return false;
    const eventId = getEventId(event);
    return eventId === undefined || !evictedIds.has(eventId);
  });

  return { ...state, events, uiEvents, prependedEventIds };
};

export interface EventState {
  events: OHEvent[];
  eventIds: Set<string | number>;
  /**
   * Ids of events inserted by a `history.prepend` ("load older") call. They
   * are protected from live-growth eviction and bounded by
   * `MAX_PREPENDED_EVENTS_PER_CONVERSATION`. An id leaves this set only when
   * its prepended event is evicted by that budget — never from `eventIds`.
   */
  prependedEventIds: Set<string | number>;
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
  /**
   * `seq` intervals the resume cursor stepped over because the server
   * skipped those events as unreadable. Cleared with the conversation.
   */
  skippedEventRanges: SkippedEventRange[];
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
  /**
   * Record a `seq` interval the resume cursor stepped over. Distinct gaps
   * are kept once each; a conversation switch clears them.
   */
  recordSkippedEventRange: (from: number, to: number) => void;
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
  prependedEventIds: new Set(),
  uiEvents: [],
  loadedConversationId: null,
  loadedConversationScope: null,
  historyPagination: null,
  skippedEventRanges: [],
  addEvent: (event: OHEvent) =>
    set((state) => trimToCap(applyAddEvent(state, event))),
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
      // Only ids that first arrive in a prepend page are reclassified; an
      // event seen live before stays a live-segment event.
      const prependedEventIds = history?.prepend
        ? new Set(state.prependedEventIds)
        : state.prependedEventIds;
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
            if (history?.prepend) {
              prependedEventIds.add(eventId);
            }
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
      const sorted = sortEventState(
        {
          ...state,
          events,
          eventIds,
          prependedEventIds,
          uiEvents,
          historyPagination,
        },
        compare,
      );
      // A prepend skips the live cap: step 2 of the trim only ever evicts
      // live-segment events, which a prepend does not add. It is still bounded
      // by the prepend budget (step 1), so one huge page cannot grow the store
      // without limit.
      return trimToCap(sorted);
    }),
  clearEvents: () =>
    set(() => ({
      events: [],
      eventIds: new Set(),
      prependedEventIds: new Set(),
      uiEvents: [],
      loadedConversationId: null,
      loadedConversationScope: null,
      historyPagination: null,
      skippedEventRanges: [],
    })),
  clearEventsForConversation: (conversationId: string | null, scope = null) =>
    set(() => ({
      events: [],
      eventIds: new Set(),
      prependedEventIds: new Set(),
      uiEvents: [],
      loadedConversationId: conversationId,
      loadedConversationScope: scope,
      historyPagination: null,
      skippedEventRanges: [],
    })),
  recordSkippedEventRange: (from: number, to: number) =>
    set((state) =>
      state.skippedEventRanges.some(
        (range) => range.from === from && range.to === to,
      )
        ? state
        : {
            ...state,
            skippedEventRanges: [...state.skippedEventRanges, { from, to }],
          },
    ),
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
