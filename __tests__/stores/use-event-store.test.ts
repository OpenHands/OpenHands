import { act, renderHook } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { useEventStore } from "#/stores/use-event-store";
import { isStreamingDeltaEvent } from "#/types/agent-server/type-guards";
import {
  ActionEvent,
  MessageEvent,
  ObservationEvent,
  SecurityRisk,
} from "#/types/agent-server/core";
import { StreamingDeltaEvent } from "#/types/agent-server/core/events/streaming-delta-event";

const mockUserMessageEvent: MessageEvent = {
  id: "test-event-1",
  timestamp: Date.now().toString(),
  source: "user",
  llm_message: {
    role: "user",
    content: [{ type: "text", text: "Hello, world!" }],
  },
  activated_skills: [],
  extended_content: [],
};

const mockActionEvent: ActionEvent = {
  id: "test-action-1",
  timestamp: Date.now().toString(),
  source: "agent",
  thought: [{ type: "text", text: "I need to execute a bash command" }],
  thinking_blocks: [],
  action: {
    kind: "ExecuteBashAction",
    command: "echo hello",
    is_input: false,
    timeout: null,
    reset: false,
  },
  tool_name: "execute_bash",
  tool_call_id: "call_123",
  tool_call: {
    id: "call_123",
    type: "function",
    function: {
      name: "execute_bash",
      arguments: '{"command": "echo hello"}',
    },
  },
  llm_response_id: "response_123",
  security_risk: SecurityRisk.UNKNOWN,
};

const mockObservationEvent: ObservationEvent = {
  id: "test-observation-1",
  timestamp: Date.now().toString(),
  source: "environment",
  tool_name: "execute_bash",
  tool_call_id: "call_123",
  observation: {
    kind: "ExecuteBashObservation",
    content: [{ type: "text", text: "hello\n" }],
    command: "echo hello",
    exit_code: 0,
    error: false,
    timeout: false,
    metadata: {
      exit_code: 0,
      pid: 12345,
      username: "user",
      hostname: "localhost",
      working_dir: "/home/user",
      py_interpreter_path: null,
      prefix: "",
      suffix: "",
    },
  },
  action_id: "test-action-1",
};

const mockAgentMessageEvent: MessageEvent = {
  ...mockUserMessageEvent,
  id: "test-agent-message-1",
  source: "agent",
  llm_message: {
    role: "assistant",
    content: [{ type: "text", text: "partial text, finished" }],
  },
};

const makeUserMessageEvent = (id: string, timestamp: string): MessageEvent => ({
  ...mockUserMessageEvent,
  id,
  timestamp,
});

describe("useEventStore", () => {
  it("should render initial state correctly", () => {
    const { result } = renderHook(() => useEventStore());
    expect(result.current.events).toEqual([]);
  });

  it("should add an event to the store", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.addEvent(mockUserMessageEvent);
    });

    expect(result.current.events).toEqual([mockUserMessageEvent]);
  });

  it("should retrieve events whose actions are replaced by their observations", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.addEvent(mockUserMessageEvent);
      result.current.addEvent(mockActionEvent);
      result.current.addEvent(mockObservationEvent);
    });

    expect(result.current.uiEvents).toEqual([
      mockUserMessageEvent,
      mockObservationEvent,
    ]);
  });

  it("should bulk-add events and sort them chronologically", () => {
    const { result } = renderHook(() => useEventStore());

    const newest = makeUserMessageEvent("evt-newest", "2024-03-01T00:00:00Z");
    const middle = makeUserMessageEvent("evt-middle", "2024-02-01T00:00:00Z");
    const oldest = makeUserMessageEvent("evt-oldest", "2024-01-01T00:00:00Z");

    // Seed with the newest event, then bulk-prepend older ones (the
    // pagination-on-scroll case). The store should re-sort chronologically.
    act(() => {
      result.current.addEvent(newest);
      result.current.addEvents([oldest, middle]);
    });

    expect(result.current.events.map((event) => event.id)).toEqual([
      "evt-oldest",
      "evt-middle",
      "evt-newest",
    ]);
  });

  it("prepends tied history in server order without moving existing slots or duplicating rows", () => {
    const timestamp = "2024-06-01T00:00:00Z";
    const recent = { ...makeUserMessageEvent("recent", timestamp), seq: 10 };
    const older = makeUserMessageEvent("older", timestamp);
    const oldest = makeUserMessageEvent("oldest", timestamp);
    const store = useEventStore.getState();
    store.addEvents([recent], { nextPageId: "older-page", hasMore: true });
    store.openStreamingSlot({
      type: "item_started",
      item_id: "stream",
      anchor_seq: 10,
    });
    const slot = useEventStore.getState().uiEvents[1];
    store.addEvents([oldest, older, { ...recent }], {
      nextPageId: null,
      hasMore: false,
      prepend: true,
    });
    expect(useEventStore.getState().events).toEqual([oldest, older, recent]);
    expect(useEventStore.getState().uiEvents).toEqual([
      oldest,
      older,
      recent,
      slot,
    ]);
    expect(useEventStore.getState().uiEvents[3]).toBe(slot);
    store.addEvent(makeUserMessageEvent("live", timestamp));
    expect(useEventStore.getState().uiEvents.map((event) => event.id)).toEqual([
      "oldest",
      "older",
      "recent",
      "stream",
      "live",
    ]);
  });

  it("refreshes the initial history frontier until backfill starts, independently of live or planner events", () => {
    const store = useEventStore.getState();
    const recent = makeUserMessageEvent("recent", "2024-06-01T00:00:00Z");
    store.addEvents([recent], { nextPageId: null, hasMore: false });
    store.addEvents([recent], { nextPageId: "refreshed-page", hasMore: true });
    const pagination = useEventStore.getState().historyPagination;
    expect(pagination).toMatchObject({
      nextPageId: "refreshed-page",
      hasMore: true,
    });
    store.addEvent({
      ...makeUserMessageEvent("planner", recent.timestamp),
      isFromPlanningAgent: true,
    });
    expect(useEventStore.getState().historyPagination).toBe(pagination);
    store.clearEventsForConversation("another-conversation", "another-scope");
    expect(useEventStore.getState().historyPagination).toBeNull();
  });

  it("should de-duplicate events on bulk add", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.addEvent(mockUserMessageEvent);
      result.current.addEvents([mockUserMessageEvent, mockActionEvent]);
    });

    expect(result.current.events).toHaveLength(2);
  });

  it("keeps streaming slots out of the durable event log and eventIds", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.addEvent(mockUserMessageEvent);
      result.current.openStreamingSlot({
        type: "item_started",
        item_id: "item-1",
      });
      for (let i = 0; i < 1000; i += 1) {
        result.current.appendStreamingDeltas([
          {
            type: "delta",
            item_id: "item-1",
            attempt: 1,
            order: i,
            content: "x",
          },
        ]);
      }
    });

    // The slot renders, but `events` and `eventIds` only ever hold durable
    // records — the slot's id IS the coming message's id, so tracking it would
    // dedupe the real message away.
    expect(result.current.events).toEqual([mockUserMessageEvent]);
    expect(result.current.eventIds.size).toBe(1);
    expect(result.current.uiEvents).toHaveLength(2);
    expect(
      (result.current.uiEvents[1] as StreamingDeltaEvent).content,
    ).toHaveLength(1000);
  });

  it("retires a slot when the durable event with its id arrives", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.openStreamingSlot({
        type: "item_started",
        item_id: mockAgentMessageEvent.id,
      });
      result.current.appendStreamingDeltas([
        {
          type: "delta",
          item_id: mockAgentMessageEvent.id,
          attempt: 1,
          order: 0,
          content: "partial",
        },
      ]);
      result.current.addEvent(mockAgentMessageEvent);
    });

    expect(result.current.uiEvents).toEqual([mockAgentMessageEvent]);
    expect(result.current.events).toEqual([mockAgentMessageEvent]);
  });

  it("clears only the addressed socket's slots", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.openStreamingSlot({
        type: "item_started",
        item_id: "main-item",
      });
      result.current.openStreamingSlot(
        { type: "item_started", item_id: "plan-item" },
        { isFromPlanningAgent: true },
      );
      result.current.clearStreamingSlots();
    });

    expect(result.current.uiEvents.map((event) => event.id)).toEqual([
      "plan-item",
    ]);

    act(() => {
      result.current.clearStreamingSlots(true);
    });
    expect(result.current.uiEvents).toEqual([]);
  });

  it("should apply action-to-observation UI replacement during bulk add", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.addEvents([
        mockUserMessageEvent,
        mockActionEvent,
        mockObservationEvent,
      ]);
    });

    expect(result.current.uiEvents).toEqual([
      mockUserMessageEvent,
      mockObservationEvent,
    ]);
  });

  it("should clear all events when clearEvents is called", () => {
    const { result } = renderHook(() => useEventStore());

    // Add some events first
    act(() => {
      result.current.addEvent(mockUserMessageEvent);
      result.current.addEvent(mockActionEvent);
    });

    // Verify events were added
    expect(result.current.events).toHaveLength(2);
    expect(result.current.uiEvents).toHaveLength(2);

    // Clear events
    act(() => {
      result.current.clearEvents();
    });

    // Verify events were cleared
    expect(result.current.events).toEqual([]);
    expect(result.current.uiEvents).toEqual([]);
  });
});

describe("event store cap", () => {
  let counter = 0;
  function makeEvent(offsetMinutes: number): MessageEvent {
    counter += 1;
    return {
      ...mockUserMessageEvent,
      id: `cap-event-${counter}`,
      // Lexicographic ordering matches chronological ordering here.
      timestamp: (Date.now() + offsetMinutes).toString(),
    };
  }

  beforeEach(() => {
    act(() => useEventStore.getState().clearEvents());
  });

  it("keeps the newest events and every id once live appends exceed the cap", () => {
    const { result } = renderHook(() => useEventStore());
    const incoming = Array.from({ length: 2005 }, (_, i) =>
      makeEvent(i * 1000),
    );

    act(() => {
      result.current.addEvents(incoming);
    });

    expect(result.current.events).toHaveLength(2000);
    expect(result.current.uiEvents).toHaveLength(2000);
    // The oldest events were evicted; the newest are intact and ordered.
    expect(result.current.events[0].id).toBe(incoming[5].id);
    expect(result.current.events[result.current.events.length - 1].id).toBe(
      incoming[2004].id,
    );
    // Evicted ids still dedupe: replaying them must not re-append.
    act(() => {
      result.current.addEvents([incoming[0], incoming[1]]);
    });
    expect(result.current.events).toHaveLength(2000);
    expect(result.current.eventIds.size).toBe(2005);
  });

  it("does not trim pages the user explicitly loaded (history prepends)", () => {
    const { result } = renderHook(() => useEventStore());
    const tail = Array.from({ length: 2000 }, (_, i) => makeEvent(i * 1000));
    const olderPage = Array.from({ length: 50 }, (_, i) =>
      makeEvent(-1000000 - i * 1000),
    );

    act(() => {
      result.current.addEvents(tail, {
        nextPageId: "page-2",
        hasMore: true,
      });
    });
    act(() => {
      result.current.addEvents(olderPage, {
        nextPageId: null,
        hasMore: false,
        prepend: true,
      });
    });

    expect(result.current.events).toHaveLength(2050);
    expect(result.current.uiEvents).toHaveLength(2050);
  });

  it("live append after a prepend keeps the prepended page", () => {
    const { result } = renderHook(() => useEventStore());
    const tail = Array.from({ length: 2000 }, (_, i) => makeEvent(i * 1000));
    // Oldest first, all older than the tail.
    const olderPage = Array.from({ length: 50 }, (_, i) =>
      makeEvent(-1049000 + i * 1000),
    );
    const live = Array.from({ length: 10 }, (_, i) =>
      makeEvent(10000000 + i * 1000),
    );

    act(() => {
      result.current.addEvents(tail, {
        nextPageId: "page-2",
        hasMore: true,
      });
    });
    act(() => {
      result.current.addEvents(olderPage, {
        nextPageId: "page-3",
        hasMore: true,
        prepend: true,
      });
    });
    // Live growth pushes the store past the live cap.
    act(() => {
      for (const event of live) {
        result.current.addEvent(event);
      }
    });

    const eventIds = new Set(result.current.events.map((event) => event.id));
    // Every prepended event survives live-growth eviction, in both lists.
    for (const event of olderPage) {
      expect(eventIds.has(event.id)).toBe(true);
      expect(result.current.uiEvents.some((ui) => ui.id === event.id)).toBe(
        true,
      );
    }
    expect(result.current.events).toHaveLength(2050);
    expect(result.current.uiEvents).toHaveLength(2050);
    expect(result.current.events[0].id).toBe(olderPage[0].id);
    // The oldest *live* events were evicted instead.
    for (const event of tail.slice(0, 10)) {
      expect(eventIds.has(event.id)).toBe(false);
    }
    expect(eventIds.has(tail[10].id)).toBe(true);
    expect(result.current.events[result.current.events.length - 1].id).toBe(
      live[live.length - 1].id,
    );
    // Ids are never removed from the dedupe set.
    expect(result.current.eventIds.size).toBe(2060);
  });

  it("bounds the prepended segment separately from the live cap", () => {
    const { result } = renderHook(() => useEventStore());
    const tail = Array.from({ length: 100 }, (_, i) => makeEvent(i * 1000));
    // 1200 older events, oldest first, all older than the tail.
    const older = Array.from({ length: 1200 }, (_, i) =>
      makeEvent(-5000000 + i * 1000),
    );

    act(() => {
      result.current.addEvents(tail, {
        nextPageId: "page-2",
        hasMore: true,
      });
    });
    // "Load older" twice: the second page is older than the first.
    act(() => {
      result.current.addEvents(older.slice(600), {
        nextPageId: "page-3",
        hasMore: true,
        prepend: true,
      });
    });
    act(() => {
      result.current.addEvents(older.slice(0, 600), {
        nextPageId: "page-4",
        hasMore: true,
        prepend: true,
      });
    });

    const eventIds = new Set(result.current.events.map((event) => event.id));
    const prepended = result.current.events.filter((event) =>
      older.some((page) => page.id === event.id),
    );
    expect(prepended).toHaveLength(1000);
    // The newest 1000 prepended events are kept; the oldest 200 are evicted.
    for (const event of older.slice(0, 200)) {
      expect(eventIds.has(event.id)).toBe(false);
    }
    for (const event of older.slice(200)) {
      expect(eventIds.has(event.id)).toBe(true);
    }
    // The live tail is fully intact.
    for (const event of tail) {
      expect(eventIds.has(event.id)).toBe(true);
    }
    expect(result.current.events).toHaveLength(1100);
    expect(result.current.prependedEventIds.size).toBe(1000);
  });

  it("evicted ids still dedupe after a protected prepend is trimmed", () => {
    const { result } = renderHook(() => useEventStore());
    const tail = Array.from({ length: 2000 }, (_, i) => makeEvent(i * 1000));
    const olderPage = Array.from({ length: 50 }, (_, i) =>
      makeEvent(-1000000 - i * 1000),
    );
    const live = Array.from({ length: 10 }, (_, i) =>
      makeEvent(10000000 + i * 1000),
    );

    act(() => {
      result.current.addEvents(tail, { nextPageId: "page-2", hasMore: true });
    });
    act(() => {
      result.current.addEvents(olderPage, {
        nextPageId: "page-3",
        hasMore: true,
        prepend: true,
      });
    });
    act(() => {
      for (const event of live) {
        result.current.addEvent(event);
      }
    });

    const evicted = tail.slice(0, 10);
    for (const event of evicted) {
      expect(result.current.eventIds.has(event.id)).toBe(true);
    }

    // Replaying an evicted event must not re-append it.
    act(() => {
      result.current.addEvents(evicted);
    });
    expect(result.current.events).toHaveLength(2050);
    expect(
      result.current.events.some((event) => event.id === evicted[0].id),
    ).toBe(false);

    // A streaming slot cannot reopen for an evicted durable event.
    act(() => {
      result.current.openStreamingSlot({
        type: "item_started",
        item_id: evicted[0].id,
      });
    });
    expect(
      result.current.uiEvents.some(
        (event) => isStreamingDeltaEvent(event) && event.id === evicted[0].id,
      ),
    ).toBe(false);
  });

  it("never evicts an open streaming slot", () => {
    const { result } = renderHook(() => useEventStore());
    const incoming = Array.from({ length: 2000 }, (_, i) =>
      makeEvent(i * 1000),
    );

    act(() => {
      result.current.addEvents(incoming);
      result.current.openStreamingSlot({
        type: "item_started",
        item_id: "streaming-item-1",
      });
    });
    // More live events push the store past the cap again.
    act(() => {
      result.current.addEvents([makeEvent(99999999)]);
    });

    expect(result.current.events).toHaveLength(2000);
    const slot = result.current.uiEvents.find(
      (event) =>
        isStreamingDeltaEvent(event) && event.id === "streaming-item-1",
    );
    expect(slot).toBeDefined();
  });
});

describe("event store skipped seq ranges", () => {
  beforeEach(() => {
    act(() => useEventStore.getState().clearEvents());
  });

  it("records a skipped range and reports it once per distinct gap", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.recordSkippedEventRange(5, 9);
      result.current.recordSkippedEventRange(5, 9);
      result.current.recordSkippedEventRange(12, 13);
    });

    expect(result.current.skippedEventRanges).toEqual([
      { from: 5, to: 9 },
      { from: 12, to: 13 },
    ]);
  });

  it("resets skipped ranges with the conversation's events", () => {
    const { result } = renderHook(() => useEventStore());

    act(() => {
      result.current.recordSkippedEventRange(1, 2);
      result.current.clearEventsForConversation("conv-1");
    });

    expect(result.current.skippedEventRanges).toEqual([]);
    expect(result.current.loadedConversationId).toBe("conv-1");
  });
});
