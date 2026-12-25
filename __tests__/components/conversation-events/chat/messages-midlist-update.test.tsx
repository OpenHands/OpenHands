import { render as renderReact, screen } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Messages } from "#/components/conversation-events/chat/messages";
import { appendStreamingDeltas } from "#/utils/handle-event-for-ui";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import type { StreamingDeltaEvent } from "#/types/agent-server/core/events/streaming-delta-event";

const { rowEvents } = vi.hoisted(() => ({ rowEvents: new Set<string>() }));

// Records which event each row rendered: that is how the suite observes what
// the list actually rendered rather than what it was handed. The row prints
// the slot's plain text instead of mounting the real bubble, whose smooth
// reveal needs animation frames.
vi.mock("#/components/conversation-events/chat/event-message", async () => {
  const ReactModule = await import("react");
  return {
    EventMessage: ({ event }: { event: OpenHandsEvent }) => {
      rowEvents.add(String(event.id));
      const isSlot = "kind" in event && event.kind === "StreamingDeltaEvent";
      return ReactModule.createElement(
        "div",
        { "data-testid": `event-${event.id}` },
        isSlot ? (event as StreamingDeltaEvent).content : null,
      );
    },
  };
});

// `renderWithProviders` builds its wrapper inline, so RTL's `rerender` would
// remount the list and the memo comparator would never run. Rendering with a
// shared `Providers` element keeps the list mounted, so every decision under
// test is the memo comparator's.
const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: false } },
});
function Providers({ children }: { children?: ReactNode }) {
  return (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

const SLOT_ID = "live-stream";

const slot = (content: string): StreamingDeltaEvent => ({
  id: SLOT_ID,
  timestamp: "2026-08-30T00:00:01Z",
  source: "agent",
  kind: "StreamingDeltaEvent",
  content,
  reasoning_content: null,
});

const userMessage = (id: string): OpenHandsEvent =>
  ({
    id,
    timestamp: "2026-08-30T00:00:02Z",
    source: "user",
    llm_message: {
      role: "user",
      content: [{ type: "text", text: `message ${id}` }],
    },
  }) as OpenHandsEvent;

const delta = (content: string) => ({
  type: "delta" as const,
  item_id: SLOT_ID,
  order: 2,
  content,
});

const slotBubbleText = () => screen.getByTestId(`event-${SLOT_ID}`).textContent;

describe("Messages with a streaming slot below a newer user message", () => {
  beforeEach(() => {
    rowEvents.clear();
  });

  it("re-renders the slot when a delta batch replaces it in place", () => {
    // Arrange — the slot sits at index 0 with the user's interjection below
    // it, so every delta batch replaces the slot in place: same length, same
    // last element, same neighbouring references.
    const events = [slot("Hello"), userMessage("interjection")];
    const view = renderReact(
      <Messages messages={events} allEvents={events} />,
      { wrapper: Providers },
    );
    expect(slotBubbleText()).toBe("Hello");
    rowEvents.clear();

    // Act — the next delta batch goes through the real append helper.
    const advanced = appendStreamingDeltas([delta(" world")], events);
    view.rerender(<Messages messages={advanced} allEvents={advanced} />);

    // Assert
    expect(rowEvents.has("interjection")).toBe(true);
    expect(slotBubbleText()).toBe("Hello world");
  });

  it("re-renders when only the slot's identity changes deep in a long list", () => {
    // Arrange
    const history = Array.from({ length: 40 }, (_, index) =>
      userMessage(`history-${index}`),
    );
    const events = [
      history[0],
      slot("Hello"),
      ...history.slice(1),
      userMessage("interjection"),
    ];
    const view = renderReact(
      <Messages messages={events} allEvents={events} />,
      { wrapper: Providers },
    );
    rowEvents.clear();

    // Act
    const advanced = [...events];
    advanced[1] = slot("Hello world");
    view.rerender(<Messages messages={advanced} allEvents={advanced} />);

    // Assert
    expect(rowEvents.has("history-1")).toBe(true);
    expect(slotBubbleText()).toBe("Hello world");
  });

  it("keeps skipping renders when the arrays keep every element", () => {
    // Arrange — a parent re-render hands over fresh arrays whose elements all
    // keep their identity, as the virtualizer's scroll re-renders do.
    const events = [slot("Hello"), userMessage("interjection")];
    const view = renderReact(
      <Messages messages={events} allEvents={events} />,
      { wrapper: Providers },
    );
    rowEvents.clear();

    // Act
    view.rerender(<Messages messages={[...events]} allEvents={[...events]} />);

    // Assert — the memo comparator skips the list, so no row re-renders.
    expect([...rowEvents]).toEqual([]);
  });
});
