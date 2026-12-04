import type { ReactNode } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useConversationSystemMessage } from "#/hooks/query/use-conversation-system-message";
import { useEventStore } from "#/stores/use-event-store";
import EventService from "#/api/event-service/event-service.api";
import type { OpenHandsEvent } from "#/types/agent-server/core";

const harness = vi.hoisted(() => ({
  conversation: {
    id: "conversation-1",
    conversation_url: null as string | null,
    session_api_key: null as string | null,
  },
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({ data: harness.conversation }),
}));

vi.mock("#/api/event-service/event-service.api", () => ({
  default: {
    searchEvents: vi.fn(),
  },
}));

const newestPageEvent = {
  id: "newest-event",
  timestamp: "2026-11-30T12:00:00Z",
  source: "agent",
  llm_message: {
    role: "assistant",
    content: [{ type: "text", text: "newest" }],
  },
  activated_skills: [],
  extended_content: [],
} as unknown as OpenHandsEvent;

const systemPromptEvent = {
  id: "system-prompt",
  timestamp: "2026-11-30T11:59:00Z",
  source: "agent",
  system_prompt: { type: "text", text: "system prompt" },
  tools: [
    {
      type: "function",
      function: {
        name: "bash",
        description: "Run a command",
        parameters: {},
      },
    },
  ],
} as unknown as OpenHandsEvent;

function setEvents(events: OpenHandsEvent[]) {
  useEventStore.setState({
    events,
    eventIds: new Set(events.map((event) => event.id ?? "")),
    uiEvents: events,
  });
}

function renderSystemMessageHook(conversationId = "conversation-1") {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );

  return renderHook(() => useConversationSystemMessage(conversationId), {
    wrapper,
  });
}

describe("useConversationSystemMessage", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    harness.conversation = {
      id: "conversation-1",
      conversation_url: null,
      session_api_key: null,
    };
    setEvents([]);
  });

  it("fetches the oldest page when only the newest page is loaded", async () => {
    // Arrange: the initial history page has no system prompt.
    setEvents([newestPageEvent]);
    vi.mocked(EventService.searchEvents).mockResolvedValue({
      items: [systemPromptEvent],
      next_page_id: null,
    });

    // Act
    const { result } = renderSystemMessageHook();

    // Assert
    await waitFor(() => expect(result.current?.content).toBe("system prompt"));
    expect(EventService.searchEvents).toHaveBeenCalledWith(
      "conversation-1",
      null,
      null,
      {
        kind: "SystemPromptEvent",
        sortOrder: "TIMESTAMP",
        limit: 1,
      },
    );
  });

  it("uses the stored system prompt without making a request", () => {
    // Arrange
    setEvents([systemPromptEvent]);

    // Act
    const { result } = renderSystemMessageHook();

    // Assert
    expect(result.current?.content).toBe("system prompt");
    expect(EventService.searchEvents).not.toHaveBeenCalled();
  });

  it("returns null when the oldest page has no system prompt", async () => {
    // Arrange
    setEvents([newestPageEvent]);
    vi.mocked(EventService.searchEvents).mockResolvedValue({
      items: [newestPageEvent],
      next_page_id: null,
    });

    // Act
    const { result } = renderSystemMessageHook();

    // Assert
    await waitFor(() =>
      expect(EventService.searchEvents).toHaveBeenCalledOnce(),
    );
    await waitFor(() => expect(result.current).toBeNull());
  });

  it("keeps the menu usable when the oldest-page request fails", async () => {
    // Arrange
    setEvents([newestPageEvent]);
    vi.mocked(EventService.searchEvents).mockRejectedValue(
      new Error("network down"),
    );

    // Act
    const { result } = renderSystemMessageHook();

    // Assert
    await waitFor(() =>
      expect(EventService.searchEvents).toHaveBeenCalledOnce(),
    );
    await waitFor(() => expect(result.current).toBeNull());
  });
});
