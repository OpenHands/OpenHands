import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import { useRefreshFilesOnUserMessage } from "#/hooks/use-refresh-files-on-user-message";
import { useEventStore } from "#/stores/use-event-store";
import type { OHEvent } from "#/stores/use-event-store";

function makeWrapper(client: QueryClient) {
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  );
}

function messageEvent(id: string, source: "user" | "agent"): OHEvent {
  return {
    id,
    timestamp: new Date(Date.now() + Number(id) * 1000).toISOString(),
    source,
    llm_message: {
      role: source === "user" ? "user" : "assistant",
      content: [{ type: "text", text: "NEW FILES ADDED: january.csv" }],
    },
  } as unknown as OHEvent;
}

function invalidatedKeys(spy: { mock: { calls: unknown[][] } }) {
  return spy.mock.calls.map(
    (call) => (call[0] as { queryKey: unknown[] }).queryKey[0],
  );
}

describe("useRefreshFilesOnUserMessage", () => {
  beforeEach(() => {
    act(() => {
      useEventStore.getState().clearEvents();
    });
  });

  it("lists the workspace again when the user sends a message, which is how files get added", () => {
    // Arrange
    const client = new QueryClient();
    const spy = vi.spyOn(client, "invalidateQueries");
    renderHook(() => useRefreshFilesOnUserMessage(), {
      wrapper: makeWrapper(client),
    });
    spy.mockClear();

    // Act
    act(() => {
      useEventStore.getState().addEvent(messageEvent("1", "user"));
    });

    // Assert
    expect(invalidatedKeys(spy)).toEqual(["workspace-files"]);
  });

  it("does not list again for a message from the agent", () => {
    // Arrange
    const client = new QueryClient();
    const spy = vi.spyOn(client, "invalidateQueries");
    renderHook(() => useRefreshFilesOnUserMessage(), {
      wrapper: makeWrapper(client),
    });
    spy.mockClear();

    // Act
    act(() => {
      useEventStore.getState().addEvent(messageEvent("2", "agent"));
    });

    // Assert
    expect(spy).not.toHaveBeenCalled();
  });
});
