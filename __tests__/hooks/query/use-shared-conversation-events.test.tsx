import React from "react";
import { QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createAgentServerQueryClient } from "#/query-client-config";
import { useSharedConversationEvents } from "#/hooks/query/use-shared-conversation-events";
import * as ToastHandlers from "#/utils/custom-toast-handlers";

const searchSharedEventsMock = vi.hoisted(() => vi.fn());

vi.mock("@openhands/typescript-client/clients", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("@openhands/typescript-client/clients")
    >();
  return {
    ...actual,
    SharedClient: vi.fn().mockImplementation(function SharedClient() {
      return { searchSharedEvents: searchSharedEventsMock };
    }),
  };
});

afterEach(() => {
  searchSharedEventsMock.mockReset();
  vi.restoreAllMocks();
});

describe("useSharedConversationEvents", () => {
  it("leaves a missing shared conversation to the page's not-found state, without a toast", async () => {
    const toast = vi
      .spyOn(ToastHandlers, "displayErrorToast")
      .mockImplementation(() => {});
    searchSharedEventsMock.mockRejectedValue(
      new Error('HTTP request failed (404 Not Found): {"detail":"Not Found"}'),
    );
    const client = createAgentServerQueryClient();
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );

    const { result } = renderHook(
      () => useSharedConversationEvents("missing-id"),
      { wrapper },
    );

    await waitFor(() => expect(result.current.isError).toBe(true));
    expect(searchSharedEventsMock).toHaveBeenCalledTimes(1);
    expect(toast).not.toHaveBeenCalled();
  });

  it("asks only for the newest page again while it polls", async () => {
    // Arrange
    searchSharedEventsMock.mockImplementation(
      async ({ pageId }: { pageId?: string }) =>
        pageId
          ? { items: [{ id: "event-2" }], next_page_id: null }
          : { items: [{ id: "event-1" }], next_page_id: "1" },
    );
    const client = createAgentServerQueryClient();
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      const { result } = renderHook(
        () => useSharedConversationEvents("conversation-1", 5_000),
        { wrapper },
      );
      await waitFor(() => expect(result.current.hasNextPage).toBe(true));
      await act(async () => {
        await result.current.fetchNextPage();
      });
      searchSharedEventsMock.mockClear();

      // Act
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5_000);
      });

      // Assert
      await waitFor(() => expect(searchSharedEventsMock).toHaveBeenCalled());
      expect(
        searchSharedEventsMock.mock.calls.map(([request]) => request.pageId),
      ).toEqual(["1"]);
    } finally {
      vi.useRealTimers();
    }
  });
});
