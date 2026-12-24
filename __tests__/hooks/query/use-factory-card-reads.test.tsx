import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, renderHook, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  FACTORY_CARD_READS_QUERY_KEY,
  useFactoryCardReads,
} from "#/hooks/query/use-factory-card-reads";
import type { Backend } from "#/api/backend-registry/types";
import type {
  MetricCardRead,
  MetricCardReadRequest,
} from "#/types/factory-cards";
import {
  readFactoryCards,
  streamFactoryCards,
} from "#/api/factory-cards/factory-cards.api";

vi.mock("#/api/factory-cards/factory-cards.api", () => ({
  readFactoryCards: vi.fn(),
  streamFactoryCards: vi.fn(),
}));

const backend: Backend = {
  id: "local-1",
  name: "Local 1",
  host: "http://localhost:8000",
  apiKey: "session-key",
  kind: "local",
};

const request: MetricCardReadRequest = {
  cardId: "merged-prs",
  placementId: "merged-prs",
  key: { name: "merged_prs", kind: "flow", reporting: "events" },
  operation: "sum",
  window: "7d",
  bucket: null,
  headline: "window_total",
};
const requests = [request];

function read(
  value: number,
  asOf: string,
  placementId = "merged-prs",
): MetricCardRead {
  return {
    cardId: "merged-prs",
    placementId,
    asOf,
    result: {
      value,
      count: value,
      headline: "window_total",
      window: { label: "7d", until: asOf },
      total: value,
    },
  };
}

function renderReads(client: QueryClient) {
  return renderHook(() => useFactoryCardReads("factory-1", requests), {
    wrapper: ({ children }) => (
      <QueryClientProvider client={client}>
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    ),
  });
}

function readValue(entry: MetricCardRead | undefined) {
  if (!entry || !("result" in entry)) return undefined;
  return "value" in entry.result ? entry.result.value : undefined;
}

describe("useFactoryCardReads", () => {
  beforeEach(() => {
    vi.useRealTimers();
    __resetActiveStoreForTests();
    setRegisteredBackends([backend]);
    setActiveSelection({ backendId: backend.id, orgId: null });
    vi.mocked(readFactoryCards).mockReset();
    vi.mocked(streamFactoryCards).mockReset();
  });

  afterEach(() => {
    vi.useRealTimers();
    __resetActiveStoreForTests();
  });

  it("keeps the live stream open when a refresh fails", async () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    vi.mocked(readFactoryCards)
      .mockResolvedValueOnce([read(1, "2026-12-17T00:00:00Z")])
      .mockRejectedValueOnce(new Error("refresh failed"));
    vi.mocked(streamFactoryCards).mockReturnValue(new Promise(() => {}));

    renderReads(client);

    await waitFor(() => expect(streamFactoryCards).toHaveBeenCalledTimes(1));
    const signal = vi.mocked(streamFactoryCards).mock.calls[0]?.[2].signal;

    await act(async () => {
      await client.invalidateQueries({
        queryKey: FACTORY_CARD_READS_QUERY_KEY,
      });
    });
    await waitFor(() => expect(readFactoryCards).toHaveBeenCalledTimes(2));

    expect(signal?.aborted).toBe(false);
    client.clear();
  });

  it("keeps the reads of two placements of one card apart", async () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const both = [request, { ...request, placementId: "merged-prs-2" }];
    vi.mocked(readFactoryCards).mockResolvedValue([
      read(1, "2026-12-17T00:00:00Z"),
      read(5, "2026-12-17T00:00:00Z", "merged-prs-2"),
    ]);
    vi.mocked(streamFactoryCards).mockImplementation(
      async (_factory, _requests, options) => {
        options.onCard(read(2, "2026-12-17T00:01:00Z", "merged-prs-2"));
        return new Promise(() => {});
      },
    );

    const { result } = renderHook(
      () => useFactoryCardReads("factory-1", both),
      {
        wrapper: ({ children }) => (
          <QueryClientProvider client={client}>
            <ActiveBackendProvider>{children}</ActiveBackendProvider>
          </QueryClientProvider>
        ),
      },
    );

    await waitFor(() =>
      expect(readValue(result.current.reads.get("merged-prs-2"))).toBe(2),
    );
    expect(readValue(result.current.reads.get("merged-prs"))).toBe(1);
    client.clear();
  });

  it("keeps a newer live card when an older refresh finishes later", async () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    vi.mocked(readFactoryCards)
      .mockResolvedValueOnce([read(1, "2026-12-17T00:00:00Z")])
      .mockResolvedValueOnce([read(1, "2026-12-17T00:00:00Z")]);
    vi.mocked(streamFactoryCards).mockImplementation(
      async (_factory, _requests, options) => {
        options.onCard(read(2, "2026-12-17T00:01:00Z"));
        return new Promise(() => {});
      },
    );

    const { result } = renderReads(client);

    await waitFor(() =>
      expect(readValue(result.current.reads.get("merged-prs"))).toBe(2),
    );
    await act(async () => {
      await client.invalidateQueries({
        queryKey: FACTORY_CARD_READS_QUERY_KEY,
      });
    });

    await waitFor(() => expect(readFactoryCards).toHaveBeenCalledTimes(2));
    expect(readValue(result.current.reads.get("merged-prs"))).toBe(2);
    client.clear();
  });

  it("backs off stream reconnects after repeated failures", async () => {
    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    vi.mocked(readFactoryCards).mockResolvedValue([
      read(1, "2026-12-17T00:00:00Z"),
    ]);
    let failFirstStream: (error: Error) => void = () => undefined;
    vi.mocked(streamFactoryCards)
      .mockImplementationOnce(
        () =>
          new Promise((_resolve, reject) => {
            failFirstStream = reject;
          }),
      )
      .mockRejectedValue(new Error("stream down"));

    renderReads(client);
    await waitFor(() => expect(streamFactoryCards).toHaveBeenCalledTimes(1));

    vi.useFakeTimers();
    await act(async () => {
      failFirstStream(new Error("stream down"));
      await Promise.resolve();
    });
    await act(async () => {
      await vi.advanceTimersByTimeAsync(999);
    });
    expect(streamFactoryCards).toHaveBeenCalledTimes(1);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(streamFactoryCards).toHaveBeenCalledTimes(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_999);
    });
    expect(streamFactoryCards).toHaveBeenCalledTimes(2);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1);
    });
    expect(streamFactoryCards).toHaveBeenCalledTimes(3);
    client.clear();
  });
});
