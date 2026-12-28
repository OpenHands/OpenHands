import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  readFactoryCards,
  streamFactoryCards,
} from "#/api/factory-cards/factory-cards.api";
import AutomationService from "#/api/automation-service/automation-service.api";
import type {
  MetricCardRead,
  MetricCardReadRequest,
} from "#/types/factory-cards";

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    readFactoryPageCards: vi.fn(),
    streamFactoryPageCardReads: vi.fn(),
  },
}));

const liveRequest: MetricCardReadRequest = {
  cardId: "merged-prs",
  placementId: "merged-prs",
  key: { name: "merged_prs", kind: "flow", reporting: "events" },
  operation: "sum",
  window: "7d",
  bucket: null,
  headline: "window_total",
};

const sampleRequest: MetricCardReadRequest = {
  cardId: "sample:tokens-per-day",
  placementId: "sample:tokens-per-day",
  key: { name: "tokens", kind: "flow", reporting: "periods", grain: "hour" },
  operation: "sum",
  window: "all",
  bucket: "day",
  headline: "last_full_bucket",
};

describe("factory card API", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("reads explicit installed card ids through the automation service", async () => {
    // Arrange
    const reads: MetricCardRead[] = [
      {
        cardId: "merged-prs",
        placementId: "merged-prs",
        asOf: "2026-12-17T00:00:00Z",
        result: {
          value: 1,
          count: 1,
          headline: "window_total",
          window: {
            label: "7d",
            since: "2026-12-10T00:00:00Z",
            until: "2026-12-17T00:00:00Z",
          },
          total: 1,
        },
      },
    ];
    vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue(reads);

    // Act
    const result = await readFactoryCards("f-core", [liveRequest]);

    // Assert
    expect(result).toEqual(reads);
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
      "f-core",
      [liveRequest],
    );
  });

  it("answers sample card ids from local fixtures without calling automation", async () => {
    // Act
    const result = await readFactoryCards("f-core", [sampleRequest]);

    // Assert
    expect(result).toHaveLength(1);
    expect(result[0]).toMatchObject({ cardId: "sample:tokens-per-day" });
    expect(AutomationService.readFactoryPageCards).not.toHaveBeenCalled();
  });

  it("splits mixed sample and installed card reads", async () => {
    // Arrange
    const liveReads: MetricCardRead[] = [
      {
        cardId: "merged-prs",
        placementId: "merged-prs",
        asOf: "2026-12-17T00:00:00Z",
        result: {
          value: 1,
          count: 1,
          headline: "window_total",
          window: { label: "7d", until: "2026-12-17T00:00:00Z" },
          total: 1,
        },
      },
    ];
    vi.mocked(AutomationService.readFactoryPageCards).mockResolvedValue(
      liveReads,
    );

    // Act
    const result = await readFactoryCards("f-core", [
      sampleRequest,
      liveRequest,
    ]);

    // Assert
    expect(result.map((read) => read.cardId)).toEqual([
      "sample:tokens-per-day",
      "merged-prs",
    ]);
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
      "f-core",
      [liveRequest],
    );
  });

  it("reads more than 20 placements in batches the service accepts", async () => {
    // Arrange
    const requests = Array.from({ length: 21 }, (_, index) => ({
      ...liveRequest,
      placementId: index === 0 ? "merged-prs" : `merged-prs-${index + 1}`,
    }));
    vi.mocked(AutomationService.readFactoryPageCards).mockImplementation(
      async (_factoryId, batch) =>
        batch.map((request) => ({
          cardId: request.cardId,
          placementId: request.placementId,
          asOf: "2026-12-17T00:00:00Z",
          error: { code: "unknown_key", message: "" },
        })),
    );

    // Act
    const result = await readFactoryCards("f-core", requests);

    // Assert
    expect(
      vi
        .mocked(AutomationService.readFactoryPageCards)
        .mock.calls.map(([, batch]) => batch.length),
    ).toEqual([20, 1]);
    expect(result.map((read) => read.placementId)).toEqual(
      requests.map((request) => request.placementId),
    );
  });

  it("streams more than 20 placements in batches, and stops them all when one fails", async () => {
    // Arrange
    const requests = Array.from({ length: 21 }, (_, index) => ({
      ...liveRequest,
      placementId: `merged-prs-${index + 1}`,
    }));
    const signals: AbortSignal[] = [];
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockImplementation(
      (_factoryId, batch, { signal }) => {
        signals.push(signal!);
        return batch.length === 1 || batch.length > 20
          ? Promise.reject(new Error("stream failed"))
          : new Promise<void>((resolve) => {
              signal!.addEventListener("abort", () => resolve());
            });
      },
    );

    // Act
    const streaming = streamFactoryCards("f-core", requests, {
      signal: new AbortController().signal,
      onCard: vi.fn(),
    });

    // Assert
    await expect(streaming).rejects.toThrow("stream failed");
    expect(
      vi
        .mocked(AutomationService.streamFactoryPageCardReads)
        .mock.calls.map(([, batch]) => batch.length),
    ).toEqual([20, 1]);
    expect(signals.every((signal) => signal.aborted)).toBe(true);
  });

  it("streams card replacements through the automation service", async () => {
    // Arrange
    const onCard = vi.fn();
    const signal = new AbortController().signal;
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockResolvedValue();

    // Act
    await streamFactoryCards("f-core", [liveRequest], { signal, onCard });

    // Assert
    expect(AutomationService.streamFactoryPageCardReads).toHaveBeenCalledWith(
      "f-core",
      [liveRequest],
      { signal, onCard },
    );
  });
});
