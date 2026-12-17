import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  readFactoryCards,
  streamFactoryCards,
} from "#/api/factory-cards/factory-cards.api";
import AutomationService from "#/api/automation-service/automation-service.api";
import type { MetricCardRead } from "#/types/factory-cards";

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    readFactoryPageCards: vi.fn(),
    streamFactoryPageCardReads: vi.fn(),
  },
}));

describe("factory card API", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("reads explicit installed card ids through the automation service", async () => {
    // Arrange
    const reads: MetricCardRead[] = [
      {
        cardId: "merged-prs",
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
    const result = await readFactoryCards("f-core", [
      { cardId: "merged-prs", window: "7d" },
    ]);

    // Assert
    expect(result).toBe(reads);
    expect(AutomationService.readFactoryPageCards).toHaveBeenCalledWith(
      "f-core",
      [{ cardId: "merged-prs", window: "7d" }],
    );
  });

  it("streams card replacements through the automation service", async () => {
    // Arrange
    const onCard = vi.fn();
    const signal = new AbortController().signal;
    vi.mocked(AutomationService.streamFactoryPageCardReads).mockResolvedValue();

    // Act
    await streamFactoryCards(
      "f-core",
      [{ cardId: "merged-prs", window: "7d" }],
      { signal, onCard },
    );

    // Assert
    expect(AutomationService.streamFactoryPageCardReads).toHaveBeenCalledWith(
      "f-core",
      [{ cardId: "merged-prs", window: "7d" }],
      { signal, onCard },
    );
  });
});
