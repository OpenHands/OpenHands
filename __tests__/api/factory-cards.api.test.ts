import { describe, expect, it } from "vitest";
import { readFactoryCards } from "#/api/factory-cards/factory-cards.api";
import { FIXTURE_SERIES } from "#/api/factory-cards/fixtures";
import type {
  MetricCardReadRequest,
  MetricResult,
} from "#/types/factory-cards";

const request = (
  overrides: Partial<MetricCardReadRequest>,
): MetricCardReadRequest => ({
  cardId: "card",
  key: FIXTURE_SERIES.tokens.key,
  operation: "sum",
  window: "all",
  bucket: "day",
  headline: "last_full_bucket",
  ...overrides,
});

async function readOne(overrides: Partial<MetricCardReadRequest>) {
  const [read] = await readFactoryCards("f-core", [request(overrides)]);
  if (!("result" in read)) throw new Error(read.error.code);
  return read.result as MetricResult;
}

describe("readFactoryCards with fixtures", () => {
  it("headlines the last full day, leaving out the open one", async () => {
    // Act
    const result = await readOne({});

    // Assert
    expect(result.value).toBe(2.8e9);
    expect(result.headlineBucket).toBe("2026-10-25T00:00:00.000Z");
    expect(result.points?.at(-1)?.state).toBe("partial");
  });

  it("counts the open day in a window total", async () => {
    // Act
    const result = await readOne({ headline: "window_total", window: "7d" });

    // Assert
    expect(result.value).toBeCloseTo(10.09e9);
    expect(result.window.since).toBe("2026-10-20T00:00:00.000Z");
  });

  it("says how many hours each day reported", async () => {
    // Act
    const result = await readOne({});

    // Assert
    expect(result.points?.[3]).toMatchObject({
      state: "complete",
      reported: 15,
      expected: 24,
    });
  });

  it("adds days up into weeks that start on Monday", async () => {
    // Act
    const result = await readOne({ bucket: "week" });

    // Assert
    expect(result.points?.map((point) => point.time)).toEqual([
      "2026-10-19T00:00:00.000Z",
      "2026-10-26T00:00:00.000Z",
    ]);
    expect(result.points?.map((point) => point.state)).toEqual([
      "complete",
      "partial",
    ]);
  });

  it("reads the latest value of a level key", async () => {
    // Act
    const result = await readOne({
      key: FIXTURE_SERIES.host_occupancy.key,
      operation: "last",
      headline: "latest",
      bucket: null,
    });

    // Assert
    expect(result.value).toBe(7.52);
    expect(result.points).toBeUndefined();
  });

  it("counts only the latest period's facts behind a latest value", async () => {
    // Act
    const result = await readOne({
      key: FIXTURE_SERIES.pr_merge_seconds_median.key,
      operation: "last",
      headline: "latest",
      bucket: null,
    });

    // Assert
    expect(result.count).toBe(20);
  });

  it("refuses a key the factory does not have, without failing the batch", async () => {
    // Act
    const reads = await readFactoryCards("f-core", [
      request({ cardId: "a" }),
      request({
        cardId: "b",
        key: { name: "nope", kind: "flow", reporting: "events" },
      }),
    ]);

    // Assert
    expect(reads.map((read) => "error" in read)).toEqual([false, true]);
  });

  it("starts a weekly window on the Monday, so the last full week is whole", async () => {
    // Act
    const result = await readOne({
      key: FIXTURE_SERIES.merged_prs.key,
      window: "7d",
      bucket: "week",
    });

    // Assert
    expect(result.window.since).toBe("2026-10-26T00:00:00.000Z");
    expect(result.value).toBe(141);
  });
});
