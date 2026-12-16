import { describe, expect, it } from "vitest";
import {
  SAMPLE_METRIC_CARDS,
  SAMPLE_OUTCOME_KEYS,
} from "#/fixtures/factory-metric-cards/sample-cards";
import type {
  MetricCardDescriptor,
  OutcomeKeyDefinition,
} from "#/types/factory-metrics";
import {
  computeDelta,
  formatMetricValue,
} from "#/utils/factory-metrics/format-metric-value";
import {
  allowedAggregations,
  validateDescriptor,
} from "#/utils/factory-metrics/validate-descriptor";

const card = (
  key: string,
  overrides: Partial<MetricCardDescriptor["query"]> = {},
  type: MetricCardDescriptor["type"] = "stat",
): MetricCardDescriptor => ({
  id: "c",
  title: "C",
  type,
  query: {
    source: { type: "outcomes", key },
    operation: { type: "aggregate", aggregation: "sum" },
    result: { type: "scalar" },
    ...overrides,
  },
});

describe("allowedAggregations", () => {
  // The service answers recorded in .pr/factory-metric-cards/reads.json.
  it.each<[string, OutcomeKeyDefinition, string[]]>([
    [
      "number flow",
      { type: "number", kind: "flow", reporting: "events" },
      ["sum", "count", "avg", "min", "max"],
    ],
    [
      "number level, periods",
      { type: "number", kind: "level", reporting: "periods", grain: "hour" },
      ["last", "avg", "min", "max", "count"],
    ],
    [
      "number level, events",
      { type: "number", kind: "level", reporting: "events" },
      ["last", "min", "max", "count"],
    ],
    [
      "boolean",
      { type: "boolean", kind: "flow", reporting: "events" },
      ["count", "count_true", "count_false"],
    ],
    [
      "json table",
      { type: "json", kind: "flow", reporting: "events", shape: "table.v1" },
      ["count"],
    ],
  ])("matches the service for a %s key", (_, key, expected) => {
    expect(allowedAggregations(key)).toEqual(expected);
  });
});

describe("validateDescriptor", () => {
  it("accepts every sample card except the one the service refused", () => {
    const refused = SAMPLE_METRIC_CARDS.filter(
      (c) => validateDescriptor(c, SAMPLE_OUTCOME_KEYS).length > 0,
    ).map((c) => c.id);
    expect(refused).toEqual(["open-prs-sum"]);
  });

  it("refuses sum of a level, naming the allowed aggregations", () => {
    expect(validateDescriptor(card("open_prs"), SAMPLE_OUTCOME_KEYS)).toEqual([
      {
        code: "aggregation_not_allowed",
        location: "query.operation.aggregation",
        detail: {
          aggregation: "sum",
          kind: "level",
          type: "number",
          allowed: "last, avg, min, max, count",
        },
      },
    ]);
  });

  it("refuses an unknown key before anything else", () => {
    expect(
      validateDescriptor(card("nope"), SAMPLE_OUTCOME_KEYS).map((p) => p.code),
    ).toEqual(["unknown_key"]);
  });

  it("refuses a ratio of a number key", () => {
    const ratio = card("prs_merged", {
      operation: { type: "ratio", numerator: "count", denominator: "count" },
    });
    expect(
      validateDescriptor(ratio, SAMPLE_OUTCOME_KEYS).map((p) => p.code),
    ).toEqual(["ratio_needs_boolean"]);
  });

  it("refuses a result that does not match the card type", () => {
    expect(
      validateDescriptor(
        card("prs_merged", {}, "time_series"),
        SAMPLE_OUTCOME_KEYS,
      ).map((p) => p.code),
    ).toEqual(["result_not_allowed"]);
  });

  it("refuses a latest table read of a key without table.v1", () => {
    const latest = card(
      "prs_merged",
      { operation: { type: "latest" }, result: { type: "table" } },
      "table",
    );
    expect(
      validateDescriptor(latest, SAMPLE_OUTCOME_KEYS).map((p) => p.code),
    ).toEqual(["table_needs_shape"]);
  });

  it("refuses a window or bucket that cuts a reported period", () => {
    const keys: Record<string, OutcomeKeyDefinition> = {
      weekly: {
        type: "number",
        kind: "flow",
        reporting: "periods",
        grain: "week",
      },
    };
    expect(
      validateDescriptor(
        card(
          "weekly",
          {
            window: "30d",
            result: {
              type: "time_series",
              bucket: { type: "time", unit: "day" },
            },
          },
          "time_series",
        ),
        keys,
      ).map((p) => p.code),
    ).toEqual(["window_not_whole_periods", "bucket_finer_than_grain"]);
  });
});

describe("formatMetricValue", () => {
  it.each<[number | null, Parameters<typeof formatMetricValue>[1], string]>([
    [null, undefined, "\u2014"],
    [18, undefined, "18"],
    [12_345, undefined, "12.3K"],
    [0.796951219512195, { format: "currency", currency: "USD" }, "$0.80"],
    [1234.5, { format: "currency", currency: "USD" }, "$1,235"],
    [0.7439, { format: "percent" }, "74.4%"],
    [95, { format: "duration" }, "2m"],
    [5400, { format: "duration" }, "1.5h"],
  ])("formats %s", (value, display, expected) => {
    expect(formatMetricValue(value, display, "en")).toBe(expected);
  });
});

describe("computeDelta", () => {
  it("colours a fall red when up is good", () => {
    expect(computeDelta(18, 21, { direction: "up_is_good" }, "en")).toEqual({
      arrow: "down",
      tone: "bad",
      change: "3",
      relative: "-14.3%",
    });
  });

  it("colours a cost rise red when down is good", () => {
    expect(
      computeDelta(
        0.797,
        0.788,
        { format: "currency", direction: "down_is_good" },
        "en",
      ),
    ).toMatchObject({ arrow: "up", tone: "bad" });
  });

  it("reports percent changes in points, without a relative change", () => {
    expect(
      computeDelta(
        0.744,
        0.7,
        { format: "percent", direction: "up_is_good" },
        "en",
      ),
    ).toEqual({
      arrow: "up",
      tone: "good",
      change: "4.4",
      relative: undefined,
    });
  });

  it("treats under half a percent as no change", () => {
    expect(computeDelta(0.744, 0.744, { format: "percent" }, "en")?.arrow).toBe(
      "flat",
    );
  });

  it("has no delta when the previous window is empty", () => {
    expect(computeDelta(5, null, undefined, "en")).toBeNull();
  });
});
