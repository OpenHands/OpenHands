import { describe, expect, it } from "vitest";
import type { MetricCardDisplay } from "#/types/factory-cards";
import { formatMetric } from "#/utils/factory-cards/format-metric";

const number: Pick<MetricCardDisplay, "format"> = { format: "number" };

describe("formatMetric", () => {
  it.each([
    [4_321, "4,321"],
    [12_900, "12.9k"],
    [777_500_000, "777.5M"],
    [2_800_000_000, "2.80B"],
    [999_999, "1.0M"],
  ])("writes %d as %s when the card declares no notation", (value, text) => {
    expect(formatMetric(value, number, "en")).toBe(text);
  });

  it("writes a number under a thousand with its digits even when compact is declared", () => {
    expect(formatMetric(512.25, { ...number, notation: "compact" }, "en")).toBe(
      "512.25",
    );
  });

  it("writes a number under 10,000 short when the card declares compact", () => {
    expect(formatMetric(4_321, { ...number, notation: "compact" }, "en")).toBe(
      "4.3k",
    );
  });

  it("writes every digit of a large number when the card declares standard", () => {
    expect(
      formatMetric(787_454_899, { ...number, notation: "standard" }, "en"),
    ).toBe("787,454,899");
  });

  it("writes a ratio of 5,913,833% as a short percent instead of every digit", () => {
    expect(formatMetric(59_138.33, { format: "percent" }, "en")).toBe("5.9M%");
  });

  it("keeps a percent under 10,000% as it is", () => {
    expect(formatMetric(0.4123, { format: "percent" }, "en")).toBe("41.2%");
  });

  it("writes a currency with its cents, and a large one short", () => {
    const usd = { format: "currency", currency: "USD" } as const;
    expect(formatMetric(0, usd, "en")).toBe("$0.00");
    expect(formatMetric(1_234_567, usd, "en")).toBe("$1.2M");
  });

  it("writes a missing value as a dash", () => {
    expect(formatMetric(null, number, "en")).toBe("\u2014");
  });
});
