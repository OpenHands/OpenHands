import type {
  MetricCardDisplay,
  MetricDirection,
} from "#/types/factory-metrics";

const COMPACT_FROM = 10_000;
const NO_CHANGE_PERCENT = 0.5;

/** Sheet 08 of the design sheet. A missing value is an em dash, never 0. */
export function formatMetricValue(
  value: number | null,
  display: MetricCardDisplay | undefined,
  locale: string,
): string {
  if (value === null || !Number.isFinite(value)) return "\u2014";
  const format = display?.format ?? "number";
  const compact = Math.abs(value) >= COMPACT_FROM;
  if (format === "percent") {
    return new Intl.NumberFormat(locale, {
      style: "percent",
      maximumFractionDigits: display?.precision ?? 1,
    }).format(value);
  }
  if (format === "currency") {
    return new Intl.NumberFormat(locale, {
      style: "currency",
      currency: display?.currency ?? "USD",
      notation: compact ? "compact" : "standard",
      maximumFractionDigits:
        display?.precision ?? (Math.abs(value) >= 1000 ? 0 : 2),
    }).format(value);
  }
  if (format === "duration") return formatDuration(value, locale);
  return new Intl.NumberFormat(locale, {
    notation: compact ? "compact" : "standard",
    maximumFractionDigits: display?.precision ?? (compact ? 1 : 2),
  }).format(value);
}

function formatDuration(seconds: number, locale: string): string {
  const unit = (value: number, name: "second" | "minute" | "hour" | "day") =>
    new Intl.NumberFormat(locale, {
      style: "unit",
      unit: name,
      unitDisplay: "narrow",
      maximumFractionDigits: name === "second" || name === "minute" ? 0 : 1,
    }).format(value);
  if (seconds < 60) return unit(seconds, "second");
  if (seconds < 3600) return unit(seconds / 60, "minute");
  if (seconds < 48 * 3600) return unit(seconds / 3600, "hour");
  return unit(seconds / 86400, "day");
}

export type DeltaTone = "good" | "bad" | "neutral";

export interface MetricDelta {
  arrow: "up" | "down" | "flat";
  tone: DeltaTone;
  /** Absolute change, formatted like the value. Percent changes are points. */
  change: string;
  /** Relative change. Absent when the previous value is 0 or the value is a percent. */
  relative?: string;
}

export function computeDelta(
  value: number | null,
  previous: number | null | undefined,
  display: MetricCardDisplay | undefined,
  locale: string,
): MetricDelta | null {
  if (value === null || previous === null || previous === undefined) {
    return null;
  }
  const diff = value - previous;
  const isPercent = display?.format === "percent";
  const relative = previous === 0 ? undefined : (diff / previous) * 100;
  const flat = isPercent
    ? Math.abs(diff * 100) < NO_CHANGE_PERCENT
    : relative !== undefined && Math.abs(relative) < NO_CHANGE_PERCENT;
  const arrow = flat || diff === 0 ? "flat" : diff > 0 ? "up" : "down";
  const direction: MetricDirection = display?.direction ?? "neutral";
  let tone: DeltaTone = "neutral";
  if (arrow !== "flat" && direction !== "neutral") {
    tone = (arrow === "up") === (direction === "up_is_good") ? "good" : "bad";
  }
  const change = isPercent
    ? new Intl.NumberFormat(locale, { maximumFractionDigits: 1 }).format(
        Math.abs(diff * 100),
      )
    : formatMetricValue(Math.abs(diff), display, locale);
  return {
    arrow,
    tone,
    change,
    relative:
      isPercent || relative === undefined
        ? undefined
        : new Intl.NumberFormat(locale, {
            style: "percent",
            maximumFractionDigits: 1,
            signDisplay: "always",
          }).format(relative / 100),
  };
}
