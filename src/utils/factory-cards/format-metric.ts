import type { MetricCardDisplay } from "#/types/factory-cards";

const COMPACT_FROM = 10_000;
const BILLION = 1e9;
const DASH = "\u2014";

/**
 * A missing value is an em dash, never 0. A duration picks its unit from
 * `unitLike` when given, so a change of 42 minutes beside 1.6h reads 0.7h.
 */
export function formatMetric(
  value: number | null,
  display: Pick<MetricCardDisplay, "format" | "precision" | "currency">,
  locale: string,
  unitLike?: number,
): string {
  if (value === null || !Number.isFinite(value)) return DASH;
  const compact = Math.abs(value) >= COMPACT_FROM;
  if (display.format === "percent") {
    return new Intl.NumberFormat(locale, {
      style: "percent",
      maximumFractionDigits: display.precision ?? 1,
    }).format(value);
  }
  if (display.format === "currency") {
    return new Intl.NumberFormat(locale, {
      style: "currency",
      currency: display.currency ?? "USD",
      notation: compact ? "compact" : "standard",
      maximumFractionDigits: display.precision ?? 2,
    }).format(value);
  }
  if (display.format === "duration")
    return formatDuration(value, locale, unitLike ?? value);
  if (!compact) {
    return new Intl.NumberFormat(locale, {
      maximumFractionDigits: display.precision ?? 2,
    }).format(value);
  }
  // Compact counts keep three digits: 39.1M, 2.80B.
  const digits = Math.abs(value) >= BILLION ? 2 : 1;
  return new Intl.NumberFormat(locale, {
    notation: "compact",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value);
}

/** Seconds as 45s, 16.0m, 1.6h or 2.5d. */
function formatDuration(
  seconds: number,
  locale: string,
  unitLike: number,
): string {
  const unit = (amount: number, name: "second" | "minute" | "hour" | "day") => {
    const digits = name === "second" ? 0 : 1;
    return new Intl.NumberFormat(locale, {
      style: "unit",
      unit: name,
      unitDisplay: "narrow",
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    }).format(amount);
  };
  const scale = Math.abs(unitLike);
  if (scale < 60) return unit(seconds, "second");
  if (scale < 3600) return unit(seconds / 60, "minute");
  if (scale < 48 * 3600) return unit(seconds / 3600, "hour");
  return unit(seconds / 86400, "day");
}
