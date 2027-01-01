import type { MetricCardDisplay } from "#/types/factory-cards";
import { formatShortNumber } from "#/utils/format-short-number";

const COMPACT_FROM = 10_000;
const DASH = "\u2014";

/**
 * A missing value is an em dash, never 0. A duration picks its unit from
 * `unitLike` when given, so a change of 42 minutes beside 1.6h reads 0.7h.
 * Without a declared `notation`, a number of 10,000 or more (10,000% for a
 * percent) is written short.
 */
export function formatMetric(
  value: number | null,
  display: Pick<
    MetricCardDisplay,
    "format" | "precision" | "currency" | "notation"
  >,
  locale: string,
  unitLike?: number,
): string {
  if (value === null || !Number.isFinite(value)) return DASH;
  if (display.format === "duration")
    return formatDuration(value, locale, unitLike ?? value);
  const percent = display.format === "percent";
  const compact = display.notation
    ? display.notation === "compact"
    : Math.abs(percent ? value * 100 : value) >= COMPACT_FROM;
  const fractionDigits = display.precision ?? (percent ? 1 : 2);
  const style: Intl.NumberFormatOptions = percent
    ? { style: "percent" }
    : display.format === "currency"
      ? { style: "currency", currency: display.currency ?? "USD" }
      : {};
  const options = { ...style, maximumFractionDigits: fractionDigits };
  return compact
    ? formatShortNumber(value, locale, options)
    : new Intl.NumberFormat(locale, options).format(value);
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
