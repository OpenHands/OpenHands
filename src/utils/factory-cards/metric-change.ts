import type { MetricDirection, MetricFormat } from "#/types/factory-cards";

/** A relative change under this, or a percent moving by less, is "no change". */
const UNCHANGED_BELOW = 0.005;

export type ChangeTone = "good" | "bad" | "neutral";

export type MetricChange =
  | { kind: "no_prior" }
  | { kind: "unchanged" }
  | {
      kind: "up" | "down";
      /** Unsigned, in the headline's unit. Percentage points for a percent. */
      absolute: number;
      /** Signed. null for a percent, which shows points, and when the previous value was 0. */
      relative: number | null;
      tone: ChangeTone;
    };

function toneOf(
  kind: "up" | "down",
  direction: MetricDirection = "neutral",
): ChangeTone {
  if (direction === "neutral") return "neutral";
  return (kind === "up") === (direction === "up_is_good") ? "good" : "bad";
}

/** How the headline moved against the previous window's. */
export function metricChange(
  value: number,
  previous: number | null,
  format: MetricFormat,
  direction?: MetricDirection,
): MetricChange {
  if (previous === null) return { kind: "no_prior" };
  const delta = value - previous;
  const isPercent = format === "percent";
  const relative =
    isPercent || previous === 0 ? null : delta / Math.abs(previous);
  let size = delta;
  if (!isPercent) size = relative ?? (delta === 0 ? 0 : Infinity);
  if (Math.abs(size) < UNCHANGED_BELOW) return { kind: "unchanged" };
  const kind = delta > 0 ? "up" : "down";
  return {
    kind,
    absolute: Math.abs(isPercent ? delta * 100 : delta),
    relative,
    tone: toneOf(kind, direction),
  };
}
