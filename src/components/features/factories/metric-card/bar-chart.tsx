import type { CSSProperties, ReactNode } from "react";
import { Tooltip } from "#/components/shared/tooltip";
import type { BucketState } from "#/types/factory-cards";
import { cn } from "#/utils/utils";

export interface BarSegment {
  id: string;
  value: number;
  /** A `text-*` class: the solid fill and the open-bar hatch both draw in this color. */
  color: string;
}

export interface BarSpec {
  key: string;
  testId: string;
  /** `partial` is a period that has not ended: every segment of the bar is hatched. */
  state: BucketState;
  ariaLabel: string;
  tooltip: ReactNode;
  /** Bottom to top. */
  segments: readonly BarSegment[];
  /** Drawn over the bar, for example a mark for a under-reported period. */
  marker?: ReactNode;
}

const barTotal = ({ segments }: BarSpec) =>
  segments.reduce((sum, { value }) => sum + value, 0);

/** Stacked bars on one scale, with the first and last label under them. */
export function BarChart({
  bars,
  firstLabel,
  lastLabel,
}: {
  bars: readonly BarSpec[];
  firstLabel: string;
  lastLabel: string;
}) {
  const peak = Math.max(0, ...bars.map(barTotal));
  const share = (value: number) =>
    peak === 0 ? "0%" : `${(value / peak) * 100}%`;

  return (
    <div className="mt-3 flex min-h-0 flex-1 flex-col">
      <div
        className={cn(
          "flex min-h-0 flex-1 items-stretch",
          // A 4 px gap leaves no room for bars past a few dozen days.
          bars.length > 30 ? "gap-px" : "gap-1",
        )}
      >
        {bars.map((bar) => {
          // A single series always draws, so an empty period keeps its stub.
          const visible =
            bar.segments.length === 1
              ? bar.segments
              : bar.segments.filter(({ value }) => value > 0);
          return (
            <Tooltip
              key={bar.key}
              placement="top"
              className="rounded-xl border border-border bg-base-secondary p-3 text-contrast shadow-xl"
              content={
                <div className="flex flex-col gap-1 text-xs">{bar.tooltip}</div>
              }
            >
              <button
                type="button"
                data-testid={bar.testId}
                data-state={bar.state}
                aria-label={bar.ariaLabel}
                className="relative z-20 flex h-full min-w-0 flex-1 cursor-default flex-col justify-end pb-2 focus:outline-none focus-visible:ring-1 focus-visible:ring-focus"
              >
                {bar.state === "missing" ? (
                  <span className="block h-1.5 w-full rounded-t-xs border border-dotted border-text-dim" />
                ) : (
                  [...visible].reverse().map((segment, index) => (
                    <span
                      key={segment.id}
                      style={
                        {
                          "--share": share(segment.value),
                        } as CSSProperties
                      }
                      className={cn(
                        "block h-(--share) min-h-0.5 w-full",
                        segment.color,
                        index === 0 && "rounded-t-xs",
                        bar.state === "partial"
                          ? "metric-bar-partial border border-current"
                          : "bg-current",
                      )}
                    />
                  ))
                )}
                {bar.marker}
              </button>
            </Tooltip>
          );
        })}
      </div>
      <div
        aria-hidden="true"
        className="mt-1 flex justify-between text-xs text-muted"
      >
        <span>{firstLabel}</span>
        <span>{lastLabel}</span>
      </div>
    </div>
  );
}
