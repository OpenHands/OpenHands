import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { Tooltip } from "#/components/shared/tooltip";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricCardDisplay,
  MetricChart as MetricChartType,
  MetricPoint,
} from "#/types/factory-cards";
import { formatMetric } from "#/utils/factory-cards/format-metric";
import { cn } from "#/utils/utils";

const SPARK_W = 100;
const SPARK_H = 32;

const isUnderReported = (point: MetricPoint) =>
  point.state === "complete" &&
  !!point.expected &&
  point.reported !== undefined &&
  point.reported < point.expected;

/** The lines a bucket's tooltip and label say, state included. */
function usePointText(display: MetricCardDisplay, asOf: string) {
  const { t, i18n } = useTranslation("openhands");
  const locale = i18n.language;
  const date = (point: MetricPoint) =>
    new Date(point.time).toLocaleDateString(locale, {
      month: "short",
      day: "numeric",
      timeZone: "UTC",
    });
  const describe = (point: MetricPoint) => {
    const lines = [
      `${date(point)} · ${formatMetric(point.value, display, locale)}`,
    ];
    if (point.state === "partial") {
      const time = new Date(asOf).toLocaleTimeString(locale, {
        hour: "2-digit",
        minute: "2-digit",
        hourCycle: "h23",
        timeZone: "UTC",
      });
      lines.push(t(I18nKey.FACTORY_CARDS$BUCKET_PARTIAL, { time }));
    }
    if (point.state === "missing") {
      lines.push(t(I18nKey.FACTORY_CARDS$BUCKET_MISSING));
    }
    if (isUnderReported(point)) {
      lines.push(
        t(I18nKey.FACTORY_CARDS$BUCKET_REPORTED, {
          reported: point.reported,
          expected: point.expected,
        }),
      );
    }
    return lines;
  };
  return { date, describe };
}

function Bars({
  points,
  display,
  asOf,
}: {
  points: MetricPoint[];
  display: MetricCardDisplay;
  asOf: string;
}) {
  const { date, describe } = usePointText(display, asOf);
  const max = Math.max(0, ...points.map((point) => point.value ?? 0));
  const share = (value: number | null) =>
    max === 0 ? "0%" : `${((value ?? 0) / max) * 100}%`;
  const first = points[0];
  const last = points.at(-1);

  return (
    <div className="mt-3 flex min-h-0 flex-1 flex-col">
      <div
        className={cn(
          "flex min-h-0 flex-1 items-stretch",
          // A 4 px gap leaves no room for bars past a few dozen days.
          points.length > 30 ? "gap-px" : "gap-1",
        )}
      >
        {points.map((point) => {
          const lines = describe(point);
          return (
            <Tooltip
              key={point.time}
              placement="top"
              className="rounded-xl border border-border bg-base-secondary p-3 text-contrast shadow-xl"
              content={
                <div className="flex flex-col gap-1 text-xs">
                  {lines.map((line) => (
                    <span key={line}>{line}</span>
                  ))}
                </div>
              }
            >
              <button
                type="button"
                data-testid="metric-bar"
                data-state={point.state}
                aria-label={lines.join(", ")}
                className="relative flex h-full min-w-0 flex-1 cursor-default flex-col justify-end pb-2 focus:outline-none focus-visible:ring-1 focus-visible:ring-focus"
              >
                {point.state === "missing" ? (
                  <span className="block h-1.5 w-full rounded-t-xs border border-dotted border-text-dim" />
                ) : (
                  <span
                    style={{ "--share": share(point.value) } as CSSProperties}
                    className={cn(
                      "block h-(--share) min-h-0.5 w-full rounded-t-xs",
                      point.state === "complete"
                        ? "bg-content-2"
                        : "metric-bar-partial border border-content-2",
                    )}
                  />
                )}
                {isUnderReported(point) ? (
                  <span
                    aria-hidden="true"
                    data-testid="metric-bar-under-reported"
                    className="absolute bottom-0 left-1/2 size-1 -translate-x-1/2 rounded-xs bg-text-dim"
                  />
                ) : null}
              </button>
            </Tooltip>
          );
        })}
      </div>
      {first && last ? (
        <div
          aria-hidden="true"
          className="mt-1 flex justify-between text-xs text-muted"
        >
          <span>{date(first)}</span>
          <span>{date(last)}</span>
        </div>
      ) : null}
    </div>
  );
}

function sparkPath(coords: { x: number; y: number | null }[]) {
  let d = "";
  let pen = false;
  for (const { x, y } of coords) {
    if (y === null) {
      pen = false;
    } else {
      d += `${pen ? "L" : "M"}${x.toFixed(2)} ${y.toFixed(2)} `;
      pen = true;
    }
  }
  return d.trim();
}

function Sparkline({
  points,
  label,
}: {
  points: MetricPoint[];
  label: string;
}) {
  const max = Math.max(0, ...points.map((point) => point.value ?? 0));
  const step = points.length > 1 ? SPARK_W / (points.length - 1) : 0;
  const coords = points.map((point, index) => ({
    x: index * step,
    y:
      point.value === null || max === 0
        ? null
        : SPARK_H - (point.value / max) * SPARK_H,
  }));
  // An open last bucket is drawn dashed, ending in a hollow dot.
  const isOpen = points.at(-1)?.state === "partial";
  const solid = isOpen ? coords.slice(0, -1) : coords;
  const end = coords.at(-1);

  return (
    <div className="relative mt-3 min-h-10 flex-1">
      <svg
        role="img"
        aria-label={label}
        data-testid="metric-sparkline"
        viewBox={`0 0 ${SPARK_W} ${SPARK_H}`}
        preserveAspectRatio="none"
        className="absolute inset-0 h-full w-full overflow-visible"
      >
        <path
          d={sparkPath(solid)}
          fill="none"
          vectorEffect="non-scaling-stroke"
          strokeWidth={1.5}
          strokeLinejoin="round"
          className="stroke-content"
        />
        {isOpen && coords.length > 1 ? (
          <path
            data-testid="metric-sparkline-open"
            d={sparkPath(coords.slice(-2))}
            fill="none"
            vectorEffect="non-scaling-stroke"
            strokeWidth={1.5}
            strokeDasharray="2 3"
            className="stroke-content"
          />
        ) : null}
      </svg>
      {/* Outside the stretched SVG, so the end dot stays round. */}
      {end && end.y !== null ? (
        <span
          aria-hidden
          className={cn(
            "absolute top-(--y) left-(--x) size-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-content",
            isOpen ? "bg-base-secondary" : "bg-content",
          )}
          style={
            {
              "--x": `${(end.x / SPARK_W) * 100}%`,
              "--y": `${(end.y / SPARK_H) * 100}%`,
            } as CSSProperties
          }
        />
      ) : null}
    </div>
  );
}

export function MetricChart({
  chart,
  points,
  display,
  asOf,
  title,
}: {
  chart: Exclude<MetricChartType, "none">;
  points: MetricPoint[];
  display: MetricCardDisplay;
  asOf: string;
  title: string;
}) {
  const { describe } = usePointText(display, asOf);
  if (chart === "bars") {
    return <Bars points={points} display={display} asOf={asOf} />;
  }
  const label = `${title}: ${points
    .map((point) => describe(point).join(", "))
    .join("; ")}`;
  return <Sparkline points={points} label={label} />;
}
