import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricBucket,
  MetricCardDisplay,
  MetricChart as MetricChartType,
  MetricPoint,
} from "#/types/factory-cards";
import { formatMetric } from "#/utils/factory-cards/format-metric";
import { cn } from "#/utils/utils";
import { BarChart, type BarSpec } from "./bar-chart";

const SPARK_W = 100;
const SPARK_H = 32;

const isUnderReported = (point: MetricPoint) =>
  point.state === "complete" &&
  !!point.expected &&
  point.reported !== undefined &&
  point.reported < point.expected;

/** The lines a bucket's tooltip and label say, state included. */
function usePointText(
  display: MetricCardDisplay,
  asOf: string,
  bucketUnit?: MetricBucket,
) {
  const { t, i18n } = useTranslation("openhands");
  const locale = i18n.language;
  const date = (point: MetricPoint) => {
    const at = new Date(point.time);
    if (bucketUnit === "hour") {
      return at.toLocaleString(locale, {
        month: "short",
        day: "numeric",
        hour: "2-digit",
        minute: "2-digit",
        hourCycle: "h23",
        timeZone: "UTC",
      });
    }
    return at.toLocaleDateString(locale, {
      month: "short",
      day: "numeric",
      timeZone: "UTC",
    });
  };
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
  bucketUnit,
}: {
  points: MetricPoint[];
  display: MetricCardDisplay;
  asOf: string;
  bucketUnit?: MetricBucket;
}) {
  const { date, describe } = usePointText(display, asOf, bucketUnit);
  const first = points[0];
  const last = points.at(-1);
  if (!first || !last) return null;

  const bars: BarSpec[] = points.map((point) => {
    const lines = describe(point);
    return {
      key: point.time,
      testId: "metric-bar",
      state: point.state,
      ariaLabel: lines.join(", "),
      tooltip: lines.map((line) => <span key={line}>{line}</span>),
      segments: [
        { id: "value", value: point.value ?? 0, color: "text-content-2" },
      ],
      marker: isUnderReported(point) ? (
        <span
          aria-hidden="true"
          data-testid="metric-bar-under-reported"
          className="absolute bottom-0 left-1/2 size-1 -translate-x-1/2 rounded-xs bg-text-dim"
        />
      ) : null,
    };
  });

  return (
    <BarChart bars={bars} firstLabel={date(first)} lastLabel={date(last)} />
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
  // A bucket without a value, null or left out, is a gap in the line.
  const coords = points.map((point, index) => ({
    x: index * step,
    y:
      point.value == null || max === 0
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
  bucketUnit,
}: {
  chart: Exclude<MetricChartType, "none" | "share">;
  points: MetricPoint[];
  display: MetricCardDisplay;
  asOf: string;
  title: string;
  bucketUnit?: MetricBucket;
}) {
  const { describe } = usePointText(display, asOf, bucketUnit);
  if (chart === "bars") {
    return (
      <Bars
        points={points}
        display={display}
        asOf={asOf}
        bucketUnit={bucketUnit}
      />
    );
  }
  const label = `${title}: ${points
    .map((point) => describe(point).join(", "))
    .join("; ")}`;
  return <Sparkline points={points} label={label} />;
}
