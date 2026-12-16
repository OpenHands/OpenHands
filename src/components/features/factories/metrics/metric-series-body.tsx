import { useTranslation } from "react-i18next";
import type {
  MetricCardDescriptor,
  MetricChart,
  MetricTimeSeriesRead,
} from "#/types/factory-metrics";
import { formatMetricValue } from "#/utils/factory-metrics/format-metric-value";
import { MetricHeadline } from "./metric-stat-body";

const VIEW_W = 100;
const BAR_GAP = 0.25;

function seriesPath(
  values: (number | null)[],
  max: number,
  height: number,
): string {
  const step = values.length > 1 ? VIEW_W / (values.length - 1) : 0;
  let path = "";
  let pen = false;
  values.forEach((value, i) => {
    if (value === null) {
      pen = false;
      return;
    }
    const x = (i * step).toFixed(2);
    const y = (height - (value / max) * height).toFixed(2);
    path += `${pen ? "L" : "M"}${x} ${y} `;
    pen = true;
  });
  return path.trim();
}

function SeriesChart({
  chart,
  read,
  label,
  height,
}: {
  chart: MetricChart;
  read: MetricTimeSeriesRead;
  label: string;
  height: number;
}) {
  const values = read.points.map((p) => p.value);
  const max = Math.max(1, ...values.map((v) => v ?? 0));
  const gridLines = chart === "sparkline" ? [] : [0.25, 0.5, 0.75];
  return (
    <svg
      role="img"
      aria-label={label}
      viewBox={`0 0 ${VIEW_W} ${height}`}
      preserveAspectRatio="none"
      className="h-full w-full overflow-visible"
      data-testid="metric-series-chart"
      data-chart={chart}
    >
      {gridLines.map((f) => (
        <line
          key={f}
          x1={0}
          x2={VIEW_W}
          y1={height * f}
          y2={height * f}
          vectorEffect="non-scaling-stroke"
          className="stroke-border-subtle"
        />
      ))}
      {chart === "bar" ? (
        values.map((value, i) => {
          const slot = VIEW_W / values.length;
          const h = ((value ?? 0) / max) * height;
          return (
            <rect
              key={read.points[i].time}
              x={i * slot + (slot * BAR_GAP) / 2}
              y={height - h}
              width={slot * (1 - BAR_GAP)}
              height={h}
              rx={0.4}
              className="fill-primary/70"
            />
          );
        })
      ) : (
        <path
          d={seriesPath(values, max, height)}
          fill="none"
          vectorEffect="non-scaling-stroke"
          strokeWidth={chart === "sparkline" ? 1.5 : 2}
          strokeLinejoin="round"
          strokeLinecap="round"
          className="stroke-primary"
        />
      )}
    </svg>
  );
}

export function MetricSeriesBody({
  card,
  read,
}: {
  card: MetricCardDescriptor;
  read: MetricTimeSeriesRead;
}) {
  const { i18n } = useTranslation();
  const chart = card.display?.chart ?? "sparkline";
  const first = read.points[0];
  const last = read.points[read.points.length - 1];
  const dateFormat = new Intl.DateTimeFormat(i18n.language, {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
  const peak = Math.max(0, ...read.points.map((p) => p.value ?? 0));
  const label = `${card.title}: ${read.points
    .map(
      (p) =>
        `${dateFormat.format(new Date(p.time))} ${formatMetricValue(p.value, card.display, i18n.language)}`,
    )
    .join(", ")}`;

  if (chart === "sparkline") {
    return (
      <div className="mt-auto flex items-end gap-3">
        <MetricHeadline card={card} read={read} />
        <div className="h-10 min-w-0 flex-1">
          <SeriesChart chart={chart} read={read} label={label} height={40} />
        </div>
      </div>
    );
  }

  return (
    <div className="mt-2 flex min-h-0 flex-1 flex-col gap-2">
      <MetricHeadline card={card} read={read} />
      <div className="flex min-h-24 flex-1 gap-2">
        <div className="flex flex-col justify-between text-xs-plus tabular-nums text-text-dim">
          <span>{formatMetricValue(peak, card.display, i18n.language)}</span>
          <span>{formatMetricValue(0, card.display, i18n.language)}</span>
        </div>
        <div className="min-w-0 flex-1">
          <SeriesChart chart={chart} read={read} label={label} height={100} />
        </div>
      </div>
      {first && last && (
        <div className="flex justify-between text-xs-plus text-text-dim">
          <span>{dateFormat.format(new Date(first.time))}</span>
          <span>{dateFormat.format(new Date(last.time))}</span>
        </div>
      )}
    </div>
  );
}
