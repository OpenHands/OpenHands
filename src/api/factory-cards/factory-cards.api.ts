import type {
  BucketState,
  MetricCardRead,
  MetricCardReadRequest,
  MetricOperation,
  MetricPoint,
  MetricResult,
  MetricWindow,
} from "#/types/factory-cards";
import {
  FIXTURE_SERIES,
  type FixtureDay,
  type FixtureSeries,
} from "./fixtures";

const DAY_MS = 24 * 60 * 60 * 1000;
const WINDOW_DAYS: Record<Exclude<MetricWindow, "all">, number> = {
  "24h": 1,
  "7d": 7,
  "30d": 30,
};

interface Day extends FixtureDay {
  time: number;
}

function aggregate(
  operation: MetricOperation,
  days: readonly Day[],
): number | null {
  const values = days
    .map((day) => day.value)
    .filter((value): value is number => value !== null);
  if (values.length === 0) return null;
  if (operation === "sum") return values.reduce((a, b) => a + b, 0);
  if (operation === "count") return days.reduce((a, d) => a + d.count, 0);
  if (operation === "avg") {
    return values.reduce((a, b) => a + b, 0) / values.length;
  }
  if (operation === "min") return Math.min(...values);
  if (operation === "max") return Math.max(...values);
  return values[values.length - 1];
}

const startOfWeek = (time: number) => {
  const weekday = (new Date(time).getUTCDay() + 6) % 7;
  return time - weekday * DAY_MS;
};

/** What the service will do: resolve the window, bucket it, and shape the headline. */
function readFixture(
  series: FixtureSeries,
  request: MetricCardReadRequest,
): MetricResult {
  const first = Date.parse(`${series.firstDay}T00:00:00Z`);
  const asOf = Date.parse(series.asOf);
  const today = asOf - (asOf % DAY_MS);
  const all: Day[] = series.days.map((day, index) => ({
    ...day,
    time: first + index * DAY_MS,
  }));
  // Windows snap to whole days, so only the bucket holding "now" is open.
  // A weekly bucket starts on its Monday, so the window does too.
  const windowStart =
    request.window === "all"
      ? first
      : today - (WINDOW_DAYS[request.window] - 1) * DAY_MS;
  const since =
    request.bucket === "week" && request.window !== "all"
      ? startOfWeek(windowStart)
      : windowStart;
  const inWindow = all.filter((day) => day.time >= since && day.time <= today);
  const isPerPeriod = series.key.reporting === "periods";
  const expectedHours = series.key.grain === "hour" ? 24 : undefined;

  const groups = new Map<number, Day[]>();
  for (const day of inWindow) {
    const start = request.bucket === "week" ? startOfWeek(day.time) : day.time;
    groups.set(start, [...(groups.get(start) ?? []), day]);
  }
  const points: MetricPoint[] = [...groups].map(([start, days]) => {
    const value = aggregate(request.operation, days);
    const isOpen = days.some((day) => day.time === today);
    let state: BucketState = "complete";
    if (isOpen) state = "partial";
    else if (value === null && isPerPeriod) state = "missing";
    const reported = days.reduce((a, d) => a + (d.reported ?? 0), 0);
    return {
      time: new Date(start).toISOString(),
      value: value ?? (isPerPeriod ? null : 0),
      state,
      ...(expectedHours && {
        reported,
        expected: expectedHours * days.length,
      }),
    };
  });

  let value: number | null;
  let headlineBucket: string | undefined;
  // n counts the facts behind the window, except a "latest" value, which is one period's.
  let count = inWindow.reduce((a, d) => a + d.count, 0);
  if (request.headline === "last_full_bucket") {
    const full = points.filter((point) => point.state === "complete").at(-1);
    value = full?.value ?? null;
    headlineBucket = full?.time;
  } else if (request.headline === "latest") {
    const latest = inWindow.filter((day) => day.value !== null).at(-1);
    value = latest?.value ?? null;
    count = latest?.count ?? 0;
  } else {
    value = aggregate(request.operation, inWindow);
  }

  return {
    value,
    count,
    headline: request.headline,
    headlineBucket,
    window: {
      label: request.window,
      ...(request.window !== "all" && { since: new Date(since).toISOString() }),
      until: series.asOf,
    },
    total: aggregate("sum", inWindow),
    ...(request.bucket && {
      bucket: { type: "time" as const, unit: request.bucket },
      points,
    }),
  };
}

/**
 * Every card read on a factory's Overview, in one call.
 *
 * Preview only: answered from fixtures. Replace the body with
 * `POST /api/automation/v1/factories/{factoryId}/metrics/reads` when the
 * service has it; the request and read shapes stay the same.
 */
export async function readFactoryCards(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
): Promise<MetricCardRead[]> {
  return requests.map((request) => {
    const series = FIXTURE_SERIES[request.key.name];
    if (!series) {
      return {
        cardId: request.cardId,
        asOf: new Date().toISOString(),
        error: {
          code: "unknown_key",
          message: `${factoryId} has no key ${request.key.name}`,
        },
      };
    }
    return {
      cardId: request.cardId,
      asOf: series.asOf,
      result: readFixture(series, request),
    };
  });
}
