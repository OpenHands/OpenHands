import type {
  BucketState,
  MetricCardRead,
  MetricCardReadRequest,
  MetricOperation,
  MetricPoint,
  MetricPrevious,
  MetricResult,
  MetricWindow,
  ScalarMetricCardReadRequest,
  TableMetricResult,
} from "#/types/factory-cards";
import {
  FIXTURE_SERIES,
  FIXTURE_TABLES,
  FIXTURE_TABLE_DECLARATIONS,
  type FixtureTable,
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
  if (operation === "ratio") {
    const denominator = days.reduce((a, d) => a + d.count, 0);
    return denominator === 0
      ? null
      : values.reduce((a, b) => a + b, 0) / denominator;
  }
  if (operation === "sum") return values.reduce((a, b) => a + b, 0);
  if (operation === "count") return days.reduce((a, d) => a + d.count, 0);
  if (operation === "avg") {
    return values.reduce((a, b) => a + b, 0) / values.length;
  }
  if (operation === "min") return Math.min(...values);
  if (operation === "max") return Math.max(...values);
  return values[values.length - 1];
}

/** The same length of time just before the headline's: the bucket before the last full one, or the window before this one. */
function readPrevious(
  all: readonly Day[],
  request: ScalarMetricCardReadRequest,
  current: { windowStart: number; headlineBucket?: number },
): MetricPrevious {
  let span: number;
  let end: number;
  if (request.headline === "last_full_bucket") {
    if (current.headlineBucket === undefined) return { value: null };
    span = request.bucket === "week" ? 7 : 1;
    end = current.headlineBucket;
  } else if (request.window === "all") {
    return { value: null };
  } else {
    span = WINDOW_DAYS[request.window];
    end = current.windowStart;
  }
  const start = end - span * DAY_MS;
  const days = all.filter((day) => day.time >= start && day.time < end);
  const value =
    request.headline === "latest"
      ? (days.filter((day) => day.value !== null).at(-1)?.value ?? null)
      : aggregate(request.operation, days);
  return {
    value,
    window: {
      since: new Date(start).toISOString(),
      until: new Date(end).toISOString(),
    },
  };
}

const startOfWeek = (time: number) => {
  const weekday = (new Date(time).getUTCDay() + 6) % 7;
  return time - weekday * DAY_MS;
};

function isScalarRequest(
  request: MetricCardReadRequest,
): request is ScalarMetricCardReadRequest {
  return "key" in request;
}

function readFixture(
  series: FixtureSeries,
  request: ScalarMetricCardReadRequest,
): MetricResult {
  const first = Date.parse(`${series.firstDay}T00:00:00Z`);
  const asOf = Date.parse(series.asOf);
  const today = asOf - (asOf % DAY_MS);
  const all: Day[] = series.days.map((day, index) => ({
    ...day,
    time: first + index * DAY_MS,
  }));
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
    ...(request.operation === "ratio" && {
      ratio: {
        numerator: inWindow.reduce((a, d) => a + (d.value ?? 0), 0),
        denominator: inWindow.reduce((a, d) => a + d.count, 0),
      },
    }),
    ...(request.compare === "previous_window" && {
      previous: readPrevious(all, request, {
        windowStart,
        headlineBucket: headlineBucket ? Date.parse(headlineBucket) : undefined,
      }),
    }),
    ...(request.bucket && {
      bucket: { type: "time", unit: request.bucket },
      points,
    }),
  };
}

function readFixtureTable(
  table: FixtureTable,
  window: MetricWindow,
): TableMetricResult {
  return {
    type: "table",
    columns: table.columns,
    rows: table.rows,
    totalRows: table.rows.length,
    snapshotAt: table.asOf,
    headline: table.headline,
    window: { label: window, until: table.asOf },
  };
}

export function readFixtureCards(
  factoryId: string,
  requests: readonly MetricCardReadRequest[],
): MetricCardRead[] {
  return requests.map((request) => {
    if (!isScalarRequest(request)) {
      const key = FIXTURE_TABLE_DECLARATIONS.find(
        ({ id }) => id === request.cardId,
      )?.query.key;
      const table = key ? FIXTURE_TABLES[key] : undefined;
      if (!table) {
        return {
          cardId: request.cardId,
          placementId: request.placementId,
          asOf: new Date().toISOString(),
          error: {
            code: "fixture_table_unsupported",
            message: `${factoryId} sample data has no table fixture for ${request.cardId}`,
          },
        };
      }
      return {
        cardId: request.cardId,
        placementId: request.placementId,
        asOf: table.asOf,
        result: readFixtureTable(table, request.window),
      };
    }
    const series = FIXTURE_SERIES[request.key.name];
    if (!series) {
      return {
        cardId: request.cardId,
        placementId: request.placementId,
        asOf: new Date().toISOString(),
        error: {
          code: "unknown_key",
          message: `${factoryId} has no key ${request.key.name}`,
        },
      };
    }
    return {
      cardId: request.cardId,
      placementId: request.placementId,
      asOf: series.asOf,
      result: readFixture(series, request),
    };
  });
}
