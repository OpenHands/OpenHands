import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  FIXTURE_DECLARATIONS,
  FIXTURE_SERIES,
  type FixtureDay,
  type FixtureSeries,
} from "#/api/factory-cards/fixtures";
import {
  bucketOf,
  resolveView,
} from "#/components/features/factories/factory-card-options";
import { MetricCard } from "#/components/features/factories/metric-card/metric-card";
import { I18nKey } from "#/i18n/declaration";
import type {
  BucketState,
  MetricBucket,
  MetricCardDeclaration,
  MetricCardRead,
  MetricCardView,
  MetricOperation,
  MetricPoint,
  MetricResult,
  MetricWindow,
} from "#/types/factory-cards";

const DAY_MS = 24 * 60 * 60 * 1000;
const WINDOW_DAYS: Record<Exclude<MetricWindow, "all">, number> = {
  "24h": 1,
  "7d": 7,
  "30d": 30,
};

interface Day extends FixtureDay {
  time: number;
}

interface FixtureReadRequest {
  cardId: string;
  key: string;
  operation: MetricOperation;
  window: MetricWindow;
  bucket: MetricBucket | null;
  headline: MetricResult["headline"];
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

function readFixture(
  series: FixtureSeries,
  request: FixtureReadRequest,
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
    ...(request.bucket && {
      bucket: { type: "time" as const, unit: request.bucket },
      points,
    }),
  };
}

function fixtureRead(
  card: MetricCardDeclaration,
  view: MetricCardView,
): MetricCardRead {
  const series = FIXTURE_SERIES[card.key.name];
  if (!series) {
    return {
      cardId: card.id,
      asOf: new Date().toISOString(),
      error: { code: "unknown_key", message: card.key.name },
    };
  }
  return {
    cardId: card.id,
    asOf: series.asOf,
    result: readFixture(series, {
      cardId: card.id,
      key: card.key.name,
      operation: card.operation,
      window: view.window,
      bucket: bucketOf(view),
      headline: view.headline,
    }),
  };
}

const declaration = (id: string) => {
  const found = FIXTURE_DECLARATIONS.find((entry) => entry.id === id);
  if (!found) throw new Error(id);
  return found;
};

async function renderCard(
  card: MetricCardDeclaration,
  saved?: Partial<MetricCardView>,
  isSample = false,
) {
  const view = resolveView(card, saved?.size ?? card.view.size, saved);
  const read = fixtureRead(card, view);
  render(
    <MetricCard
      declaration={card}
      view={view}
      title={card.display.title}
      state={{ status: "read", read }}
      testId="value"
      isSample={isSample}
    />,
  );
}

describe("MetricCard", () => {
  it("headlines the last full day and draws the open day hatched", async () => {
    // Act
    await renderCard(declaration("sample:tokens-per-day"));

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("2.80B");
    expect(screen.getByTestId("metric-card-unit")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$HEADLINE_LAST_FULL_DAY,
    );
    expect(
      screen.getAllByTestId("metric-bar").map((bar) => bar.dataset.state),
    ).toEqual([
      "complete",
      "complete",
      "complete",
      "complete",
      "complete",
      "partial",
    ]);
  });

  it("marks a complete day that missed hourly reports, without colour", async () => {
    // Act
    await renderCard(declaration("sample:tokens-per-day"));

    // Assert
    expect(screen.getAllByTestId("metric-bar-under-reported")).toHaveLength(1);
  });

  it("shows the window total when the headline is changed", async () => {
    // Act
    await renderCard(declaration("sample:merged-prs-per-day"), {
      headline: "window_total",
      window: "7d",
    });

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("179");
    expect(screen.queryByTestId("metric-card-unit")).toBeNull();
  });

  it("draws a sparkline whose open last segment is dashed", async () => {
    // Act
    await renderCard(declaration("sample:merged-prs-per-day"), {
      size: "small",
      chart: "sparkline",
      window: "7d",
    });

    // Assert
    expect(screen.getByTestId("metric-sparkline")).toBeInTheDocument();
    expect(screen.getByTestId("metric-sparkline-open")).toBeInTheDocument();
  });

  it("formats a median duration and puts its footnote before n", async () => {
    // Act
    await renderCard(declaration("sample:tick-cadence-median"));

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("16.0m");
    expect(screen.getByTestId("metric-card-footer")).toHaveTextContent(
      "median the orchestrator writes · 41 ticks",
    );
  });

  it("shows a dash and no footer when the key has no data", () => {
    // Arrange
    const card = declaration("sample:host-occupancy");

    // Act
    render(
      <MetricCard
        declaration={card}
        view={resolveView(card, "small", undefined)}
        title={card.display.title}
        testId="value"
        state={{
          status: "read",
          read: {
            cardId: card.id,
            asOf: "2026-11-03T13:10:00Z",
            result: {
              value: null,
              count: 0,
              headline: "latest",
              window: { label: "all", until: "2026-11-03T13:10:00Z" },
              total: null,
            },
          },
        }}
      />,
    );

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("\u2014");
    expect(screen.getByText(I18nKey.FACTORY_CARDS$NO_DATA)).toBeInTheDocument();
    expect(screen.queryByTestId("metric-card-footer")).toBeNull();
  });

  it("shows the refusal code when the read refused the card", async () => {
    // Arrange
    const card: MetricCardDeclaration = {
      ...declaration("sample:host-occupancy"),
      key: { name: "unknown", kind: "level", reporting: "events" },
    };

    // Act
    await renderCard(card);

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("\u2014");
    expect(screen.getByTestId("metric-card-error")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$ERROR,
    );
  });

  it("marks a sample card as sample data", async () => {
    // Act
    await renderCard(declaration("sample:tokens-per-day"), undefined, true);

    // Assert
    expect(screen.getByTestId("metric-card-sample")).toHaveTextContent(
      I18nKey.FACTORIES$CARD_SAMPLE,
    );
  });

  it("names the period in the n footer", async () => {
    // Act
    await renderCard(declaration("sample:merged-prs-per-day"), {
      window: "7d",
      footer: "count",
    });

    // Assert
    expect(screen.getByTestId("metric-card-footer")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$WINDOW_7D,
    );
  });
});
