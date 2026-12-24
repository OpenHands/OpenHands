import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { readFixtureCards } from "#/api/factory-cards/fixture-reads";
import { FIXTURE_DECLARATIONS } from "#/api/factory-cards/fixtures";
import {
  readRequest,
  resolveView,
} from "#/components/features/factories/factory-card-options";
import { MetricCard } from "#/components/features/factories/metric-card/metric-card";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricCardDeclaration,
  MetricCardRead,
  MetricCardView,
  MetricPoint,
} from "#/types/factory-cards";

const declaration = (id: string) => {
  const found = FIXTURE_DECLARATIONS.find((entry) => entry.id === id);
  if (!found) throw new Error(id);
  return found;
};

function fixtureRead(
  card: MetricCardDeclaration,
  view: MetricCardView,
): MetricCardRead {
  const [read] = readFixtureCards("test-factory", [readRequest(card, view, card.id)]);
  if (!read) throw new Error(`No fixture read for ${card.id}`);
  return read;
}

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

  it("draws a bucket without a value as a gap in the sparkline", () => {
    // Arrange: the first bucket came without a value.
    const card = declaration("sample:merged-prs-per-day");
    const view = resolveView(card, "small", {
      chart: "sparkline",
      window: "7d",
    });
    const points = [
      { time: "2026-12-15T00:00:00Z", state: "complete" } as MetricPoint,
      { time: "2026-12-16T00:00:00Z", value: 30, state: "complete" },
      { time: "2026-12-17T00:00:00Z", value: 20, state: "complete" },
      { time: "2026-12-18T00:00:00Z", value: 10, state: "partial" },
    ] satisfies MetricPoint[];

    // Act
    render(
      <MetricCard
        declaration={card}
        view={view}
        title={card.display.title}
        testId="value"
        state={{
          status: "read",
          read: {
            cardId: card.id,
            placementId: card.id,
            asOf: "2026-12-18T11:00:00Z",
            result: {
              value: 60,
              count: 3,
              headline: "window_total",
              window: { label: "7d", until: "2026-12-18T11:00:00Z" },
              total: 60,
              bucket: { type: "time", unit: "day" },
              points,
            },
          },
        }}
      />,
    );

    // Assert: the line starts at the first bucket with a value.
    const sparkline = screen.getByTestId("metric-sparkline");
    expect(sparkline.querySelector("path")).toHaveAttribute(
      "d",
      "M33.33 0.00 L66.67 10.67",
    );
    expect(screen.getByTestId("metric-sparkline-open")).toHaveAttribute(
      "d",
      "M66.67 10.67 L100.00 21.33",
    );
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
            placementId: card.id,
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
