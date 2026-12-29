import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { readFixtureCards } from "#/api/factory-cards/fixture-reads";
import { FIXTURE_DECLARATIONS } from "#/api/factory-cards/fixtures";
import {
  readRequest,
  resolveView,
} from "#/components/features/factories/factory-card-options";
import {
  factoryCardsFor,
  findFactoryCard,
} from "#/components/features/factories/factory-cards";
import { MetricCard } from "#/components/features/factories/metric-card/metric-card";
import { I18nKey } from "#/i18n/declaration";
import type { Factory } from "#/types/automation";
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
  const [read] = readFixtureCards("test-factory", [
    readRequest(card, view, card.id),
  ]);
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

  it("draws a ratio as a share bar with its x of y line", async () => {
    // Act
    await renderCard(declaration("sample:rework-rate"));

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("15%");
    expect(screen.getByTestId("metric-share-bar")).toHaveAttribute(
      "aria-valuenow",
      "15",
    );
    expect(screen.getByTestId("metric-share-counts")).toHaveTextContent(
      `${I18nKey.FACTORY_CARDS$SHARE_OF} merged PRs`,
    );
    expect(screen.getByTestId("metric-card-footer")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$FOOTER_COUNT,
    );
    expect(screen.queryByTestId("metric-bar")).toBeNull();
  });

  it("draws a percent the automation writes as a bar with no x of y line", async () => {
    // Act
    await renderCard(declaration("sample:llm-cache-hit-rate"));

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("95.8%");
    expect(screen.getByTestId("metric-share-bar")).toHaveAttribute(
      "aria-valuenow",
      "96",
    );
    expect(screen.queryByTestId("metric-share-counts")).toBeNull();
  });

  it("draws no bar when the share has no data", () => {
    // Arrange
    const card = declaration("sample:rework-rate");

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
              headline: "window_total",
              window: { label: "all", until: "2026-11-03T13:10:00Z" },
              total: null,
            },
          },
        }}
      />,
    );

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("\u2014");
    expect(screen.queryByTestId("metric-share-bar")).toBeNull();
  });

  describe("change against the previous window", () => {
    const withPrevious = (
      format: MetricCardDeclaration["display"]["format"],
      value: number,
      previous: number | null,
      direction?: MetricCardDeclaration["display"]["direction"],
    ) => {
      const card: MetricCardDeclaration = {
        ...declaration("sample:host-occupancy"),
        display: { title: "Rate", format, direction },
      };
      const view = resolveView(card, "small", undefined);
      render(
        <MetricCard
          declaration={card}
          view={{ ...view, compare: "previous_window" }}
          title="Rate"
          testId="value"
          state={{
            status: "read",
            read: {
              cardId: card.id,
              placementId: card.id,
              asOf: "2026-11-03T13:10:00Z",
              result: {
                value,
                count: 20,
                headline: "latest",
                window: { label: "7d", until: "2026-11-03T13:10:00Z" },
                total: value,
                previous: { value: previous },
              },
            },
          }}
        />,
      );
    };

    it("compares a day with the day before and does not judge it when direction is neutral", async () => {
      // Act
      await renderCard(declaration("sample:tokens-per-day"));

      // Assert
      expect(screen.getByTestId("metric-card-change")).toHaveTextContent(
        "\u25B2 1.59B \u00B7 +131%",
      );
      expect(screen.getByTestId("metric-card-change")).toHaveAttribute(
        "data-tone",
        "neutral",
      );
      expect(screen.getByTestId("metric-card-compare")).toHaveTextContent(
        `${I18nKey.FACTORY_CARDS$COMPARE_DAY} \u00B7 1.21B`,
      );
    });

    it("compares the last 7 days with the 7 before, in the headline's unit, good when down is good", async () => {
      // Act
      await renderCard(declaration("sample:pr-merge-median"));

      // Assert
      expect(screen.getByTestId("value")).toHaveTextContent("1.6h");
      expect(screen.getByTestId("metric-card-change")).toHaveTextContent(
        "\u25BC 0.7h \u00B7 -30.4%",
      );
      expect(screen.getByTestId("metric-card-change")).toHaveAttribute(
        "data-tone",
        "good",
      );
      expect(screen.getByTestId("metric-card-compare")).toHaveTextContent(
        `${I18nKey.FACTORY_CARDS$COMPARE_7D} \u00B7 2.3h`,
      );
    });

    it("colours a move against the direction as bad", () => {
      // Act
      withPrevious("number", 12, 10, "down_is_good");

      // Assert
      expect(screen.getByTestId("metric-card-change")).toHaveAttribute(
        "data-tone",
        "bad",
      );
    });

    it("shows a percent's change in percentage points, with no relative change", () => {
      // Act
      withPrevious("percent", 0.14, 0.1, "up_is_good");

      // Assert
      expect(screen.getByTestId("metric-card-change")).toHaveTextContent(
        `\u25B2 ${I18nKey.FACTORY_CARDS$CHANGE_POINTS}`,
      );
      expect(screen.getByTestId("metric-card-change")).not.toHaveTextContent(
        "%",
      );
    });

    it("says no change under 0.5%", () => {
      // Act
      withPrevious("number", 1002, 1000, "up_is_good");

      // Assert
      expect(screen.getByTestId("metric-card-change")).toHaveTextContent(
        I18nKey.FACTORY_CARDS$CHANGE_UNCHANGED,
      );
    });

    it("hides the chip when nothing was reported before", () => {
      // Act
      withPrevious("number", 5, null, "up_is_good");

      // Assert
      expect(screen.queryByTestId("metric-card-change")).toBeNull();
      expect(screen.getByTestId("metric-card-compare")).toHaveTextContent(
        I18nKey.FACTORY_CARDS$CHANGE_NO_PRIOR,
      );
    });

    it("shows no change when the card does not ask to compare", async () => {
      // Act
      await renderCard(declaration("sample:tick-cadence-median"));

      // Assert
      expect(screen.queryByTestId("metric-card-change")).toBeNull();
      expect(screen.queryByTestId("metric-card-compare")).toBeNull();
    });

    describe("a card installed from a spec, read from the service", () => {
      const installed = (defaultView: Record<string, string>) => {
        const factory: Factory = {
          id: "f-core",
          name: "Core",
          automation_count: 0,
          created_at: "2026-12-01T00:00:00Z",
          updated_at: "2026-12-01T00:00:00Z",
          metric_cards: [
            {
              id: "merged-prs",
              type: "metric",
              title: "Merged PRs",
              query: { key: "merged_prs", operation: "sum" },
              default_view: defaultView,
            },
          ],
          outcome_keys: { merged_prs: { kind: "flow" } },
        };
        const found = findFactoryCard("merged-prs", factoryCardsFor(factory));
        if (found?.kind !== "metric") throw new Error("merged-prs");
        return found.declaration;
      };
      const renderRead = (
        card: MetricCardDeclaration,
        previous: { value: number | null },
      ) =>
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
                asOf: "2026-12-18T00:00:00Z",
                result: {
                  value: 9,
                  count: 3,
                  headline: "window_total",
                  window: { label: "7d", until: "2026-12-18T00:00:00Z" },
                  total: 9,
                  previous,
                },
              },
            }}
          />,
        );

      it("draws the chip, compared with the previous 7 days", () => {
        // Act
        renderRead(installed({ compare: "previous_window" }), { value: 6 });

        // Assert
        expect(screen.getByTestId("metric-card-change")).toHaveTextContent(
          "\u25B2 3 \u00B7 +50%",
        );
        expect(screen.getByTestId("metric-card-compare")).toHaveTextContent(
          I18nKey.FACTORY_CARDS$COMPARE_7D,
        );
      });

      it("says there is no prior data, with no chip, when the previous window had no facts", () => {
        // Act
        renderRead(installed({ compare: "previous_window" }), { value: null });

        // Assert
        expect(screen.queryByTestId("metric-card-change")).toBeNull();
        expect(screen.getByTestId("metric-card-compare")).toHaveTextContent(
          I18nKey.FACTORY_CARDS$CHANGE_NO_PRIOR,
        );
      });

      it("shows no chip for a card that does not declare compare, even when the read has a previous", () => {
        // Act
        renderRead(installed({}), { value: 6 });

        // Assert
        expect(screen.queryByTestId("metric-card-change")).toBeNull();
        expect(screen.queryByTestId("metric-card-compare")).toBeNull();
      });
    });

    it("keeps a small card's sparkline tall by putting the chip in the footer line", async () => {
      // Act
      await renderCard(declaration("sample:pr-merge-median"), {
        size: "small",
        chart: "sparkline",
      });

      // Assert
      expect(screen.getByTestId("metric-sparkline")).toBeInTheDocument();
      expect(screen.queryByTestId("metric-card-change-row")).toBeNull();
      expect(screen.getByTestId("metric-card-change")).toHaveTextContent(
        "\u25BC 0.7h",
      );
      expect(screen.getByTestId("metric-card-change")).toHaveAttribute(
        "title",
        `${I18nKey.FACTORY_CARDS$COMPARE_7D} \u00B7 2.3h`,
      );
    });
  });
});
