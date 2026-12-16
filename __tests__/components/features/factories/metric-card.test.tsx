import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  MetricCardGrid,
  metricCardSize,
} from "#/components/features/factories/metrics/metric-card";
import {
  SAMPLE_METRIC_CARDS,
  SAMPLE_METRIC_READS,
} from "#/fixtures/factory-metric-cards/sample-cards";
import { I18nKey } from "#/i18n/declaration";

function renderGrid() {
  render(
    <MetricCardGrid cards={SAMPLE_METRIC_CARDS} reads={SAMPLE_METRIC_READS} />,
  );
}

const cardEl = (id: string) => screen.getByTestId(`metric-card-${id}`);

describe("MetricCardGrid", () => {
  it("orders cards by their dashboard hint and gives each its size", () => {
    renderGrid();
    const cards = within(screen.getByTestId("metric-card-grid")).getAllByTestId(
      /^metric-card-/,
    );
    expect(cards.map((c) => c.dataset.testid)).toEqual(
      [...SAMPLE_METRIC_CARDS]
        .sort((a, b) => a.dashboard_hint!.order! - b.dashboard_hint!.order!)
        .map((c) => `metric-card-${c.id}`),
    );
    expect(cardEl("prs-merged-per-day").dataset.size).toBe("large");
    expect(cardEl("open-prs-table").dataset.size).toBe("tall");
    expect(cardEl("prs-merged-trend").dataset.size).toBe("small");
  });

  it("shows a stat with its unit and a red fall when up is good", () => {
    renderGrid();
    const card = cardEl("prs-merged-7d");
    expect(within(card).getByTestId("metric-value")).toHaveTextContent("18");
    expect(within(card).getByText("PRs")).toBeInTheDocument();
    const delta = within(card).getByTestId("metric-delta");
    expect(delta.dataset.tone).toBe("bad");
    expect(delta).toHaveTextContent("3 · -14.3%");
  });

  it("shows a currency stat with its description as the hint", () => {
    renderGrid();
    const card = cardEl("review-cost-30d");
    expect(within(card).getByTestId("metric-value")).toHaveTextContent("$0.80");
    expect(within(card).getByText("LLM spend for one review")).toBeVisible();
  });

  it("shows a ratio as a percent with no change against an equal window", () => {
    renderGrid();
    const card = cardEl("review-pass-rate-30d");
    expect(within(card).getByTestId("metric-value")).toHaveTextContent("74.4%");
    expect(within(card).getByTestId("metric-delta")).toHaveTextContent(
      I18nKey.FACTORY_METRICS$NO_CHANGE,
    );
    expect(
      within(card).getByText(I18nKey.FACTORY_METRICS$RATIO_SUPPORT),
    ).toBeInTheDocument();
  });

  it("makes a linked card one external link named by its title", () => {
    renderGrid();
    const link = screen.getByRole("link", { name: "PRs awaiting review" });
    expect(link).toHaveAttribute(
      "href",
      "https://github.com/acme/api/pulls?q=is%3Aopen",
    );
    expect(link).toHaveAttribute("target", "_blank");
  });

  it("draws each series chart with an accessible summary", () => {
    renderGrid();
    const bars = within(cardEl("prs-merged-per-day")).getByRole("img");
    expect(bars.dataset.chart).toBe("bar");
    expect(bars.querySelectorAll("rect")).toHaveLength(30);
    expect(bars.getAttribute("aria-label")).toMatch(
      /^PRs merged per day: Nov 17 2, Nov 18 5, Nov 19 2, Nov 20 0,/,
    );
    const line = within(cardEl("open-prs-by-day")).getByRole("img");
    expect(line.dataset.chart).toBe("line");
    expect(line.getAttribute("aria-label")).toContain("Dec 10 \u2014");
  });

  it("shows a table with column titles, links and the hidden-row count", () => {
    renderGrid();
    const card = cardEl("open-prs-table");
    expect(
      within(card)
        .getAllByRole("columnheader")
        .map((h) => h.textContent),
    ).toEqual(["PR", "Status", "Age (days)"]);
    expect(within(card).getByRole("link", { name: "#1420" })).toHaveAttribute(
      "href",
      "https://github.com/acme/api/pull/1420",
    );
    expect(
      within(card).getByText(I18nKey.FACTORY_METRICS$ROWS_SHOWN),
    ).toBeInTheDocument();
  });

  it("shows an em dash, not zero, when a window has no facts", () => {
    renderGrid();
    const card = cardEl("empty-window");
    expect(within(card).getByTestId("metric-value")).toHaveTextContent(
      "\u2014",
    );
    expect(
      within(card).getByText(I18nKey.FACTORY_METRICS$NO_DATA),
    ).toBeInTheDocument();
  });

  it("shows the service refusal on the one card it applies to", () => {
    renderGrid();
    const alert = within(cardEl("open-prs-sum")).getByRole("alert");
    expect(alert).toHaveTextContent(I18nKey.FACTORY_METRICS$LOAD_ERROR);
    expect(alert).toHaveTextContent(
      "sum does not apply to outcome key 'open_prs'",
    );
    expect(screen.getAllByRole("alert")).toHaveLength(1);
  });
});

describe("metricCardSize", () => {
  it("defaults by type when no hint is set", () => {
    const { dashboard_hint: _, ...table } = SAMPLE_METRIC_CARDS.find(
      (c) => c.type === "table",
    )!;
    expect(metricCardSize(table)).toBe("tall");
  });
});
