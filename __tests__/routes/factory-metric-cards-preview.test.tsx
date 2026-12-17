import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import FactoryMetricCardsPreview from "#/routes/factory-metric-cards-preview";

vi.mock("#/routes/not-found", () => ({
  default: () => <div data-testid="not-found" />,
}));

describe("FactoryMetricCardsPreview", () => {
  afterEach(() => vi.unstubAllEnvs());

  it("is not found unless the preview flag is on", () => {
    vi.stubEnv("VITE_FACTORY_METRIC_CARDS_PREVIEW", "false");
    render(<FactoryMetricCardsPreview />);
    expect(screen.getByTestId("not-found")).toBeInTheDocument();
    expect(screen.queryByTestId("metric-cards-draft-badge")).toBeNull();
  });

  it("marks the sample as DRAFT 2 and lists the refused card", () => {
    vi.stubEnv("VITE_FACTORY_METRIC_CARDS_PREVIEW", "true");
    render(<FactoryMetricCardsPreview />);
    expect(screen.getByTestId("metric-cards-draft-badge")).toHaveTextContent(
      "FACTORY_METRICS$DRAFT_BADGE",
    );
    expect(screen.getByTestId("metric-card-preflight")).toHaveTextContent(
      "open-prs-sum",
    );
  });
});
