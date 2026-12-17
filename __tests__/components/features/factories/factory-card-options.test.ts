import { describe, expect, it } from "vitest";
import {
  bucketOf,
  choicesFor,
  readRequest,
  resolveCardView,
} from "#/components/features/factories/factory-card-options";
import {
  findFactoryCard,
  sanitizeLayout,
  type MetricFactoryCard,
} from "#/components/features/factories/factory-cards";

const metricCard = (id: string) => {
  const card = findFactoryCard(id);
  if (card?.kind !== "metric") throw new Error(id);
  return card as MetricFactoryCard;
};

describe("card view options", () => {
  it("uses the declared view when nothing is saved", () => {
    // Arrange
    const card = metricCard("sample:tokens-per-day");

    // Act
    const view = resolveCardView(card, "tall", undefined);

    // Assert
    expect(view).toEqual({ ...card.declaration.view, size: "tall" });
  });

  it("offers no window total for a level key", () => {
    // Arrange
    const card = metricCard("sample:host-occupancy");

    // Act
    const { headline } = choicesFor(card.declaration, "small");

    // Assert
    expect(headline).toEqual(["latest", "last_full_bucket"]);
  });

  it("drops a saved choice the key no longer allows", () => {
    // Arrange
    const card = metricCard("sample:host-occupancy");

    // Act
    const view = resolveCardView(card, "small", { headline: "window_total" });

    // Assert
    expect(view.headline).toBe("latest");
  });

  it("offers no bars on a small card", () => {
    // Arrange
    const card = metricCard("sample:tokens-per-day");

    // Act
    const view = resolveCardView(card, "small", undefined);

    // Assert
    expect(choicesFor(card.declaration, "small").chart).toEqual([
      "none",
      "sparkline",
    ]);
    expect(view.chart).toBe("none");
  });

  it("keeps a built-in run card to the options its run counts can answer", () => {
    // Arrange
    const card = metricCard("builtin:runs");

    // Act
    const choices = choicesFor(card.declaration, "small", card.viewChoices);
    const view = resolveCardView(card, "small", { window: "7d" });

    // Assert
    expect(choices.window).toEqual(["all"]);
    expect(view.window).toBe("all");
  });

  it("asks for no buckets when the card has no chart and no bucket headline", () => {
    // Arrange
    const card = metricCard("sample:pr-merge-median");
    const view = resolveCardView(card, "small", undefined);

    // Act
    const request = readRequest(card.declaration, view);

    // Assert
    expect(bucketOf(view)).toBeNull();
    expect(request).toMatchObject({
      key: card.declaration.key,
      operation: "last",
      headline: "latest",
      bucket: null,
    });
  });
});

describe("sanitizeLayout", () => {
  it("keeps saved view options and drops ones that are not strings", () => {
    // Act
    const layout = sanitizeLayout([
      {
        id: "sample:tokens-per-day",
        size: "large",
        view: { chart: "sparkline", window: 7, title: "Tokens" },
      },
    ]);

    // Assert
    expect(layout).toEqual([
      {
        id: "sample:tokens-per-day",
        size: "large",
        view: { chart: "sparkline", title: "Tokens" },
      },
    ]);
  });
});
