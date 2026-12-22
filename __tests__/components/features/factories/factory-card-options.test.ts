import { describe, expect, it } from "vitest";
import { FIXTURE_DECLARATIONS } from "#/api/factory-cards/fixtures";
import {
  bucketOf,
  choicesFor,
  readRequest,
  resolveCardView,
} from "#/components/features/factories/factory-card-options";
import {
  BUILTIN_CARDS,
  findFactoryCard,
  layoutFromPlacements,
  placementsFor,
  type MetricFactoryCard,
} from "#/components/features/factories/factory-cards";

const sampleCards: MetricFactoryCard[] = FIXTURE_DECLARATIONS.map(
  (declaration) => ({
    id: declaration.id,
    source: "automation",
    kind: "metric",
    title: { text: declaration.display.title },
    sizes: declaration.sizes,
    declaration,
  }),
);

const testCards = [...BUILTIN_CARDS, ...sampleCards];

const metricCard = (id: string) => {
  const card = findFactoryCard(id, testCards);
  if (card?.kind !== "metric") throw new Error(id);
  return card;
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
    const card = metricCard("platform:runs");

    // Act
    const choices = choicesFor(card.declaration, "small", card.viewChoices);
    const view = resolveCardView(card, "small", { window: "7d" });

    // Assert
    expect(choices.window).toEqual(["all"]);
    expect(view.window).toBe("all");
  });

  it("preserves an installed hourly bucket choice", () => {
    // Arrange
    const card = metricCard("sample:tokens-per-day");
    const declaration = {
      ...card.declaration,
      view: {
        ...card.declaration.view,
        chart: "sparkline" as const,
        bucket: "hour" as const,
      },
    };

    // Act
    const choices = choicesFor(declaration, "tall", { bucket: ["hour"] });
    const view = resolveCardView(
      { ...card, declaration, viewChoices: { bucket: ["hour"] } },
      "tall",
      undefined,
    );
    const request = readRequest(declaration, view);

    // Assert
    expect(choices.bucket).toEqual(["hour"]);
    expect(view.bucket).toBe("hour");
    expect(request).toMatchObject({ cardId: declaration.id, bucket: "hour" });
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
      cardId: card.declaration.id,
      key: card.declaration.key,
      operation: "last",
      window: view.window,
      headline: "latest",
      bucket: null,
    });
  });
});

describe("last full bucket in a 24 hour window", () => {
  it("is not offered, and a saved choice falls back to the default", () => {
    // Arrange
    const card = metricCard("sample:merged-prs-per-day");

    // Act
    const { headline } = choicesFor(
      card.declaration,
      "large",
      undefined,
      "24h",
    );
    const view = resolveCardView(card, "large", {
      window: "24h",
      headline: "last_full_bucket",
    });

    // Assert
    expect(headline).toEqual(["window_total"]);
    expect(view.headline).toBe("window_total");
  });
});

describe("a saved page", () => {
  it("shows its cards in the saved order and sizes, without unknown and repeated ones", () => {
    // Act
    const layout = layoutFromPlacements(
      [
        { card_id: "platform:failed", view: { size: "large" } },
        { card_id: "removed-card", view: { size: "small" } },
        { card_id: "platform:runs", view: { size: "full" } },
        { card_id: "platform:failed", view: { size: "tall" } },
        { card_id: "platform:completed" },
      ],
      testCards,
    );

    // Assert: a run card does not fit `full`, so it has its default size.
    expect(layout).toEqual([
      { id: "platform:failed", size: "large" },
      { id: "platform:runs", size: "small" },
      { id: "platform:completed", size: "small" },
    ]);
  });

  it.each([
    {
      name: "a title",
      sent: { title: "All runs" },
      view: { title: "All runs" },
    },
    {
      name: "a trimmed title",
      sent: { title: "  All runs " },
      view: { title: "All runs" },
    },
    { name: "no blank title", sent: { title: "   " }, view: undefined },
    { name: "a footer", sent: { footer: "none" }, view: { footer: "none" } },
  ] as const)("shows $name saved with a card", ({ sent, view }) => {
    // Act
    const [card] = layoutFromPlacements(
      [{ card_id: "platform:runs", view: { size: "small", ...sent } }],
      testCards,
    );

    // Assert
    expect(card).toEqual({
      id: "platform:runs",
      size: "small",
      ...(view && { view }),
    });
  });

  it.each([
    {
      name: "a trimmed title and a footer",
      display: true,
      view: { title: "  All runs ", footer: "as_of" },
      saved: { title: "All runs", footer: "as_of" },
    },
    {
      name: "a footer without a blank title",
      display: true,
      view: { title: "   ", footer: "none" },
      saved: { footer: "none" },
    },
    {
      name: "no title or footer to a service without them",
      display: false,
      view: { title: "All runs", footer: "none" },
      saved: {},
    },
  ] as const)("saves $name", ({ display, view, saved }) => {
    // Act
    const placements = placementsFor(
      [{ id: "platform:runs", size: "tall", view: { ...view, window: "24h" } }],
      { display },
    );

    // Assert: the service has no other view option of the dashboard.
    expect(placements).toEqual([
      { card_id: "platform:runs", view: { size: "tall", ...saved } },
    ]);
  });

  it("saves the cards with their sizes, without sample cards and other view options", () => {
    // Act
    const placements = placementsFor([
      { id: "platform:runs", size: "tall", view: { title: "All runs" } },
      { id: "sample:tokens-per-day", size: "large" },
      { id: "merged-prs", size: "small" },
    ]);

    // Assert
    expect(placements).toEqual([
      { card_id: "platform:runs", view: { size: "tall" } },
      { card_id: "merged-prs", view: { size: "small" } },
    ]);
  });
});
