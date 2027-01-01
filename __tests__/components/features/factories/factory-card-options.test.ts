import { describe, expect, it } from "vitest";
import { FIXTURE_DECLARATIONS } from "#/api/factory-cards/fixtures";
import type { Factory, FactoryPagePlacement } from "#/types/automation";
import type { MetricCardView } from "#/types/factory-cards";
import {
  bucketOf,
  choicesFor,
  readRequest,
  resolveCardView,
  viewChanges,
} from "#/components/features/factories/factory-card-options";
import {
  BUILTIN_CARDS,
  addCard,
  cardOptionChanges,
  cardOptionsFromView,
  defaultLayoutFor,
  factoryCardsFor,
  findFactoryCard,
  layoutChanges,
  layoutFromPlacements,
  moveCard,
  placementsFor,
  sizesInOrder,
  withCardOptions,
  type MetricFactoryCard,
  type PlacedCard,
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

    // Assert: a chart shows the bucket it is read in, not "from the window".
    expect(view).toEqual({
      ...card.declaration.view,
      size: "tall",
      bucket: "day",
    });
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

  it("offers the share bar only on a percent card", () => {
    // Arrange
    const percent = metricCard("sample:rework-rate");
    const count = metricCard("sample:tokens-per-day");

    // Act
    const percentCharts = choicesFor(percent.declaration, "small").chart;
    const countCharts = choicesFor(count.declaration, "large").chart;

    // Assert
    expect(percentCharts).toContain("share");
    expect(countCharts).not.toContain("share");
  });

  it("reads one total for a share bar, with no buckets", () => {
    // Arrange
    const card = metricCard("sample:rework-rate");
    const view = resolveCardView(card, "small", undefined);

    // Act
    const request = readRequest(card.declaration, view, "p1");

    // Assert
    expect(view.chart).toBe("share");
    expect("bucket" in request && request.bucket).toBeNull();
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
    const request = readRequest(declaration, view, declaration.id);

    // Assert
    expect(choices.bucket).toEqual(["hour"]);
    expect(view.bucket).toBe("hour");
    expect(request).toMatchObject({ cardId: declaration.id, bucket: "hour" });
  });

  it("names the chosen window even when it is the declared one, if the service saves card options", () => {
    // Arrange
    const card = metricCard("sample:merged-prs-per-day");
    const view = resolveCardView(card, "small", undefined);

    // Act
    const saving = readRequest(card.declaration, view, card.id, {
      savesCardOptions: true,
    });
    const notSaving = readRequest(card.declaration, view, card.id);

    // Assert
    expect(saving).toMatchObject({ previewWindow: view.window });
    expect(notSaving).not.toHaveProperty("previewWindow");
  });

  it("asks for no buckets when the card has no chart and no bucket headline", () => {
    // Arrange
    const card = metricCard("sample:pr-merge-median");
    const view = resolveCardView(card, "small", undefined);

    // Act
    const request = readRequest(card.declaration, view, card.id);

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

describe("an installed metric card's options", () => {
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
        default_view: { size: "tall", chart: "sparkline", group_by: "day" },
      },
      {
        id: "spend",
        type: "metric",
        title: "Spend",
        query: { key: "spend", operation: "sum" },
      },
    ],
    outcome_keys: {
      merged_prs: { kind: "flow" },
      spend: { kind: "flow", grain: "day" },
    },
  };
  const installed = (id: string, savesCardOptions: boolean) => {
    const card = findFactoryCard(
      id,
      factoryCardsFor(factory, { savesCardOptions }),
    );
    if (card?.kind !== "metric") throw new Error(id);
    return card;
  };
  const installedFrom = (
    card: Partial<NonNullable<Factory["metric_cards"]>[number]>,
    defaultView: NonNullable<Factory["metric_cards"]>[number]["default_view"],
    outcomeKeys: NonNullable<Factory["outcome_keys"]> = {
      merged_prs: { kind: "flow" },
      queue: { kind: "level" },
    },
  ) => {
    const found = findFactoryCard(
      "extra",
      factoryCardsFor(
        {
          ...factory,
          metric_cards: [
            {
              id: "extra",
              type: "metric",
              title: "Extra",
              default_view: defaultView,
              ...card,
            },
          ],
          outcome_keys: outcomeKeys,
        },
        { savesCardOptions: true },
      ),
    );
    if (found?.kind !== "metric") throw new Error("extra");
    return found;
  };
  it("carries a declared notation to a metric card and a table card", () => {
    // Arrange
    const withNotation: Factory = {
      ...factory,
      metric_cards: [
        {
          id: "tokens",
          type: "metric",
          title: "Tokens",
          query: { key: "merged_prs", operation: "sum" },
          display: { notation: "compact" },
        },
        {
          id: "usage",
          type: "table",
          title: "Usage",
          query: { key: "usage" },
          display: { notation: "standard" },
        },
        {
          id: "odd",
          type: "metric",
          title: "Odd",
          query: { key: "merged_prs", operation: "sum" },
          display: { notation: "short" },
        },
      ],
      outcome_keys: {
        merged_prs: { kind: "flow" },
        usage: {
          type: "json",
          shape: "table.v1",
          columns: [
            {
              name: "tokens",
              type: "integer",
              display: { notation: "compact" },
            },
          ],
        },
      },
    };

    // Act
    const cards = factoryCardsFor(withNotation);

    // Assert
    const displays = Object.fromEntries(
      cards.flatMap((card) =>
        card.kind === "metric" || card.kind === "table"
          ? [[card.id, card.declaration.display.notation]]
          : [],
      ),
    );
    expect(displays).toMatchObject({
      tokens: "compact",
      usage: "standard",
      odd: undefined,
    });
    const usage = cards.find((card) => card.id === "usage");
    expect(usage?.kind === "table" && usage.declaration.columns[0]).toEqual({
      name: "tokens",
      type: "integer",
      display: { notation: "compact" },
    });
  });

  const offered = (
    card: MetricFactoryCard,
    saved?: Partial<MetricCardView>,
  ) => {
    const view = resolveCardView(card, "tall", saved);
    return choicesFor(card.declaration, "tall", card.viewChoices, view.window);
  };

  it("starts from what the spec declares, and lets each choice be changed when the service saves card options", () => {
    // Arrange
    const card = installed("merged-prs", true);

    // Act
    const view = resolveCardView(card, "tall", undefined);

    // Assert
    expect(view).toMatchObject({
      size: "tall",
      chart: "sparkline",
      bucket: "day",
      window: "7d",
      headline: "window_total",
    });
    expect(offered(card)).toMatchObject({
      chart: ["none", "sparkline"],
      window: ["24h", "7d", "30d", "all"],
      bucket: ["hour", "day", "week"],
      headline: ["window_total"],
    });
  });

  it("keeps every choice as declared when the service does not save card options", () => {
    // Arrange
    const card = installed("merged-prs", false);

    // Act
    const view = resolveCardView(card, "tall", {
      chart: "none",
      window: "30d",
      bucket: "week",
    });

    // Assert
    expect(view).toMatchObject({
      chart: "sparkline",
      window: "7d",
      bucket: "day",
    });
    expect(offered(card)).toMatchObject({
      chart: ["sparkline"],
      window: ["7d"],
      bucket: ["day"],
      headline: ["window_total"],
    });
  });

  it("offers hours only over a short window, and none for a key reported by day", () => {
    // Arrange
    const merged = installed("merged-prs", true);
    const spend = installed("spend", true);

    // Act
    const overMonth = resolveCardView(merged, "tall", {
      bucket: "hour",
      window: "30d",
    });

    // Assert
    expect(offered(merged, { window: "24h" }).bucket).toContain("hour");
    expect(offered(merged, { window: "30d" }).bucket).not.toContain("hour");
    expect(overMonth.bucket).toBe("day");
    expect(offered(spend).bucket).toEqual(["auto", "day", "week"]);
  });

  it("sends the chosen buckets for a placement when the service saves card options, and none when it does not", () => {
    // Arrange
    const merged = installed("merged-prs", true);
    const spend = installed("spend", true);
    const send = { savesCardOptions: true };

    // Act
    const declared = readRequest(
      merged.declaration,
      resolveCardView(merged, "tall", undefined),
      merged.id,
      send,
    );
    const weekly = readRequest(
      merged.declaration,
      resolveCardView(merged, "tall", { bucket: "week" }),
      merged.id,
      send,
    );
    const total = readRequest(
      merged.declaration,
      resolveCardView(merged, "tall", { chart: "none" }),
      merged.id,
      send,
    );
    const charted = readRequest(
      spend.declaration,
      resolveCardView(spend, "tall", { chart: "sparkline" }),
      spend.id,
      send,
    );
    const unsaved = readRequest(
      merged.declaration,
      resolveCardView(merged, "tall", undefined),
      merged.id,
    );

    // Assert: the declared bucket is sent too, or the saved one would win.
    expect(declared).toMatchObject({ bucket: "day", previewGroupBy: "day" });
    expect(weekly).toMatchObject({ bucket: "week", previewGroupBy: "week" });
    expect(total).toMatchObject({ bucket: null, previewGroupBy: "none" });
    expect(charted).toMatchObject({ bucket: "day", previewGroupBy: "day" });
    expect(unsaved).not.toHaveProperty("previewGroupBy");
  });

  it("keeps the headline a card declares, and shows a level's latest value when it declares none", () => {
    // Arrange
    const lastOfSum = installedFrom(
      { query: { key: "merged_prs", operation: "sum" } },
      { headline: "last" },
    );
    const level = installedFrom(
      { query: { key: "queue", operation: "last" } },
      {},
    );

    // Act
    const view = resolveCardView(lastOfSum, "tall", {
      headline: "window_total",
    });

    // Assert
    expect(offered(lastOfSum).headline).toEqual(["latest"]);
    expect(view.headline).toBe("latest");
    expect(level.declaration.view.headline).toBe("latest");
    expect(offered(level).headline).toEqual(["latest"]);
  });

  it("offers only the buckets a weekly key can be read in, and reads it by week unless told otherwise", () => {
    // Arrange
    const weekly = installedFrom(
      { query: { key: "velocity", operation: "sum" } },
      { chart: "sparkline" },
      { velocity: { kind: "flow", grain: "week" } },
    );

    // Act
    const view = resolveCardView(weekly, "tall", undefined);
    const request = readRequest(weekly.declaration, view, weekly.id, {
      savesCardOptions: true,
    });

    // Assert
    expect(offered(weekly).bucket).toEqual(["auto", "week"]);
    expect(request).toMatchObject({ bucket: "week", previewGroupBy: "week" });
  });

  it("saves the bucket a chart is read in when the spec names none, so the service can draw it", () => {
    // Arrange
    const spend = installed("spend", true);
    const weekly = installedFrom(
      { query: { key: "velocity", operation: "sum" } },
      {},
      { velocity: { kind: "flow", grain: "week" } },
    );

    // Act
    const charted = viewChanges(spend, "tall", undefined, "chart", "sparkline");
    const chartedWeekly = viewChanges(
      weekly,
      "tall",
      undefined,
      "chart",
      "sparkline",
    );
    const view = resolveCardView(spend, "tall", charted);

    // Assert
    expect(charted).toEqual({ chart: "sparkline", bucket: "day" });
    expect(chartedWeekly).toEqual({ chart: "sparkline", bucket: "week" });
    expect(cardOptionsFromView(charted)).toEqual({
      chart: "sparkline",
      group_by: "day",
    });
    expect(
      choicesFor(
        spend.declaration,
        "tall",
        spend.viewChoices,
        view.window,
        view,
      ).bucket,
    ).toEqual(["day", "week"]);
  });

  it("keeps reading from the window, and saves no bucket, while nothing is bucketed", () => {
    // Arrange
    const spend = installed("spend", true);

    // Act
    const changes = viewChanges(spend, "tall", undefined, "window", "30d");
    const view = resolveCardView(spend, "tall", changes);

    // Assert
    expect(changes).toEqual({ window: "30d" });
    expect(view.bucket).toBe("auto");
    expect(offered(spend).bucket).toContain("auto");
  });

  it("shows the bucket of a chart saved without one, and saves it with the next choice", () => {
    // Arrange: options saved before the bucket was saved with the chart.
    const spend = installed("spend", true);
    const saved = { chart: "sparkline" } as const;

    // Act
    const view = resolveCardView(spend, "tall", saved);
    const changes = viewChanges(spend, "tall", saved, "window", "30d");

    // Assert
    expect(view.bucket).toBe("day");
    expect(
      readRequest(spend.declaration, view, spend.id, {
        savesCardOptions: true,
      }),
    ).toMatchObject({ bucket: "day", previewGroupBy: "day" });
    expect(changes).toEqual({ window: "30d", bucket: "day" });
  });

  it("saves no bucket when the spec declares one, and no value the spec declares", () => {
    // Arrange
    const merged = installed("merged-prs", true);

    // Act
    const window = viewChanges(merged, "tall", undefined, "window", "30d");
    const declared = viewChanges(
      merged,
      "tall",
      { chart: "none" },
      "chart",
      "sparkline",
    );

    // Assert
    expect(window).toEqual({ window: "30d" });
    expect(declared).toEqual({ chart: undefined });
  });

  it("offers every size when the spec names none, starting at its declared size", () => {
    // Arrange
    const merged = installed("merged-prs", true);
    const spend = installed("spend", true);

    // Assert
    expect(sizesInOrder(merged)).toEqual(["small", "tall", "large", "full"]);
    expect(merged.declaration.view.size).toBe("tall");
    expect(sizesInOrder(spend)).toEqual(["small", "tall", "large", "full"]);
    expect(spend.declaration.view.size).toBe("small");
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
      { id: "platform:failed", placementId: "platform:failed", size: "large" },
      { id: "platform:runs", placementId: "platform:runs", size: "small" },
      {
        id: "platform:completed",
        placementId: "platform:completed",
        size: "small",
      },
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
      placementId: "platform:runs",
      size: "small",
      ...(view && { view }),
    });
  });

  it("shows one card as often as it is placed, each with its own size, title and footer", () => {
    // Act
    const layout = layoutFromPlacements(
      [
        {
          card_id: "platform:runs",
          view: { size: "small", title: "Runs this week", footer: "count" },
        },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "tall", title: "Runs by day", footer: "none" },
        },
      ],
      testCards,
    );

    // Assert
    expect(layout).toEqual([
      {
        id: "platform:runs",
        placementId: "platform:runs",
        size: "small",
        view: { title: "Runs this week", footer: "count" },
      },
      {
        id: "platform:runs",
        placementId: "platform:runs-2",
        size: "tall",
        view: { title: "Runs by day", footer: "none" },
      },
    ]);
  });

  it("drops a placement that repeats another one's id", () => {
    // Act
    const layout = layoutFromPlacements(
      [
        { card_id: "platform:runs", placement_id: "same" },
        { card_id: "platform:failed", placement_id: "same" },
      ],
      testCards,
    );

    // Assert
    expect(layout.map(({ id }) => id)).toEqual(["platform:runs"]);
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
      [
        {
          id: "platform:runs",
          placementId: "platform:runs",
          size: "tall",
          view: { ...view, window: "24h" },
        },
      ],
      { display },
    );

    // Assert: the service has no other view option of the dashboard.
    expect(placements).toEqual([
      { card_id: "platform:runs", view: { size: "tall", ...saved } },
    ]);
  });

  it("saves each placement of a card with its own title and footer, and reads them back", () => {
    // Arrange
    const layout = [
      {
        id: "platform:runs",
        placementId: "platform:runs",
        size: "small" as const,
        view: { title: "Runs this week", footer: "count" as const },
      },
      {
        id: "platform:runs",
        placementId: "platform:runs-2",
        size: "tall" as const,
        view: { title: "Runs by day", footer: "none" as const },
      },
    ];

    // Act
    const placements = placementsFor(layout, { display: true });

    // Assert
    expect(placements).toEqual([
      {
        card_id: "platform:runs",
        view: { size: "small", title: "Runs this week", footer: "count" },
      },
      {
        card_id: "platform:runs",
        placement_id: "platform:runs-2",
        view: { size: "tall", title: "Runs by day", footer: "none" },
      },
    ]);
    expect(layoutFromPlacements(placements, testCards)).toEqual(layout);
  });

  it("saves the cards with their sizes, without sample cards and other view options", () => {
    // Act
    const placements = placementsFor([
      {
        id: "platform:runs",
        placementId: "platform:runs",
        size: "tall",
        view: { title: "All runs" },
      },
      {
        id: "sample:tokens-per-day",
        placementId: "sample:tokens-per-day",
        size: "large",
      },
      { id: "merged-prs", placementId: "merged-prs", size: "small" },
    ]);

    // Assert
    expect(placements).toEqual([
      { card_id: "platform:runs", view: { size: "tall" } },
      { card_id: "merged-prs", view: { size: "small" } },
    ]);
  });

  it("saves sample cards for a service that takes them", () => {
    // Arrange
    const layout: PlacedCard[] = [
      { id: "platform:runs", placementId: "platform:runs", size: "tall" },
      {
        id: "sample:tokens-per-day",
        placementId: "sample:tokens-per-day",
        size: "large",
      },
    ];

    // Act
    const placements = placementsFor(layout, { savesSamples: true });

    // Assert
    expect(placements).toEqual([
      { card_id: "platform:runs", view: { size: "tall" } },
      { card_id: "sample:tokens-per-day", view: { size: "large" } },
    ]);
  });

  it("saves a placement id only for the placements that need one", () => {
    // Act
    const placements = placementsFor([
      { id: "platform:runs", placementId: "platform:runs", size: "small" },
      { id: "platform:runs", placementId: "platform:runs-2", size: "tall" },
    ]);

    // Assert
    expect(placements).toEqual([
      { card_id: "platform:runs", view: { size: "small" } },
      {
        card_id: "platform:runs",
        placement_id: "platform:runs-2",
        view: { size: "tall" },
      },
    ]);
  });
});

describe("placing a card more than once", () => {
  const runs = {
    id: "platform:runs",
    placementId: "platform:runs",
    size: "small" as const,
  };
  const failed = {
    id: "platform:failed",
    placementId: "platform:failed",
    size: "small" as const,
  };

  it("adds a second placement of a card that is already on the page", () => {
    // Act
    const layout = addCard([runs, failed], "platform:runs", null, testCards);

    // Assert
    expect(layout.map(({ id, placementId }) => [id, placementId])).toEqual([
      ["platform:runs", "platform:runs"],
      ["platform:failed", "platform:failed"],
      ["platform:runs", "platform:runs-2"],
    ]);
  });

  it("gives each further placement an id that is free", () => {
    // Arrange: the second placement was removed, so `-2` is free again.
    const withThird = addCard(
      [runs, { ...runs, placementId: "platform:runs-3" }],
      "platform:runs",
      null,
      testCards,
    );

    // Assert
    expect(withThird.map(({ placementId }) => placementId)).toEqual([
      "platform:runs",
      "platform:runs-3",
      "platform:runs-2",
    ]);
  });

  it("adds the placement next to the one it was dropped on", () => {
    // Act
    const layout = addCard(
      [runs, failed],
      "platform:runs",
      { id: "platform:runs", position: "after" },
      testCards,
    );

    // Assert
    expect(layout.map(({ placementId }) => placementId)).toEqual([
      "platform:runs",
      "platform:runs-2",
      "platform:failed",
    ]);
  });

  it("adds nothing for a card that does not exist", () => {
    expect(addCard([runs], "removed-card", null, testCards)).toEqual([runs]);
  });

  it("moves one placement and leaves the other placement of the same card", () => {
    // Arrange
    const second = { ...runs, placementId: "platform:runs-2" };

    // Act
    const layout = moveCard([runs, second, failed], "platform:runs-2", {
      id: "platform:runs",
      position: "before",
    });

    // Assert
    expect(layout.map(({ placementId }) => placementId)).toEqual([
      "platform:runs-2",
      "platform:runs",
      "platform:failed",
    ]);
  });

  it("moves a placement to the end when it is dropped past the last one", () => {
    // Act
    const layout = moveCard([runs, failed], "platform:runs", null);

    // Assert
    expect(layout.map(({ placementId }) => placementId)).toEqual([
      "platform:failed",
      "platform:runs",
    ]);
  });
});

describe("card options saved per placement", () => {
  const runs: PlacedCard = {
    id: "platform:runs",
    placementId: "platform:runs",
    size: "small",
  };
  const runsAgain: PlacedCard = { ...runs, placementId: "platform:runs-2" };

  it("shows each placement's saved options over the layout, the layout's title until it has its own", () => {
    // Arrange
    const layout = layoutFromPlacements(
      [
        { card_id: "platform:runs", view: { size: "small", title: "Old" } },
        {
          card_id: "platform:runs",
          placement_id: "platform:runs-2",
          view: { size: "tall", title: "Old", footer: "count" },
        },
      ],
      testCards,
    );

    // Act
    const shown = withCardOptions(layout, [
      {
        placement_id: "platform:runs-2",
        card_id: "platform:runs",
        options: { title: "Merged this week", window: "30d", group_by: "x" },
      },
      // Options saved for another card under this id are not this placement's.
      {
        placement_id: "platform:runs",
        card_id: "platform:failed",
        options: { title: "Failed" },
      },
    ]);

    // Assert
    expect(shown).toEqual([
      { ...runs, view: { title: "Old" } },
      {
        ...runsAgain,
        size: "tall",
        view: { title: "Merged this week", footer: "count", window: "30d" },
      },
    ]);
  });

  it("sends only the fields this edit changed, null for one set back to its declaration", () => {
    // Arrange
    const saved = [
      {
        placement_id: "platform:runs",
        card_id: "platform:runs",
        options: { title: "Runs", footer: "total" as const, per: "day" },
      },
    ];

    // Act
    const changes = cardOptionChanges(
      [
        { ...runs, view: { title: "All runs" } },
        { ...runsAgain, view: { footer: "as_of", window: "24h" } },
        {
          id: "sample:tokens-per-day",
          placementId: "s",
          size: "large",
          view: { title: "x" },
        },
      ],
      saved,
    );

    // Assert: `per`, which Canvas does not show, is left alone.
    expect(changes).toEqual([
      {
        placementId: "platform:runs",
        options: { title: "All runs", footer: null },
      },
      {
        placementId: "platform:runs-2",
        options: { footer: "as_of", window: "24h" },
      },
    ]);
  });

  it("resets a placement left with no option, and sends nothing for one that did not change", () => {
    // Act
    const changes = cardOptionChanges(
      [runs, { ...runsAgain, view: { title: "Today" } }],
      [
        {
          placement_id: "platform:runs",
          card_id: "platform:runs",
          options: { title: "Runs", footer: "none" },
        },
        {
          placement_id: "platform:runs-2",
          card_id: "platform:runs",
          options: { title: "Today" },
        },
      ],
    );

    // Assert
    expect(changes).toEqual([{ placementId: "platform:runs", options: null }]);
  });

  it("sends the options of a sample card only to a service that saves them", () => {
    // Arrange
    const sample: PlacedCard = {
      id: "sample:tokens-per-day",
      placementId: "sample:tokens-per-day",
      size: "large",
      view: { title: "Tokens" },
    };

    // Act
    const dropped = cardOptionChanges([sample], []);
    const kept = cardOptionChanges([sample], [], { savesSamples: true });

    // Assert
    expect(dropped).toEqual([]);
    expect(kept).toEqual([
      {
        placementId: "sample:tokens-per-day",
        options: { title: "Tokens" },
      },
    ]);
  });

  it("counts a sample card as a layout change only for a service that saves them", () => {
    // Arrange
    const saved: FactoryPagePlacement[] = [
      { card_id: "platform:runs", view: { size: "small" } },
    ];
    const withSample: PlacedCard[] = [
      { id: "platform:runs", placementId: "platform:runs", size: "small" },
      {
        id: "sample:tokens-per-day",
        placementId: "sample:tokens-per-day",
        size: "large",
      },
    ];

    // Act / Assert
    expect(layoutChanges(withSample, saved, testCards)).toBe(false);
    expect(
      layoutChanges(withSample, saved, testCards, { savesSamples: true }),
    ).toBe(true);
  });

  it("shows a saved sample card, and no sample card on a page nobody arranged", () => {
    // Arrange
    const saved: FactoryPagePlacement[] = [
      { card_id: "sample:tokens-per-day", view: { size: "tall" } },
    ];

    // Act
    const shown = layoutFromPlacements(saved, testCards);
    const defaults = defaultLayoutFor(testCards);

    // Assert
    expect(shown).toEqual([
      {
        id: "sample:tokens-per-day",
        placementId: "sample:tokens-per-day",
        size: "tall",
      },
    ]);
    expect(defaults.some(({ id }) => id.startsWith("sample:"))).toBe(false);
  });

  it("keeps the layout as it is when only card options changed", () => {
    // Arrange
    const saved = [
      { card_id: "platform:runs", view: { size: "small" } },
      {
        card_id: "platform:runs",
        placement_id: "platform:runs-2",
        view: { size: "small" },
      },
    ];

    // Act / Assert
    expect(
      layoutChanges(
        [{ ...runs, view: { title: "A", window: "24h" } }, runsAgain],
        saved,
        testCards,
      ),
    ).toBe(false);
    expect(layoutChanges([runsAgain, runs], saved, testCards)).toBe(true);
    expect(
      layoutChanges([runs, { ...runsAgain, size: "tall" }], saved, testCards),
    ).toBe(true);
    expect(layoutChanges(null, null, testCards)).toBe(false);
    expect(layoutChanges(null, saved, testCards)).toBe(true);
  });

  it("leaves a title or footer the saved layout shows to the card options", () => {
    // Arrange
    const saved: FactoryPagePlacement[] = [
      {
        card_id: "platform:runs",
        view: { size: "small", title: "Runs", footer: "count" },
      },
    ];

    // Act / Assert
    expect(
      layoutChanges(
        [{ ...runs, view: { title: "New", footer: "none" } }],
        saved,
        testCards,
      ),
    ).toBe(false);
    expect(layoutChanges([runs], saved, testCards)).toBe(false);
  });
});
