import {
  FIXTURE_DECLARATIONS,
  FIXTURE_TABLE_DECLARATIONS,
  isSampleCardId,
} from "#/api/factory-cards/fixtures";
import { I18nKey } from "#/i18n/declaration";
import type {
  Factory,
  FactoryCardOptions,
  FactoryCardOptionsEntry,
  FactoryInstalledMetricCard,
  FactoryPagePlacement,
} from "#/types/automation";
import type {
  CardSize,
  MetricBucket,
  MetricCardDeclaration,
  MetricCardView,
  TableCardDeclaration,
  MetricChart,
  MetricFooter,
  MetricFormat,
  MetricHeadline,
  MetricOperation,
  MetricWindow,
  OutcomeGrain,
} from "#/types/factory-cards";
import type { ViewOption } from "./factory-card-options";

export type { CardSize };

/** The order the resize buttons are shown in, whatever order a card lists its sizes. */
const SIZE_ORDER: readonly CardSize[] = ["small", "tall", "large", "full"];

export const sizesInOrder = (card: Pick<FactoryCard, "sizes">): CardSize[] =>
  SIZE_ORDER.filter((size) => card.sizes.includes(size));

interface CardBase {
  /** Built-in ids have a prefix, so an id from an automation cannot clash with them. */
  id: string;
  source: "builtin" | "automation";
  title: { key: I18nKey } | { text: string };
  /**
   * The sizes this card works in. An installed card may not list its default
   * first: `defaultCardSize` gives the size it is placed at.
   */
  sizes: [CardSize, ...CardSize[]];
}

/** A Metric card: one number from a key, with an optional chart. */
export interface MetricFactoryCard extends CardBase {
  kind: "metric";
  declaration: MetricCardDeclaration;
  /** Narrows the options a card's data source can answer. */
  viewChoices?: Partial<Record<ViewOption, readonly string[]>>;
}

export interface TableFactoryCard extends CardBase {
  kind: "table";
  declaration: TableCardDeclaration;
}

/** Completed and failed runs per day, stacked. Not a DRAFT 3 card type. */
export interface RunsPerDayFactoryCard extends CardBase {
  kind: "runs-per-day";
}

/** Conversations belonging to the factory, rendered with sidebar-style rows. */
export interface ConversationsFactoryCard extends CardBase {
  kind: "conversations";
}

export type FactoryCard =
  | MetricFactoryCard
  | TableFactoryCard
  | RunsPerDayFactoryCard
  | ConversationsFactoryCard;

export interface PlacedCard {
  /** The card this places. */
  id: string;
  /** This placement on the page. A card placed once has its card id. */
  placementId: string;
  size: CardSize;
  /** View options chosen while editing. Absent ones come from the card's declaration. */
  view?: Partial<Omit<MetricCardView, "size">>;
}

const runCount = (
  id: string,
  name: string,
  title: I18nKey,
  display: Partial<MetricCardDeclaration["display"]> = {},
): MetricFactoryCard => ({
  id,
  source: "builtin",
  kind: "metric",
  title: { key: title },
  sizes: ["small", "tall", "large"],
  // Run summaries are lifetime totals: no window, bucket or chart to choose.
  viewChoices: {
    window: ["all"],
    bucket: ["auto"],
    chart: ["none"],
    headline: ["window_total"],
  },
  declaration: {
    id,
    type: "metric",
    key: { name, kind: "flow", reporting: "events" },
    operation: "sum",
    display: { title: "", format: "number", ...display },
    sizes: ["small", "tall", "large"],
    view: {
      size: "small",
      chart: "none",
      window: "all",
      bucket: "auto",
      headline: "window_total",
      footer: "none",
    },
  },
});

export const BUILTIN_CARDS: FactoryCard[] = [
  runCount("platform:runs", "runs", I18nKey.AUTOMATIONS$DETAIL$RUNS),
  runCount(
    "platform:completed",
    "completed_runs",
    I18nKey.FACTORIES$OVERVIEW_COMPLETED,
  ),
  runCount("platform:failed", "failed_runs", I18nKey.AUTOMATIONS$DETAIL$FAILED),
  runCount(
    "platform:success-rate",
    "run_success_rate",
    I18nKey.FACTORIES$OVERVIEW_SUCCESS_RATE,
    { format: "percent", precision: 0 },
  ),
  {
    id: "platform:runs-per-day",
    source: "builtin",
    kind: "runs-per-day",
    title: { key: I18nKey.FACTORIES$OVERVIEW_RUNS_PER_DAY },
    sizes: ["full", "large", "tall", "small"],
  },
  {
    id: "platform:conversations",
    source: "builtin",
    kind: "conversations",
    title: { key: I18nKey.SIDEBAR$CONVERSATIONS },
    sizes: ["large", "tall", "full", "small"],
  },
];

/** Built-in cards placed on a factory page that has neither installed cards nor a saved layout. */
const DEFAULT_BUILTIN_CARDS: FactoryCard[] = BUILTIN_CARDS.filter(
  (card) => card.kind !== "conversations",
);

/** Preview only: installed declarations now come from Automation, but samples preserve the parent Overview demo catalog. */
const SAMPLE_AUTOMATION_CARDS: FactoryCard[] = [
  ...FIXTURE_DECLARATIONS.map((declaration): FactoryCard => ({
    id: declaration.id,
    source: "automation",
    kind: "metric",
    title: { text: declaration.display.title },
    sizes: declaration.sizes,
    declaration,
  })),
  ...FIXTURE_TABLE_DECLARATIONS.map((declaration): FactoryCard => ({
    id: declaration.id,
    source: "automation",
    kind: "table",
    title: { text: declaration.display.title },
    sizes: declaration.sizes,
    declaration,
  })),
];

const isCardSize = (value: unknown): value is CardSize =>
  value === "small" ||
  value === "tall" ||
  value === "large" ||
  value === "full";

function cardSize(value: unknown): CardSize | null {
  if (isCardSize(value)) return value;
  if (value === "medium") return "large";
  return null;
}

const isMetricFormat = (value: unknown): value is MetricFormat =>
  value === "number" ||
  value === "currency" ||
  value === "percent" ||
  value === "duration";

const FOOTER_VALUES: readonly MetricFooter[] = [
  "count",
  "total",
  "as_of",
  "none",
];

const isMetricWindow = (value: unknown): value is MetricWindow =>
  value === "24h" || value === "7d" || value === "30d" || value === "all";

const isMetricChart = (value: unknown): value is MetricChart =>
  value === "none" || value === "sparkline" || value === "bars";

function metricHeadline(value: unknown): MetricHeadline | null {
  if (
    value === "window_total" ||
    value === "last_full_bucket" ||
    value === "latest"
  ) {
    return value;
  }
  return value === "last" ? "latest" : null;
}

const isMetricOperation = (value: unknown): value is MetricOperation =>
  value === "sum" ||
  value === "count" ||
  value === "avg" ||
  value === "min" ||
  value === "max" ||
  value === "last" ||
  value === "ratio";

const metricBucket = (value: unknown): MetricBucket | null => {
  if (value === "hour" || value === "day" || value === "week") {
    return value;
  }
  return null;
};

function installedDeclarations(factory: Factory | undefined) {
  return factory?.metric_cards ?? [];
}

const isOutcomeGrain = (value: unknown): value is OutcomeGrain =>
  value === "hour" || value === "day" || value === "week" || value === "month";

function toMetricDeclaration(
  card: FactoryInstalledMetricCard,
  factory: Factory,
): MetricCardDeclaration | null {
  if (card.type !== "metric" || !card.id || !card.title) return null;
  const key = card.query?.key ?? card.query?.numerator?.key ?? card.id;
  const outcome = factory.outcome_keys?.[key];
  const sizes = [
    ...new Set((card.sizes ?? []).flatMap((value) => cardSize(value) ?? [])),
  ];
  const declaredSize = cardSize(card.default_view?.size);
  const size =
    declaredSize && (sizes.length === 0 || sizes.includes(declaredSize))
      ? declaredSize
      : (sizes[0] ?? "small");
  const chart = isMetricChart(card.default_view?.chart)
    ? card.default_view.chart
    : "none";
  const window = isMetricWindow(card.default_view?.window)
    ? card.default_view.window
    : "7d";
  const kind =
    (outcome?.kind ?? outcome?.semantics) === "level" ? "level" : "flow";
  const headline =
    metricHeadline(card.default_view?.headline) ??
    (kind === "level" ? "latest" : "window_total");
  const operation = isMetricOperation(card.query?.operation)
    ? card.query.operation
    : "sum";
  const bucket = metricBucket(card.default_view?.group_by) ?? "auto";
  const format = isMetricFormat(card.display?.format)
    ? card.display.format
    : operation === "ratio"
      ? "percent"
      : "number";
  const footer: MetricFooter = "count";
  return {
    id: card.id,
    type: "metric",
    key: {
      name: key,
      kind,
      reporting: outcome?.grain ? "periods" : "events",
      ...(isOutcomeGrain(outcome?.grain) ? { grain: outcome.grain } : {}),
    },
    operation,
    display: {
      title: card.title,
      ...(card.description && { description: card.description }),
      format,
      ...(card.display?.unit && { unit: card.display.unit }),
      ...(typeof card.display?.precision === "number" && {
        precision: card.display.precision,
      }),
      ...(card.display?.currency && { currency: card.display.currency }),
    },
    // A spec that names no sizes gets every size, as a table card does.
    sizes: (sizes.length ? sizes : SIZE_ORDER) as [CardSize, ...CardSize[]],
    view: {
      size,
      chart,
      window,
      bucket,
      headline,
      footer,
    },
  };
}

const TABLE_CARD_SIZES: [CardSize, ...CardSize[]] = [
  "small",
  "tall",
  "large",
  "full",
];

function toTableDeclaration(
  card: FactoryInstalledMetricCard,
  factory: Factory,
): TableCardDeclaration | null {
  if (card.type !== "table" || !card.id || !card.title) return null;
  const key = card.query?.key;
  if (!key) return null;
  const outcome = factory.outcome_keys?.[key];
  if (outcome?.type !== "json" || outcome.shape !== "table.v1") return null;
  // A table reads best wide, so it starts full width unless the spec picks a
  // size; every size stays selectable, as for other cards.
  const size = cardSize(card.default_view?.size) ?? "full";
  const format = isMetricFormat(card.display?.format)
    ? card.display.format
    : "number";
  return {
    id: card.id,
    type: "table",
    query: {
      key,
      ...(card.query?.stream_name && { streamName: card.query.stream_name }),
      ...(card.query?.headline_key && { headlineKey: card.query.headline_key }),
    },
    display: {
      title: card.title,
      ...(card.description && { description: card.description }),
      format,
      ...(card.display?.unit && { unit: card.display.unit }),
      ...(typeof card.display?.precision === "number" && {
        precision: card.display.precision,
      }),
      ...(card.display?.currency && { currency: card.display.currency }),
    },
    columns: outcome.columns ?? [],
    sizes: TABLE_CARD_SIZES,
    // The service applies max_rows; the card shows the rows it returns.
    view: { size, window: "7d" },
  };
}

/**
 * The options of an installed metric card that the service can save and read:
 * its card options have no bars and no last-full-bucket headline. "From the
 * window" has no saved value, so it is offered only when it is the declared
 * bucket. The headline stays as declared: it says what the card's number means
 * for its operation, so a sum card that declares the last value keeps it.
 */
function savableViewChoices(
  declaration: MetricCardDeclaration,
): MetricFactoryCard["viewChoices"] {
  return {
    chart: ["none", "sparkline"],
    headline: [declaration.view.headline],
    bucket:
      declaration.view.bucket === "auto"
        ? ["auto", "hour", "day", "week"]
        : ["hour", "day", "week"],
  };
}

/**
 * `savesCardOptions`: the service saves each placement's options, so an
 * installed metric card's chart, window, bucket and headline can be chosen
 * for that placement. Otherwise they stay as declared.
 */
export function factoryCardsFor(
  factory: Factory | undefined,
  { includeInstalledMetricCards = true, savesCardOptions = false } = {},
): FactoryCard[] {
  const automationCards: FactoryCard[] = factory
    ? installedDeclarations(factory)
        .filter(() => includeInstalledMetricCards)
        .flatMap((card): FactoryCard[] => {
          const declaration =
            toMetricDeclaration(card, factory) ??
            toTableDeclaration(card, factory);
          if (!declaration) return [];
          if (declaration.type === "table") {
            return [
              {
                id: declaration.id,
                source: "automation" as const,
                kind: "table" as const,
                title: { text: declaration.display.title },
                sizes: declaration.sizes,
                declaration,
              },
            ];
          }
          return [
            {
              id: declaration.id,
              source: "automation" as const,
              kind: "metric" as const,
              title: { text: declaration.display.title },
              sizes: declaration.sizes,
              declaration,
              viewChoices: savesCardOptions
                ? savableViewChoices(declaration)
                : {
                    chart: [declaration.view.chart],
                    bucket: [declaration.view.bucket],
                    headline: [declaration.view.headline],
                    window: [declaration.view.window],
                  },
            },
          ];
        })
    : [];
  return [...BUILTIN_CARDS, ...SAMPLE_AUTOMATION_CARDS, ...automationCards];
}

export const FACTORY_CARDS: FactoryCard[] = factoryCardsFor(undefined);

/** The size a card is placed at: its declared size, else its first size. */
export const defaultCardSize = (card: FactoryCard): CardSize =>
  card.kind === "metric" || card.kind === "table"
    ? card.declaration.view.size
    : card.sizes[0];

/**
 * The cards of a page nobody has arranged: every installed card, in the order
 * the factory declares them, or the built-in cards when none is installed.
 */
export function defaultLayoutFor(cards: readonly FactoryCard[]): PlacedCard[] {
  const installedCards = cards.filter(
    (card) => card.source === "automation" && !isSampleCardId(card.id),
  );
  return (installedCards.length ? installedCards : DEFAULT_BUILTIN_CARDS).map(
    (card) => ({
      id: card.id,
      placementId: card.id,
      size: defaultCardSize(card),
    }),
  );
}

export const findFactoryCard = (
  id: string,
  cards: readonly FactoryCard[] = FACTORY_CARDS,
) => cards.find((card) => card.id === id);

/**
 * The cards of a saved page. Drops unknown cards and repeated placements, and
 * gives a card its default size when the saved one does not fit it. A placement
 * saved without an id is known by its card id.
 */
export function layoutFromPlacements(
  placements: readonly FactoryPagePlacement[],
  cards: readonly FactoryCard[] = FACTORY_CARDS,
): PlacedCard[] {
  const layout: PlacedCard[] = [];
  for (const placement of placements) {
    const card = findFactoryCard(placement.card_id, cards);
    const placementId = placement.placement_id ?? placement.card_id;
    if (card && !layout.some((placed) => placed.placementId === placementId)) {
      const size = card.sizes.find(
        (candidate) => candidate === placement.view?.size,
      );
      const title = placement.view?.title?.trim();
      const footer = placement.view?.footer;
      const view = { ...(title && { title }), ...(footer && { footer }) };
      layout.push({
        id: card.id,
        placementId,
        size: size ?? defaultCardSize(card),
        ...(Object.keys(view).length > 0 && { view }),
      });
    }
  }
  return layout;
}

/** The longest card title the automation service saves. */
export const CARD_TITLE_MAX_LENGTH = 80;

/**
 * Whether a service that does not take sample cards would leave this
 * placement out of what it saves. A service that takes them keeps all.
 */
const isKept = (id: string, savesSamples: boolean) =>
  savesSamples || !isSampleCardId(id);

/**
 * What the service saves of a layout: the placements, in order, with their
 * sizes, and their titles and footers when the service saves them. It has no
 * fields for the other view options. A service that does not list
 * `factoryPageSampleCards` refuses sample cards, so they are left out for it.
 * A placement id equal to its card id is left out, so a page with each card
 * once saves as it did before placement ids, and an older service takes it.
 */
export function placementsFor(
  layout: readonly PlacedCard[],
  {
    display = false,
    savesSamples = false,
  }: { display?: boolean; savesSamples?: boolean } = {},
): FactoryPagePlacement[] {
  return layout
    .filter(({ id }) => isKept(id, savesSamples))
    .map(({ id, placementId, size, view }) => {
      const title = display ? view?.title?.trim() : undefined;
      const footer = display ? view?.footer : undefined;
      return {
        card_id: id,
        ...(placementId !== id && { placement_id: placementId }),
        view: { size, ...(title && { title }), ...(footer && { footer }) },
      };
    });
}

/** Canvas headline modes and the service's names for them. */
const HEADLINE_TO_OPTION: Partial<Record<MetricHeadline, string>> = {
  window_total: "window_total",
  latest: "last",
};

/**
 * A placement's view as the service saves it in card options. A choice the
 * service has no value for (bars, a last-full-bucket headline) is not saved.
 */
export function cardOptionsFromView(
  view: PlacedCard["view"],
): FactoryCardOptions {
  const title = view?.title?.trim();
  const chart =
    view?.chart === "none" || view?.chart === "sparkline"
      ? view.chart
      : undefined;
  const groupBy =
    view?.bucket && view.bucket !== "auto" ? view.bucket : undefined;
  const headline = view?.headline && HEADLINE_TO_OPTION[view.headline];
  return {
    ...(title && { title }),
    ...(view?.footer && { footer: view.footer }),
    ...(chart && { chart }),
    ...(view?.window && { window: view.window }),
    ...(groupBy && { group_by: groupBy }),
    ...(headline && { headline }),
  };
}

/** Saved card options as a placement's view. Values Canvas does not show are left out. */
export function viewFromCardOptions(
  options: FactoryCardOptions,
): NonNullable<PlacedCard["view"]> {
  const title = options.title?.trim();
  const footer = FOOTER_VALUES.find((value) => value === options.footer);
  const chart = isMetricChart(options.chart) ? options.chart : undefined;
  const window = isMetricWindow(options.window) ? options.window : undefined;
  const bucket = metricBucket(options.group_by) ?? undefined;
  const headline =
    options.headline === "window_total" || options.headline === "last"
      ? (metricHeadline(options.headline) ?? undefined)
      : undefined;
  return {
    ...(title && { title }),
    ...(footer && { footer }),
    ...(chart && { chart }),
    ...(window && { window }),
    ...(bucket && { bucket }),
    ...(headline && { headline }),
  };
}

/**
 * A layout with each placement's saved options over it. A title or footer
 * still in the layout's view counts until the placement has its own.
 */
export function withCardOptions(
  layout: readonly PlacedCard[],
  entries: readonly FactoryCardOptionsEntry[],
): PlacedCard[] {
  return layout.map((placed) => {
    const entry = entries.find(
      ({ placement_id: placementId, card_id: cardId }) =>
        placementId === placed.placementId && cardId === placed.id,
    );
    if (!entry) return placed;
    const view = { ...placed.view, ...viewFromCardOptions(entry.options) };
    return Object.keys(view).length > 0 ? { ...placed, view } : placed;
  });
}

const OPTION_FIELDS = [
  "title",
  "footer",
  "chart",
  "window",
  "group_by",
  "headline",
] as const satisfies readonly (keyof FactoryCardOptions)[];

/** What one save sends for a placement: a change, or `null` to reset it to its declaration. */
export interface CardOptionsChange {
  placementId: string;
  options: FactoryCardOptions | null;
}

/**
 * The card-options requests that make the saved options match a layout: a
 * field set to a new value, `null` for one taken back to the declaration, and
 * a reset for a placement left with none. Only fields Canvas shows are
 * compared, so a saved value it cannot show is never cleared. Sample cards
 * are included only for a service that saves them, and the service drops the
 * options of removed placements.
 */
export function cardOptionChanges(
  layout: readonly PlacedCard[],
  saved: readonly FactoryCardOptionsEntry[],
  { savesSamples = false } = {},
): CardOptionsChange[] {
  return layout
    .filter(({ id }) => isKept(id, savesSamples))
    .flatMap(({ id, placementId, view }): CardOptionsChange[] => {
      const entry = saved.find(
        ({ placement_id: savedId, card_id: cardId }) =>
          savedId === placementId && cardId === id,
      );
      const before = cardOptionsFromView(
        entry ? viewFromCardOptions(entry.options) : undefined,
      );
      const after = cardOptionsFromView(view);
      const options: FactoryCardOptions = {};
      for (const field of OPTION_FIELDS) {
        if (after[field] !== undefined && after[field] !== before[field]) {
          Object.assign(options, { [field]: after[field] });
        } else if (after[field] === undefined && before[field] !== undefined) {
          options[field] = null;
        }
      }
      if (Object.keys(options).length === 0) return [];
      const keepsAny = Object.entries({ ...entry?.options, ...options }).some(
        ([, value]) => value !== null && value !== undefined,
      );
      return [{ placementId, options: keepsAny ? options : null }];
    });
}

/**
 * Whether a layout differs from the saved one in what the layout keeps: its
 * placements, their order and their sizes. Every other view field is a card
 * option, even one a saved layout still shows in its `view`. Null is the
 * default layout, which a page nobody arranged shows.
 */
export function layoutChanges(
  next: readonly PlacedCard[] | null,
  saved: readonly FactoryPagePlacement[] | null,
  cards: readonly FactoryCard[],
  { savesSamples = false } = {},
): boolean {
  if (next === null) return saved !== null;
  const before = saved
    ? layoutFromPlacements(saved, cards)
    : defaultLayoutFor(cards);
  const after = next.filter(({ id }) => isKept(id, savesSamples));
  return (
    after.length !== before.length ||
    after.some((placed, index) => {
      const was = before[index];
      return (
        was.placementId !== placed.placementId ||
        was.id !== placed.id ||
        was.size !== placed.size
      );
    })
  );
}

export interface DropPlace {
  /** The placement the card lands next to. */
  id: string;
  position: "before" | "after";
}

/** The placement id for one more placement of a card: its card id, else the first free `-2`, `-3`, … */
function nextPlacementId(layout: readonly PlacedCard[], cardId: string) {
  const taken = new Set(layout.map(({ placementId }) => placementId));
  let candidate = cardId;
  for (let count = 2; taken.has(candidate); count += 1) {
    candidate = `${cardId}-${count}`;
  }
  return candidate;
}

function insertAt(
  layout: readonly PlacedCard[],
  placed: PlacedCard,
  place: DropPlace | null,
): PlacedCard[] {
  const next = layout.filter(
    ({ placementId }) => placementId !== placed.placementId,
  );
  const target = next.findIndex(({ placementId }) => placementId === place?.id);
  const index =
    target < 0 ? next.length : target + (place?.position === "after" ? 1 : 0);
  next.splice(index, 0, placed);
  return next;
}

/** Puts one more placement of a card next to another placement, or at the end. */
export function addCard(
  layout: readonly PlacedCard[],
  cardId: string,
  place: DropPlace | null,
  cards: readonly FactoryCard[] = FACTORY_CARDS,
): PlacedCard[] {
  const card = findFactoryCard(cardId, cards);
  if (!card) return [...layout];
  return insertAt(
    layout,
    {
      id: card.id,
      placementId: nextPlacementId(layout, card.id),
      size: defaultCardSize(card),
    },
    place,
  );
}

/** Moves a placement next to another one, or to the end. */
export function moveCard(
  layout: readonly PlacedCard[],
  placementId: string,
  place: DropPlace | null,
): PlacedCard[] {
  const placed = layout.find((entry) => entry.placementId === placementId);
  if (!placed || place?.id === placementId) return [...layout];
  return insertAt(layout, placed, place);
}
