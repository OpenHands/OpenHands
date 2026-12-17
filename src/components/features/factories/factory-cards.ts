import { FIXTURE_DECLARATIONS } from "#/api/factory-cards/fixtures";
import { I18nKey } from "#/i18n/declaration";
import type {
  CardSize,
  MetricCardDeclaration,
  MetricCardView,
} from "#/types/factory-cards";
import type { ViewOption } from "./factory-card-options";

export type { CardSize };

interface CardBase {
  /** Built-in ids have a prefix, so an id from an automation cannot clash with them. */
  id: string;
  source: "builtin" | "automation";
  title: { key: I18nKey } | { text: string };
  /** The sizes this card works in, its default first. */
  sizes: [CardSize, ...CardSize[]];
}

/** A Metric card: one number from a key, with an optional chart. */
export interface MetricFactoryCard extends CardBase {
  kind: "metric";
  declaration: MetricCardDeclaration;
  /** Narrows the options a card's data source can answer. */
  viewChoices?: Partial<Record<ViewOption, readonly string[]>>;
}

/** Completed and failed runs per day, stacked. Not a DRAFT 3 card type. */
export interface RunsPerDayFactoryCard extends CardBase {
  kind: "runs-per-day";
}

export type FactoryCard = MetricFactoryCard | RunsPerDayFactoryCard;

export interface PlacedCard {
  id: string;
  size: CardSize;
  /** Saved view options. Absent ones come from the card's declaration. */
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

const BUILTIN_CARDS: FactoryCard[] = [
  runCount("builtin:runs", "runs", I18nKey.AUTOMATIONS$DETAIL$RUNS),
  runCount(
    "builtin:completed",
    "completed_runs",
    I18nKey.FACTORIES$OVERVIEW_COMPLETED,
  ),
  runCount("builtin:failed", "failed_runs", I18nKey.AUTOMATIONS$DETAIL$FAILED),
  runCount(
    "builtin:success-rate",
    "run_success_rate",
    I18nKey.FACTORIES$OVERVIEW_SUCCESS_RATE,
    { format: "percent", precision: 0 },
  ),
  {
    id: "builtin:runs-per-day",
    source: "builtin",
    kind: "runs-per-day",
    title: { key: I18nKey.FACTORIES$OVERVIEW_RUNS_PER_DAY },
    sizes: ["wide", "large"],
  },
];

/** Preview only: no automation can declare a card yet, so fixtures stand in for them. */
const SAMPLE_AUTOMATION_CARDS: FactoryCard[] = FIXTURE_DECLARATIONS.map(
  (declaration) => ({
    id: declaration.id,
    source: "automation",
    kind: "metric",
    title: { text: declaration.display.title },
    sizes: declaration.sizes,
    declaration,
  }),
);

export const FACTORY_CARDS: FactoryCard[] = [
  ...BUILTIN_CARDS,
  ...SAMPLE_AUTOMATION_CARDS,
];

const defaultSize = (card: FactoryCard) =>
  card.kind === "metric" ? card.declaration.view.size : card.sizes[0];

export const DEFAULT_LAYOUT: PlacedCard[] = BUILTIN_CARDS.map((card) => ({
  id: card.id,
  size: defaultSize(card),
}));

export const findFactoryCard = (id: string) =>
  FACTORY_CARDS.find((card) => card.id === id);

const VIEW_KEYS = [
  "chart",
  "window",
  "bucket",
  "headline",
  "footer",
  "title",
] as const;

function sanitizeView(value: unknown): PlacedCard["view"] {
  if (!value || typeof value !== "object") return undefined;
  const entries = VIEW_KEYS.flatMap((key) => {
    const option = (value as Record<string, unknown>)[key];
    return typeof option === "string" ? [[key, option]] : [];
  });
  return entries.length ? Object.fromEntries(entries) : undefined;
}

/**
 * Drops unknown and repeated cards, and gives a card its default size when the
 * saved one does not fit it. View options are checked when the card resolves them.
 */
export function sanitizeLayout(value: unknown): PlacedCard[] | null {
  if (!Array.isArray(value)) return null;
  const layout: PlacedCard[] = [];
  for (const entry of value as Partial<PlacedCard | null>[]) {
    const card = findFactoryCard(String(entry?.id));
    if (card && !layout.some(({ id }) => id === card.id)) {
      const size = card.sizes.find((candidate) => candidate === entry?.size);
      const view = sanitizeView(entry?.view);
      layout.push({
        id: card.id,
        size: size ?? defaultSize(card),
        ...(view && { view }),
      });
    }
  }
  return layout;
}

export interface DropPlace {
  id: string;
  position: "before" | "after";
}

/** Puts a card next to another one, or at the end. Moves it when it is already on the page. */
export function placeCard(
  layout: readonly PlacedCard[],
  cardId: string,
  place: DropPlace | null,
): PlacedCard[] {
  const card = findFactoryCard(cardId);
  if (!card || place?.id === cardId) return [...layout];
  const placed = layout.find(({ id }) => id === cardId) ?? {
    id: card.id,
    size: defaultSize(card),
  };
  const next = layout.filter(({ id }) => id !== cardId);
  const target = next.findIndex(({ id }) => id === place?.id);
  const index =
    target < 0 ? next.length : target + (place?.position === "after" ? 1 : 0);
  next.splice(index, 0, placed);
  return next;
}
