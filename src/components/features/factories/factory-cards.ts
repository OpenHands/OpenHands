import { I18nKey } from "#/i18n/declaration";

/** Columns by rows: 1×1, 1×2, 2×2 and 4×2. */
export type CardSize = "small" | "tall" | "large" | "wide";

export interface FactoryCard {
  /** Built-in ids have a prefix, so an id from an automation cannot clash with them. */
  id: string;
  source: "builtin" | "automation";
  kind: "number" | "runs-per-day" | "list";
  title: { key: I18nKey } | { text: string };
  /** The sizes this card works in, its default first. */
  sizes: [CardSize, ...CardSize[]];
}

export interface PlacedCard {
  id: string;
  size: CardSize;
}

const NUMBER_SIZES: FactoryCard["sizes"] = ["small", "tall", "large"];

const BUILTIN_CARDS: FactoryCard[] = [
  {
    id: "builtin:runs",
    source: "builtin",
    kind: "number",
    title: { key: I18nKey.AUTOMATIONS$DETAIL$RUNS },
    sizes: NUMBER_SIZES,
  },
  {
    id: "builtin:completed",
    source: "builtin",
    kind: "number",
    title: { key: I18nKey.FACTORIES$OVERVIEW_COMPLETED },
    sizes: NUMBER_SIZES,
  },
  {
    id: "builtin:failed",
    source: "builtin",
    kind: "number",
    title: { key: I18nKey.AUTOMATIONS$DETAIL$FAILED },
    sizes: NUMBER_SIZES,
  },
  {
    id: "builtin:success-rate",
    source: "builtin",
    kind: "number",
    title: { key: I18nKey.FACTORIES$OVERVIEW_SUCCESS_RATE },
    sizes: NUMBER_SIZES,
  },
  {
    id: "builtin:runs-per-day",
    source: "builtin",
    kind: "runs-per-day",
    title: { key: I18nKey.FACTORIES$OVERVIEW_RUNS_PER_DAY },
    sizes: ["wide", "large"],
  },
];

/** Preview only: no automation can define a card yet, so these stand in for them. */
const SAMPLE_AUTOMATION_CARDS: FactoryCard[] = [
  {
    id: "sample:reviews-posted",
    source: "automation",
    kind: "number",
    title: { text: "Reviews posted" },
    sizes: NUMBER_SIZES,
  },
  {
    id: "sample:average-review-cost",
    source: "automation",
    kind: "number",
    title: { text: "Average review cost" },
    sizes: NUMBER_SIZES,
  },
  {
    id: "sample:items-by-type",
    source: "automation",
    kind: "list",
    title: { text: "Items by type" },
    sizes: ["tall", "large"],
  },
];

export const SAMPLE_NUMBERS: Record<string, string> = {
  "sample:reviews-posted": "105",
  "sample:average-review-cost": "$0.42",
};

export const SAMPLE_ITEMS: [label: string, count: number][] = [
  ["Bug fix", 12],
  ["Feature", 8],
  ["Refactor", 6],
  ["Docs", 4],
];

export const FACTORY_CARDS: FactoryCard[] = [
  ...BUILTIN_CARDS,
  ...SAMPLE_AUTOMATION_CARDS,
];

export const DEFAULT_LAYOUT: PlacedCard[] = BUILTIN_CARDS.map((card) => ({
  id: card.id,
  size: card.sizes[0],
}));

export const findFactoryCard = (id: string) =>
  FACTORY_CARDS.find((card) => card.id === id);

/** Drops unknown and repeated cards, and gives a card its default size when the saved one does not fit it. */
export function sanitizeLayout(value: unknown): PlacedCard[] | null {
  if (!Array.isArray(value)) return null;
  const layout: PlacedCard[] = [];
  for (const entry of value as Partial<PlacedCard | null>[]) {
    const card = findFactoryCard(String(entry?.id));
    if (card && !layout.some(({ id }) => id === card.id)) {
      const size = card.sizes.find((candidate) => candidate === entry?.size);
      layout.push({ id: card.id, size: size ?? card.sizes[0] });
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
    size: card.sizes[0],
  };
  const next = layout.filter(({ id }) => id !== cardId);
  const target = next.findIndex(({ id }) => id === place?.id);
  const index =
    target < 0 ? next.length : target + (place?.position === "after" ? 1 : 0);
  next.splice(index, 0, placed);
  return next;
}
