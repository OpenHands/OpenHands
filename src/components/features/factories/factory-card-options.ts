import type {
  CardSize,
  MetricBucket,
  FactoryMetricCardDeclaration,
  MetricCardDeclaration,
  MetricCardReadRequest,
  MetricCardView,
  TableCardDeclaration,
  MetricChart,
  MetricFooter,
  MetricHeadline,
  MetricWindow,
  OutcomeGrain,
  TableCardView,
} from "#/types/factory-cards";

export type ViewOption = Exclude<keyof MetricCardView, "size" | "title">;

export const WINDOWS: MetricWindow[] = ["24h", "7d", "30d", "all"];
export const BUCKETS: (MetricBucket | "auto")[] = [
  "auto",
  "hour",
  "day",
  "week",
];

/** Hourly points over a longer window pass the service's cap of 366 points. */
const HOURLY_WINDOWS: readonly MetricWindow[] = ["24h", "7d"];

const BUCKET_RANK: Record<MetricBucket, number> = { hour: 0, day: 1, week: 2 };
const GRAIN_RANK: Record<OutcomeGrain, number> = {
  hour: 0,
  day: 1,
  week: 2,
  month: 3,
};

/**
 * A bucket finer than a key's period would split one report, and the service
 * refuses it. An hour also needs a short window.
 */
function bucketsFor(
  declaration: Pick<MetricCardDeclaration, "key">,
  window?: MetricWindow,
): (MetricBucket | "auto")[] {
  const { grain } = declaration.key;
  return BUCKETS.filter(
    (bucket) =>
      bucket === "auto" ||
      ((!grain || BUCKET_RANK[bucket] >= GRAIN_RANK[grain]) &&
        (bucket !== "hour" ||
          window === undefined ||
          HOURLY_WINDOWS.includes(window))),
  );
}
export const CHARTS: MetricChart[] = ["none", "sparkline", "bars"];
export const FOOTERS: MetricFooter[] = ["count", "total", "as_of", "none"];

/** A window total adds up a flow. A level has no total, so it shows its latest value. */
export function headlinesFor(
  declaration: Pick<MetricCardDeclaration, "key">,
): MetricHeadline[] {
  return declaration.key.kind === "flow"
    ? ["window_total", "last_full_bucket"]
    : ["latest", "last_full_bucket"];
}

/** The choices the dashboard offers for each option of a card. */
export function choicesFor(
  declaration: MetricCardDeclaration,
  size: CardSize,
  limits?: Partial<Record<ViewOption, readonly string[]>>,
  window?: MetricWindow,
): Record<ViewOption, readonly string[]> {
  const choices: Record<ViewOption, readonly string[]> = {
    // A sparkline is the small card's chart; bars need the room of a bigger one.
    chart: size === "small" ? ["none", "sparkline"] : CHARTS,
    window: WINDOWS,
    bucket: bucketsFor(declaration, window),
    // A 24 hour window holds only today, which is never a full bucket.
    headline: headlinesFor(declaration).filter(
      (headline) => !(window === "24h" && headline === "last_full_bucket"),
    ),
    footer: FOOTERS,
  };
  for (const option of Object.keys(limits ?? {}) as ViewOption[]) {
    const allowed = limits?.[option] ?? [];
    const filtered = choices[option].filter((value) => allowed.includes(value));
    choices[option] = filtered.length > 0 ? filtered : allowed;
  }
  return choices;
}

/**
 * The card's view: its declared defaults, then the saved choices the key and
 * size allow. A choice that no longer fits falls back to the default.
 */
export function resolveView(
  declaration: MetricCardDeclaration,
  size: CardSize,
  saved: Partial<MetricCardView> | undefined,
  limits?: Partial<Record<ViewOption, readonly string[]>>,
): MetricCardView {
  const choices = choicesFor(declaration, size, limits);
  const pick = <K extends ViewOption>(
    option: K,
    from: readonly string[] = choices[option],
  ): MetricCardView[K] => {
    const value = saved?.[option] ?? declaration.view[option];
    if (from.includes(value)) return value;
    const fallback = declaration.view[option];
    return (from.includes(fallback) ? fallback : from[0]) as MetricCardView[K];
  };
  const window = pick("window");
  const inWindow = choicesFor(declaration, size, limits, window);
  return {
    size,
    chart: pick("chart"),
    window,
    bucket: pick("bucket", inWindow.bucket),
    headline: pick("headline", inWindow.headline),
    footer: pick("footer"),
    ...(saved?.title?.trim() && { title: saved.title.trim() }),
  };
}

/**
 * The bucket a chart or a "last full bucket" headline reads: a day unless one
 * is chosen, or a week for a key reported by week, which a day would split.
 */
export function bucketOf(
  view: MetricCardView,
  grain?: OutcomeGrain,
): MetricBucket | null {
  if (view.chart === "none" && view.headline !== "last_full_bucket") {
    return null;
  }
  if (view.bucket !== "auto") return view.bucket;
  return grain === "week" ? "week" : "day";
}

/** A card's own limits on top of what its key allows (built-in cards answer fewer options). */
export function resolveCardView(
  card: {
    declaration: MetricCardDeclaration;
    viewChoices?: Partial<Record<ViewOption, readonly string[]>>;
  },
  size: CardSize,
  saved: Partial<MetricCardView> | undefined,
): MetricCardView {
  const allowed = Object.fromEntries(
    Object.entries(saved ?? {}).filter(([option, value]) => {
      const limit = card.viewChoices?.[option as ViewOption];
      return !limit || limit.includes(value as string);
    }),
  ) as Partial<MetricCardView>;
  return resolveView(card.declaration, size, allowed, card.viewChoices);
}

/** A saved row count above the declared one falls back to the declared one. */
export function resolveTableCardView(
  declaration: TableCardDeclaration,
  size: CardSize,
  saved: Partial<TableCardView> | undefined,
): TableCardView {
  const declared = declaration.view.maxRows;
  return {
    ...declaration.view,
    size,
    ...(saved?.title?.trim() && { title: saved.title.trim() }),
    maxRows:
      saved?.maxRows && saved.maxRows < declared ? saved.maxRows : declared,
  };
}

const ROW_CHOICES = [3, 5, 10];

/** The row counts a Table card offers: its declared count, fewer, and the one in use. */
export function rowChoicesFor(
  declaration: TableCardDeclaration,
  current: number,
): number[] {
  const declared = declaration.view.maxRows;
  const fewer = ROW_CHOICES.filter((rows) => rows < declared);
  return [...new Set([...fewer, current, declared])].sort((a, b) => a - b);
}

/** The read a placed card asks the service for. */
export function readRequest(
  declaration: FactoryMetricCardDeclaration,
  view: MetricCardView | TableCardView,
  placementId: string,
  {
    savesCardOptions = false,
    hasSavedRows = false,
  }: { savesCardOptions?: boolean; hasSavedRows?: boolean } = {},
): MetricCardReadRequest {
  if (declaration.type === "table") {
    if (!("maxRows" in view)) {
      throw new Error(`Table card ${declaration.id} has a metric view`);
    }
    // The declared count is sent only over a saved one: left out, the service
    // reads the saved count, even when the edit just took it back.
    const isChosen = view.maxRows !== declaration.view.maxRows;
    return {
      cardId: declaration.id,
      placementId,
      window: view.window,
      ...(savesCardOptions &&
        (isChosen || hasSavedRows) && { previewMaxRows: view.maxRows }),
    };
  }
  if (!("headline" in view)) {
    throw new Error(`Metric card ${declaration.id} has a table view`);
  }
  const bucket = bucketOf(view, declaration.key.grain);
  return {
    cardId: declaration.id,
    placementId,
    key: declaration.key,
    operation: declaration.operation,
    window: view.window,
    bucket,
    headline: view.headline,
    // Always sent when the service saves card options: left out, the service
    // reads the window and buckets saved for the placement, not the ones just
    // picked.
    ...(savesCardOptions && {
      previewWindow: view.window,
      previewGroupBy: bucket ?? "none",
    }),
  };
}
