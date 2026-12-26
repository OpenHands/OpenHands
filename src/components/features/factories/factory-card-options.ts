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

export type ViewOption = Exclude<
  keyof MetricCardView,
  "size" | "title" | "compare"
>;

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

/** A share bar draws a 0 to 100% value, so only a percent card offers it. */
const chartsFor = (
  declaration: Pick<MetricCardDeclaration, "display">,
  size: CardSize,
): MetricChart[] => {
  // A sparkline is the small card's chart; bars need the room of a bigger one.
  const charts: MetricChart[] =
    size === "small" ? ["none", "sparkline"] : CHARTS;
  return declaration.display.format === "percent"
    ? [...charts, "share"]
    : charts;
};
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
  drawn?: Pick<MetricCardView, "chart" | "headline">,
): Record<ViewOption, readonly string[]> {
  const choices: Record<ViewOption, readonly string[]> = {
    chart: chartsFor(declaration, size),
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
  // A card drawn from buckets reads in a bucket it can name, so "from the
  // window" is offered only when nothing is bucketed. A card whose buckets
  // cannot be chosen keeps it: Canvas picks the bucket when it reads.
  const named = choices.bucket.filter((bucket) => bucket !== "auto");
  if (drawn && drawsBuckets(drawn) && named.length > 0) {
    choices.bucket = named;
  }
  return choices;
}

/** Whether a view is drawn from buckets: a chart, or a last-full-bucket headline. */
export const drawsBuckets = (
  view: Pick<MetricCardView, "chart" | "headline">,
): boolean =>
  (view.chart !== "none" && view.chart !== "share") ||
  view.headline === "last_full_bucket";

/** The bucket a card drawn from buckets reads in when none is chosen. */
const defaultBucket = (grain?: OutcomeGrain): MetricBucket =>
  grain === "week" ? "week" : "day";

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
    preferred?: string,
  ): MetricCardView[K] => {
    const value = saved?.[option] ?? declaration.view[option];
    if (from.includes(value)) return value;
    const fallback = [declaration.view[option], preferred].find(
      (candidate) => candidate !== undefined && from.includes(candidate),
    );
    return (fallback ?? from[0]) as MetricCardView[K];
  };
  const window = pick("window");
  const inWindow = choicesFor(declaration, size, limits, window);
  const chart = pick("chart");
  const headline = pick("headline", inWindow.headline);
  const buckets = choicesFor(declaration, size, limits, window, {
    chart,
    headline,
  }).bucket;
  return {
    size,
    chart,
    window,
    bucket: pick("bucket", buckets, defaultBucket(declaration.key.grain)),
    headline,
    footer: pick("footer"),
    ...(declaration.view.compare && { compare: declaration.view.compare }),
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
  if (!drawsBuckets(view)) return null;
  if (view.bucket !== "auto") return view.bucket;
  return defaultBucket(grain);
}

/** View options to set on a placement; undefined goes back to the declared default. */
export type ViewChanges = {
  [K in keyof Omit<MetricCardView, "size">]?: MetricCardView[K] | undefined;
};

/**
 * What one choice in a card's options saves. A value equal to the declared
 * default is not saved, so a later default change reaches the card. A card
 * that now draws from buckets also saves the bucket it shows when its
 * declaration names none: the service draws a chart or a last-full-bucket
 * headline only from a bucket it is given.
 */
export function viewChanges<K extends ViewOption>(
  card: {
    declaration: MetricCardDeclaration;
    viewChoices?: Partial<Record<ViewOption, readonly string[]>>;
  },
  size: CardSize,
  saved: Partial<MetricCardView> | undefined,
  option: K,
  value: MetricCardView[K],
): ViewChanges {
  const { declaration } = card;
  const changes: ViewChanges = {
    [option]: value === declaration.view[option] ? undefined : value,
  };
  const next = { ...saved, ...changes };
  if (option === "bucket" || next.bucket !== undefined) return changes;
  const view = resolveCardView(card, size, next);
  if (
    drawsBuckets(view) &&
    view.bucket !== "auto" &&
    view.bucket !== declaration.view.bucket
  ) {
    changes.bucket = view.bucket;
  }
  return changes;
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

export function resolveTableCardView(
  declaration: TableCardDeclaration,
  size: CardSize,
  saved: Partial<MetricCardView> | undefined,
): TableCardView {
  return {
    ...declaration.view,
    size,
    ...(saved?.title?.trim() && { title: saved.title.trim() }),
  };
}

/** The read a placed card asks the service for. */
export function readRequest(
  declaration: FactoryMetricCardDeclaration,
  view: MetricCardView | TableCardView,
  placementId: string,
  { savesCardOptions = false }: { savesCardOptions?: boolean } = {},
): MetricCardReadRequest {
  if (declaration.type === "table") {
    return { cardId: declaration.id, placementId, window: view.window };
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
    ...(view.compare === "previous_window" && { compare: view.compare }),
    // Always sent when the service saves card options: left out, the service
    // reads the window and buckets saved for the placement, not the ones just
    // picked.
    ...(savesCardOptions && {
      previewWindow: view.window,
      previewGroupBy: bucket ?? "none",
    }),
  };
}
