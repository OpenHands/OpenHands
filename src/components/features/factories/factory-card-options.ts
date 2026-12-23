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
  TableCardView,
} from "#/types/factory-cards";

export type ViewOption = Exclude<keyof MetricCardView, "size" | "title">;

export const WINDOWS: MetricWindow[] = ["24h", "7d", "30d", "all"];
export const BUCKETS: (MetricBucket | "auto")[] = ["auto", "day", "week"];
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
    bucket: BUCKETS,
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
  return {
    size,
    chart: pick("chart"),
    window,
    bucket: pick("bucket"),
    headline: pick(
      "headline",
      choicesFor(declaration, size, limits, window).headline,
    ),
    footer: pick("footer"),
    ...(saved?.title?.trim() && { title: saved.title.trim() }),
  };
}

/** The bucket a chart or a "last full bucket" headline reads: the window's own, unless one is chosen. */
export function bucketOf(view: MetricCardView): MetricBucket | null {
  if (view.chart === "none" && view.headline !== "last_full_bucket") {
    return null;
  }
  return view.bucket === "auto" ? "day" : view.bucket;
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
  return {
    cardId: declaration.id,
    placementId,
    key: declaration.key,
    operation: declaration.operation,
    window: view.window,
    bucket: bucketOf(view),
    headline: view.headline,
    // Always sent when the service saves card options: left out, the service
    // reads the window saved for the placement, not the one just picked.
    ...(savesCardOptions && { previewWindow: view.window }),
  };
}
