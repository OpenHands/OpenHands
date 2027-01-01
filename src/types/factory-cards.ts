/**
 * Factory Overview cards, DRAFT 3 (`.pr/factory-metrics-m1/README.md` in PR #20068).
 *
 * The plugin declares what a card measures ({@link MetricCardDeclaration}).
 * The dashboard saves how the card shows it ({@link MetricCardView}).
 * The service answers one read per card ({@link MetricCardRead}).
 *
 * Only build step 1 (card basics and time chart) is modelled here.
 */

/** Columns by rows: 1×1, 1×2, 2×2 and 4×3. */
export type CardSize = "small" | "tall" | "large" | "full";

export type OutcomeKind = "flow" | "level";
export type OutcomeReporting = "events" | "periods";
export type OutcomeGrain = "hour" | "day" | "week" | "month";

export interface OutcomeKeyRef {
  name: string;
  kind: OutcomeKind;
  reporting: OutcomeReporting;
  /** Only for a key reported by period. */
  grain?: OutcomeGrain;
}

/**
 * `last` reads the newest value, for example a median the automation writes.
 * `ratio` divides one aggregate by another; the service does the division, so
 * a ratio cannot be rebuilt by adding up its buckets.
 */
export type MetricOperation =
  "sum" | "count" | "avg" | "min" | "max" | "last" | "ratio";

export type MetricWindow = "24h" | "7d" | "30d" | "all";

export type MetricBucket = "hour" | "day" | "week";

/** `share` draws the headline as a 0 to 100% bar; offered on a `percent` card. */
export type MetricChart = "none" | "sparkline" | "bars" | "share";

export type MetricHeadline = "window_total" | "last_full_bucket" | "latest";

/** `previous_window`: the same length of time just before the headline's. */
export type MetricCompare = "none" | "previous_window";

export type MetricFooter = "count" | "total" | "as_of" | "none";

export type MetricFormat = "number" | "currency" | "percent" | "duration";

/** `compact` writes 12.9k, `standard` writes every digit. Absent: by the size of the number. */
export type MetricNotation = "compact" | "standard";

export type MetricDirection = "up_is_good" | "down_is_good" | "neutral";

export interface MetricCardDisplay {
  title: string;
  /** Plugin text under the headline. */
  description?: string;
  /** Plugin text in the footer, before the footer stat. */
  footnote?: string;
  format: MetricFormat;
  /** Noun after the headline, for example "tok". */
  unit?: string;
  /** Noun after the count in the footer, for example "ticks". Default: "n = …". */
  countUnit?: string;
  precision?: number;
  /** ISO 4217 code for `currency`. */
  currency?: string;
  /** On a table card, the default for a numeric cell. */
  notation?: MetricNotation;
  direction?: MetricDirection;
  /** Noun the denominator counts in a share bar's "x of y" line, for example "merged PRs". */
  denominatorUnit?: string;
}

/** How the dashboard shows a card. Saved per card in the layout. */
export interface MetricCardView {
  size: CardSize;
  chart: MetricChart;
  /** "Follow the dashboard" waits for a dashboard window control. */
  window: MetricWindow;
  /** `auto`: from the window. */
  bucket: MetricBucket | "auto";
  headline: MetricHeadline;
  footer: MetricFooter;
  /** Not yet a dashboard option: only a declaration sets it. */
  compare?: MetricCompare;
  /** Overrides the declared title. */
  title?: string;
}

export interface MetricCardDeclaration {
  id: string;
  type: "metric";
  key: OutcomeKeyRef;
  operation: MetricOperation;
  display: MetricCardDisplay;
  link?: { url: string };
  /** Sizes the card works in. */
  sizes: [CardSize, ...CardSize[]];
  /** Suggested view: defaults for every view option. */
  view: MetricCardView;
}

export type TableColumnType =
  "string" | "number" | "integer" | "boolean" | "datetime";

export interface TableColumn {
  name: string;
  title?: string | null;
  type: TableColumnType;
  /** How a numeric cell is written. What it leaves out falls back to the card's notation. */
  display?: Partial<
    Pick<MetricCardDisplay, "format" | "precision" | "currency" | "notation">
  > | null;
}

export type TableCellValue = string | number | boolean | null;

export type TableCell =
  | TableCellValue
  | { v: TableCellValue; f?: string | null; href?: string | null };

/**
 * Compact rows (build step 7): which columns play a part, by column name.
 * Every field is optional, and a name that matches no column is ignored.
 */
export interface TableRowStyle {
  /** Shorter rows. */
  compact?: boolean;
  /** A numeric column drawn with a bar, scaled to the column's largest value. */
  barColumn?: string;
  /** A string column drawn as a badge when a row's value is not empty. */
  flagColumn?: string;
  /** A boolean column: a row where it is true is drawn muted. The column is not shown. */
  mutedColumn?: string;
}

/** What a Table card's view holds: a table has no operation, so no headline mode, chart, bucket or footer. */
export type TableCardView = Pick<MetricCardView, "size" | "window" | "title">;

export interface TableCardDeclaration {
  id: string;
  type: "table";
  query: {
    key: string;
    streamName?: string;
    headlineKey?: string;
  };
  display: Pick<
    MetricCardDisplay,
    | "title"
    | "description"
    | "format"
    | "unit"
    | "precision"
    | "currency"
    | "notation"
  >;
  columns: TableColumn[];
  rowStyle?: TableRowStyle;
  sizes: [CardSize, ...CardSize[]];
  view: TableCardView;
}

export type FactoryMetricCardDeclaration =
  MetricCardDeclaration | TableCardDeclaration;

export interface MetricResolvedWindow {
  label: MetricWindow;
  /** Absent for `all`. */
  since?: string;
  until: string;
}

export type BucketState = "complete" | "partial" | "missing";

export interface MetricPoint {
  /** Bucket start, UTC. */
  time: string;
  /** null when `missing`. */
  value: number | null;
  state: BucketState;
  /** Periods reported in the bucket, for a key reported by period. */
  reported?: number;
  expected?: number;
}

/** What the headline is compared with. */
export interface MetricPrevious {
  /** null: nothing was reported in the previous window. */
  value: number | null;
  /** Absent when no window comes before this one, as for `all`. */
  window?: { since: string; until: string };
}

export interface MetricResult {
  /** null: no facts in the window. */
  value: number | null;
  count: number;
  headline: MetricHeadline;
  /** For `last_full_bucket`: the bucket the headline is. */
  headlineBucket?: string;
  window: MetricResolvedWindow;
  /** The window total, for the `total` footer. */
  total: number | null;
  /** The two counts behind a `ratio` headline, for the "x of y" line. */
  ratio?: { numerator: number; denominator: number };
  /** Only when the request asked to compare. */
  previous?: MetricPrevious;
  bucket?: { type: "time"; unit: MetricBucket };
  points?: MetricPoint[];
}

export interface TableMetricResult {
  type: "table";
  columns: TableColumn[];
  rows: TableCell[][];
  totalRows: number;
  snapshotAt?: string;
  headline?: number | null;
  window: MetricResolvedWindow;
}

export interface MetricCardError {
  code: string;
  message: string;
}

export type MetricCardReadResult = MetricResult | TableMetricResult;

export interface MetricCardReadSuccess {
  cardId: string;
  /** Tells two placements of one card apart. */
  placementId: string;
  asOf: string;
  result: MetricCardReadResult;
}

export interface MetricCardReadFailure {
  cardId: string;
  placementId: string;
  asOf: string;
  error: MetricCardError;
}

/** One card of `POST /metrics/reads`. A refused card does not fail the batch. */
export type MetricCardRead = MetricCardReadSuccess | MetricCardReadFailure;

export interface ScalarMetricCardReadRequest {
  cardId: string;
  /** Tells two placements of one card apart. */
  placementId: string;
  key: OutcomeKeyRef;
  operation: MetricOperation;
  window: MetricWindow;
  bucket: MetricBucket | null;
  headline: MetricHeadline;
  compare?: MetricCompare;
  /** A window this placement chose over its declaration's, saved or not yet. */
  previewWindow?: MetricWindow;
  /** The buckets this placement reads when its chart or bucket differs from its declaration's; `none` reads one total. */
  previewGroupBy?: MetricBucket | "none";
}

export interface TableMetricCardReadRequest {
  cardId: string;
  placementId: string;
  window: MetricWindow;
}

/** What the page asks the service for, one per placed card. */
export type MetricCardReadRequest =
  ScalarMetricCardReadRequest | TableMetricCardReadRequest;
