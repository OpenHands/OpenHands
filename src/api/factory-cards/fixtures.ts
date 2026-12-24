import type {
  MetricCardDeclaration,
  MetricCardView,
  OutcomeKeyRef,
  TableCardDeclaration,
  TableCell,
  TableColumn,
} from "#/types/factory-cards";

/** One stored day of a fixture key. */
export interface FixtureDay {
  /** For a boolean key, the facts that were true: the ratio's numerator. */
  value: number | null;
  /** Facts behind the value: the card's `n`, and a boolean key's denominator. */
  count: number;
  /** Hours reported, for a key reported per hour. */
  reported?: number;
}

export interface FixtureSeries {
  key: OutcomeKeyRef;
  /** "Now" for this key's reads. The day that holds it is still open. */
  asOf: string;
  /** First stored day, UTC. */
  firstDay: string;
  days: FixtureDay[];
}

const daily = (values: number[], count: (value: number) => number) =>
  values.map((value) => ({ value, count: count(value) }));

const periodKey = (name: string): OutcomeKeyRef => ({
  name,
  kind: "level",
  reporting: "periods",
  grain: "day",
});

const HOUR = 3600;

/** maven-2 run values, from the revised experiment dashboard. */
export const FIXTURE_SERIES: Record<string, FixtureSeries> = {
  merged_prs: {
    key: { name: "merged_prs", kind: "flow", reporting: "events" },
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-10-22",
    days: daily([9, 11, 8, 13, 11, 16, 14, 21, 19, 27, 33, 53, 12], (v) => v),
  },
  tokens: {
    key: { name: "tokens", kind: "flow", reporting: "periods", grain: "hour" },
    asOf: "2026-10-26T13:10:00Z",
    firstDay: "2026-10-21",
    days: [
      { value: 0.85e9, count: 7911, reported: 24 },
      { value: 1.41e9, count: 13127, reported: 24 },
      { value: 1.82e9, count: 16944, reported: 24 },
      { value: 1.21e9, count: 11265, reported: 15 },
      { value: 2.8e9, count: 26112, reported: 24 },
      { value: 2.0e9, count: 18620, reported: 13 },
    ],
  },
  pr_merge_seconds_median: {
    key: periodKey("pr_merge_seconds_median"),
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-10-27",
    days: daily([2.3, 2.6, 2.3, 2.1, 1.9, 1.7, 1.6], () => 20).map((day) => ({
      ...day,
      value: (day.value ?? 0) * HOUR,
    })),
  },
  pr_tokens_median: {
    key: periodKey("pr_tokens_median"),
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-10-28",
    days: daily([52.0e6, 48.2e6, 45.5e6, 42.0e6, 40.3e6, 39.1e6], () => 20),
  },
  pr_cost_usd_median: {
    key: periodKey("pr_cost_usd_median"),
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-10-28",
    days: daily([26.0, 24.1, 22.75, 21.0, 20.15, 19.55], () => 20),
  },
  host_occupancy: {
    key: periodKey("host_occupancy"),
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-10-28",
    days: daily([6.4, 6.8, 7.1, 6.9, 7.3, 7.52], () => 1),
  },
  needed_fix_round: {
    key: { name: "needed_fix_round", kind: "flow", reporting: "events" },
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-10-29",
    days: [
      { value: 0, count: 2 },
      { value: 1, count: 3 },
      { value: 0, count: 4 },
      { value: 1, count: 3 },
      { value: 1, count: 5 },
      { value: 0, count: 3 },
    ],
  },
  llm_cache_hit_rate: {
    key: periodKey("llm_cache_hit_rate"),
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-10-29",
    days: daily([0.957, 0.959, 0.958, 0.956, 0.96, 0.958], () => 1),
  },
  tick_cadence_seconds_median: {
    key: periodKey("tick_cadence_seconds_median"),
    asOf: "2026-11-03T13:10:00Z",
    firstDay: "2026-11-01",
    days: daily([17.1 * 60, 16.4 * 60, 16.0 * 60], () => 41),
  },
};

const SCALAR_VIEW: MetricCardView = {
  size: "small",
  chart: "none",
  window: "all",
  bucket: "auto",
  headline: "latest",
  footer: "count",
};

const SCALAR_SIZES: MetricCardDeclaration["sizes"] = ["small", "tall", "large"];

/**
 * What a factory plugin would declare: build step 1's cards. Their ids are
 * saved in factory layouts, so renaming or removing one drops that card from
 * every page that placed it.
 */
export const FIXTURE_DECLARATIONS: MetricCardDeclaration[] = [
  {
    id: "sample:merged-prs-per-day",
    type: "metric",
    key: FIXTURE_SERIES.merged_prs.key,
    operation: "sum",
    display: { title: "Merged PRs per day", format: "number" },
    sizes: ["large", "full", "tall", "small"],
    view: {
      size: "large",
      chart: "bars",
      window: "all",
      bucket: "auto",
      headline: "last_full_bucket",
      footer: "count",
    },
  },
  {
    id: "sample:tokens-per-day",
    type: "metric",
    key: FIXTURE_SERIES.tokens.key,
    operation: "sum",
    display: {
      title: "Tokens per day",
      format: "number",
      direction: "neutral",
    },
    link: { url: "#tokens" },
    sizes: ["tall", "large", "full", "small"],
    view: {
      size: "tall",
      chart: "bars",
      window: "all",
      bucket: "auto",
      headline: "last_full_bucket",
      footer: "total",
      compare: "previous_window",
    },
  },
  {
    id: "sample:pr-merge-median",
    type: "metric",
    key: FIXTURE_SERIES.pr_merge_seconds_median.key,
    operation: "last",
    display: {
      title: "PR → merge, median",
      format: "duration",
      direction: "down_is_good",
    },
    link: { url: "#pr-merge" },
    sizes: SCALAR_SIZES,
    view: { ...SCALAR_VIEW, window: "7d", compare: "previous_window" },
  },
  {
    id: "sample:pr-tokens-median",
    type: "metric",
    key: FIXTURE_SERIES.pr_tokens_median.key,
    operation: "last",
    display: {
      title: "Cost per merged PR, tokens",
      format: "number",
      unit: "tok",
      footnote: "median",
    },
    link: { url: "#pr-tokens" },
    sizes: SCALAR_SIZES,
    view: SCALAR_VIEW,
  },
  {
    id: "sample:host-occupancy",
    type: "metric",
    key: FIXTURE_SERIES.host_occupancy.key,
    operation: "last",
    display: {
      title: "Host occupancy, time-weighted mean",
      format: "number",
      precision: 2,
    },
    link: { url: "#host-occupancy" },
    sizes: SCALAR_SIZES,
    view: { ...SCALAR_VIEW, footer: "as_of" },
  },
  {
    id: "sample:pr-cost-usd-median",
    type: "metric",
    key: FIXTURE_SERIES.pr_cost_usd_median.key,
    operation: "last",
    display: {
      title: "Cost per merged PR, USD",
      description: "39.1M tok × $0.50/M (placeholder)",
      format: "currency",
      currency: "USD",
    },
    sizes: SCALAR_SIZES,
    view: SCALAR_VIEW,
  },
  {
    id: "sample:tick-cadence-median",
    type: "metric",
    key: FIXTURE_SERIES.tick_cadence_seconds_median.key,
    operation: "last",
    display: {
      title: "Orchestrator tick cadence, median",
      format: "duration",
      countUnit: "ticks",
      footnote: "median the orchestrator writes",
    },
    sizes: SCALAR_SIZES,
    view: SCALAR_VIEW,
  },
  {
    id: "sample:rework-rate",
    type: "metric",
    key: FIXTURE_SERIES.needed_fix_round.key,
    operation: "ratio",
    display: {
      title: "Rework rate · needed a fix round",
      format: "percent",
      precision: 0,
      denominatorUnit: "merged PRs",
    },
    link: { url: "#rework" },
    sizes: SCALAR_SIZES,
    view: { ...SCALAR_VIEW, chart: "share", headline: "window_total" },
  },
  {
    id: "sample:llm-cache-hit-rate",
    type: "metric",
    key: FIXTURE_SERIES.llm_cache_hit_rate.key,
    operation: "last",
    display: {
      title: "LLM cache hit rate",
      format: "percent",
      footnote: "percent the automation writes",
    },
    sizes: SCALAR_SIZES,
    view: { ...SCALAR_VIEW, chart: "share", footer: "none" },
  },
];

/** One stored `table.v1` snapshot of a fixture key. */
export interface FixtureTable {
  asOf: string;
  columns: TableColumn[];
  rows: TableCell[][];
  /** The second key's value, for a headline the rows cannot give. */
  headline: number;
}

const shown = (v: number, f: string): TableCell => ({ v, f });

const TABLE_AS_OF = "2026-11-03T13:10:00Z";

/** maven-2 run values, from the Table card sheet (`table-card.html`, step 7). Rows are written largest first, as a plugin would. */
export const FIXTURE_TABLES: Record<string, FixtureTable> = {
  tokens_per_worker: {
    asOf: TABLE_AS_OF,
    columns: [
      { name: "source", title: "Source", type: "string" },
      { name: "tokens", title: "Tokens", type: "number" },
      { name: "flag", title: "Flag", type: "string" },
      { name: "mistagged", title: "Mistagged", type: "boolean" },
    ],
    rows: [
      ["qwen · implementation", shown(13.8e6, "13.8M"), "", false],
      ["qwen · testing", shown(6.1e6, "6.1M"), "", false],
      ["qwen · expansion", shown(4.9e6, "4.9M"), "", false],
      ["qwen · orchestrator", shown(4.5e6, "4.5M"), "", false],
      ["glm (mistagged, n=2)", shown(2.0e6, "2.0M"), "watch", true],
    ],
    headline: 33.3e6,
  },
  stage_duration_minutes: {
    asOf: TABLE_AS_OF,
    columns: [
      { name: "stage", title: "Stage", type: "string" },
      { name: "duration", title: "Duration", type: "number" },
    ],
    rows: [
      ["Expansion", shown(11.5, "11.5m")],
      ["Implementation", shown(36.3, "36.3m")],
      ["Testing", shown(24.7, "24.7m")],
      ["Merge", shown(10.0, "10.0m")],
    ],
    headline: 36.3 * 60,
  },
};

const COMPACT_SIZES: TableCardDeclaration["sizes"] = ["tall", "large", "full"];

export const FIXTURE_TABLE_DECLARATIONS: TableCardDeclaration[] = [
  {
    id: "sample:spend-by-worker-type",
    type: "table",
    query: { key: "tokens_per_worker" },
    display: {
      title: "Spend by worker type",
      format: "number",
      unit: "median / issue",
    },
    columns: FIXTURE_TABLES.tokens_per_worker.columns,
    rowStyle: {
      compact: true,
      barColumn: "tokens",
      flagColumn: "flag",
      mutedColumn: "mistagged",
    },
    sizes: COMPACT_SIZES,
    view: { size: "tall", window: "all" },
  },
  {
    id: "sample:duration-by-stage",
    type: "table",
    query: { key: "stage_duration_minutes" },
    display: {
      title: "Duration by stage, median",
      format: "duration",
      unit: "implementation",
    },
    columns: FIXTURE_TABLES.stage_duration_minutes.columns,
    rowStyle: { compact: true, barColumn: "duration" },
    sizes: COMPACT_SIZES,
    view: { size: "tall", window: "all" },
  },
];

export const isSampleCardId = (id: string) => id.startsWith("sample:");
