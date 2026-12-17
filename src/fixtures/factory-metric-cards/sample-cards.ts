import type {
  MetricCardDescriptor,
  MetricCardRead,
  MetricCardResultRead,
  OutcomeKeyDefinition,
} from "#/types/factory-metrics";
import {
  CHECKED_AS_OF,
  CHECKED_OUTCOME_KEYS,
  CHECKED_REFUSAL,
  CHECKED_RESULTS,
} from "./checked-reads";

/** The `factory.metrics.cards[]` of a sample factory spec. */
export const SAMPLE_METRIC_CARDS: MetricCardDescriptor[] = [
  {
    id: "prs-merged-7d",
    title: "PRs merged, 7 days",
    description: "One fact for each merged PR",
    type: "stat",
    query: {
      source: {
        type: "outcomes",
        key: "prs_merged",
        stream_name: "code-review",
      },
      operation: { type: "aggregate", aggregation: "sum" },
      window: "7d",
      compare: "previous_window",
      result: { type: "scalar" },
    },
    display: { format: "number", unit: "PRs", direction: "up_is_good" },
    dashboard_hint: { order: 10, size: "small" },
  },
  {
    id: "review-cost-30d",
    title: "Average review cost",
    description: "LLM spend for one review",
    type: "stat",
    query: {
      source: { type: "outcomes", key: "review_cost_usd" },
      operation: { type: "aggregate", aggregation: "avg" },
      window: "30d",
      compare: "previous_window",
      result: { type: "scalar" },
    },
    display: { format: "currency", currency: "USD", direction: "down_is_good" },
    dashboard_hint: { order: 20, size: "small" },
  },
  {
    id: "review-pass-rate-30d",
    title: "Reviews that passed",
    type: "stat",
    query: {
      source: { type: "outcomes", key: "review_passed" },
      operation: {
        type: "ratio",
        numerator: "count_true",
        denominator: "count",
      },
      window: "30d",
      compare: "previous_window",
      result: { type: "scalar" },
    },
    display: { format: "percent", unit: "reviews", direction: "up_is_good" },
    dashboard_hint: { order: 30, size: "small" },
  },
  {
    id: "open-prs-now",
    title: "PRs awaiting review",
    description: "As of the last hourly scan",
    type: "stat",
    query: {
      source: { type: "outcomes", key: "open_prs" },
      operation: { type: "aggregate", aggregation: "last" },
      window: "all",
      result: { type: "scalar" },
    },
    display: { format: "number", direction: "down_is_good" },
    link: { url: "https://github.com/acme/api/pulls?q=is%3Aopen" },
    dashboard_hint: { order: 40, size: "small" },
  },
  {
    id: "prs-merged-trend",
    title: "PRs merged, 30 days",
    type: "time_series",
    query: {
      source: { type: "outcomes", key: "prs_merged" },
      operation: { type: "aggregate", aggregation: "sum" },
      window: "30d",
      result: { type: "time_series", bucket: { type: "time", unit: "day" } },
    },
    display: { chart: "sparkline", unit: "PRs", direction: "up_is_good" },
    dashboard_hint: { order: 50, size: "small" },
  },
  {
    id: "prs-merged-per-day",
    title: "PRs merged per day",
    type: "time_series",
    query: {
      source: { type: "outcomes", key: "prs_merged" },
      operation: { type: "aggregate", aggregation: "sum" },
      window: "30d",
      result: { type: "time_series", bucket: { type: "time", unit: "day" } },
    },
    display: { chart: "bar", unit: "PRs" },
    dashboard_hint: { order: 60, size: "large" },
  },
  {
    id: "open-prs-table",
    title: "Open PRs",
    type: "table",
    query: {
      source: { type: "outcomes", key: "open_prs_table" },
      operation: { type: "latest" },
      window: "all",
      result: { type: "table" },
    },
    dashboard_hint: { order: 70, size: "tall" },
  },
  {
    id: "open-prs-by-day",
    title: "PRs awaiting review, by day",
    description: "Last reading of each day",
    type: "time_series",
    query: {
      source: { type: "outcomes", key: "open_prs" },
      operation: { type: "aggregate", aggregation: "last" },
      window: "7d",
      result: { type: "time_series", bucket: { type: "time", unit: "day" } },
    },
    display: { chart: "line", direction: "down_is_good" },
    dashboard_hint: { order: 80, size: "tall" },
  },
  {
    id: "merged-last-7-days",
    title: "Merged, last 7 whole days",
    description: "Daily totals from issue-to-pr",
    type: "stat",
    query: {
      source: {
        type: "outcomes",
        key: "merged_daily",
        stream_name: "issue-to-pr",
      },
      operation: { type: "aggregate", aggregation: "sum" },
      window: "7d",
      result: { type: "scalar" },
    },
    display: { format: "number", unit: "PRs", direction: "up_is_good" },
    dashboard_hint: { order: 90, size: "small" },
  },
  {
    id: "empty-window",
    title: "PRs merged, a quiet week",
    type: "stat",
    query: {
      source: { type: "outcomes", key: "prs_merged" },
      operation: { type: "aggregate", aggregation: "sum" },
      window: "7d",
      result: { type: "scalar" },
    },
    dashboard_hint: { order: 100, size: "small" },
  },
  {
    id: "open-prs-sum",
    title: "PRs awaiting review (sum)",
    type: "stat",
    query: {
      source: { type: "outcomes", key: "open_prs" },
      operation: { type: "aggregate", aggregation: "sum" },
      window: "7d",
      result: { type: "scalar" },
    },
    dashboard_hint: { order: 110, size: "small" },
  },
];

export const SAMPLE_OUTCOME_KEYS: Record<string, OutcomeKeyDefinition> =
  CHECKED_OUTCOME_KEYS;

const RESULTS: Record<string, MetricCardResultRead> = CHECKED_RESULTS as never;

/** The batch read `GET /factories/{id}/metrics/reads` would return for the sample cards. */
export const SAMPLE_METRIC_READS: MetricCardRead[] = SAMPLE_METRIC_CARDS.map(
  (card) =>
    RESULTS[card.id]
      ? { card_id: card.id, as_of: CHECKED_AS_OF, result: RESULTS[card.id] }
      : {
          card_id: card.id,
          as_of: CHECKED_AS_OF,
          error: { code: "aggregation_not_allowed", message: CHECKED_REFUSAL },
        },
);
