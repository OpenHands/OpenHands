/**
 * Factory metric cards: the outcome key a plugin declares, the card a factory
 * spec declares on top of it, and the card read the automation service returns.
 *
 * Proposed contract for OpenHands/automation#874-#877 on top of the outcome key
 * contract 1 (OpenHands/automation#900). Spec: `.pr/factory-metric-cards/README.md`.
 */

/** OpenHands/automation#900. `flow` adds up over time, `level` does not. */
export type OutcomeKind = "flow" | "level";
export type OutcomeReporting = "events" | "periods";
export type OutcomeGrain = "hour" | "day" | "week" | "month";
export type OutcomeValueType =
  "number" | "string" | "boolean" | "datetime" | "json";

/** An outcome key as `GET /factories/{id}` returns it (contract 1). */
export interface OutcomeKeyDefinition {
  type: OutcomeValueType;
  contract?: 1 | null;
  kind: OutcomeKind;
  reporting: OutcomeReporting;
  grain?: OutcomeGrain | null;
  shape?: "table.v1" | null;
}

export type OutcomeAggregation =
  | "sum"
  | "count"
  | "avg"
  | "min"
  | "max"
  | "last"
  | "count_true"
  | "count_false";

/** Render family. `breakdown` stays reserved until dimensions can be grouped. */
export type MetricCardType = "stat" | "time_series" | "table" | "event_table";

export type MetricWindow = "24h" | "7d" | "30d" | "90d" | "ytd" | "all";

export type MetricBucketUnit = "hour" | "day" | "week" | "month";

export interface MetricCardSource {
  type: "outcomes";
  key: string;
  stream_name?: string;
}

export type MetricCardOperation =
  | { type: "aggregate"; aggregation: OutcomeAggregation }
  /** A share of one boolean key, for example `count_true` of `count`. */
  | {
      type: "ratio";
      numerator: OutcomeAggregation;
      denominator: OutcomeAggregation;
    }
  /** The latest `table.v1` value. */
  | { type: "latest" }
  /** Recent raw facts. */
  | { type: "list" };

export type MetricCardResult =
  | { type: "scalar" }
  | { type: "time_series"; bucket: { type: "time"; unit: MetricBucketUnit } }
  | { type: "table" }
  | { type: "rows"; limit: number; order: "asc" | "desc" };

export interface MetricCardQuery {
  source: MetricCardSource;
  operation: MetricCardOperation;
  /** Absent: the card follows the dashboard window. Present: pinned. */
  window?: MetricWindow;
  /** Adds the previous window of the same length to the read. */
  compare?: "previous_window";
  result: MetricCardResult;
}

export type MetricValueFormat = "number" | "currency" | "percent" | "duration";

export type MetricDirection = "up_is_good" | "down_is_good" | "neutral";

export type MetricChart = "sparkline" | "line" | "bar";

export interface MetricCardDisplay {
  format?: MetricValueFormat;
  /** ISO 4217 code for `currency`. */
  currency?: string;
  /** Maximum fraction digits. */
  precision?: number;
  /** Noun after a count, for example "PRs". */
  unit?: string;
  direction?: MetricDirection;
  /** Only for `time_series`. */
  chart?: MetricChart;
}

/** Same words as the saved dashboard layout (OHE-4444). */
export type MetricCardSize = "small" | "tall" | "large";

export interface MetricCardDescriptor {
  /** Slug, unique within the factory. */
  id: string;
  title: string;
  /** The hint line under the value. */
  description?: string;
  type: MetricCardType;
  query: MetricCardQuery;
  display?: MetricCardDisplay;
  /** Makes the whole card a link. */
  link?: { url: string };
  dashboard_hint?: { order?: number; size?: MetricCardSize };
}

export interface MetricResolvedWindow {
  label: MetricWindow;
  /** Absent for `all`. */
  since?: string;
  until: string;
}

export interface MetricTimePoint {
  /** Bucket start, UTC. */
  time: string;
  value: number | null;
  count: number;
}

export interface MetricScalarRead {
  type: "scalar";
  /** null: no facts in the window. */
  value: number | null;
  count: number;
  window: MetricResolvedWindow;
  /** Only for a ratio. */
  numerator?: number;
  denominator?: number;
  /** Only with `compare`. */
  previous?: {
    value: number | null;
    count: number;
    window: MetricResolvedWindow;
  };
}

export interface MetricTimeSeriesRead extends Omit<MetricScalarRead, "type"> {
  type: "time_series";
  bucket: { type: "time"; unit: MetricBucketUnit };
  /** Ascending. Every bucket of the window, empty ones with a null value. */
  points: MetricTimePoint[];
}

export type MetricTableCell =
  | string
  | number
  | boolean
  | null
  | { v: string | number | boolean | null; f?: string; href?: string };

export interface MetricTableRead {
  type: "table";
  /** From the key's `table.v1` columns. `name` is an identifier; show `title`. */
  columns: {
    name: string;
    title?: string;
    type: "string" | "number" | "boolean";
  }[];
  rows: MetricTableCell[][];
  total_rows?: number;
}

export type MetricCardResultRead =
  MetricScalarRead | MetricTimeSeriesRead | MetricTableRead;

/** One card in `GET /factories/{id}/metrics/reads`. A failed card does not fail the batch. */
export type MetricCardRead =
  | { card_id: string; as_of: string; result: MetricCardResultRead }
  | {
      card_id: string;
      as_of: string;
      error: { code: string; message: string };
    };
