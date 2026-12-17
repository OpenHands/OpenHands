import type {
  MetricCardDescriptor,
  MetricCardResult,
  MetricCardType,
  MetricWindow,
  OutcomeAggregation,
  OutcomeKeyDefinition,
} from "#/types/factory-metrics";

/** Same rules as `allowed_aggregations` in OpenHands/automation#901. */
export function allowedAggregations(
  key: OutcomeKeyDefinition,
): OutcomeAggregation[] {
  if (key.type === "boolean") return ["count", "count_true", "count_false"];
  if (key.type !== "number") return ["count"];
  if (key.kind === "flow") return ["sum", "count", "avg", "min", "max"];
  return key.reporting === "periods"
    ? ["last", "avg", "min", "max", "count"]
    : ["last", "min", "max", "count"];
}

const RESULTS_FOR_CARD: Record<MetricCardType, MetricCardResult["type"][]> = {
  stat: ["scalar"],
  time_series: ["time_series"],
  table: ["table"],
  event_table: ["rows"],
};

const WINDOW_HOURS: Partial<Record<MetricWindow, number>> = {
  "24h": 24,
  "7d": 7 * 24,
  "30d": 30 * 24,
  "90d": 90 * 24,
};

const GRAIN_HOURS = { hour: 1, day: 24, week: 7 * 24 } as const;

export type DescriptorProblemCode =
  | "unknown_key"
  | "unknown_stream"
  | "key_not_in_stream"
  | "aggregation_not_allowed"
  | "result_not_allowed"
  | "ratio_needs_boolean"
  | "table_needs_shape"
  | "window_not_whole_periods"
  | "bucket_finer_than_grain";

export interface DescriptorProblem {
  code: DescriptorProblemCode;
  /** JSON path inside the card, for example `query.operation.aggregation`. */
  location: string;
  /** Values the message needs; the UI or the service words it. */
  detail: Record<string, string>;
}

function aggregationProblems(
  card: MetricCardDescriptor,
  key: OutcomeKeyDefinition,
): DescriptorProblem[] {
  const allowed = allowedAggregations(key);
  const { operation } = card.query;
  const used: [string, OutcomeAggregation][] = [];
  if (operation.type === "aggregate") {
    used.push(["query.operation.aggregation", operation.aggregation]);
  } else if (operation.type === "ratio") {
    used.push(["query.operation.numerator", operation.numerator]);
    used.push(["query.operation.denominator", operation.denominator]);
  }
  return used
    .filter(([, aggregation]) => !allowed.includes(aggregation))
    .map(([location, aggregation]) => ({
      code: "aggregation_not_allowed" as const,
      location,
      detail: {
        aggregation,
        kind: key.kind,
        type: key.type,
        allowed: allowed.join(", "),
      },
    }));
}

function windowProblems(
  card: MetricCardDescriptor,
  key: OutcomeKeyDefinition,
): DescriptorProblem[] {
  const { window, result } = card.query;
  const problems: DescriptorProblem[] = [];
  if (key.reporting !== "periods" || !key.grain) return problems;
  const grainHours = key.grain === "month" ? undefined : GRAIN_HOURS[key.grain];
  const windowHours = window ? WINDOW_HOURS[window] : undefined;
  if (
    windowHours !== undefined &&
    (grainHours === undefined || windowHours % grainHours !== 0)
  ) {
    problems.push({
      code: "window_not_whole_periods",
      location: "query.window",
      detail: { window: window ?? "", grain: key.grain },
    });
  }
  if (result.type === "time_series") {
    const order = ["hour", "day", "week", "month"];
    if (order.indexOf(result.bucket.unit) < order.indexOf(key.grain)) {
      problems.push({
        code: "bucket_finer_than_grain",
        location: "query.result.bucket.unit",
        detail: { unit: result.bucket.unit, grain: key.grain },
      });
    }
  }
  return problems;
}

/**
 * Problems a factory spec preflight reports for one card. The service runs the
 * same checks; Canvas uses them to explain a card the service refused.
 */
export function validateDescriptor(
  card: MetricCardDescriptor,
  keys: Record<string, OutcomeKeyDefinition>,
  streams?: Record<string, string[]>,
): DescriptorProblem[] {
  const { key: keyName, stream_name: streamName } = card.query.source;
  const key = keys[keyName];
  if (!key) {
    return [
      {
        code: "unknown_key",
        location: "query.source.key",
        detail: { key: keyName },
      },
    ];
  }
  const problems: DescriptorProblem[] = [];
  if (streams && streamName !== undefined) {
    if (!streams[streamName]) {
      problems.push({
        code: "unknown_stream",
        location: "query.source.stream_name",
        detail: { stream_name: streamName },
      });
    } else if (!streams[streamName].includes(keyName)) {
      problems.push({
        code: "key_not_in_stream",
        location: "query.source.stream_name",
        detail: { stream_name: streamName, key: keyName },
      });
    }
  }
  if (!RESULTS_FOR_CARD[card.type].includes(card.query.result.type)) {
    problems.push({
      code: "result_not_allowed",
      location: "query.result.type",
      detail: { card: card.type, result: card.query.result.type },
    });
  }
  if (card.query.operation.type === "ratio" && key.type !== "boolean") {
    problems.push({
      code: "ratio_needs_boolean",
      location: "query.operation",
      detail: { type: key.type },
    });
  }
  if (card.query.operation.type === "latest" && key.shape !== "table.v1") {
    problems.push({
      code: "table_needs_shape",
      location: "query.source.key",
      detail: { key: card.query.source.key },
    });
  }
  return [
    ...problems,
    ...aggregationProblems(card, key),
    ...windowProblems(card, key),
  ];
}
