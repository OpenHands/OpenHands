import type {
  AutomationRunSummary,
  RunSummaryState,
} from "#/manifests/automation-insights";
import type { MetricCardRead } from "#/types/factory-cards";

/**
 * The built-in run cards' reads, computed in the browser from each automation's
 * run summary. They are not outcome keys, so they never go to `readFactoryCards`.
 *
 * Null when any automation's count is unknown: a partial sum would mislead.
 */
export function builtinRunReads(
  summaries: readonly RunSummaryState[],
): Map<string, MetricCardRead> {
  const sum = (count: (summary: AutomationRunSummary) => number | null) =>
    summaries.reduce<number | null>((total, { summary }) => {
      const value = summary && count(summary);
      return total === null || value === null ? null : total + value;
    }, 0);

  const runs = sum((summary) => summary.total);
  const completed = sum((summary) => summary.completedTotal);
  const failed = sum((summary) => summary.failedTotal);
  const finished =
    completed === null || failed === null ? null : completed + failed;
  const successRate =
    finished === null || finished === 0 || completed === null
      ? null
      : Math.round((completed / finished) * 100) / 100;

  const asOf = new Date().toISOString();
  const read = (cardId: string, value: number | null): MetricCardRead => ({
    cardId,
    placementId: cardId,
    asOf,
    result: {
      value,
      count: runs ?? 0,
      headline: "window_total",
      window: { label: "all", until: asOf },
      total: value,
    },
  });

  return new Map(
    [
      read("platform:runs", runs),
      read("platform:completed", completed),
      read("platform:failed", failed),
      read("platform:success-rate", successRate),
    ].map((entry) => [entry.cardId, entry]),
  );
}
