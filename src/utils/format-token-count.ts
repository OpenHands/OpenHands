import { formatShortNumber } from "#/utils/format-short-number";

/** Compact token counts for context-window UI (e.g. 198.5k, 1.0M). */
export function formatCompactTokenCount(value: number): string {
  return formatShortNumber(value);
}

export function getContextWindowUsagePercentage(
  perTurnToken: number,
  contextWindow: number,
): number {
  if (contextWindow <= 0) {
    return 0;
  }

  return Math.min(100, (perTurnToken / contextWindow) * 100);
}
