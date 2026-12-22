export type LlmFallbackOutcome = "succeeded" | "failed" | "exhausted";

/**
 * Presentation view of an SDK `LLMFallbackEvent` (`software-agent-sdk` #7721).
 *
 * Canvas reads the event through this narrow view model because the published
 * `@openhands/typescript-client` does not yet export the new event type. The
 * wire model stays owned by the SDK/TypeScript client; swap this adapter for
 * the exported type once the client release lands.
 */
export interface LlmFallbackEventView {
  id: string;
  timestamp: string;
  outcome: LlmFallbackOutcome;
  primaryModel: string;
  primaryProvider: string | null;
  fallbackModel: string | null;
  fallbackProvider: string | null;
  fallbackProfile: string | null;
  attempt: number;
  totalFallbacks: number;
  primaryErrorType: string | null;
  errorType: string | null;
  pinnedForSession: boolean;
}

export const LLM_FALLBACK_EVENT_KIND = "LLMFallbackEvent";

const OUTCOMES: ReadonlySet<string> = new Set<LlmFallbackOutcome>([
  "succeeded",
  "failed",
  "exhausted",
]);

function readString(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed ? trimmed : null;
}

function readCount(value: unknown): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    return 0;
  }
  return Math.floor(value);
}

export function getLlmFallbackEventView(
  event: unknown,
): LlmFallbackEventView | null {
  if (typeof event !== "object" || event === null || Array.isArray(event)) {
    return null;
  }
  const record = event as Record<string, unknown>;
  if (record.kind !== LLM_FALLBACK_EVENT_KIND) return null;

  const outcome = readString(record.outcome)?.toLowerCase();
  const primaryModel = readString(record.primary_model);
  if (!outcome || !OUTCOMES.has(outcome) || !primaryModel) return null;

  return {
    id: readString(record.id) ?? "",
    timestamp: readString(record.timestamp) ?? "",
    outcome: outcome as LlmFallbackOutcome,
    primaryModel,
    primaryProvider: readString(record.primary_provider),
    fallbackModel: readString(record.fallback_model),
    fallbackProvider: readString(record.fallback_provider),
    fallbackProfile: readString(record.fallback_profile),
    attempt: readCount(record.attempt),
    totalFallbacks: readCount(record.total_fallbacks),
    primaryErrorType: readString(record.primary_error_type),
    errorType: readString(record.error_type),
    pinnedForSession: record.pinned_for_session === true,
  };
}

export function isLlmFallbackEvent(event: unknown): boolean {
  return getLlmFallbackEventView(event) !== null;
}
