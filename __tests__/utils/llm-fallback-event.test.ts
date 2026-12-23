import { describe, expect, it } from "vitest";
import {
  getLlmFallbackEventView,
  isLlmFallbackEvent,
} from "#/utils/llm-fallback-event";

describe("llm-fallback-event view adapter", () => {
  it("parses a valid fallback event into a presentation view", () => {
    const event = {
      id: "evt-1",
      kind: "LLMFallbackEvent",
      timestamp: "2026-12-22T12:00:00Z",
      source: "environment",
      outcome: "succeeded",
      primary_model: "openai/google/gemini-4-neon",
      primary_provider: "openai",
      fallback_model: "deepseek/deepseek-v4.1-flash",
      fallback_provider: "deepseek",
      fallback_profile: "omp-deepseek",
      attempt: 1,
      total_fallbacks: 2,
      primary_error_type: "LLMServiceUnavailableError",
      error_type: null,
      pinned_for_session: true,
    };

    expect(getLlmFallbackEventView(event)).toEqual({
      id: "evt-1",
      timestamp: "2026-12-22T12:00:00Z",
      outcome: "succeeded",
      primaryModel: "openai/google/gemini-4-neon",
      primaryProvider: "openai",
      fallbackModel: "deepseek/deepseek-v4.1-flash",
      fallbackProvider: "deepseek",
      fallbackProfile: "omp-deepseek",
      attempt: 1,
      totalFallbacks: 2,
      primaryErrorType: "LLMServiceUnavailableError",
      errorType: null,
      pinnedForSession: true,
    });
    expect(isLlmFallbackEvent(event)).toBe(true);
  });

  it.each([
    null,
    {},
    { kind: "MessageEvent" },
    { kind: "LLMFallbackEvent", outcome: "succeeded" },
    {
      kind: "LLMFallbackEvent",
      primary_model: "gpt-4o",
      outcome: "mystery",
    },
  ])("ignores malformed/non-fallback payload %j", (payload) => {
    expect(getLlmFallbackEventView(payload)).toBeNull();
    expect(isLlmFallbackEvent(payload)).toBe(false);
  });
});
