import { describe, expect, it, beforeEach, vi } from "vitest";
import { screen } from "@testing-library/react";
import type * as ReactI18next from "react-i18next";
import { renderWithProviders } from "test-utils";
import { EventMessage } from "#/components/conversation-events/chat/event-message";
import { useAgentState } from "#/hooks/use-agent-state";
import { AgentState } from "#/types/agent-state";
import type { OpenHandsEvent } from "#/types/agent-server/core";

const TEMPLATES: Record<string, string> = {
  LLM_FALLBACK$TITLE_SUCCEEDED: "Fallback succeeded",
  LLM_FALLBACK$TITLE_FAILED: "Fallback failed",
  LLM_FALLBACK$TITLE_EXHAUSTED: "Fallback chain exhausted",
  LLM_FALLBACK$DETAIL_SUCCEEDED:
    "Attempt {{attempt}} of {{total}}: {{target}} answered after {{primary}} failed with {{error}}.",
  LLM_FALLBACK$DETAIL_FAILED:
    "Attempt {{attempt}} of {{total}}: {{target}} failed with {{error}} after {{primary}} failed with {{primaryError}}.",
  LLM_FALLBACK$DETAIL_EXHAUSTED:
    "Primary {{primary}} failed with {{error}}; all {{total}} fallback profiles were exhausted.",
  LLM_FALLBACK$PINNED_FOR_SESSION:
    "Using this fallback for the rest of the session.",
};

vi.mock("react-i18next", async () => {
  const actual = await vi.importActual<typeof ReactI18next>("react-i18next");
  return {
    ...actual,
    useTranslation: () => ({
      t: (key: string, values?: Record<string, unknown>) => {
        const template = TEMPLATES[key] ?? key;
        return template.replace(/\{\{(\w+)\}\}/g, (_, name: string) =>
          String(values?.[name] ?? ""),
        );
      },
    }),
  };
});

vi.mock("#/hooks/query/use-config", () => ({
  useConfig: () => ({ data: {} }),
}));
vi.mock("#/hooks/use-agent-state");
vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => ({ conversationId: "test-conversation-id" }),
  useConversationId: () => ({ conversationId: "test-conversation-id" }),
}));

interface FallbackEventFields {
  outcome: "succeeded" | "failed" | "exhausted";
  primary_model?: string;
  primary_provider?: string | null;
  fallback_model?: string | null;
  fallback_provider?: string | null;
  fallback_profile?: string | null;
  attempt?: number;
  total_fallbacks?: number;
  primary_error_type?: string | null;
  error_type?: string | null;
  pinned_for_session?: boolean;
}

const makeFallbackEvent = (fields: FallbackEventFields): OpenHandsEvent =>
  ({
    kind: "LLMFallbackEvent",
    id: "fallback-event-1",
    timestamp: "2026-12-22T12:00:00.000Z",
    source: "environment",
    primary_model: "openai/google/gemini-4-neon",
    primary_provider: "openai",
    attempt: 1,
    total_fallbacks: 2,
    ...fields,
  }) as unknown as OpenHandsEvent;

const renderEvent = (event: OpenHandsEvent) =>
  renderWithProviders(
    <EventMessage
      event={event}
      isLastMessage={false}
      isInLast10Actions={false}
    />,
  );

describe("EventMessage - LLMFallbackEvent", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(useAgentState).mockReturnValue({
      curAgentState: AgentState.INIT,
    });
  });

  it("renders a succeeded fallback with profile, model, provider, and primary error", () => {
    renderEvent(
      makeFallbackEvent({
        outcome: "succeeded",
        fallback_profile: "omp-deepseek",
        fallback_model: "deepseek/deepseek-v4.1-flash",
        fallback_provider: "deepseek",
        primary_error_type: "LLMNoResponseError",
      }),
    );

    const note = screen.getByTestId("llm-fallback-event");
    expect(note).toHaveAttribute("role", "note");
    expect(note).toHaveAttribute("data-outcome", "succeeded");
    expect(note).toHaveTextContent("Fallback succeeded");
    expect(note).toHaveTextContent(
      "Attempt 1 of 2: omp-deepseek · deepseek/deepseek-v4.1-flash (deepseek)",
    );
    expect(note).toHaveTextContent("openai/google/gemini-4-neon (openai)");
    expect(note).toHaveTextContent("LLMNoResponseError");
    expect(screen.queryByTestId("environment-message")).not.toBeInTheDocument();
    expect(screen.queryByTestId("agent-message")).not.toBeInTheDocument();
    expect(screen.queryByTestId("llm-fallback-pinned")).toBeNull();
  });

  it("shows a pinned note when the fallback is sticky for the session", () => {
    renderEvent(
      makeFallbackEvent({
        outcome: "succeeded",
        fallback_profile: "omp-deepseek",
        fallback_model: "deepseek/deepseek-v4.1-flash",
        pinned_for_session: true,
      }),
    );

    expect(screen.getByTestId("llm-fallback-pinned")).toHaveTextContent(
      "Using this fallback for the rest of the session.",
    );
  });

  it("renders a failed fallback attempt with both error types", () => {
    renderEvent(
      makeFallbackEvent({
        outcome: "failed",
        attempt: 2,
        fallback_profile: "omp-sol",
        fallback_model: "openai/openai/gpt-6.2-sol",
        primary_error_type: "LLMTimeoutError",
        error_type: "LLMRateLimitError",
      }),
    );

    const note = screen.getByTestId("llm-fallback-event");
    expect(note).toHaveAttribute("data-outcome", "failed");
    expect(note).toHaveTextContent("Fallback failed");
    expect(note).toHaveTextContent(
      "Attempt 2 of 2: omp-sol · openai/openai/gpt-6.2-sol failed with LLMRateLimitError",
    );
    expect(note).toHaveTextContent(
      "openai/google/gemini-4-neon (openai) failed with LLMTimeoutError",
    );
  });

  it("renders an exhausted chain without inventing a fallback model", () => {
    renderEvent(
      makeFallbackEvent({
        outcome: "exhausted",
        attempt: 2,
        fallback_model: null,
        fallback_profile: null,
        primary_error_type: "LLMServiceUnavailableError",
      }),
    );

    const note = screen.getByTestId("llm-fallback-event");
    expect(note).toHaveAttribute("data-outcome", "exhausted");
    expect(note).toHaveTextContent("Fallback chain exhausted");
    expect(note).toHaveTextContent(
      "Primary openai/google/gemini-4-neon (openai) failed with LLMServiceUnavailableError; all 2 fallback profiles were exhausted.",
    );
  });
});
