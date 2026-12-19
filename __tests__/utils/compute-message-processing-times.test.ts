import { describe, expect, it } from "vitest";
import { computeAssistantProcessingTimes } from "#/utils/compute-message-processing-times";
import type { MessageEvent } from "#/types/agent-server/core";

const message = (
  id: string,
  source: "user" | "agent",
  timestamp: string,
): MessageEvent => ({
  id,
  source,
  timestamp,
  llm_message: {
    role: source === "user" ? "user" : "assistant",
    content: [{ type: "text", text: id }],
  },
  activated_skills: [],
  extended_content: [],
});

describe("computeAssistantProcessingTimes", () => {
  it("measures each reply from its preceding user message", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:00Z"),
      message("a1", "agent", "2026-01-01T00:00:12Z"),
      message("u2", "user", "2026-01-01T00:01:00Z"),
      message("a2", "agent", "2026-01-01T00:02:05Z"),
    ];

    const result = computeAssistantProcessingTimes(events);
    expect(result.get("a1")).toBe(12_000);
    expect(result.get("a2")).toBe(65_000);
  });

  it("skips replies with no preceding user message", () => {
    const events = [message("a1", "agent", "2026-01-01T00:00:12Z")];
    expect(computeAssistantProcessingTimes(events).has("a1")).toBe(false);
  });

  it("reads offset-less timestamps as UTC", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:00"),
      message("a1", "agent", "2026-01-01T00:00:12"),
    ];
    expect(computeAssistantProcessingTimes(events).get("a1")).toBe(12_000);
  });

  it("clamps negative deltas to zero", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:12Z"),
      message("a1", "agent", "2026-01-01T00:00:00Z"),
    ];
    expect(computeAssistantProcessingTimes(events).get("a1")).toBe(0);
  });

  it("attributes a turn's time only to its last reply", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:00Z"),
      message("a1", "agent", "2026-01-01T00:00:20Z"),
      message("a2", "agent", "2026-01-01T00:02:00Z"),
      message("a3", "agent", "2026-01-01T00:04:00Z"),
    ];

    const result = computeAssistantProcessingTimes(events);
    expect(result.has("a1")).toBe(false);
    expect(result.has("a2")).toBe(false);
    expect(result.get("a3")).toBe(4 * 60_000);
  });

  it("measures each turn independently from its own user message", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:00Z"),
      message("a1", "agent", "2026-01-01T00:00:10Z"),
      message("a2", "agent", "2026-01-01T00:00:30Z"),
      message("u2", "user", "2026-01-01T00:05:00Z"),
      message("a3", "agent", "2026-01-01T00:05:45Z"),
    ];

    const result = computeAssistantProcessingTimes(events);
    expect(result.has("a1")).toBe(false);
    expect(result.get("a2")).toBe(30_000);
    expect(result.get("a3")).toBe(45_000);
  });

  it("does not label a turn that is still running", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:00Z"),
      message("a1", "agent", "2026-01-01T00:00:20Z"),
    ];

    const result = computeAssistantProcessingTimes(
      events,
      true,
      "2026-01-01T00:00:00Z",
    );
    expect(result.has("a1")).toBe(false);
  });

  it("measures a mid-run follow-up from the run start, not the follow-up", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:00Z"),
      message("a1", "agent", "2026-01-01T00:01:00Z"),
      message("u2", "user", "2026-01-01T00:02:50Z"),
      message("a2", "agent", "2026-01-01T00:03:00Z"),
    ];

    const result = computeAssistantProcessingTimes(
      events,
      false,
      "2026-01-01T00:00:00Z",
    );
    expect(result.has("a1")).toBe(false);
    expect(result.get("a2")).toBe(3 * 60_000);
  });

  it("treats a new run after idle as a fresh turn", () => {
    const events = [
      message("u1", "user", "2026-01-01T00:00:00Z"),
      message("a1", "agent", "2026-01-01T00:01:00Z"),
      message("u2", "user", "2026-01-01T00:05:00Z"),
      message("a2", "agent", "2026-01-01T00:06:00Z"),
    ];

    const result = computeAssistantProcessingTimes(
      events,
      false,
      "2026-01-01T00:05:00Z",
    );
    expect(result.get("a1")).toBe(60_000);
    expect(result.get("a2")).toBe(60_000);
  });
});
