import { describe, expect, it } from "vitest";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import {
  isAgentServerEvent,
  isAgentStatusConversationStateUpdateEvent,
  isFullStateConversationStateUpdateEvent,
  isGoalConversationStateUpdateEvent,
  isStatsConversationStateUpdateEvent,
  isUserRejectObservation,
} from "#/types/agent-server/type-guards";

const eventFrom = (source: string) => ({
  id: "event-1",
  timestamp: "2026-12-08T00:00:00Z",
  source,
  kind: "MessageEvent",
});

describe("isAgentServerEvent", () => {
  it.each(["agent", "user", "environment", "system", "hook"])(
    "accepts events from the %s source",
    (source) => {
      expect(isAgentServerEvent(eventFrom(source))).toBe(true);
    },
  );

  it("rejects an event from a source outside the contract", () => {
    expect(isAgentServerEvent(eventFrom("plugin"))).toBe(false);
  });

  it("rejects inherited property names as sources", () => {
    expect(isAgentServerEvent(eventFrom("toString"))).toBe(false);
  });
});

describe("isUserRejectObservation", () => {
  it("accepts a canonical typescript-client UserRejectObservation without optional rejection_reason or source", () => {
    const wireRejection = {
      id: "rej-1",
      timestamp: "2026-12-08T00:00:00Z",
      kind: "UserRejectObservation",
      action_id: "action-1",
      tool_name: "terminal",
      tool_call_id: "call-1",
      rejection_source: "hook",
    } as unknown as OpenHandsEvent;

    expect(isUserRejectObservation(wireRejection)).toBe(true);
  });

  it("preserves legacy rejection payloads without kind", () => {
    const legacyRejection = {
      id: "rej-legacy",
      timestamp: "2026-12-08T00:00:00Z",
      source: "environment",
      tool_name: "execute_bash",
      tool_call_id: "call-legacy",
      action_id: "action-legacy",
      rejection_reason: "User rejected the action",
    } as unknown as OpenHandsEvent;

    expect(isUserRejectObservation(legacyRejection)).toBe(true);
  });
});

describe("ConversationStateUpdateEvent sub-guards", () => {
  const stateUpdate = (key: string, value: unknown) =>
    ({
      id: `state-${key}`,
      timestamp: "2026-12-08T00:00:00Z",
      source: "environment",
      kind: "ConversationStateUpdateEvent",
      key,
      value,
    }) as unknown as Extract<
      OpenHandsEvent,
      { kind: "ConversationStateUpdateEvent" }
    >;

  it("rejects null or malformed state values", () => {
    expect(isGoalConversationStateUpdateEvent(stateUpdate("goal", null))).toBe(
      false,
    );
    expect(
      isFullStateConversationStateUpdateEvent(stateUpdate("full_state", null)),
    ).toBe(false);
    expect(
      isStatsConversationStateUpdateEvent(
        stateUpdate("stats", "not-an-object"),
      ),
    ).toBe(false);
    expect(
      isAgentStatusConversationStateUpdateEvent(
        stateUpdate("execution_status", null),
      ),
    ).toBe(false);
  });

  it("accepts valid payloads for each state key", () => {
    expect(
      isGoalConversationStateUpdateEvent(
        stateUpdate("goal", {
          active: false,
          status: "complete",
          iteration: 1,
          max_iterations: 5,
          objective: "done",
          verdict: null,
        }),
      ),
    ).toBe(true);
    expect(
      isFullStateConversationStateUpdateEvent(
        stateUpdate("full_state", { execution_status: "idle" }),
      ),
    ).toBe(true);
    expect(
      isStatsConversationStateUpdateEvent(
        stateUpdate("stats", { usage_to_metrics: {} }),
      ),
    ).toBe(true);
    expect(
      isAgentStatusConversationStateUpdateEvent(
        stateUpdate("execution_status", "running"),
      ),
    ).toBe(true);
  });
});
