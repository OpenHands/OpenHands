import { describe, expect, it } from "vitest";
import { isAgentServerEvent } from "#/types/agent-server/type-guards";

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
