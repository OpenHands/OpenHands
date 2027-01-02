import { describe, expect, it } from "vitest";
import { describeConnectorCall } from "#/flavors/connector-call";

describe("describeConnectorCall", () => {
  it("names the connector a tool belongs to and the action in plain words", () => {
    expect(describeConnectorCall("quickbooks-online_create_invoice")).toEqual({
      connector: "QuickBooks",
      action: "Create invoice",
    });
  });

  it("reads a camel-case tool name as words too", () => {
    expect(describeConnectorCall("datadog_muteMonitor").action).toBe(
      "Mute monitor",
    );
  });

  it("does not guess a connector for a tool without a known prefix", () => {
    expect(describeConnectorCall("create_invoice")).toEqual({
      connector: null,
      action: "Create invoice",
    });
  });
});
