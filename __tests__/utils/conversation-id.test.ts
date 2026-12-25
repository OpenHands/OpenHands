import { describe, expect, it } from "vitest";
import {
  isSameConversationId,
  matchingConversationId,
} from "#/utils/conversation-id";

const DASHED = "0A1B2C3D-1111-4111-8111-111111111111";
const DASHLESS = "0a1b2c3d111141118111111111111111";

describe("isSameConversationId", () => {
  it("ignores dashes and case", () => {
    expect(isSameConversationId(DASHED, DASHLESS)).toBe(true);
    expect(isSameConversationId(DASHLESS, DASHED.toLowerCase())).toBe(true);
  });

  it("rejects different or missing ids", () => {
    expect(
      isSameConversationId(DASHED, "0a1b2c3d111141118111111111111112"),
    ).toBe(false);
    expect(isSameConversationId(DASHED, undefined)).toBe(false);
    expect(isSameConversationId(null, DASHED)).toBe(false);
  });
});

describe("matchingConversationId", () => {
  it("returns the loaded conversation's own id for a dashless route id", () => {
    expect(matchingConversationId(DASHLESS, { id: DASHED })).toBe(DASHED);
  });

  it("returns null for another conversation or none", () => {
    expect(
      matchingConversationId("ffffffff111141118111111111111111", {
        id: DASHED,
      }),
    ).toBeNull();
    expect(matchingConversationId(DASHLESS, undefined)).toBeNull();
  });
});
