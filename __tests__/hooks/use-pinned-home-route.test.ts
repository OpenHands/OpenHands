import { describe, expect, it } from "vitest";
import {
  AGENTS_PATH,
  CUSTOMIZE_PATH,
  getPinnedHomeRouteKey,
  isPinnableRoute,
  PINNED_HOME_ROUTE_KEY,
} from "#/hooks/use-pinned-home-route";

describe("getPinnedHomeRouteKey", () => {
  it("scopes the storage key by backend and org", () => {
    expect(getPinnedHomeRouteKey("backend-a", "org-1")).toBe(
      `${PINNED_HOME_ROUTE_KEY}:backend-a:org-1`,
    );
    expect(getPinnedHomeRouteKey("backend-a", null)).toBe(
      `${PINNED_HOME_ROUTE_KEY}:backend-a:-`,
    );
    expect(getPinnedHomeRouteKey("backend-a", "org-1")).not.toBe(
      getPinnedHomeRouteKey("backend-b", "org-1"),
    );
  });
});

describe("isPinnableRoute", () => {
  it.each([CUSTOMIZE_PATH, AGENTS_PATH])(
    "accepts the sidebar page %s",
    (path) => {
      expect(isPinnableRoute(path)).toBe(true);
    },
  );

  it.each(["/", "/conversations", "/plugins", "/factories"])(
    "rejects %s, which has no pin affordance",
    (path) => {
      expect(isPinnableRoute(path)).toBe(false);
    },
  );
});
