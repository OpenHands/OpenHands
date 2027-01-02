import { afterEach, describe, expect, it } from "vitest";
import {
  getActiveConversationFlavor,
  getActiveFlavor,
} from "#/flavors/registry";

function setMount(mount?: string) {
  const globals = window as unknown as Record<string, unknown>;
  if (mount) globals.__AGENT_CANVAS_MOUNT__ = mount;
  else delete globals.__AGENT_CANVAS_MOUNT__;
}

afterEach(() => setMount());

describe("active flavor", () => {
  it("is none when the page is served at the build's own path", () => {
    expect(getActiveFlavor()).toBeNull();
    expect(getActiveConversationFlavor()).toBeNull();
  });

  it("follows the mount the page was opened at", () => {
    setMount("/cyber");

    expect(getActiveFlavor()?.id).toBe("cyber");
    expect(getActiveConversationFlavor()).toBe("cyber");
  });

  it("treats Code as the general app, whose conversations carry no flavor", () => {
    setMount("/code");

    expect(getActiveFlavor()?.id).toBe("code");
    expect(getActiveConversationFlavor()).toBeNull();
  });

  it("is none under a mount that no flavor owns", () => {
    setMount("/elsewhere");

    expect(getActiveFlavor()).toBeNull();
  });
});
