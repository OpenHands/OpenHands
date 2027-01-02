import { afterEach, describe, expect, it } from "vitest";
import {
  getActiveConversationFlavor,
  getActiveFlavor,
  getFlavorConversationTabs,
  opensConversationPanel,
  showsRepositoryControls,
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

describe("repository controls in a conversation", () => {
  it("are part of the general app, with or without a repository", () => {
    expect(showsRepositoryControls(null)).toBe(true);
  });

  it("show in a flavor only for a conversation that works on a repository", () => {
    setMount("/cyber");

    expect(showsRepositoryControls(null)).toBe(false);
    expect(showsRepositoryControls("example-org/storefront-web")).toBe(true);
  });
});

describe("a conversation's right panel", () => {
  it("starts closed in the general app", () => {
    const atBuildPath = opensConversationPanel();
    setMount("/code");

    expect(atBuildPath).toBe(false);
    expect(opensConversationPanel()).toBe(false);
  });

  it.each(["/finance", "/cyber"])(
    "starts open under %s, whose conversations have a panel of their own",
    (mount) => {
      setMount(mount);

      expect(opensConversationPanel()).toBe(true);
    },
  );
});

describe("the tabs of a flavor's conversation", () => {
  it("give a security test its findings, and an agent fixing one the code instead", () => {
    setMount("/cyber");

    const test = getFlavorConversationTabs(null);
    const fix = getFlavorConversationTabs("example-org/storefront-web");

    expect(test?.has("findings")).toBe(true);
    expect(fix?.has("findings")).toBe(false);
    expect(fix?.has("commits")).toBe(true);
  });

  it("are every tab in the general app", () => {
    expect(getFlavorConversationTabs(null)).toBeNull();
  });
});
