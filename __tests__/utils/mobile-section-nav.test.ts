import { describe, expect, it } from "vitest";
import { getMobileTopBarState } from "#/utils/mobile-section-nav";
import { I18nKey } from "#/i18n/declaration";

describe("getMobileTopBarState", () => {
  it("shows menu on settings and customize hubs", () => {
    expect(getMobileTopBarState("/settings")).toEqual({ mode: "menu" });
    expect(getMobileTopBarState("/customize")).toEqual({ mode: "menu" });
  });

  it("shows menu on the Marketplace, where Customize redirects", () => {
    expect(getMobileTopBarState("/marketplace")).toEqual({ mode: "menu" });
  });

  it("backs from settings detail pages to the settings hub", () => {
    expect(getMobileTopBarState("/settings/llm")).toEqual({
      mode: "back",
      backTo: "/settings",
      backLabelKey: I18nKey.SETTINGS$TITLE,
    });
  });

  it("backs from Plugins to Customize, not from legacy agent routes", () => {
    expect(getMobileTopBarState("/plugins")).toEqual({
      mode: "back",
      backTo: "/customize",
      backLabelKey: I18nKey.NAV$CUSTOMIZE,
    });
    expect(getMobileTopBarState("/skills")).toEqual({ mode: "menu" });
    expect(getMobileTopBarState("/mcp")).toEqual({ mode: "menu" });
  });

  it("backs from the apps management page but not extension pages", () => {
    expect(getMobileTopBarState("/apps")).toEqual({
      mode: "back",
      backTo: "/customize",
      backLabelKey: I18nKey.NAV$CUSTOMIZE,
    });
    expect(getMobileTopBarState("/extensions/demo-page/hello")).toEqual({
      mode: "menu",
    });
  });

  it("shows menu on main app routes", () => {
    expect(getMobileTopBarState("/conversations")).toEqual({ mode: "menu" });
  });
});
