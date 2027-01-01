import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import { WorkspaceModeSelector } from "#/components/features/chat/workspace-mode-selector";

const MENU_WIDTH_PX = 256;

/** Place the chip's wrapper at `anchorLeft` and give the menu its real width. */
function stubLayout(anchorLeft: number) {
  vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(
    function getRect(this: HTMLElement) {
      const isMenu = this.getAttribute("role") === "menu";
      const left = isMenu ? 0 : anchorLeft;
      const width = isMenu ? MENU_WIDTH_PX : 72;
      return {
        left,
        right: left + width,
        width,
        top: 0,
        bottom: 0,
        height: 0,
        x: left,
        y: 0,
        toJSON: () => ({}),
      } as DOMRect;
    },
  );
}

function menuLeftOffset(): string {
  return screen
    .getByTestId("workspace-mode-selector-menu")
    .style.getPropertyValue("--workspace-mode-menu-left");
}

describe("WorkspaceModeSelector menu placement", () => {
  const originalInnerWidth = window.innerWidth;

  beforeEach(() => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: 390,
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: originalInnerWidth,
    });
  });

  it.each(["chip", "icon-only"] as const)(
    "shifts the %s menu back inside a phone-width viewport",
    async (displayMode) => {
      // Arrange: the chip starts at x 163, so a left-anchored 256 px menu
      // would end at x 419 on a 390 px screen.
      stubLayout(163);
      renderWithProviders(
        <WorkspaceModeSelector
          value="local_repo"
          options={["local_repo", "new_worktree"]}
          backendKind="local"
          onChange={() => {}}
          displayMode={displayMode}
          onDisplayModeChange={() => {}}
        />,
      );

      // Act
      await userEvent.click(screen.getByTestId("workspace-mode-selector"));

      // Assert: right edge lands 8 px inside the viewport (390 - 8 - 256 = 126).
      expect(menuLeftOffset()).toBe(`${126 - 163}px`);
    },
  );

  it("keeps the menu on the chip's left edge when it fits", async () => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: 1440,
    });
    stubLayout(400);
    renderWithProviders(
      <WorkspaceModeSelector
        value="local_repo"
        options={["local_repo"]}
        backendKind="local"
        onChange={() => {}}
      />,
    );

    await userEvent.click(screen.getByTestId("workspace-mode-selector"));

    expect(menuLeftOffset()).toBe("0px");
  });
});
