import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { CSSProperties } from "react";
import { useDockedCardReserve } from "#/hooks/use-docked-card-reserve";

const DOCKED_CARD_HEIGHT_VARIABLE = "--automation-setup-dock-height";

function DockedForm({ showDock = true }: { showDock?: boolean }) {
  const { dockRef, dockHeight } = useDockedCardReserve();
  return (
    <div
      data-testid="setup-frame"
      style={{ [DOCKED_CARD_HEIGHT_VARIABLE]: dockHeight } as CSSProperties}
    >
      {showDock ? <div data-testid="dock" ref={dockRef} /> : null}
    </div>
  );
}

function setDockHeight(height: number) {
  Object.defineProperty(screen.getByTestId("dock"), "offsetHeight", {
    configurable: true,
    value: height,
  });
}

const nativeOffsetHeight = Object.getOwnPropertyDescriptor(
  HTMLElement.prototype,
  "offsetHeight",
);

describe("useDockedCardReserve", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    if (nativeOffsetHeight) {
      Object.defineProperty(
        HTMLElement.prototype,
        "offsetHeight",
        nativeOffsetHeight,
      );
    }
  });

  it("publishes the docked card's height and follows it when the card grows", () => {
    // Arrange
    let notifyResize = () => {};
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(callback: () => void) {
          notifyResize = callback;
        }

        observe() {}

        disconnect() {}
      },
    );
    // The card's desktop height, measured on its first layout.
    Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
      configurable: true,
      get: () => 90,
    });
    render(<DockedForm />);
    const frame = screen.getByTestId("setup-frame");
    expect(frame.style.getPropertyValue(DOCKED_CARD_HEIGHT_VARIABLE)).toBe(
      "90px",
    );

    // Act: the card stacks its button under the text at phone width.
    setDockHeight(214);
    act(() => notifyResize());

    // Assert
    expect(frame.style.getPropertyValue(DOCKED_CARD_HEIGHT_VARIABLE)).toBe(
      "214px",
    );
  });

  it("leaves the default reserve in place when no card is docked", () => {
    render(<DockedForm showDock={false} />);

    expect(
      screen
        .getByTestId("setup-frame")
        .style.getPropertyValue(DOCKED_CARD_HEIGHT_VARIABLE),
    ).toBe("");
  });
});
