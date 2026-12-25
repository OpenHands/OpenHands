import type { ReactNode } from "react";
import { createPortal } from "react-dom";
import { createEvent, fireEvent, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useLeftEdgeSwipe } from "#/hooks/use-left-edge-swipe";

const drag = {
  start: vi.fn(),
  move: vi.fn(),
  end: vi.fn(),
  cancel: vi.fn(),
};

function SwipeSurface({
  enabled = true,
  children,
}: {
  enabled?: boolean;
  children: ReactNode;
}) {
  const handlers = useLeftEdgeSwipe({ enabled, drag });
  return (
    <div data-testid="surface" {...handlers}>
      {children}
    </div>
  );
}

type Point = [x: number, y: number];

function touchAt([clientX, clientY]: Point, identifier = 0) {
  return { identifier, clientX, clientY };
}

/** Fires a touch event `time` ms into the gesture, as the browser stamps it. */
function fireTouch(
  element: Element,
  type: "touchStart" | "touchMove" | "touchEnd",
  init: object,
  time: number,
) {
  const event = createEvent[type](element, init);
  Object.defineProperty(event, "timeStamp", { value: 1000 + time });
  fireEvent(element, event);
}

/**
 * Touch down at `from`, move through `moves` one every `stepMs`, and lift at
 * the last point.
 */
function swipe(element: Element, from: Point, ...moves: Point[]) {
  swipeEvery(16, element, from, ...moves);
}

function swipeEvery(
  stepMs: number,
  element: Element,
  from: Point,
  ...moves: Point[]
) {
  fireTouch(element, "touchStart", { touches: [touchAt(from)] }, 0);
  moves.forEach((point, index) => {
    fireTouch(
      element,
      "touchMove",
      { touches: [touchAt(point)], changedTouches: [touchAt(point)] },
      (index + 1) * stepMs,
    );
  });
  const end = moves.at(-1) ?? from;
  fireTouch(
    element,
    "touchEnd",
    { touches: [], changedTouches: [touchAt(end)] },
    moves.length * stepMs,
  );
}

/** Mimic a scroll container whose content overflows horizontally or not. */
function makeScrollable(element: HTMLElement, overflowsHorizontally: boolean) {
  // Browsers compute overflow-x to auto once either axis scrolls.
  element.style.setProperty("overflow-x", "auto");
  element.style.setProperty("overflow-y", "auto");
  Object.defineProperties(element, {
    clientWidth: { configurable: true, value: 300 },
    scrollWidth: {
      configurable: true,
      value: overflowsHorizontally ? 900 : 300,
    },
  });
}

/** A phone-width surface: the swipe zone runs from 24px to 130px. */
function renderSurface(ui: ReactNode) {
  render(ui);
  vi.spyOn(
    screen.getByTestId("surface"),
    "getBoundingClientRect",
  ).mockReturnValue({ left: 0, top: 0, width: 390, height: 844 } as DOMRect);
}

function PortaledTarget() {
  return createPortal(<div data-testid="target" />, document.body);
}

describe("useLeftEdgeSwipe", () => {
  beforeEach(() => {
    Object.values(drag).forEach((fn) => fn.mockClear());
  });

  it("drags with a rightward swipe from the left third inside a vertical scroller", () => {
    renderSurface(
      <SwipeSurface>
        <div data-testid="message-list">
          <p data-testid="target">message</p>
        </div>
      </SwipeSurface>,
    );
    makeScrollable(screen.getByTestId("message-list"), false);

    swipe(
      screen.getByTestId("target"),
      [40, 300],
      [70, 304],
      [120, 310],
      [200, 312],
    );

    expect(drag.start).toHaveBeenCalledOnce();
    expect(drag.move.mock.calls.map(([offset]) => offset)).toEqual([
      30, 80, 160, 160,
    ]);
    expect(drag.end).toHaveBeenCalledOnce();
    expect(drag.end.mock.calls[0][0]).toBe(160);
    expect(drag.cancel).not.toHaveBeenCalled();
  });

  it("reports how fast the finger was moving as it lifted, in px/ms", () => {
    renderSurface(
      <SwipeSurface>
        <p data-testid="target">message</p>
      </SwipeSurface>,
    );

    // 40px every 10ms, then lifted.
    swipeEvery(
      10,
      screen.getByTestId("target"),
      [40, 300],
      [80, 300],
      [120, 300],
      [160, 300],
    );

    expect(drag.end.mock.calls[0][1]).toBeCloseTo(4);
  });

  it.each<[string, Point, Point]>([
    ["at the inner edge of the OS gutter", [24, 300], [160, 304]],
    ["at the end of the left third", [130, 300], [260, 304]],
  ])("drags for a swipe that starts %s", (_name, from, to) => {
    renderSurface(
      <SwipeSurface>
        <p data-testid="target">message</p>
      </SwipeSurface>,
    );

    swipe(screen.getByTestId("target"), from, to);

    expect(drag.start).toHaveBeenCalledOnce();
    expect(drag.end).toHaveBeenCalledOnce();
  });

  it("drags on release when the browser coalesces the whole swipe", () => {
    renderSurface(
      <SwipeSurface>
        <p data-testid="target">message</p>
      </SwipeSurface>,
    );
    const target = screen.getByTestId("target");

    fireEvent.touchStart(target, { touches: [touchAt([30, 200])] });
    fireEvent.touchEnd(target, {
      touches: [],
      changedTouches: [touchAt([150, 210])],
    });

    expect(drag.start).toHaveBeenCalledOnce();
    expect(drag.end.mock.calls[0][0]).toBe(120);
  });

  it.each<[string, Point, ...Point[]]>([
    ["starts in the OS edge gutter", [23, 300], [200, 300]],
    ["starts beyond the left third", [131, 300], [300, 300]],
    ["barely moves, as a tap", [40, 300], [45, 300]],
    ["scrolls vertically first", [40, 300], [42, 250], [160, 240]],
    ["is mostly diagonal", [40, 300], [120, 240]],
    ["moves leftward", [100, 300], [40, 300]],
  ])("does not drag for a touch that %s", (_name, from, ...moves) => {
    renderSurface(
      <SwipeSurface>
        <p data-testid="target">message</p>
      </SwipeSurface>,
    );

    swipe(screen.getByTestId("target"), from, ...moves);

    expect(drag.start).not.toHaveBeenCalled();
    expect(drag.end).not.toHaveBeenCalled();
  });

  it("does not drag while disabled", () => {
    renderSurface(
      <SwipeSurface enabled={false}>
        <p data-testid="target">message</p>
      </SwipeSurface>,
    );

    swipe(screen.getByTestId("target"), [40, 300], [200, 300]);

    expect(drag.start).not.toHaveBeenCalled();
  });

  it("cancels the drag when a second finger joins", () => {
    renderSurface(
      <SwipeSurface>
        <p data-testid="target">message</p>
      </SwipeSurface>,
    );
    const target = screen.getByTestId("target");

    fireEvent.touchStart(target, { touches: [touchAt([40, 300])] });
    fireEvent.touchMove(target, { touches: [touchAt([70, 300])] });
    fireEvent.touchMove(target, {
      touches: [touchAt([90, 300]), touchAt([200, 100], 1)],
    });
    fireEvent.touchEnd(target, {
      touches: [],
      changedTouches: [touchAt([200, 300])],
    });

    expect(drag.start).toHaveBeenCalledOnce();
    expect(drag.cancel).toHaveBeenCalledOnce();
    expect(drag.end).not.toHaveBeenCalled();
  });

  it("cancels the drag when the browser cancels the touch", () => {
    renderSurface(
      <SwipeSurface>
        <p data-testid="target">message</p>
      </SwipeSurface>,
    );
    const target = screen.getByTestId("target");

    fireEvent.touchStart(target, { touches: [touchAt([40, 300])] });
    fireEvent.touchMove(target, { touches: [touchAt([120, 300])] });
    fireEvent.touchCancel(target);

    expect(drag.cancel).toHaveBeenCalledOnce();
    expect(drag.end).not.toHaveBeenCalled();
  });

  it.each<[string, () => ReactNode]>([
    ["a text input", () => <input data-testid="target" aria-label="Name" />],
    ["a textarea", () => <textarea data-testid="target" aria-label="Notes" />],
    [
      "a contenteditable composer",
      () => (
        <div contentEditable suppressContentEditableWarning>
          <span data-testid="target">draft</span>
        </div>
      ),
    ],
    [
      "a horizontal scroller",
      () => (
        <div data-testid="scroller">
          <code data-testid="target">long line</code>
        </div>
      ),
    ],
    ["portaled content", () => <PortaledTarget />],
  ])("leaves touches on %s to their native behaviour", (_name, content) => {
    renderSurface(<SwipeSurface>{content()}</SwipeSurface>);
    const scroller = screen.queryByTestId("scroller");
    if (scroller) makeScrollable(scroller, true);

    swipe(screen.getByTestId("target"), [40, 300], [200, 300]);

    expect(drag.start).not.toHaveBeenCalled();
  });
});
