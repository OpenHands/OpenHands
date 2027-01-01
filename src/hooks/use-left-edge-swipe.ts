import {
  useRef,
  type TouchEvent as ReactTouchEvent,
  type TouchList as ReactTouchList,
} from "react";

/** The outer strip belongs to OS back gestures (iOS Safari, Android). */
const EDGE_SWIPE_SYSTEM_GUTTER_PX = 24;
/** A swipe must begin within this fraction of the element's width. */
const EDGE_SWIPE_START_ZONE_FRACTION = 1 / 3;
/** Rightward travel before the touch counts as a drag rather than a tap. */
const EDGE_SWIPE_DRAG_START_PX = 10;
/** Vertical travel tolerated before the touch is treated as a scroll. */
const EDGE_SWIPE_VERTICAL_SLOP_PX = 10;
/** Horizontal travel must exceed vertical travel by this factor. */
const EDGE_SWIPE_HORIZONTAL_RATIO = 1.5;
/** Release speed is measured over the touch's last moves within this time. */
const EDGE_SWIPE_VELOCITY_WINDOW_MS = 100;

const TEXT_ENTRY_SELECTOR =
  "input, textarea, select, [contenteditable]:not([contenteditable='false'])";
const HORIZONTAL_SCROLL_OVERFLOW = new Set(["auto", "scroll", "overlay"]);

interface Sample {
  x: number;
  time: number;
}

interface SwipeStart {
  identifier: number;
  x: number;
  y: number;
  dragging: boolean;
  samples: Sample[];
}

/** A drag from the edge: rightward travel in px, release speed in px/ms. */
export interface LeftEdgeSwipeDrag {
  start: () => void;
  move: (offset: number) => void;
  end: (offset: number, velocity: number) => void;
  cancel: () => void;
}

interface UseLeftEdgeSwipeOptions {
  enabled: boolean;
  drag: LeftEdgeSwipeDrag;
}

export interface LeftEdgeSwipeHandlers {
  onTouchStart: (event: ReactTouchEvent<HTMLElement>) => void;
  onTouchMove: (event: ReactTouchEvent<HTMLElement>) => void;
  onTouchEnd: (event: ReactTouchEvent<HTMLElement>) => void;
  onTouchCancel: () => void;
}

function findTouch(list: ReactTouchList, identifier: number) {
  for (let index = 0; index < list.length; index += 1) {
    const touch = list[index];
    if (touch.identifier === identifier) return touch;
  }
  return null;
}

/** Whether a touch starting at `target` belongs to a horizontal scroller. */
function isInHorizontalScroller(target: Element, boundary: Element) {
  for (
    let element: Element | null = target;
    element && element !== boundary;
    element = element.parentElement
  ) {
    if (
      element.scrollWidth > element.clientWidth &&
      HORIZONTAL_SCROLL_OVERFLOW.has(window.getComputedStyle(element).overflowX)
    ) {
      return true;
    }
  }
  return false;
}

function isRightwardDrag(deltaX: number, deltaY: number) {
  return (
    deltaX >= EDGE_SWIPE_DRAG_START_PX &&
    deltaX >= Math.abs(deltaY) * EDGE_SWIPE_HORIZONTAL_RATIO
  );
}

/** Speed over the recent samples, in px/ms; zero for a single sample. */
function releaseVelocity(samples: Sample[]) {
  const last = samples.at(-1);
  if (!last) return 0;
  const first =
    samples.find(
      (sample) => last.time - sample.time <= EDGE_SWIPE_VELOCITY_WINDOW_MS,
    ) ?? last;
  const elapsed = last.time - first.time;
  return elapsed > 0 ? (last.x - first.x) / elapsed : 0;
}

/**
 * Touch handlers that report a deliberate rightward drag that starts in the
 * element's left third, clear of the outer strip the OS uses for its back
 * gesture, so the caller can follow the finger and settle on release.
 * Vertical scrolls, diagonal swipes, multi-touch, text-entry controls and
 * horizontal scrollers keep their native behaviour. Spread the result onto
 * the element that owns the edge.
 */
export function useLeftEdgeSwipe({
  enabled,
  drag,
}: UseLeftEdgeSwipeOptions): LeftEdgeSwipeHandlers {
  const startRef = useRef<SwipeStart | null>(null);

  const cancel = () => {
    if (startRef.current?.dragging) drag.cancel();
    startRef.current = null;
  };

  const onTouchStart = (event: ReactTouchEvent<HTMLElement>) => {
    cancel();
    if (!enabled || event.touches.length !== 1) return;

    const container = event.currentTarget;
    const { target } = event;
    // Touches from portaled content bubble through React but sit elsewhere.
    if (!(target instanceof Element) || !container.contains(target)) return;

    const touch = event.touches[0];
    const bounds = container.getBoundingClientRect();
    const startOffset = touch.clientX - bounds.left;
    if (
      startOffset < EDGE_SWIPE_SYSTEM_GUTTER_PX ||
      startOffset > bounds.width * EDGE_SWIPE_START_ZONE_FRACTION
    ) {
      return;
    }
    if (
      target.closest(TEXT_ENTRY_SELECTOR) ||
      isInHorizontalScroller(target, container)
    ) {
      return;
    }

    startRef.current = {
      identifier: touch.identifier,
      x: touch.clientX,
      y: touch.clientY,
      dragging: false,
      samples: [{ x: touch.clientX, time: event.timeStamp }],
    };
  };

  /** Follows the touch to `x, y`; false once it stops being an edge drag. */
  const follow = (x: number, y: number, time: number) => {
    const start = startRef.current;
    if (!start) return false;
    const deltaX = x - start.x;
    const deltaY = y - start.y;
    if (!start.dragging) {
      if (
        Math.abs(deltaY) > EDGE_SWIPE_VERTICAL_SLOP_PX &&
        Math.abs(deltaY) >= Math.abs(deltaX)
      ) {
        // The browser is scrolling; leave the rest of this touch alone.
        startRef.current = null;
        return false;
      }
      if (!isRightwardDrag(deltaX, deltaY)) return true;
      start.dragging = true;
      drag.start();
    }
    start.samples = [...start.samples, { x, time }].filter(
      (sample) => time - sample.time <= EDGE_SWIPE_VELOCITY_WINDOW_MS,
    );
    drag.move(Math.max(0, deltaX));
    return true;
  };

  const onTouchMove = (event: ReactTouchEvent<HTMLElement>) => {
    const start = startRef.current;
    if (!start) return;

    const touch =
      event.touches.length === 1
        ? findTouch(event.touches, start.identifier)
        : null;
    if (!touch) {
      cancel();
      return;
    }
    follow(touch.clientX, touch.clientY, event.timeStamp);
  };

  const onTouchEnd = (event: ReactTouchEvent<HTMLElement>) => {
    const start = startRef.current;
    if (!start) return;

    const touch = findTouch(event.changedTouches, start.identifier);
    // A browser may coalesce the whole swipe into its release.
    if (!touch || !follow(touch.clientX, touch.clientY, event.timeStamp)) {
      cancel();
      return;
    }
    startRef.current = null;
    if (!start.dragging) return;
    drag.end(
      Math.max(0, touch.clientX - start.x),
      releaseVelocity(start.samples),
    );
  };

  return { onTouchStart, onTouchMove, onTouchEnd, onTouchCancel: cancel };
}
