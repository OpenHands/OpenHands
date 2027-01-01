import { useLayoutEffect, useRef, useState } from "react";

export interface UseRowsThatFitOptions {
  /** Selector for one body row inside the measured box (e.g. `"tbody tr"` or `"li"`). */
  rowSelector: string;
  /** Optional header element inside the box whose height is subtracted before dividing. */
  headerSelector?: string;
  /** Disable measurement when the current card size does not render the list (e.g. `"small"`). */
  enabled?: boolean;
}

/**
 * How many body rows fit a card's scroll-free list box so no row is clipped
 * mid-line. Returns `null` until measured (and in test DOMs with no layout),
 * which renders every available row.
 */
export function useRowsThatFit(
  rowCount: number,
  { rowSelector, headerSelector, enabled = true }: UseRowsThatFitOptions,
) {
  const boxRef = useRef<HTMLDivElement>(null);
  // Kept across renders: when no row fits there is no row left to measure.
  const rowHeightRef = useRef(0);
  const [fit, setFit] = useState<number | null>(null);

  useLayoutEffect(() => {
    const box = boxRef.current;
    if (!enabled || !box || typeof ResizeObserver === "undefined") {
      return undefined;
    }
    const measure = () => {
      const head = headerSelector
        ? box.querySelector(headerSelector)?.getBoundingClientRect().height
        : 0;
      const row = box
        .querySelector(rowSelector)
        ?.getBoundingClientRect().height;
      if (row) rowHeightRef.current = row;
      if ((headerSelector && !head) || !rowHeightRef.current) {
        setFit(null);
        return;
      }
      setFit(
        Math.max(
          0,
          Math.floor((box.clientHeight - (head ?? 0)) / rowHeightRef.current),
        ),
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    return () => observer.disconnect();
  }, [rowCount, rowSelector, headerSelector, enabled]);

  return { boxRef, fit: enabled ? fit : null };
}
