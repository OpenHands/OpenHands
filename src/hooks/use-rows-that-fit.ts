import { useLayoutEffect, useRef, useState } from "react";

interface UseRowsThatFitOptions {
  rowSelector: string;
  headerSelector?: string;
}

/**
 * How many rows fit the container's box, so a row is never cut off.
 * Returns null until measured (and in test DOMs that have no layout),
 * which shows every row.
 */
export function useRowsThatFit(
  rowCount: number,
  options: UseRowsThatFitOptions = {
    headerSelector: "thead",
    rowSelector: "tbody tr",
  },
) {
  const boxRef = useRef<HTMLDivElement>(null);
  // Kept across renders: when no row fits there is no row left to measure.
  const rowHeightRef = useRef(0);
  const [fit, setFit] = useState<number | null>(null);
  const { headerSelector, rowSelector } = options;

  useLayoutEffect(() => {
    const box = boxRef.current;
    if (!box || typeof ResizeObserver === "undefined") return undefined;
    const measure = () => {
      const head = headerSelector
        ? (box.querySelector(headerSelector)?.getBoundingClientRect().height ??
          0)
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
          Math.floor((box.clientHeight - head) / rowHeightRef.current),
        ),
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    return () => observer.disconnect();
  }, [rowCount, headerSelector, rowSelector]);

  return { boxRef, fit };
}
