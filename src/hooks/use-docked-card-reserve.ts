import { useEffect, useLayoutEffect, useState } from "react";

const useIsomorphicLayoutEffect =
  typeof window !== "undefined" ? useLayoutEffect : useEffect;

/**
 * Measures a card docked over the foot of a scrolling setup form, so the form
 * can reserve at least that much room below its last field.
 *
 * Put `dockRef` on the dock and set `--automation-setup-dock-height` to
 * `dockHeight` on an element that contains the scrolling form. The form's
 * `automation-setup-dock-reserve` padding (tailwind.css) then grows with the
 * card, for example when the card stacks its button at phone width.
 */
export function useDockedCardReserve() {
  const [dock, setDock] = useState<HTMLElement | null>(null);
  const [height, setHeight] = useState<number | null>(null);

  useIsomorphicLayoutEffect(() => {
    if (!dock) {
      setHeight(null);
      return undefined;
    }

    const update = () => setHeight(dock.offsetHeight);
    update();

    if (typeof ResizeObserver === "undefined") {
      return undefined;
    }

    const observer = new ResizeObserver(update);
    observer.observe(dock);
    return () => observer.disconnect();
  }, [dock]);

  return {
    dockRef: setDock,
    dockHeight: height === null ? undefined : `${height}px`,
  };
}
