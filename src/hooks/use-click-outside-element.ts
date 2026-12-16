import React from "react";

/**
 * Hook to call a callback function when an element is clicked outside.
 * Pass `enabled = false` while the menu/popover is closed so closed instances
 * do not keep global `document` click listeners attached.
 *
 * @param callback The callback function to call when the element is clicked outside
 * @param ignoreOutsideClickRef Optional trigger element excluded from outside clicks
 * @param enabled Whether the document click listener is active (defaults to true)
 */
export const useClickOutsideElement = <T extends HTMLElement>(
  callback: () => void,
  ignoreOutsideClickRef?: React.RefObject<HTMLElement | null>,
  enabled = true,
) => {
  const ref = React.useRef<T>(null);
  // Hold the latest callback in a ref so the listener effect doesn't
  // re-register every render when callers pass an inline arrow function.
  const callbackRef = React.useRef(callback);
  React.useEffect(() => {
    callbackRef.current = callback;
  }, [callback]);

  React.useEffect(() => {
    if (!enabled) return undefined;

    const handleClickOutside = (event: MouseEvent) => {
      if (!ref.current) return;
      // Check the path recorded when the click was dispatched rather than
      // `contains(event.target)`: an inside element that unmounts in its own
      // click handler (a menu option closing its menu) is already detached
      // when this document listener runs, but was clicked inside.
      const path = event.composedPath();
      if (path.includes(ref.current)) return;
      const ignoredElement = ignoreOutsideClickRef?.current;
      if (ignoredElement && path.includes(ignoredElement)) return;
      callbackRef.current();
    };

    document.addEventListener("click", handleClickOutside);

    return () => document.removeEventListener("click", handleClickOutside);
  }, [ignoreOutsideClickRef, enabled]);

  return ref;
};
