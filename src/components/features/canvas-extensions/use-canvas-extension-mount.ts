import React from "react";
import type { CanvasExtensionDispose } from "#/types/canvas-extension";

export type CanvasExtensionViewMount = (
  container: HTMLElement,
) => void | CanvasExtensionDispose | Promise<void | CanvasExtensionDispose>;

/**
 * Mounts an App's page or panel into `containerRef` whenever `mount` changes,
 * and runs the App's cleanup and empties the container when it changes again
 * or the view unmounts. `failed` is true once the current `mount` threw, with
 * its message when the App threw an Error; a new `mount` clears it, so a
 * refreshed App or another route renders the container and mounts again.
 */
export function useCanvasExtensionMount(
  mount: CanvasExtensionViewMount | null,
) {
  const containerRef = React.useRef<HTMLDivElement>(null);
  const [failure, setFailure] = React.useState<{
    mount: CanvasExtensionViewMount;
    message: string | null;
  } | null>(null);

  React.useEffect(() => {
    const container = containerRef.current;
    if (!container || !mount) return undefined;
    let disposed = false;
    let disposeMount: (() => void) | undefined;
    container.replaceChildren();

    Promise.resolve()
      .then(() => mount(container))
      .then((dispose) => {
        if (typeof dispose !== "function") return;
        if (disposed) dispose();
        else disposeMount = dispose;
      })
      .catch((error: unknown) => {
        if (!disposed) {
          setFailure({
            mount,
            message: error instanceof Error ? error.message : null,
          });
        }
      });

    return () => {
      disposed = true;
      try {
        disposeMount?.();
      } catch (error) {
        console.error("Canvas Extension view cleanup failed", error);
      }
      container.replaceChildren();
    };
  }, [mount]);

  const failed = failure !== null && failure.mount === mount;
  return {
    containerRef,
    failed,
    failureMessage: failed ? failure.message : null,
  };
}
