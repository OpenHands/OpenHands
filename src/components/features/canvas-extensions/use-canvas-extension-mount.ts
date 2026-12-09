import React from "react";
import type { CanvasExtensionDispose } from "#/types/canvas-extension";

export type CanvasExtensionViewMount = (
  container: HTMLElement,
) => void | CanvasExtensionDispose | Promise<void | CanvasExtensionDispose>;

/**
 * Mounts `mount` into `containerRef`, cleaning up when it changes or unmounts.
 * `failed` covers only the current `mount`, so a new one renders and mounts again.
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
