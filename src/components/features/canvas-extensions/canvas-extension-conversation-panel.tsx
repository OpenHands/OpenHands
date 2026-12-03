import React from "react";
import { useTranslation } from "react-i18next";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { useCanvasExtensionsRuntime } from "#/components/features/canvas-extensions/canvas-extensions-runtime";
import { I18nKey } from "#/i18n/declaration";
import type { AppConversationTab } from "#/stores/conversation-store";

interface CanvasExtensionConversationPanelProps {
  tab: AppConversationTab;
  conversationId: string;
}

/** Mounts the App panel behind `tab` into the conversation drawer. */
export function CanvasExtensionConversationPanel({
  tab,
  conversationId,
}: CanvasExtensionConversationPanelProps) {
  const { t } = useTranslation("openhands");
  const { conversationPanels, activating, errors } =
    useCanvasExtensionsRuntime();
  const containerRef = React.useRef<HTMLDivElement>(null);
  const [mountError, setMountError] = React.useState<string | null>(null);
  const panel = conversationPanels.find((candidate) => candidate.tab === tab);

  React.useEffect(() => {
    const container = containerRef.current;
    if (!container || !panel) return undefined;
    let disposed = false;
    let disposeMount: (() => void) | undefined;
    setMountError(null);
    container.replaceChildren();

    Promise.resolve()
      .then(() => panel.mount({ container, conversationId }))
      .then((dispose) => {
        if (typeof dispose !== "function") return;
        if (disposed) dispose();
        else disposeMount = dispose;
      })
      .catch((error: unknown) => {
        if (!disposed) {
          setMountError(
            error instanceof Error ? error.message : "App panel failed.",
          );
        }
      });

    return () => {
      disposed = true;
      try {
        disposeMount?.();
      } catch (error) {
        console.error("Canvas Extension panel cleanup failed", error);
      }
      container.replaceChildren();
    };
  }, [conversationId, panel]);

  if (activating && !panel) {
    return (
      <div className="flex h-full items-center justify-center">
        <LoadingSpinner size="large" />
      </div>
    );
  }

  const extensionName = tab.split(":")[1];
  const error = mountError ?? errors.get(extensionName);
  if (error || !panel) {
    return (
      <div className="flex h-full items-center justify-center p-6">
        <div className="max-w-md text-center">
          <h2 className="text-sm font-semibold text-contrast">
            {t(I18nKey.SETUP$UNAVAILABLE_TITLE)}
          </h2>
          <p className="mt-2 text-sm text-tertiary-light">
            {error || t(I18nKey.SETTINGS$APPS_PAGE_UNAVAILABLE)}
          </p>
        </div>
      </div>
    );
  }

  return (
    // Keyed so React never reuses the App's container for the notice above:
    // the App's cleanup empties it after the notice has already rendered.
    <div
      key="panel"
      ref={containerRef}
      data-testid="canvas-extension-conversation-panel"
      className="h-full min-h-0 overflow-auto"
    />
  );
}
