import React from "react";
import { useTranslation } from "react-i18next";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { useCanvasExtensionsRuntime } from "#/components/features/canvas-extensions/canvas-extensions-runtime";
import { useCanvasExtensionMount } from "#/components/features/canvas-extensions/use-canvas-extension-mount";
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
  const panel = conversationPanels.find((candidate) => candidate.tab === tab);
  const mount = React.useMemo(
    () =>
      panel
        ? (container: HTMLElement) => panel.mount({ container, conversationId })
        : null,
    [conversationId, panel],
  );
  const { containerRef, failed, failureMessage } =
    useCanvasExtensionMount(mount);

  if (activating && !panel) {
    return (
      <div className="flex h-full items-center justify-center">
        <LoadingSpinner size="large" />
      </div>
    );
  }

  const extensionName = tab.split(":")[1];
  const mountError = failed
    ? (failureMessage ?? t(I18nKey.SETTINGS$APPS_PANEL_FAILED))
    : undefined;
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
