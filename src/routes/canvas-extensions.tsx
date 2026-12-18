import { EnableCanvasAppModal } from "#/components/features/canvas-extensions/enable-canvas-app-modal";
import React from "react";
import { useTranslation } from "react-i18next";
import { ExternalLink } from "lucide-react";
import {
  ExtensionsNavigation,
  ExtensionsCompactNavigation,
} from "#/components/features/skills/extensions-navigation";
import { AddCanvasExtensionModal } from "#/components/features/canvas-extensions/add-canvas-extension-modal";
import { CanvasExtensionCard } from "#/components/features/canvas-extensions/canvas-extension-card";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import {
  CanvasExtensionsUnsupportedError,
  isCanvasExtensionsUnsupportedError,
} from "#/api/canvas-extensions-service";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  useCanvasExtensions,
  useCanvasExtensionsSupported,
} from "#/hooks/query/use-canvas-extensions";
import { useCanManageCanvasApps } from "#/hooks/use-can-manage-canvas-apps";
import {
  useRefreshCanvasExtension,
  useSetCanvasExtensionEnabled,
  useUninstallCanvasExtension,
} from "#/hooks/mutation/use-manage-canvas-extensions";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import {
  extensionModuleCardGridClassName,
  extensionModuleCardGridContainerClassName,
  extensionModuleEmptyStateClassName,
} from "#/utils/extension-module-card-classes";
import type { InstalledCanvasExtensionInfo } from "#/types/canvas-extension";

type PendingAction =
  | { type: "enable"; extension: InstalledCanvasExtensionInfo }
  | { type: "uninstall"; extension: InstalledCanvasExtensionInfo };

const CANVAS_EXTENSIONS_DOCS_URL =
  "https://docs.openhands.dev/openhands/usage/agent-canvas/canvas-extensions";

// @spec WN-001 — Apps trust notice uses theme-aware warning feedback
export default function CanvasExtensionsScreen() {
  const { t } = useTranslation("openhands");
  const { backend } = useActiveBackend();
  const [showAddModal, setShowAddModal] = React.useState(false);
  const [pendingAction, setPendingAction] =
    React.useState<PendingAction | null>(null);
  const query = useCanvasExtensions();
  React.useEffect(() => {
    setPendingAction(null);
  }, [backend.id, backend.connectionRevision]);
  const setEnabled = useSetCanvasExtensionEnabled();
  React.useEffect(() => {
    const refresh = () => {
      void query.refetch();
    };
    window.addEventListener("canvas-app-revoked", refresh);
    return () => window.removeEventListener("canvas-app-revoked", refresh);
  }, [query.refetch]);
  const uninstall = useUninstallCanvasExtension();
  const refresh = useRefreshCanvasExtension();

  const support = useCanvasExtensionsSupported();
  const canManage = useCanManageCanvasApps();
  const unsupported =
    !support.isLoading &&
    (!support.isSupported || isCanvasExtensionsUnsupportedError(query.error));
  const isBusy =
    setEnabled.isPending || uninstall.isPending || refresh.isPending;

  return (
    <div
      data-testid="canvas-extensions-screen"
      className="flex h-full gap-4 md:gap-6 md:pl-8 lg:gap-10 lg:pl-10"
    >
      <ExtensionsNavigation />
      <main className={cn(settingsLikeMainScrollClassName, "h-full")}>
        <div className="mx-auto flex w-full min-w-0 max-w-200 flex-col gap-6">
          <ExtensionsCompactNavigation />
          <div className="flex min-w-0 items-start justify-between gap-4">
            <div className="min-w-0 space-y-1">
              <h2 className="text-xl font-semibold leading-6 text-foreground">
                {t(I18nKey.SETTINGS$APPS_PAGE_TITLE)}
              </h2>
              <p className="max-w-2xl text-sm text-tertiary-light">
                {t(I18nKey.SETTINGS$APPS_PAGE_DESCRIPTION)}
              </p>
              <a
                href={CANVAS_EXTENSIONS_DOCS_URL}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-sm text-link hover:underline"
              >
                {t(I18nKey.SETTINGS$APPS_BUILD_LINK)}
                <ExternalLink className="size-3.5" aria-hidden />
              </a>
            </div>
            {canManage && (
              <BrandButton
                type="button"
                variant="secondary"
                testId="canvas-extensions-add-button"
                isDisabled={
                  !support.isSupported || unsupported || query.isLoading
                }
                className="flex-shrink-0 whitespace-nowrap"
                onClick={() => setShowAddModal(true)}
              >
                {t(I18nKey.SETTINGS$APPS_ADD_BUTTON)}
              </BrandButton>
            )}
          </div>

          <div className="rounded-xl border border-warning/40 bg-warning-soft px-4 py-3 text-sm text-warning-soft-foreground dark:border-warning/30 dark:bg-warning/5 dark:text-feedback-warning">
            {t(I18nKey.SETTINGS$APPS_TRUST_NOTICE)}
          </div>

          <h3 className="text-base font-semibold text-foreground">
            {t(I18nKey.SETTINGS$APPS_INSTALLED)}
          </h3>

          {unsupported ? (
            <div className={extensionModuleEmptyStateClassName}>
              <h3 className="text-sm font-semibold text-contrast">
                {t(I18nKey.SETUP$UNAVAILABLE_TITLE)}
              </h3>
              <p className="mt-2 text-sm text-tertiary-light">
                {isCanvasExtensionsUnsupportedError(query.error)
                  ? query.error.message
                  : query.data === null
                    ? t(I18nKey.SETTINGS$APPS_ORG_NOT_ENABLED)
                    : backend.kind === "cloud"
                      ? new CanvasExtensionsUnsupportedError("cloud-backend")
                          .message
                      : new CanvasExtensionsUnsupportedError("no-backend")
                          .message}
              </p>
            </div>
          ) : support.isLoading || query.isLoading ? (
            <div className="flex flex-col gap-4">
              {[1, 2].map((index) => (
                <div
                  key={index}
                  className="h-40 animate-pulse rounded-xl bg-base-secondary"
                />
              ))}
            </div>
          ) : query.isError ? (
            <div className={extensionModuleEmptyStateClassName}>
              <p className="text-sm text-tertiary-light">
                {query.error instanceof Error
                  ? query.error.message
                  : t(I18nKey.ERROR$GENERIC)}
              </p>
              <BrandButton
                type="button"
                variant="secondary"
                className="mt-4"
                onClick={() => void query.refetch()}
              >
                {t(I18nKey.AUTOMATIONS$ERROR_RETRY)}
              </BrandButton>
            </div>
          ) : query.data?.length ? (
            <div className={extensionModuleCardGridContainerClassName}>
              <div className={extensionModuleCardGridClassName}>
                {query.data.map((extension) => (
                  <CanvasExtensionCard
                    key={`${backend.id}:${backend.connectionRevision}:${extension.name}`}
                    extension={extension}
                    isBusy={isBusy}
                    onToggle={() => {
                      if (extension.enabled) {
                        setEnabled.mutate({
                          name: extension.name,
                          enabled: false,
                          backend,
                        });
                      } else {
                        setPendingAction({ type: "enable", extension });
                      }
                    }}
                    onRefresh={
                      backend.kind === "cloud"
                        ? undefined
                        : () => refresh.mutate(extension)
                    }
                    onUninstall={
                      canManage
                        ? () =>
                            setPendingAction({ type: "uninstall", extension })
                        : undefined
                    }
                  />
                ))}
              </div>
            </div>
          ) : (
            <div className={extensionModuleEmptyStateClassName}>
              <p className="text-sm text-tertiary-light">
                {t(I18nKey.SETTINGS$APPS_EMPTY)}
              </p>
            </div>
          )}
        </div>
      </main>

      {showAddModal ? (
        <AddCanvasExtensionModal onClose={() => setShowAddModal(false)} />
      ) : null}
      {pendingAction?.type === "enable" ? (
        <EnableCanvasAppModal
          extension={pendingAction.extension}
          onClose={() => setPendingAction(null)}
        />
      ) : pendingAction ? (
        <ConfirmationModal
          text={t(I18nKey.SETTINGS$APPS_UNINSTALL_CONFIRM, {
            name:
              pendingAction.extension.manifest?.display_name ||
              pendingAction.extension.name,
          })}
          onCancel={() => setPendingAction(null)}
          onConfirm={() =>
            uninstall.mutate(pendingAction.extension.name, {
              onSuccess: () => setPendingAction(null),
            })
          }
          isConfirming={isBusy}
        />
      ) : null}
    </div>
  );
}
