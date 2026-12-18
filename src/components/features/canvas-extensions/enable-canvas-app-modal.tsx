import CanvasExtensionsService, {
  type CanvasAppBackendStatus,
} from "#/api/canvas-extensions-service";
import { ProfileScopeList } from "#/components/features/settings/agent-profiles/profile-scope-list";
import { useSearchSecrets } from "#/hooks/query/use-get-secrets";
import React from "react";
import { buildAgentCanvasPath } from "#/utils/base-path";
import { useTranslation } from "react-i18next";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { I18nKey } from "#/i18n/declaration";
import type { InstalledCanvasExtensionInfo } from "#/types/canvas-extension";
import { useSetCanvasExtensionEnabled } from "#/hooks/mutation/use-manage-canvas-extensions";

export function EnableCanvasAppModal({
  extension,
  onClose,
}: {
  extension: InstalledCanvasExtensionInfo;
  onClose: () => void;
}) {
  const { t } = useTranslation("openhands");
  const { backend } = useActiveBackend();
  const [approval, setApproval] = React.useState<CanvasAppBackendStatus | null>(
    null,
  );
  const [selectedSecrets, setSelectedSecrets] = React.useState<string[]>([]);
  const [approvalError, setApprovalError] = React.useState(false);
  const needsBackend = !!extension.manifest?.backend;
  const catalog = useSearchSecrets({ enabled: needsBackend });
  React.useEffect(() => {
    let active = true;
    setApproval(null);
    setSelectedSecrets([]);
    setApprovalError(false);
    if (needsBackend) {
      CanvasExtensionsService.backendStatus(extension.name, backend)
        .then((status) => {
          if (active) {
            setApproval(status);
            setSelectedSecrets(
              status.secret_grant_revision === status.revision
                ? (status.secret_refs ?? [])
                : [],
            );
          }
        })
        .catch(() => {
          if (active) setApprovalError(true);
        });
    }
    return () => {
      active = false;
    };
  }, [extension.name, needsBackend, backend]);
  const requiredSecrets = extension.manifest?.backend?.secret_refs ?? [];
  const missingSecrets = requiredSecrets.filter(
    (name) => !catalog.data.some((secret) => secret.name === name),
  );
  const consentReady =
    !needsBackend ||
    (!!approval?.revision &&
      !approvalError &&
      !catalog.isError &&
      missingSecrets.length === 0 &&
      requiredSecrets.every((name) => selectedSecrets.includes(name)));

  const setEnabled = useSetCanvasExtensionEnabled();
  const isBusy = setEnabled.isPending;
  const confirmAction = () => {
    if (!consentReady) return;
    setEnabled.mutate(
      {
        name: extension.name,
        enabled: true,
        backend,
        consent: approval?.revision
          ? {
              revision: approval.revision,
              secret_refs: selectedSecrets,
            }
          : undefined,
      },
      { onSuccess: onClose },
    );
  };
  return (
    <ConfirmationModal
      text={t(I18nKey.SETTINGS$APPS_ENABLE_CONFIRM)}
      onCancel={onClose}
      onConfirm={confirmAction}
      confirmText={t(I18nKey.SETTINGS$APPS_ENABLE_ACTION)}
      isConfirming={isBusy}
      confirmDisabled={!consentReady}
    >
      {needsBackend && (
        <>
          <p>{t(I18nKey.SETTINGS$APPS_BACKEND_WARNING)}</p>
          <ProfileScopeList
            testId="app-secret"
            items={requiredSecrets.map((name) => ({
              name,
              description: catalog.data.find((secret) => secret.name === name)
                ?.description,
            }))}
            selected={selectedSecrets}
            isDisabled={
              isBusy ||
              !approval ||
              catalog.isLoading ||
              missingSecrets.length > 0
            }
            onToggle={(name, checked) =>
              setSelectedSecrets((previous) =>
                checked
                  ? [...previous, name]
                  : previous.filter((entry) => entry !== name),
              )
            }
          />
          {missingSecrets.length > 0 && (
            <p role="alert">
              {t(I18nKey.SETTINGS$APPS_BACKEND_SECRETS, {
                names: missingSecrets.join(", "),
              })}{" "}
              —{" "}
              <a href={buildAgentCanvasPath("/settings/secrets")}>
                {t(I18nKey.COMMAND_MENU$SECRETS_SETTINGS_TITLE)}
              </a>
            </p>
          )}
          {(approvalError || catalog.isError || setEnabled.isError) && (
            <p role="alert">
              {setEnabled.error instanceof Error
                ? setEnabled.error.message
                : t(I18nKey.SETTINGS$APPS_BACKEND_ERROR)}
            </p>
          )}
        </>
      )}
    </ConfirmationModal>
  );
}
