import { useCallback, useRef } from "react";
import { useTranslation } from "react-i18next";
import { Navigate, useBlocker } from "react-router";
import { AgentProfilesLocalView } from "#/components/features/settings/agent-profiles";
import { isSameAgentEditor } from "#/components/features/settings/agent-profiles/agent-editor-url";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { PhoneFullDialogContext } from "#/components/shared/modals/phone-full-dialog-context";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import { I18nKey } from "#/i18n/declaration";
import { settingsLikeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";

export default function AgentsRoute() {
  const { t } = useTranslation("openhands");
  const agentProfilesAvailable = useUnifiedAgentProfilesAvailability();
  // A ref, because the editor clears it and then navigates in one go.
  const hasUnsavedChangesRef = useRef(false);
  const handleUnsavedChange = useCallback((hasUnsavedChanges: boolean) => {
    hasUnsavedChangesRef.current = hasUnsavedChanges;
  }, []);
  // Covers every way out inside the app: Back, a sidebar link, browser history.
  const blocker = useBlocker(
    ({ currentLocation, nextLocation }) =>
      hasUnsavedChangesRef.current &&
      (currentLocation.pathname !== nextLocation.pathname ||
        !isSameAgentEditor(currentLocation.search, nextLocation.search)),
  );
  if (!agentProfilesAvailable) return <Navigate to="/settings" replace />;

  return (
    <main
      data-testid="agents-page"
      className={`${settingsLikeMainScrollClassName} h-full`}
    >
      <div className="mx-auto flex w-full min-w-0 max-w-200 flex-col gap-6">
        <AgentProfilesLocalView onUnsavedChange={handleUnsavedChange} />
      </div>
      {blocker.state === "blocked" ? (
        <PhoneFullDialogContext.Provider value>
          <ConfirmationModal
            text={t(I18nKey.AUTOMATIONS$DETAIL$KV_DISCARD_PROMPT)}
            confirmText={t(I18nKey.AUTOMATIONS$DETAIL$KV_DISCARD)}
            isDestructive
            onConfirm={() => blocker.proceed()}
            onCancel={() => blocker.reset()}
          />
        </PhoneFullDialogContext.Provider>
      ) : null}
    </main>
  );
}
