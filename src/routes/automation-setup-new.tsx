import { useEffect, useState } from "react";
import { AppearancePortal } from "#/components/shared/appearance-portal";
import { useTranslation } from "react-i18next";
import { useSearchParams } from "react-router";
import AutomationService from "#/api/automation-service/automation-service.api";
import {
  PENDING_AUTOMATION_SETUP_ID,
  getAutomationFormSession,
  initializeAutomationFormSession,
  subscribeAutomationFormSession,
} from "#/api/automation-form-session";
import type { AutomationSetupDraft } from "#/api/automation-setup-types";
import { setupDraftFromServerDraft } from "#/components/features/automations/setup/automation-setup-draft-service";
import { AutomationSetupPanel } from "#/components/features/automations/setup/automation-setup-panel";
import { InteractiveChatBox } from "#/components/features/chat/interactive-chat-box";
import { ComposerDockedProvider } from "#/contexts/composer-docked-context";
import { useStartAutomationSetup } from "#/hooks/use-start-automation-setup";
import { I18nKey } from "#/i18n/declaration";
import {
  automationDetailPath,
  automationListPath,
} from "#/manifests/automation-interface";
import { AutomationPageHeader } from "#/components/features/automations/automation-page-header";
import { factoryPath, withFactoryContext } from "#/constants/factories";
import { useFactoryContext } from "#/hooks/use-factory-context";
import { buildAutomationDraftTags } from "#/utils/automation-draft-tags";
import { setupDraftFromAutomation } from "#/utils/automation-edit-draft";
import { displayErrorToast } from "#/utils/custom-toast-handlers";

const BLANK_DRAFT: AutomationSetupDraft = { prompt: "", kind: "prompt" };

/**
 * New automation form before any conversation exists.
 *
 * The agent drawer stays hidden. Sending the docked prompt is what creates
 * the conversation and reveals the agent.
 */
export default function AutomationSetupNew() {
  const { t } = useTranslation("openhands");
  const [searchParams] = useSearchParams();
  const factoryContext = useFactoryContext();
  const automationId = searchParams.get("automationId")?.trim() ?? "";
  const draftId = searchParams.get("draftId")?.trim() ?? "";
  const { startConversationFromPrompt, isPending } = useStartAutomationSetup();
  const [toolbarElement, setToolbarElement] = useState<HTMLDivElement | null>(
    null,
  );
  const [composerTarget, setComposerTarget] = useState<HTMLDivElement | null>(
    null,
  );
  const [draft, setDraft] = useState<AutomationSetupDraft | null>(() => {
    const existing = getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID);
    return existing ?? (automationId || draftId ? null : BLANK_DRAFT);
  });

  useEffect(
    () =>
      subscribeAutomationFormSession(PENDING_AUTOMATION_SETUP_ID, (next) => {
        // The panel clears the session when it unmounts, so a cleared session
        // must not drop the draft: that would unmount the panel and leave the
        // page on the loading state, since nothing loads the draft again.
        if (next) setDraft(next);
      }),
    [],
  );

  useEffect(() => {
    const existing = getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID);
    if (existing) {
      setDraft(existing);
      return undefined;
    }

    let cancelled = false;
    const loadDraft = async () => {
      try {
        if (automationId) {
          const automation =
            await AutomationService.getAutomation(automationId);
          const next = setupDraftFromAutomation(automation);
          initializeAutomationFormSession(PENDING_AUTOMATION_SETUP_ID, next);
          if (!cancelled) setDraft(next);
          return;
        }
        if (draftId) {
          const savedDraft = await AutomationService.getServerDraft(draftId);
          const next = setupDraftFromServerDraft(savedDraft);
          initializeAutomationFormSession(PENDING_AUTOMATION_SETUP_ID, next);
          if (!cancelled) setDraft(next);
          return;
        }
        if (!cancelled) setDraft(BLANK_DRAFT);
      } catch (error) {
        if (!cancelled) {
          displayErrorToast(error instanceof Error ? error.message : null);
          setDraft(BLANK_DRAFT);
        }
      }
    };

    void loadDraft();
    return () => {
      cancelled = true;
    };
  }, [automationId, draftId]);

  const closeFactoryId = draft?.factoryId ?? factoryContext;
  const closePath = closeFactoryId
    ? factoryPath(closeFactoryId)
    : automationListPath();
  const title = draft?.form?.name?.trim() || t(I18nKey.AUTOMATION_SETUP$TITLE);
  const conversationTags = draft?.serverDraftId
    ? buildAutomationDraftTags(
        null,
        draft.serverDraftId,
        draft.materializedAutomationId,
      )
    : null;

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden bg-canvas-base">
      <AutomationPageHeader
        testId="automation-setup-topbar"
        title={title}
        backTo={
          automationId
            ? withFactoryContext(
                automationDetailPath(automationId),
                factoryContext,
              )
            : closePath
        }
        actionsRef={setToolbarElement}
      />
      <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        {draft ? (
          <AutomationSetupPanel
            draft={draft}
            conversationId={PENDING_AUTOMATION_SETUP_ID}
            conversationTags={conversationTags}
            toolbarPortal={toolbarElement}
            showInlineHeader={false}
            reserveComposerSpace
            onAskAgent={startConversationFromPrompt}
          />
        ) : (
          <div
            role="status"
            className="flex flex-1 items-center justify-center text-sm text-muted"
          >
            {t(I18nKey.AUTOMATION_SETUP$LOADING_DRAFT)}
          </div>
        )}
        <div className="automation-setup-scroll-gutter custom-scrollbar-always pointer-events-none absolute inset-0 z-20 overflow-y-scroll px-5 [&::-webkit-scrollbar-thumb]:bg-transparent">
          <div className="automation-setup-content relative mx-auto h-full w-full min-w-0">
            <div
              ref={setComposerTarget}
              data-testid="automation-setup-docked-composer"
              className="automation-setup-composer-dock pointer-events-auto absolute inset-x-0 bottom-5 overflow-visible"
            />
          </div>
        </div>
        {composerTarget ? (
          <AppearancePortal container={composerTarget}>
            <ComposerDockedProvider enabled minimal>
              <InteractiveChatBox
                onSubmit={(content) => startConversationFromPrompt(content)}
                disabled={isPending || !draft}
                persistDraft={false}
                showGitControlBar={false}
                placeholder={t(
                  I18nKey.AUTOMATION_SETUP$DOCKED_COMPOSER_PLACEHOLDER,
                )}
              />
            </ComposerDockedProvider>
          </AppearancePortal>
        ) : null}
      </div>
    </div>
  );
}
