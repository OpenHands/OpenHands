import { useMemo } from "react";
import { Info } from "lucide-react";
import { useTranslation } from "react-i18next";
import { useNavigation } from "#/context/navigation-context";
import { useCanManageOrgProfiles } from "#/hooks/use-can-manage-org-profiles";
import { I18nKey } from "#/i18n/declaration";
import { Typography } from "#/ui/typography";
import {
  agentEditorPath,
  readAgentEditorTarget,
  readOpenSections,
  type AgentEditorTarget,
} from "./agent-editor-url";
import { AgentProfileEditor } from "./agent-profile-editor";
import { AgentProfilesManager } from "./agent-profiles-manager";
import { ProviderConnectionsSection } from "./provider-connections-section";

/**
 * The user's agent profiles: the list, or the editor for the one named in the
 * URL. The URL is the only record of which is open, so a reload, a shared link
 * and the browser's Back button all land in the right place.
 */
export function AgentProfilesLocalView({
  onUnsavedChange,
}: {
  /** Told whether leaving the editor now would lose edits. */
  onUnsavedChange?: (hasUnsavedChanges: boolean) => void;
}) {
  const { t } = useTranslation("openhands");
  const { currentPath, currentSearch, navigate } = useNavigation();
  const canManage = useCanManageOrgProfiles();
  const target = useMemo(
    () => readAgentEditorTarget(currentSearch),
    [currentSearch],
  );
  const openEditor = (next: AgentEditorTarget) =>
    navigate(agentEditorPath(currentPath, next));

  if (target && canManage) {
    const openSections = readOpenSections(currentSearch, target);
    return (
      <AgentProfileEditor
        target={target}
        openSections={openSections}
        onOpenSectionsChange={(sections) =>
          navigate(agentEditorPath(currentPath, target, sections), {
            replace: true,
          })
        }
        onClose={() => navigate(currentPath)}
        onRenamed={(name) => {
          // Still the same agent, so this is not leaving unsaved edits behind.
          onUnsavedChange?.(false);
          navigate(
            agentEditorPath(currentPath, { mode: "edit", name }, openSections),
            { replace: true },
          );
          onUnsavedChange?.(true);
        }}
        onUnsavedChange={onUnsavedChange}
      />
    );
  }

  return (
    <div className="flex flex-col gap-6">
      <header className="space-y-1">
        <Typography.H2>{t(I18nKey.SETTINGS$NAV_AGENT)}</Typography.H2>
        <p className="text-sm leading-5 text-tertiary-light">
          {t(I18nKey.SETTINGS$PAGE_AGENT_PROFILES_SUBLINE)}
        </p>
      </header>
      <div
        role="note"
        aria-label={t(I18nKey.SETTINGS$AGENT_SETUP_MOVED_TITLE)}
        className="flex items-start gap-3 rounded-xl border border-border bg-surface-raised px-4 py-3"
      >
        <Info className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
        <div className="flex flex-col gap-1">
          <p className="text-sm font-medium text-foreground">
            {t(I18nKey.SETTINGS$AGENT_SETUP_MOVED_TITLE)}
          </p>
          <p className="text-sm leading-5 text-text-secondary">
            {t(I18nKey.SETTINGS$AGENT_SETUP_MOVED_MESSAGE)}
          </p>
        </div>
      </div>
      <AgentProfilesManager
        onAddProfile={() => openEditor({ mode: "create" })}
        onEditProfile={({ name }) => openEditor({ mode: "edit", name })}
      />
      <ProviderConnectionsSection />
    </div>
  );
}
