import { useTranslation } from "react-i18next";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

interface AgentSaveBarProps {
  status: string;
  /** Why Save is unavailable. */
  problem: string | null;
  isProblemError: boolean;
  canSave: boolean;
  isSaving: boolean;
  discardLabel: string;
  onDiscard: () => void;
  onSave: () => void;
}

export function AgentSaveBar({
  status,
  problem,
  isProblemError,
  canSave,
  isSaving,
  discardLabel,
  onDiscard,
  onSave,
}: AgentSaveBarProps) {
  const { t } = useTranslation("openhands");
  return (
    // The page background hides the form scrolling past below the bar.
    <div
      data-testid="agent-save-bar"
      className="sticky -bottom-12 z-20 bg-canvas-base pb-4"
    >
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3 rounded-xl border border-border bg-surface-raised px-4 py-3 shadow-lg">
        <div
          role="status"
          data-testid="agent-profile-save-status"
          className="flex min-w-0 flex-1 basis-56 flex-col gap-0.5 text-sm"
        >
          <p className="break-words text-contrast">{status}</p>
          {problem ? (
            <p
              data-testid="agent-profile-save-problem"
              className={cn(
                "break-words",
                isProblemError ? "text-feedback-error" : "text-text-secondary",
              )}
            >
              {problem}
            </p>
          ) : null}
        </div>
        <div className="ml-auto flex gap-2">
          <BrandButton
            testId="discard-agent-changes"
            type="button"
            variant="secondary"
            onClick={onDiscard}
            isDisabled={isSaving}
          >
            {discardLabel}
          </BrandButton>
          <BrandButton
            testId="save-agent-profile-btn"
            type="button"
            variant="primary"
            onClick={onSave}
            isDisabled={!canSave || isSaving}
            aria-busy={isSaving}
          >
            {isSaving ? t(I18nKey.SETTINGS$SAVING) : t(I18nKey.BUTTON$SAVE)}
          </BrandButton>
        </div>
      </div>
    </div>
  );
}
