import { useTranslation } from "react-i18next";
import type { LaunchSkillOption } from "#/api/cloud/agent-profiles-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsSwitch } from "#/components/features/settings/settings-switch";
import { I18nKey } from "#/i18n/declaration";
import { Typography } from "#/ui/typography";
import { AgentFormSection } from "./agent-form-section";

const SCOPE_LABELS: Record<LaunchSkillOption["scope"], I18nKey> = {
  instance: I18nKey.MARKETPLACES$SCOPE_INSTANCE,
  org: I18nKey.AUTOMATION_SETUP$VISIBILITY_ORGANIZATION,
  personal: I18nKey.MARKETPLACES$SCOPE_PERSONAL,
};

export interface CloudSkillCatalog {
  canSelect: boolean;
  options?: LaunchSkillOption[];
  isLoading: boolean;
  isError: boolean;
  onRetry: () => void;
}

interface CloudSkillAllowlistProps {
  catalog: CloudSkillCatalog;
  selected: string[] | null;
  isSaving: boolean;
  onModeChange: (isExact: boolean) => void;
  onToggle: (id: string, checked: boolean) => void;
}

export function CloudSkillAllowlist({
  catalog,
  selected,
  isSaving,
  onModeChange,
  onToggle,
}: CloudSkillAllowlistProps) {
  const { t } = useTranslation("openhands");
  const { canSelect, options, isLoading, isError, onRetry } = catalog;
  const unavailable = isError || (canSelect && !options && !isLoading);
  const canEdit = canSelect && options !== undefined && !isError && !isSaving;
  const knownIds = new Set(options?.map(({ id }) => id));
  const missing = selected?.filter((id) => !knownIds.has(id)) ?? [];
  const selectedIds = new Set(selected);

  return (
    <AgentFormSection
      testId="agent-settings-cloud-skills-section"
      title={t(I18nKey.SETTINGS$AGENT_PROFILE_SKILLS)}
    >
      <SettingsSwitch
        isToggled={selected !== null}
        isDisabled={!canEdit}
        onToggle={onModeChange}
      >
        {t(I18nKey.SETTINGS$AGENT_PROFILE_CLOUD_SKILLS_EXACT)}
      </SettingsSwitch>
      <Typography.Text className="text-xs text-tertiary-alt">
        {t(I18nKey.SETTINGS$AGENT_PROFILE_CLOUD_SKILLS_HINT)}
      </Typography.Text>
      {unavailable ? (
        <div className="flex items-center gap-2">
          <p className="text-xs text-feedback-error" role="status">
            {t(I18nKey.SETTINGS$AGENT_PROFILE_SKILLS_LOAD_FAILED)}
          </p>
          <BrandButton
            type="button"
            variant="secondary"
            isDisabled={isSaving || isLoading}
            onClick={onRetry}
          >
            {t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_RETRY)}
          </BrandButton>
        </div>
      ) : !options && isLoading ? (
        <p className="text-xs text-tertiary-alt" role="status">
          {t(I18nKey.HOME$LOADING)}
        </p>
      ) : null}
      {selected !== null &&
      ((options?.length ?? 0) > 0 || missing.length > 0) ? (
        <div className="max-h-80 space-y-3 overflow-y-auto pr-1">
          {options?.length ? (
            <ul className="flex flex-col gap-2.5">
              {options.map(({ id, name, scope, source, description }) => (
                <li key={id}>
                  <SettingsSwitch
                    isToggled={selectedIds.has(id)}
                    isDisabled={!canEdit}
                    onToggle={(checked) => onToggle(id, checked)}
                  >
                    <span className="block break-all">{name}</span>
                    <span className="block break-all text-xs text-tertiary-alt">
                      {`${t(SCOPE_LABELS[scope])} · ${source}`}
                    </span>
                  </SettingsSwitch>
                  {description ? (
                    <Typography.Text className="block pl-11 text-xs text-tertiary-alt">
                      {description}
                    </Typography.Text>
                  ) : null}
                </li>
              ))}
            </ul>
          ) : null}
          {missing.length > 0 ? (
            <fieldset className="min-w-0 space-y-2">
              <legend className="text-xs text-tertiary-alt">
                {t(
                  options && !isError
                    ? I18nKey.SETTINGS$AGENT_PROFILE_CLOUD_SKILLS_MISSING
                    : I18nKey.SETTINGS$AGENT_PROFILE_CLOUD_SKILLS_SAVED,
                )}
              </legend>
              {missing.map((id) => (
                <SettingsSwitch
                  key={id}
                  isToggled
                  isDisabled={!canEdit}
                  onToggle={(checked) => onToggle(id, checked)}
                >
                  <span className="block break-all font-mono">{id}</span>
                </SettingsSwitch>
              ))}
            </fieldset>
          ) : null}
        </div>
      ) : null}
    </AgentFormSection>
  );
}
