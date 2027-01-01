import { CircleDollarSign, Factory, Users } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { Automation } from "#/types/automation";
import CogIcon from "#/icons/cog.svg?react";
import UserIcon from "#/icons/user.svg?react";
import BellIcon from "#/icons/bell.svg?react";
import ClockIcon from "#/icons/clock.svg?react";
import CalendarIcon from "#/icons/calendar.svg?react";
import LockIcon from "#/icons/lock.svg?react";
import { formatCompactDuration } from "#/manifests/automation-insights";
import { NavigationLink } from "#/components/shared/navigation-link";
import { factoryPath } from "#/constants/factories";
import { formatDate } from "#/utils/format-relative-time";
import { formatRunBudgetUsd } from "#/utils/automation-run-budget";
import { SectionCard } from "./section-card";
import { ConfigField } from "./config-field";

interface SettingsSectionProps {
  automation: Automation;
  /**
   * Identity the automation runs as: a person's email (or raw user id when
   * the email could not be resolved), or a service account's name (its raw id
   * when a manager's lookup failed, or a generic label for a member).
   * Omitted/null hides the field (local backends, or while the lookup is
   * still in flight).
   */
  runsAs?: string | null;
  /** `runsAs` is a service account: show the SA badge next to it. */
  runsAsServiceAccount?: boolean;
  /**
   * The person who created the automation, resolved like `runsAs`. Passed
   * only when it differs from `runsAs` (an automation that runs as a service
   * account); omitted/null hides the field.
   */
  createdBy?: string | null;
  /**
   * The factory the automation is in. Omitted hides the field (Factories is
   * off). `id` is null when it is in none, and `name` is unset until the
   * factory has loaded, or when it could not be loaded (`isLoading` false).
   * `onChange` shows a Change factory button.
   */
  factory?: {
    id: string | null;
    name?: string;
    isLoading?: boolean;
    onChange?: () => void;
  };
  /**
   * The organization has All Hands Mode on. Omitted/false hides the field,
   * whatever the automation's own setting says.
   */
  isAllHandsModeEnabled?: boolean;
}

/** How the automation runs, rather than what it does or when. */
export function SettingsSection({
  automation,
  runsAs,
  runsAsServiceAccount = false,
  createdBy,
  factory,
  isAllHandsModeEnabled = false,
}: SettingsSectionProps) {
  const { t, i18n } = useTranslation("openhands");

  return (
    <SectionCard
      testId="automation-settings-section"
      icon={<CogIcon className="size-4" />}
      title={t(I18nKey.AUTOMATIONS$SECTION$SETTINGS)}
    >
      <div className="grid grid-cols-2 gap-x-4 gap-y-5">
        {runsAs ? (
          <ConfigField
            icon={<UserIcon className="size-3.5" />}
            label={t(I18nKey.AUTOMATIONS$DETAIL$RUNS_AS)}
          >
            <span className="flex flex-wrap items-center gap-2">
              <span className="break-all">{runsAs}</span>
              {runsAsServiceAccount ? (
                <span
                  data-testid="service-account-badge"
                  title={t(I18nKey.AUTOMATIONS$SERVICE_ACCOUNT_LABEL)}
                  className="rounded-md bg-surface-raised px-1.5 py-0.5 text-xs font-medium text-muted"
                >
                  {t(I18nKey.AUTOMATIONS$SERVICE_ACCOUNT_BADGE)}
                </span>
              ) : null}
            </span>
          </ConfigField>
        ) : null}

        {createdBy ? (
          <ConfigField
            icon={<UserIcon className="size-3.5" />}
            label={t(I18nKey.AUTOMATIONS$DETAIL$CREATED_BY)}
          >
            <span className="break-all">{createdBy}</span>
          </ConfigField>
        ) : null}

        {factory ? (
          <ConfigField
            icon={<Factory className="size-3.5" aria-hidden />}
            label={t(I18nKey.AUTOMATIONS$CHANGE_FACTORY_TARGET)}
          >
            <span className="flex flex-wrap items-center gap-2">
              {factory.id === null ? (
                <span
                  data-testid="automation-factory-none"
                  className="text-muted"
                >
                  {t(I18nKey.AUTOMATIONS$CHANGE_FACTORY_NONE)}
                </span>
              ) : (
                <NavigationLink
                  to={factoryPath(factory.id)}
                  data-testid="automation-factory-link"
                  className="break-all underline-offset-2 hover:underline"
                >
                  {factory.name ??
                    t(
                      factory.isLoading
                        ? I18nKey.HOME$LOADING
                        : I18nKey.AUTOMATIONS$CHANGE_FACTORY_TARGET,
                    )}
                </NavigationLink>
              )}
              {factory.onChange ? (
                <button
                  type="button"
                  data-testid="automation-factory-change"
                  onClick={factory.onChange}
                  className="rounded-md border border-border px-2 py-0.5 text-xs font-medium text-content hover:bg-surface-raised"
                >
                  {t(I18nKey.AUTOMATIONS$CHANGE_FACTORY)}
                </button>
              ) : null}
            </span>
          </ConfigField>
        ) : null}

        {automation.visibility === "private" ? (
          <ConfigField
            icon={<LockIcon className="size-3.5" />}
            label={t(I18nKey.AUTOMATION_SETUP$VISIBILITY)}
          >
            {t(I18nKey.AUTOMATION_SETUP$VISIBILITY_PRIVATE)}
          </ConfigField>
        ) : null}

        {/* Only an automation that runs as a service account has the setting,
            and only while its organization has All Hands Mode on. */}
        {isAllHandsModeEnabled &&
        automation.run_as_kind === "service" &&
        automation.all_hands_mode !== undefined ? (
          <ConfigField
            icon={<Users className="size-3.5" aria-hidden />}
            label={t(I18nKey.AUTOMATION_SETUP$ALL_HANDS_MODE)}
          >
            <span data-testid="automation-all-hands-mode">
              {t(
                automation.all_hands_mode
                  ? I18nKey.AUTOMATIONS$GIT_SYNC$ENABLED
                  : I18nKey.AUTOMATIONS$GIT_SYNC$DISABLED,
              )}
            </span>
          </ConfigField>
        ) : null}

        {automation.timeout ? (
          <ConfigField
            icon={<ClockIcon className="size-3.5" />}
            label={t(I18nKey.AUTOMATIONS$DETAIL$TIMEOUT)}
          >
            {formatCompactDuration(automation.timeout * 1000)}
          </ConfigField>
        ) : null}

        {typeof automation.max_budget_per_run === "number" ? (
          <ConfigField
            icon={<CircleDollarSign className="size-3.5" aria-hidden />}
            label={t(I18nKey.AUTOMATIONS$DETAIL$RUN_BUDGET)}
          >
            {formatRunBudgetUsd(automation.max_budget_per_run)}
          </ConfigField>
        ) : null}

        {automation.notification ? (
          <ConfigField
            icon={<BellIcon className="size-3.5" />}
            label={t(I18nKey.AUTOMATIONS$DETAIL$NOTIFICATION)}
          >
            {automation.notification}
          </ConfigField>
        ) : null}

        <ConfigField
          icon={<CalendarIcon className="size-3.5" />}
          label={t(I18nKey.AUTOMATIONS$DETAIL$CREATED)}
        >
          {formatDate(automation.created_at, i18n.language)}
        </ConfigField>
      </div>
    </SectionCard>
  );
}
