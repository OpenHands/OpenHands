import React from "react";
import { useTranslation } from "react-i18next";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsDropdownInput } from "#/components/features/settings/settings-dropdown-input";
import { NavigationLink } from "#/components/shared/navigation-link";
import { I18nKey } from "#/i18n/declaration";
import {
  useIntelligentUiSettings,
  useTestHelper,
  useUpdateIntelligentUiSettings,
} from "#/hooks/query/use-intelligent-ui";
import {
  formatCost,
  IntelligentUIRequestError,
  type HelperStatus,
  type IntelligentUIUpdate,
} from "#/api/intelligent-ui-service/intelligent-ui-service.api";
import {
  displayApiErrorToast,
  displayErrorToast,
  displaySuccessToast,
} from "#/utils/custom-toast-handlers";
import { cn } from "#/utils/utils";
import {
  statusToneBadgeClassName,
  statusToneBannerClassName,
} from "#/utils/status-tone-classes";

const OFF = "__off__";

const STATUS_LABELS: Record<HelperStatus, I18nKey> = {
  off: I18nKey.INTELLIGENT_UI$STATUS_OFF,
  ready: I18nKey.INTELLIGENT_UI$STATUS_READY,
  missing: I18nKey.INTELLIGENT_UI$STATUS_MISSING,
  paused: I18nKey.INTELLIGENT_UI$STATUS_PAUSED,
  failing: I18nKey.INTELLIGENT_UI$STATUS_FAILING,
};

function StatusPill({ status }: { status: HelperStatus }) {
  const { t } = useTranslation("openhands");
  return (
    <span
      data-testid="helper-status"
      data-status={status}
      className={cn(
        "rounded-full px-2 py-0.5 text-xs",
        status === "ready" && statusToneBadgeClassName.success,
        (status === "paused" || status === "missing") &&
          statusToneBadgeClassName.warning,
        status === "failing" && statusToneBadgeClassName.danger,
        status === "off" && "bg-surface-deep text-muted",
      )}
    >
      {t(STATUS_LABELS[status])}
    </span>
  );
}

/**
 * The Intelligent interface's own settings, shown under its switch while it
 * is on, and nowhere else: which saved LLM profile the helper runs on
 * (cheapest typical use first), its daily limit, and what it spent.
 */
export function HelperSettings() {
  const { t } = useTranslation("openhands");
  const { data, isLoading, error } = useIntelligentUiSettings();
  const update = useUpdateIntelligentUiSettings();
  const test = useTestHelper();
  const [limit, setLimit] = React.useState<string | null>(null);

  // A server that lists the switch but predates these settings answers 404.
  if (error instanceof IntelligentUIRequestError && error.status === 404) {
    return (
      <p
        data-testid="helper-settings-unsupported"
        className={cn(
          "ml-12 max-w-2xl rounded-md px-3 py-2 text-xs",
          statusToneBannerClassName.warning,
        )}
      >
        {t(I18nKey.INTELLIGENT_UI$SERVER_UNSUPPORTED)}
      </p>
    );
  }
  if (isLoading || !data) return null;
  const { helper, spend } = data;

  const save = (change: IntelligentUIUpdate) =>
    update.mutate(change, {
      onError: (error) =>
        displayApiErrorToast(error, t(I18nKey.INTELLIGENT_UI$UPDATE_FAILED)),
    });

  const items = [
    { key: OFF, label: t(I18nKey.INTELLIGENT_UI$OPTION_OFF) },
    ...data.choices.map((choice) => ({
      key: choice.profile,
      label: `${choice.profile} · ${
        choice.cost_per_use === null
          ? t(I18nKey.INTELLIGENT_UI$PRICE_UNKNOWN)
          : t(I18nKey.INTELLIGENT_UI$PER_USE, {
              cost: formatCost(choice.cost_per_use),
            })
      }`,
    })),
  ];

  return (
    <div
      data-testid="helper-settings"
      className="ml-12 flex max-w-2xl flex-col gap-3 rounded-lg border border-border bg-base-secondary p-4"
    >
      {helper.status === "paused" ? (
        <p
          data-testid="helper-paused"
          className={cn(
            "rounded-md px-3 py-2 text-xs",
            statusToneBannerClassName.warning,
          )}
        >
          {t(I18nKey.INTELLIGENT_UI$PAUSED_BANNER, {
            limit: formatCost(data.daily_limit),
          })}
        </p>
      ) : null}
      {helper.status === "failing" ? (
        <div
          data-testid="helper-failing"
          className={cn(
            "flex flex-wrap items-center gap-3 rounded-md px-3 py-2 text-xs",
            statusToneBannerClassName.danger,
          )}
        >
          <span className="flex-1">
            {t(I18nKey.INTELLIGENT_UI$FAILING_BANNER, {
              error: spend.last_error ?? "",
            })}
          </span>
          <BrandButton
            testId="helper-test-again"
            variant="secondary"
            type="button"
            isDisabled={test.isPending || update.isPending}
            onClick={() =>
              test.mutate(undefined, {
                onSuccess: ({ ok }) =>
                  ok
                    ? displaySuccessToast(t(I18nKey.INTELLIGENT_UI$TEST_OK))
                    : displayErrorToast(t(I18nKey.INTELLIGENT_UI$TEST_FAILED)),
              })
            }
          >
            {t(I18nKey.INTELLIGENT_UI$TEST_AGAIN)}
          </BrandButton>
        </div>
      ) : null}

      <div className="flex flex-col gap-1">
        <span className="flex items-center gap-2 text-sm font-medium text-foreground">
          {t(I18nKey.INTELLIGENT_UI$HELPER)}{" "}
          <StatusPill status={helper.status} />
        </span>
        <span className="text-xs text-muted">
          {t(I18nKey.INTELLIGENT_UI$HELPER_USE)}
        </span>
      </div>
      {data.choices.length === 0 ? (
        <p data-testid="helper-no-profiles" className="text-xs text-muted">
          {t(I18nKey.INTELLIGENT_UI$NO_PROFILES)}{" "}
          <NavigationLink to="/settings" className="text-link hover:underline">
            {t(I18nKey.SETTINGS$MANAGE_LLM_PROFILES)}
          </NavigationLink>
        </p>
      ) : (
        <SettingsDropdownInput
          wrapperClassName="md:w-96"
          testId="helper-profile"
          name="helper-profile"
          ariaLabel={t(I18nKey.INTELLIGENT_UI$HELPER)}
          items={items}
          selectedKey={helper.profile ?? OFF}
          isClearable={false}
          isDisabled={update.isPending}
          onSelectionChange={(key) => {
            const value = key?.toString();
            if (!value) return;
            const profile = value === OFF ? null : value;
            if (profile !== helper.profile) save({ helper_profile: profile });
          }}
        />
      )}

      <label className="flex items-center gap-3 text-xs text-muted">
        {t(I18nKey.INTELLIGENT_UI$DAILY_LIMIT)}
        <input
          data-testid="helper-daily-limit"
          type="number"
          min={0}
          step={0.05}
          value={limit ?? String(data.daily_limit)}
          onChange={(event) => setLimit(event.target.value)}
          onBlur={() => {
            if (limit === null) return;
            const value = Math.max(0, Number(limit) || 0);
            setLimit(null);
            if (value !== data.daily_limit) save({ daily_limit: value });
          }}
          className="w-24 rounded-md border border-border bg-background px-2 py-1 text-sm text-foreground"
        />
      </label>
      {helper.profile ? (
        <div className="flex flex-col gap-1" data-testid="helper-spend">
          <span className="text-xs text-muted">
            {t(I18nKey.INTELLIGENT_UI$SPEND, {
              today: formatCost(spend.today_cost) ?? "$0",
              limit: formatCost(data.daily_limit),
              uses: spend.week_uses,
              week: formatCost(spend.week_cost) ?? "$0",
            })}
          </span>
          <progress
            className="h-1.5 w-64 accent-foreground"
            max={data.daily_limit || 1}
            value={Math.min(spend.today_cost, data.daily_limit || 1)}
          />
        </div>
      ) : null}
    </div>
  );
}
