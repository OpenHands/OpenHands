import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { Tooltip } from "#/components/shared/tooltip";
import {
  useFactoryRunsPerDay,
  type RunsOnDay,
} from "#/hooks/query/use-factory-runs-per-day";
import { I18nKey } from "#/i18n/declaration";
import type { Automation } from "#/types/automation";
import { extensionModuleCardSurfaceClassName } from "#/utils/extension-module-card-classes";
import { cn } from "#/utils/utils";

/** A round, even number that holds the value, so that the middle tick is whole too. */
function axisMax(value: number): number {
  for (let power = 1; ; power *= 10) {
    const max = [2, 3, 4, 6, 8, 10]
      .map((step) => step * power)
      .find((candidate) => candidate >= value && candidate % 2 === 0);
    if (max) return max;
  }
}

const WEEKDAY = { weekday: "short" } as const;

const total = ({ completed, failed }: RunsOnDay) => completed + failed;

/** A large card (two columns by two rows): completed and failed runs, stacked by day. */
export function FactoryRunsPerDay({
  automations,
  isLoading: isLoadingAutomations,
}: {
  automations: readonly Automation[];
  isLoading: boolean;
}) {
  const { t, i18n } = useTranslation("openhands");
  const { days, isLoading, isError } = useFactoryRunsPerDay(automations);

  const series = [
    {
      id: "completed" as const,
      label: t(I18nKey.FACTORIES$OVERVIEW_COMPLETED),
      color: "bg-info",
    },
    {
      id: "failed" as const,
      label: t(I18nKey.AUTOMATIONS$DETAIL$FAILED),
      color: "bg-danger",
    },
  ];
  const peak = Math.max(...days.map(total));
  const max = axisMax(peak);
  const share = (count: number) =>
    ({ "--share": `${(count / max) * 100}%` }) as CSSProperties;
  const isCounting = isLoading || isLoadingAutomations;

  return (
    <div
      className={cn(
        extensionModuleCardSurfaceClassName,
        "flex h-84 min-w-0 flex-col p-4 @sm:col-span-2 @sm:row-span-2",
      )}
    >
      <dt className="flex flex-wrap items-baseline justify-between gap-x-4 text-sm text-muted">
        {t(I18nKey.FACTORIES$OVERVIEW_RUNS_PER_DAY)}
        <span className="flex gap-3 text-xs">
          {series.map(({ id, label, color }) => (
            <span key={id} className="flex items-center gap-1.5">
              <span
                aria-hidden="true"
                className={cn("size-2 rounded-xs", color)}
              />
              {label}
            </span>
          ))}
        </span>
      </dt>
      <dd
        data-testid="factory-overview-runs-per-day"
        className="mt-4 flex min-h-0 flex-1 flex-col"
      >
        {isCounting || isError ? (
          <span className="m-auto text-3xl font-semibold text-content">
            {isCounting ? "…" : "—"}
          </span>
        ) : (
          <>
            <div className="relative mt-4 min-h-0 flex-1">
              {[max, max / 2, 0].map((tick) => (
                <div
                  key={tick}
                  aria-hidden="true"
                  style={share(tick)}
                  className="absolute inset-x-0 bottom-(--share) border-b border-border"
                >
                  <span className="absolute bottom-0.5 left-0 text-xs text-muted">
                    {tick.toLocaleString(i18n.language)}
                  </span>
                </div>
              ))}
              <div className="absolute inset-y-0 right-0 left-10 flex">
                {days.map((entry) => (
                  <Tooltip
                    key={entry.day.toISOString()}
                    placement="top"
                    className="rounded-xl border border-border bg-base-secondary p-3 text-contrast shadow-xl"
                    content={
                      <div className="flex flex-col gap-1 text-xs">
                        <span className="text-muted">
                          {entry.day.toLocaleDateString(i18n.language, {
                            weekday: "long",
                            day: "numeric",
                            month: "short",
                          })}
                        </span>
                        {series.map(({ id, label, color }) => (
                          <span key={id} className="flex items-center gap-1.5">
                            <span
                              aria-hidden="true"
                              className={cn("h-0.5 w-3", color)}
                            />
                            <strong className="text-contrast">
                              {entry[id].toLocaleString(i18n.language)}
                            </strong>
                            <span className="text-muted">{label}</span>
                          </span>
                        ))}
                      </div>
                    }
                  >
                    <button
                      type="button"
                      aria-label={`${entry.day.toLocaleDateString(i18n.language)}: ${series
                        .map(({ id, label }) => `${label} ${entry[id]}`)
                        .join(", ")}`}
                      className="group/day relative flex h-full min-w-0 flex-1 cursor-default flex-col items-center justify-end gap-0.5 focus:outline-none focus-visible:ring-1 focus-visible:ring-focus"
                    >
                      {peak > 0 && total(entry) === peak ? (
                        <span className="text-xs text-content">
                          {peak.toLocaleString(i18n.language)}
                        </span>
                      ) : null}
                      {[...series]
                        .reverse()
                        .map(({ id, color }) =>
                          entry[id] > 0 ? (
                            <span
                              key={id}
                              style={share(entry[id])}
                              className={cn(
                                "h-(--share) min-h-0.5 w-6 max-w-3/4 shrink-0 group-hover/day:brightness-125",
                                (id === "failed" || entry.failed === 0) &&
                                  "rounded-t",
                                color,
                              )}
                            />
                          ) : null,
                        )}
                    </button>
                  </Tooltip>
                ))}
              </div>
            </div>
            <div aria-hidden="true" className="mt-2 flex pl-10">
              {days.map(({ day }) => (
                <span
                  key={day.toISOString()}
                  className="min-w-0 flex-1 truncate text-center text-xs text-muted"
                >
                  {day.toLocaleDateString(i18n.language, WEEKDAY)}
                </span>
              ))}
            </div>
          </>
        )}
      </dd>
      <dd className="mt-2 truncate text-xs text-muted">
        {t(I18nKey.FACTORIES$OVERVIEW_LAST_7_DAYS)}
      </dd>
    </div>
  );
}
