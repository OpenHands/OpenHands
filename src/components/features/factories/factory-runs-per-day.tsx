import type { CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { Tooltip } from "#/components/shared/tooltip";
import {
  useFactoryRunsPerDay,
  type RunsOnDay,
} from "#/hooks/query/use-factory-runs-per-day";
import { I18nKey } from "#/i18n/declaration";
import type { Automation } from "#/types/automation";
import { cn } from "#/utils/utils";

const SHORT_DATE = { month: "short", day: "numeric" } as const;

const total = ({ completed, failed }: RunsOnDay) => completed + failed;

/** Completed and failed runs, stacked by day, in the same monochrome style as the metric cards. */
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
      color: "bg-content-2",
    },
    {
      id: "failed" as const,
      label: t(I18nKey.AUTOMATIONS$DETAIL$FAILED),
      color: "bg-text-dim",
    },
  ];
  const peak = Math.max(...days.map(total));
  const share = (count: number) =>
    peak === 0 ? "0%" : `${(count / peak) * 100}%`;
  const isCounting = isLoading || isLoadingAutomations;
  const first = days[0];
  const last = days.at(-1);

  if (isCounting || isError) {
    return (
      <p
        data-testid="factory-overview-runs-per-day"
        className="mt-auto text-3xl font-semibold text-content"
      >
        {isCounting ? "…" : "—"}
      </p>
    );
  }

  return (
    <div
      data-testid="factory-overview-runs-per-day"
      className="flex min-h-0 flex-1 flex-col"
    >
      <div className="mt-1 flex min-w-0 items-baseline gap-2">
        <span className="shrink-0 text-3xl font-semibold text-content">
          {days
            .reduce((sum, day) => sum + total(day), 0)
            .toLocaleString(i18n.language)}
        </span>
        <span className="min-w-0 truncate text-sm text-muted">
          {t(I18nKey.FACTORIES$OVERVIEW_LAST_7_DAYS)}
        </span>
      </div>
      <div className="mt-3 flex min-h-0 flex-1 flex-col">
        <div className="flex min-h-0 flex-1 items-stretch gap-1">
          {days.map((entry, index) => {
            const isToday = index === days.length - 1;
            return (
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
                          className={cn("size-2 rounded-xs", color)}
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
                  data-testid="runs-per-day-bar"
                  data-state={isToday ? "partial" : "complete"}
                  aria-label={`${entry.day.toLocaleDateString(i18n.language)}: ${series
                    .map(({ id, label }) => `${label} ${entry[id]}`)
                    .join(", ")}`}
                  className="flex h-full min-w-0 flex-1 cursor-default flex-col justify-end pb-2 focus:outline-none focus-visible:ring-1 focus-visible:ring-focus"
                >
                  {[...series]
                    .reverse()
                    .map(({ id, color }) =>
                      entry[id] > 0 ? (
                        <span
                          key={id}
                          style={
                            { "--share": share(entry[id]) } as CSSProperties
                          }
                          className={cn(
                            "block h-(--share) min-h-0.5 w-full",
                            (id === "failed" || entry.failed === 0) &&
                              "rounded-t-xs",
                            id === "completed" && isToday
                              ? "metric-bar-partial border border-content-2"
                              : color,
                          )}
                        />
                      ) : null,
                    )}
                </button>
              </Tooltip>
            );
          })}
        </div>
        {first && last ? (
          <div
            aria-hidden="true"
            className="mt-1 flex justify-between text-xs text-muted"
          >
            <span>
              {first.day.toLocaleDateString(i18n.language, SHORT_DATE)}
            </span>
            <span>
              {last.day.toLocaleDateString(i18n.language, SHORT_DATE)}
            </span>
          </div>
        ) : null}
      </div>
      <div className="mt-2 flex justify-end gap-3 text-xs text-muted">
        {series.map(({ id, label, color }) => (
          <span key={id} className="flex items-center gap-1.5">
            <span
              aria-hidden="true"
              className={cn("size-2 rounded-xs", color)}
            />
            {label}
          </span>
        ))}
      </div>
    </div>
  );
}
