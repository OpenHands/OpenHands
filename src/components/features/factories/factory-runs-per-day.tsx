import { useTranslation } from "react-i18next";
import {
  BarChart,
  type BarSpec,
} from "#/components/features/factories/metric-card/bar-chart";
import {
  HeadlineLoading,
  HeadlineRow,
} from "#/components/features/factories/metric-card/headline-row";
import {
  useFactoryRunsPerDay,
  type RunsOnDay,
} from "#/hooks/query/use-factory-runs-per-day";
import { I18nKey } from "#/i18n/declaration";
import type { Automation } from "#/types/automation";
import type { CardSize } from "#/components/features/factories/factory-cards";
import { cn } from "#/utils/utils";

const TEST_ID = "factory-overview-runs-per-day";

const LONG_DATE = {
  weekday: "long",
  day: "numeric",
  month: "short",
} as const;
const SHORT_DATE = { month: "short", day: "numeric" } as const;

const total = ({ completed, failed }: RunsOnDay) => completed + failed;

const Swatch = ({ color }: { color: string }) => (
  <span
    aria-hidden="true"
    className={cn("size-2 rounded-xs bg-current", color)}
  />
);

/** Completed and failed runs, stacked by day, in the same monochrome style as the metric cards. */
export function FactoryRunsPerDay({
  automations,
  isLoading: isLoadingAutomations,
  size,
}: {
  automations: readonly Automation[];
  isLoading: boolean;
  size: CardSize;
}) {
  const { t, i18n } = useTranslation("openhands");
  const { days, isLoading, isError } = useFactoryRunsPerDay(automations);

  const series = [
    {
      id: "completed" as const,
      label: t(I18nKey.FACTORIES$OVERVIEW_COMPLETED),
      color: "text-content-2",
    },
    {
      id: "failed" as const,
      label: t(I18nKey.AUTOMATIONS$DETAIL$FAILED),
      color: "text-text-dim",
    },
  ];
  const isCounting = isLoading || isLoadingAutomations;
  const first = days[0];
  const last = days.at(-1);
  const date = (day: Date) => day.toLocaleDateString(i18n.language, SHORT_DATE);

  if (isCounting) return <HeadlineLoading testId={TEST_ID} />;
  if (isError || !first || !last) {
    return (
      <p
        data-testid={TEST_ID}
        className="mt-auto text-3xl font-semibold text-content"
      >
        —
      </p>
    );
  }

  const bars: BarSpec[] = days.map((entry, index) => ({
    key: entry.day.toISOString(),
    testId: "runs-per-day-bar",
    state: index === days.length - 1 ? "partial" : "complete",
    ariaLabel: `${entry.day.toLocaleDateString(i18n.language)}: ${series
      .map(({ id, label }) => `${label} ${entry[id]}`)
      .join(", ")}`,
    tooltip: (
      <>
        <span className="text-muted">
          {entry.day.toLocaleDateString(i18n.language, LONG_DATE)}
        </span>
        {series.map(({ id, label, color }) => (
          <span key={id} className="flex items-center gap-1.5">
            <Swatch color={color} />
            <strong className="text-contrast">
              {entry[id].toLocaleString(i18n.language)}
            </strong>
            <span className="text-muted">{label}</span>
          </span>
        ))}
      </>
    ),
    segments: series.map(({ id, color }) => ({
      id,
      value: entry[id],
      color,
    })),
  }));

  return (
    <div data-testid={TEST_ID} className="flex min-h-0 flex-1 flex-col">
      <HeadlineRow
        value={days
          .reduce((sum, day) => sum + total(day), 0)
          .toLocaleString(i18n.language)}
        unit={t(I18nKey.FACTORIES$OVERVIEW_LAST_7_DAYS)}
      />
      <BarChart
        bars={bars}
        firstLabel={date(first.day)}
        lastLabel={date(last.day)}
      />
      {/* A Small card has no height to spare; the tooltips name the series. */}
      {size === "small" ? null : (
        <div className="mt-2 flex justify-end gap-3 text-xs text-muted">
          {series.map(({ id, label, color }) => (
            <span key={id} className="flex items-center gap-1.5">
              <Swatch color={color} />
              {label}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
