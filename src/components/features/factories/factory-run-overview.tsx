import { useEffect, useMemo } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { ErrorState } from "#/components/features/automations/error-state";
import { useAutomationRunSummaries } from "#/hooks/query/use-automation-run-summaries";
import { useAutomations } from "#/hooks/query/use-automations";
import type { AutomationRunSummary } from "#/manifests/automation-insights";
import { isDraftAutomation } from "#/utils/automation-state";
import { extensionModuleCardSurfaceClassName } from "#/utils/extension-module-card-classes";
import { cn } from "#/utils/utils";

/** The factory's lifetime run counts, added up over its automations. */
export function FactoryRunOverview({ factoryId }: { factoryId: string }) {
  const { t } = useTranslation("openhands");
  const {
    data,
    isPending,
    isPlaceholderData,
    isError,
    refetch,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
  } = useAutomations({ factoryId });

  // The cards add up every automation, so every page is loaded.
  useEffect(() => {
    if (hasNextPage && !isFetchingNextPage && !isError) void fetchNextPage();
  }, [hasNextPage, isFetchingNextPage, isError, fetchNextPage]);

  const automations = useMemo(
    () =>
      (data?.automations ?? []).filter(
        (automation) => !isDraftAutomation(automation),
      ),
    [data?.automations],
  );
  const runSummaries = [...useAutomationRunSummaries(automations).values()];

  // A failed refresh keeps the loaded numbers.
  if (isError && (!data || hasNextPage)) {
    return <ErrorState onRetry={() => void refetch()} />;
  }

  // Pending covers a load that waits for the network, and placeholder data is
  // the previous factory's list: neither has this factory's numbers.
  const isCounting =
    isPending ||
    isPlaceholderData ||
    hasNextPage ||
    runSummaries.some((state) => state.isLoading);

  /** Null when any automation's count is unknown: a partial sum would mislead. */
  const sum = (count: (summary: AutomationRunSummary) => number | null) =>
    runSummaries.reduce<number | null>((total, { summary }) => {
      const value = summary && count(summary);
      return total === null || value === null ? null : total + value;
    }, 0);

  const runs = sum((summary) => summary.total);
  const completed = sum((summary) => summary.completedTotal);
  const failed = sum((summary) => summary.failedTotal);
  const successRate =
    completed === null || failed === null || completed + failed === 0
      ? null
      : Math.round((completed / (completed + failed)) * 100);

  const cards = [
    {
      id: "runs",
      label: t(I18nKey.AUTOMATIONS$DETAIL$RUNS),
      value: runs?.toLocaleString(),
    },
    {
      id: "completed",
      label: t(I18nKey.FACTORIES$OVERVIEW_COMPLETED),
      value: completed?.toLocaleString(),
    },
    {
      id: "failed",
      label: t(I18nKey.AUTOMATIONS$DETAIL$FAILED),
      value: failed?.toLocaleString(),
    },
    {
      id: "success-rate",
      label: t(I18nKey.FACTORIES$OVERVIEW_SUCCESS_RATE),
      value: successRate === null ? undefined : `${successRate}%`,
    },
  ];

  return (
    <div className="@container">
      <dl className="grid grid-cols-1 gap-4 @sm:grid-cols-2 @2xl:grid-cols-4">
        {cards.map((card) => (
          <div
            key={card.id}
            className={cn(
              extensionModuleCardSurfaceClassName,
              "flex h-40 min-w-0 flex-col p-4",
            )}
          >
            <dt className="truncate text-sm text-muted">{card.label}</dt>
            <dd
              data-testid={`factory-overview-${card.id}`}
              className="mt-auto text-3xl font-semibold text-content"
            >
              {isCounting ? "…" : (card.value ?? "—")}
            </dd>
            <dd className="mt-1 truncate text-xs text-muted">
              {t(I18nKey.FACTORIES$OVERVIEW_ALL_TIME)}
            </dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
