import { useQueries } from "@tanstack/react-query";
import AutomationService from "#/api/automation-service/automation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { automationRunRequestsLimiter } from "#/hooks/query/concurrency-limiter";
import { AUTOMATION_RUNS_QUERY_KEY } from "#/hooks/query/use-automation-detail";
import {
  AutomationRunStatus,
  type Automation,
  type AutomationRun,
} from "#/types/automation";

export const RUNS_PER_DAY_DAYS = 7;
const PAGE_SIZE = 100;

export interface RunsOnDay {
  /** Local midnight at the start of the day. */
  day: Date;
  completed: number;
  failed: number;
}

/** Local midnights of the last days, oldest first, today last. */
function lastDays(): Date[] {
  const today = new Date();
  return Array.from(
    { length: RUNS_PER_DAY_DAYS },
    (_, index) =>
      new Date(
        today.getFullYear(),
        today.getMonth(),
        today.getDate() - (RUNS_PER_DAY_DAYS - 1 - index),
      ),
  );
}

const createdAt = (run: AutomationRun) =>
  new Date(run.created_at ?? run.started_at);

/** Every run of one automation created since `since`; the API lists newest first. */
async function fetchRunsSince(
  automationId: string,
  since: Date,
  signal: AbortSignal,
): Promise<AutomationRun[]> {
  // By id: a run created while paging shifts the next page by one.
  const runs = new Map<string, AutomationRun>();
  for (let offset = 0; ; offset += PAGE_SIZE) {
    const page = await automationRunRequestsLimiter.run(
      () =>
        AutomationService.listAutomationRuns(automationId, {
          limit: PAGE_SIZE,
          offset,
        }),
      signal,
    );
    const recent = page.runs.filter((run) => createdAt(run) >= since);
    recent.forEach((run) => runs.set(run.id, run));
    if (recent.length < PAGE_SIZE) return [...runs.values()];
  }
}

/**
 * Preview only. The automation service has no per-day counts, so this downloads
 * every run of the period and counts in the browser.
 */
export function useFactoryRunsPerDay(automations: readonly Automation[]): {
  days: RunsOnDay[];
  isLoading: boolean;
  isError: boolean;
} {
  const active = useActiveBackend();
  const days = lastDays();
  const since = days[0].toISOString();

  return useQueries({
    queries: automations.map((automation) => ({
      queryKey: [
        ...AUTOMATION_RUNS_QUERY_KEY,
        automation.id,
        { since },
        active.backend.id,
        active.orgId,
      ],
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        fetchRunsSince(automation.id, new Date(since), signal),
      staleTime: 5 * 60 * 1000,
      retry: false,
      refetchOnWindowFocus: false,
      meta: { disableToast: true },
    })),
    combine: (results) => {
      const runs = results.flatMap((result) => result.data ?? []);
      return {
        isLoading: results.some((result) => result.isLoading),
        isError: results.some((result) => result.isError),
        days: days.map((day) => {
          const onDay = runs.filter(
            (run) => createdAt(run).toDateString() === day.toDateString(),
          );
          const count = (status: AutomationRunStatus) =>
            onDay.filter((run) => run.status === status).length;
          return {
            day,
            completed: count(AutomationRunStatus.COMPLETED),
            failed: count(AutomationRunStatus.FAILED),
          };
        }),
      };
    },
  });
}
