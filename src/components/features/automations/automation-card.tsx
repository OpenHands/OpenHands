import { Tooltip } from "#/components/shared/tooltip";
import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { Automation } from "#/types/automation";
import { getAutomationRunDisplay } from "#/utils/automation-run-display";
import { KebabMenu } from "./kebab-menu";
import { useAutomationAccess } from "#/hooks/use-automation-access";
import { useNavigation } from "#/context/navigation-context";
import { withFactoryContext } from "#/constants/factories";
import { useFactoryContext } from "#/hooks/use-factory-context";
import PlayIcon from "#/icons/play.svg?react";
import { SkillCardPillRow } from "#/components/features/skills/skill-card-pill-row";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { cn } from "#/utils/utils";
import { formatRelativeTime } from "#/utils/format-relative-time";
import { buildAutomationMetadataPills } from "./build-automation-pills";
import { buildAutomationMenuItems } from "./build-automation-menu-items";
import { automationIconActionButtonClassName } from "./automation-action-button-classes";
import {
  AutomationPendingCount,
  AutomationRunStats,
} from "./automation-run-insights";
import {
  automationCardStatusStripClassName,
  automationCardStatusSummaryClassName,
} from "./automation-view-mode";
import {
  extensionModuleCardInteractiveClassName,
  extensionModuleCardSurfaceClassName,
} from "#/utils/extension-module-card-classes";
import { toLatestRunState } from "./to-latest-run-state";
import { RunPhase, shouldShowRunPhase } from "./detail/run-phase";
import { resolveAutomationImpactStatement } from "#/utils/automation-catalog";
import { RunStatusBadge } from "./detail/run-status-badge";
import { ActiveStatusBadge } from "./detail/active-status-badge";
import { AutomationRunActivitySparkline } from "#/components/features/home/featured-automations/automation-run-activity-sparkline";
import type { RunSummaryState } from "#/manifests/automation-insights";
import type { InterfaceListInsights } from "#/manifests/types";
import {
  getLastRunTimestamp,
  shortenAutomationRunSummary,
  shouldShowAutomationRunSummaryHovercard,
} from "#/components/features/home/featured-automations/automation-run-health";
import { isDraftAutomation } from "#/utils/automation-state";
import { describeSchedule } from "#/utils/automation-trigger-description";

/** Run insights shown when the manifest declares the dashboard surface. */
export interface AutomationInsightsProps {
  spec: InterfaceListInsights;
  state: RunSummaryState | undefined;
}

interface AutomationCardProps {
  automation: Automation;
  onToggle: (id: string, enabled: boolean) => void;
  onRunNow: (id: string) => void;
  isRunPending?: boolean;
  onDelete: (id: string) => void;
  onExport: (automation: Automation) => void;
  onEdit?: (id: string) => void;
  /** When provided, the menu offers Change factory. */
  onChangeFactory?: (id: string) => void;
  insights?: AutomationInsightsProps;
}

export function AutomationCard({
  automation,
  onToggle,
  onRunNow,
  isRunPending = false,
  onDelete,
  onExport,
  onEdit,
  onChangeFactory,
  insights,
}: AutomationCardProps) {
  const { navigate } = useNavigation();
  const factoryContext = useFactoryContext();
  const { t, i18n } = useTranslation("openhands");
  const { canManage, canEdit, canToggle } = useAutomationAccess(automation);
  const isDraft = isDraftAutomation(automation);

  const scheduleLabel =
    describeSchedule(automation.trigger, t, i18n.language) ??
    automation.trigger.type;
  // A factory's own page lists only its automations, so naming it there is noise.
  const showFactory = automation.factory_id !== factoryContext;
  const pills = useMemo(
    () =>
      buildAutomationMetadataPills(automation, scheduleLabel, { showFactory }),
    [automation, scheduleLabel, showFactory],
  );

  const handleView = () => {
    navigate?.(
      withFactoryContext(`/automations/${automation.id}`, factoryContext),
    );
  };

  const menuItems = buildAutomationMenuItems({
    automation,
    t,
    canManage,
    canEdit,
    canToggle,
    onRunNow,
    isRunPending,
    onView: handleView,
    onExport,
    onEdit,
    onChangeFactory,
    onToggle,
    onDelete,
  });

  const runState = toLatestRunState(insights?.state);
  const impactStatement = resolveAutomationImpactStatement(
    automation,
    insights?.state?.summary?.completedTotal ?? null,
  );
  const { latestRun, recentRuns, isLoading, isError } = runState;
  const timestamp = latestRun ? getLastRunTimestamp(latestRun) : null;
  const display = latestRun ? getAutomationRunDisplay(latestRun) : null;
  const summary = display?.summary ?? null;
  const shortSummary = summary ? shortenAutomationRunSummary(summary) : null;
  const showSummaryHovercard =
    summary != null &&
    shortSummary != null &&
    shouldShowAutomationRunSummaryHovercard(summary, shortSummary);
  const showPhase = shouldShowRunPhase(latestRun?.status);
  const disableAnimation = import.meta.env.MODE === "test";
  const showDraftBadge = isDraft;

  return (
    <div
      role="link"
      tabIndex={0}
      data-testid={`automation-card-${automation.id}`}
      onClick={handleView}
      onKeyDown={(event) => {
        if (event.key === "Enter") handleView();
      }}
      className={cn(
        "group relative flex min-w-0 flex-col overflow-hidden p-4 text-left",
        extensionModuleCardSurfaceClassName,
        extensionModuleCardInteractiveClassName,
      )}
    >
      <header className="flex flex-col gap-1.5">
        <div className="flex h-8 items-center justify-between gap-3">
          <div className="flex min-w-0 flex-1 items-center gap-2">
            <h3 className="min-w-0 truncate text-sm font-semibold leading-none text-foreground">
              {automation.name}
            </h3>
            {showDraftBadge ? (
              <ActiveStatusBadge automation={automation} compact />
            ) : null}
          </div>
          <div className="flex shrink-0 items-center gap-0.5">
            {canManage ? (
              <StyledTooltip
                content={t(I18nKey.AUTOMATIONS$RUN_NOW)}
                placement="top"
              >
                <button
                  type="button"
                  data-testid={`automation-run-now-${automation.id}`}
                  aria-label={t(I18nKey.AUTOMATIONS$RUN_NOW)}
                  aria-busy={isRunPending}
                  disabled={isRunPending || !automation.enabled}
                  onClick={(event) => {
                    event.stopPropagation();
                    onRunNow(automation.id);
                  }}
                  className={automationIconActionButtonClassName}
                >
                  <PlayIcon className="size-4 shrink-0" aria-hidden />
                </button>
              </StyledTooltip>
            ) : null}
            <KebabMenu
              items={menuItems}
              triggerClassName="opacity-70 group-hover:opacity-100"
            />
          </div>
        </div>
        {automation.prompt ? (
          <p className="line-clamp-2 text-xs leading-relaxed text-text-secondary">
            {automation.prompt}
          </p>
        ) : null}
      </header>

      {pills.length > 0 || recentRuns.length > 0 ? (
        <div
          className={cn(
            "mt-3 flex items-center gap-3",
            pills.length > 0 ? "justify-between" : "justify-end",
          )}
        >
          {pills.length > 0 ? (
            <div className="min-w-0 flex-1 overflow-hidden">
              <SkillCardPillRow
                pills={pills}
                testId={`automation-pills-${automation.id}`}
              />
            </div>
          ) : null}
          {recentRuns.length > 0 ? (
            <AutomationRunActivitySparkline
              automationId={automation.id}
              runs={recentRuns}
              testId={`automation-activity-${automation.id}`}
            />
          ) : null}
        </div>
      ) : null}

      {insights ? (
        <div className={automationCardStatusStripClassName}>
          <div className="flex min-w-0 flex-1 items-center gap-2 overflow-hidden">
            {isLoading ? (
              <div
                className="h-3.5 w-3/4 animate-pulse rounded bg-surface-raised motion-reduce:animate-none"
                aria-hidden="true"
              />
            ) : null}

            {!isLoading && isError ? (
              <p className="truncate text-text-secondary">
                {t(I18nKey.FEATURED_AUTOMATIONS$STATUS_UNAVAILABLE)}
              </p>
            ) : null}

            {!isLoading && !isError && !latestRun ? (
              <p className="truncate text-text-secondary">
                {t(I18nKey.AUTOMATIONS$DETAIL$NO_RUNS)}
              </p>
            ) : null}

            {latestRun ? (
              <>
                <RunStatusBadge
                  status={display?.badgeStatus ?? latestRun.status}
                  iconOnly
                  showLabel
                />

                {showPhase ? (
                  <RunPhase currentPhase={latestRun.current_phase} />
                ) : null}

                {shortSummary ? (
                  showSummaryHovercard && summary ? (
                    <Tooltip
                      content={
                        <p className="max-w-xs whitespace-pre-wrap break-words p-2 text-xs">
                          {summary}
                        </p>
                      }
                      placement="top"
                      closeDelay={100}
                      disableAnimation={disableAnimation}
                      className="rounded-xl border border-border bg-base-secondary p-0 text-contrast shadow-xl"
                    >
                      <span
                        className={cn(
                          automationCardStatusSummaryClassName,
                          "cursor-default",
                        )}
                      >
                        {shortSummary}
                      </span>
                    </Tooltip>
                  ) : (
                    <p className={automationCardStatusSummaryClassName}>
                      {shortSummary}
                    </p>
                  )
                ) : null}
              </>
            ) : null}

            <AutomationPendingCount state={insights.state} />
          </div>

          {timestamp ? (
            <span
              data-testid={`automation-last-run-${automation.id}`}
              className="shrink-0 text-text-secondary"
            >
              {formatRelativeTime(timestamp, i18n.language, t)}
            </span>
          ) : null}
        </div>
      ) : null}

      {impactStatement ? (
        <p
          data-testid={`automation-impact-${automation.id}`}
          className="mt-3 truncate text-xs text-text-secondary"
        >
          {impactStatement}
        </p>
      ) : null}

      {insights ? (
        <div className="mt-3">
          <AutomationRunStats
            state={insights.state}
            copy={insights.spec.stats}
          />
        </div>
      ) : null}
    </div>
  );
}
