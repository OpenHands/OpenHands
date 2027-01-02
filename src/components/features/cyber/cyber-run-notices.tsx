import { useTranslation } from "react-i18next";
import { Info, TriangleAlert } from "lucide-react";
import type { CyberRun } from "#/api/cloud/cyber-service.api";
import {
  isCyberRunActive,
  useCyberRun,
  useCyberRunFindings,
} from "#/hooks/query/use-cyber-run";
import { useConversationId } from "#/hooks/use-conversation-id";
import { I18nKey } from "#/i18n/declaration";
import { statusToneBannerClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

const FINDINGS_SO_FAR_KEY = "CYBER$FINDINGS_SO_FAR";
const FIXING_TITLE_KEY = "CYBER$FIXING_TITLE";

const PHASES = [
  {
    id: "discover",
    labelKey: I18nKey.CYBER$PHASE_DISCOVER,
    nowKey: I18nKey.CYBER$PHASE_DISCOVERING,
    width: "w-1/3",
  },
  {
    id: "check",
    labelKey: I18nKey.CYBER$PHASE_CHECK,
    nowKey: I18nKey.CYBER$PHASE_CHECKING,
    width: "w-2/3",
  },
  {
    id: "report",
    labelKey: I18nKey.CYBER$PHASE_REPORT,
    nowKey: I18nKey.CYBER$PHASE_REPORTING,
    width: "w-full",
  },
] as const;

function stoppedBodyKey(run: CyberRun): I18nKey {
  if (run.status === "failed") return I18nKey.CYBER$FAILED_BODY;
  if (run.stop_reason === "user") return I18nKey.CYBER$STOPPED_BY_YOU_BODY;
  if (run.stop_reason === "time_limit") return I18nKey.CYBER$TIME_LIMIT_BODY;
  return I18nKey.CYBER$LAPSED_BODY;
}

/**
 * What the chat of a security test says about the test itself: which step it
 * is on while it runs, why it stopped when it did, and which fixes are under
 * way. Nothing for a conversation that is not a security test.
 */
export function CyberRunNotices() {
  const { t } = useTranslation("openhands");
  const { conversationId } = useConversationId();
  const { data: run } = useCyberRun(conversationId);
  const { data: findings } = useCyberRunFindings(run);
  if (!run) return null;

  const count = findings?.items.length ?? 0;
  const stoppedByUser = run.stop_reason === "user";
  const StoppedIcon = stoppedByUser ? Info : TriangleAlert;
  const fixes = (findings?.items ?? []).flatMap((finding) =>
    finding.fix ? [finding.fix] : [],
  );
  const phaseIndex = Math.max(
    0,
    PHASES.findIndex((phase) => phase.id === run.phase),
  );
  const phase = PHASES[phaseIndex];

  return (
    <div data-testid="cyber-run-notices" className="flex flex-col gap-3 pt-4">
      {isCyberRunActive(run) ? (
        <div
          role="status"
          data-testid="cyber-run-progress"
          className="flex flex-col gap-2 rounded-xl border border-border bg-base-secondary p-4"
        >
          <div className="flex items-center justify-between gap-3 text-sm">
            <span className="font-semibold text-foreground">
              {t(I18nKey.CYBER$PROGRESS_STEP, {
                step: phaseIndex + 1,
                total: PHASES.length,
                name: t(phase.nowKey),
              })}
            </span>
            <span className="text-xs text-muted">
              {t(FINDINGS_SO_FAR_KEY, { count })}
            </span>
          </div>
          <div className="h-1 w-full overflow-hidden rounded-full bg-tertiary">
            <div
              className={cn(
                "h-full rounded-full bg-primary transition-all duration-300 motion-reduce:transition-none",
                phase.width,
              )}
            />
          </div>
          <div className="flex justify-between text-xs text-muted">
            {PHASES.map((step) => (
              <span key={step.id}>{t(step.labelKey)}</span>
            ))}
          </div>
        </div>
      ) : null}

      {run.status === "stopped" || run.status === "failed" ? (
        <p
          // The person's own stop is told calmly; a stop they did not ask
          // for is an alert.
          role={stoppedByUser ? "status" : "alert"}
          data-testid="cyber-run-stopped"
          className={cn(
            "flex items-start gap-2 rounded-lg px-3 py-2 text-sm",
            statusToneBannerClassName[stoppedByUser ? "warning" : "danger"],
          )}
        >
          <StoppedIcon className="mt-0.5 size-4 shrink-0" aria-hidden />
          <span>
            <strong className="font-semibold">
              {t(
                stoppedByUser
                  ? I18nKey.CYBER$STOPPED_BY_YOU_TITLE
                  : I18nKey.CYBER$STOPPED_TITLE,
              )}
            </strong>{" "}
            {t(stoppedBodyKey(run), { hostname: run.hostname })}
          </span>
        </p>
      ) : null}

      {fixes.length > 0 ? (
        <div
          data-testid="cyber-run-fixing"
          className="flex flex-col gap-1 rounded-xl border border-border bg-base-secondary p-4"
        >
          <span className="text-sm font-semibold text-foreground">
            {t(FIXING_TITLE_KEY, {
              count: fixes.length,
              repository: fixes[0].repository,
            })}
          </span>
          <span className="text-xs text-muted">
            {t(I18nKey.CYBER$FIXING_BODY)}
          </span>
        </div>
      ) : null}
    </div>
  );
}
