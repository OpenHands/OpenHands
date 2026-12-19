import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import XMarkIcon from "#/icons/x-mark.svg?react";
import {
  useBashCommandLogs,
  type SandboxIssue,
} from "#/hooks/query/use-bash-command-logs";
import type { BashOutput } from "@openhands/typescript-client";
import { modalTitleLgMediumClassName } from "#/utils/modal-classes";
import {
  AutomationRunStatus,
  type Automation,
  type AutomationRun,
  type AutomationRunStatusDetail,
} from "#/types/automation";
import {
  getAutomationRunDisplay,
  getAutomationRunTaskSummary,
} from "#/utils/automation-run-display";
import { DebugAutomationButton } from "./debug-automation-button";
import { RunStatusBadge } from "./run-status-badge";

/**
 * Localized empty-state message key for each `SandboxIssue` reason.
 * Centralised so we don't sprinkle conditional renders for each code.
 */
const SANDBOX_ISSUE_I18N: Record<SandboxIssue, I18nKey> = {
  missing: I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_MISSING,
  paused: I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_PAUSED,
  starting: I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_STARTING,
  errored: I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_ERROR,
  unreachable: I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_UNREACHABLE,
};

type LogTab = "stdout" | "stderr";

function isActiveRunStatus(status: AutomationRunStatus | undefined): boolean {
  return (
    status === AutomationRunStatus.PENDING ||
    status === AutomationRunStatus.RUNNING
  );
}

interface RunLogsModalProps {
  /** Conversation that owns the bash command. */
  conversationId: string | null;
  /**
   * Cloud sandbox that ran the command; the runtime handle for runs with
   * no conversation (script automations).
   */
  sandboxId?: string | null;
  /**
   * Bash command id to fetch logs for; null when the run has not dispatched
   * (or never dispatched) a runner command.
   */
  bashCommandId: string | null;
  isOpen: boolean;
  onClose: () => void;
  /** The run these logs belong to; enables the debug action for failed runs. */
  run?: AutomationRun;
  /** The parent automation, used to add context to the debug prompt. */
  automation?: Automation;
}

function concatStream(outputs: BashOutput[], key: "stdout" | "stderr"): string {
  // Outputs come back from the API sorted by timestamp, but pages can
  // arrive out-of-order, so re-sort by (timestamp, order) before
  // concatenating to keep the stream chronological.
  return [...outputs]
    .sort((a, b) => {
      const ts = a.timestamp.localeCompare(b.timestamp);
      if (ts !== 0) return ts;
      return (a.order ?? 0) - (b.order ?? 0);
    })
    .map((output) => output[key] ?? "")
    .join("");
}

function stringifyDetailValue(value: unknown): string | null {
  if (typeof value === "string") return value.trim() || null;
  if (typeof value === "number" || typeof value === "boolean") {
    return String(value);
  }
  return null;
}

function formatStatusDetail(
  statusDetail: AutomationRunStatusDetail | null | undefined,
): string | null {
  if (!statusDetail) return null;
  const primary =
    stringifyDetailValue(statusDetail.formatted_detail) ??
    stringifyDetailValue(statusDetail.detail);
  const context = [
    stringifyDetailValue(statusDetail.phase),
    stringifyDetailValue(statusDetail.kind),
    stringifyDetailValue(statusDetail.source),
    stringifyDetailValue(statusDetail.operation),
    stringifyDetailValue(statusDetail.code),
    stringifyDetailValue(statusDetail.status_code),
  ].filter(Boolean);

  if (primary && context.length > 0) {
    return `${primary} (${context.join(" · ")})`;
  }
  if (primary) return primary;
  if (context.length > 0) return context.join(" · ");
  return JSON.stringify(statusDetail);
}

function RunInspectionSummary({ run }: { run: AutomationRun | undefined }) {
  const { t } = useTranslation("openhands");
  if (!run) return null;

  const display = getAutomationRunDisplay(run);
  const taskSummary =
    run.status === AutomationRunStatus.COMPLETED
      ? display.summary
      : getAutomationRunTaskSummary(run);
  const taskMetadataText = display.customTaskMetadataText;
  const taskStatus =
    run.status === AutomationRunStatus.COMPLETED || display.taskOutcome
      ? display.badgeStatus
      : null;
  const systemError = run.error_detail?.trim() || null;
  const statusDetail = formatStatusDetail(run.status_detail);
  const hasSystemDetails = systemError || statusDetail;

  return (
    <dl className="mt-4 grid gap-3 rounded-lg border border-border bg-surface-deep dark:bg-black/20 p-3 text-xs">
      <div className="grid gap-1 sm:run-log-detail-columns sm:items-center">
        <dt className="text-muted">
          {t(I18nKey.AUTOMATIONS$DETAIL$RUN_LABEL)}
        </dt>
        <dd>
          <span className="inline-flex rounded-md bg-surface-raised px-2 py-0.5 font-mono text-3xs font-medium text-muted">
            {run.status}
          </span>
        </dd>
      </div>
      {run.sandbox_id ? (
        <div className="grid gap-1 sm:run-log-detail-columns sm:items-center">
          <dt className="text-muted">
            {t(I18nKey.AUTOMATIONS$DETAIL$SANDBOX_LABEL)}
          </dt>
          <dd
            data-testid="automation-run-sandbox-id"
            className="min-w-0 break-all font-mono text-content"
          >
            {run.sandbox_id}
          </dd>
        </div>
      ) : null}
      <div className="grid gap-1 sm:run-log-detail-columns sm:items-start">
        <dt className="pt-0.5 text-muted">
          {t(I18nKey.AUTOMATIONS$DETAIL$TASK_LABEL)}
        </dt>
        <dd className="min-w-0 space-y-2">
          {taskStatus ? <RunStatusBadge status={taskStatus} compact /> : null}
          {taskSummary ? (
            <p className="break-words text-content">{taskSummary}</p>
          ) : taskMetadataText ? (
            <p className="text-muted">
              {t(I18nKey.AUTOMATIONS$DETAIL$CUSTOM_TASK_METADATA)}
            </p>
          ) : (
            <p className="text-muted">
              {t(I18nKey.AUTOMATIONS$DETAIL$NO_TASK_OUTCOME)}
            </p>
          )}
          {taskMetadataText ? (
            <div className="min-w-0 space-y-1">
              <p className="text-muted">
                {t(I18nKey.AUTOMATIONS$DETAIL$TASK_METADATA)}
              </p>
              <pre
                data-testid="automation-task-metadata"
                className="max-h-48 overflow-auto whitespace-pre-wrap break-words rounded-md border border-border bg-surface-deep dark:bg-black/30 p-2 font-mono text-2xs leading-4 text-content"
              >
                {taskMetadataText}
              </pre>
            </div>
          ) : null}
        </dd>
      </div>
      <div className="grid gap-1 sm:run-log-detail-columns sm:items-start">
        <dt className="pt-0.5 text-muted">
          {t(I18nKey.AUTOMATIONS$DETAIL$SYSTEM_LABEL)}
        </dt>
        <dd className="min-w-0 space-y-1 break-words text-content">
          {hasSystemDetails ? (
            <>
              {systemError ? (
                <p>
                  <span className="text-muted">
                    {t(I18nKey.COMMON$ERROR)}:{" "}
                  </span>
                  {systemError}
                </p>
              ) : null}
              {statusDetail ? (
                <p>
                  <span className="text-muted">
                    {t(I18nKey.AUTOMATIONS$DETAIL$STATUS_DETAIL)}:{" "}
                  </span>
                  {statusDetail}
                </p>
              ) : null}
            </>
          ) : (
            <p className="text-muted">
              {t(I18nKey.AUTOMATIONS$DETAIL$NO_SYSTEM_ISSUES)}
            </p>
          )}
        </dd>
      </div>
    </dl>
  );
}

export function RunLogsModal({
  conversationId,
  sandboxId,
  bashCommandId,
  isOpen,
  onClose,
  run,
  automation,
}: RunLogsModalProps) {
  const { t } = useTranslation("openhands");
  const [activeTab, setActiveTab] = useState<LogTab>("stdout");
  const isRunActive = isActiveRunStatus(run?.status);

  const {
    data: outputs,
    isTruncated,
    hasFinalOutput,
    isAuthError,
    isFetching,
    isResolvingConversation,
    sandboxIssue,
    conversationMissing,
    error,
  } = useBashCommandLogs({
    conversationId,
    sandboxId,
    bashCommandId,
    enabled: isOpen,
    isRunActive,
  });

  // Reset to the default tab whenever the modal opens for a different run.
  useEffect(() => {
    if (isOpen) setActiveTab("stdout");
  }, [isOpen, bashCommandId]);

  // Close on Escape.
  useEffect(() => {
    if (!isOpen) return undefined;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [isOpen, onClose]);

  const { stdout, stderr } = useMemo(() => {
    if (!outputs) return { stdout: "", stderr: "" };
    return {
      stdout: concatStream(outputs, "stdout"),
      stderr: concatStream(outputs, "stderr"),
    };
  }, [outputs]);

  if (!isOpen) return null;

  const loading = isResolvingConversation || (isFetching && !outputs);
  const noBashCommand = !bashCommandId;
  const activeBody = activeTab === "stdout" ? stdout : stderr;
  // An active run whose runner has published nothing yet is waiting, not
  // empty: "(no output)" is reserved for output that is known to be final.
  const awaitingOutput =
    isRunActive && !hasFinalOutput && (outputs?.length ?? 0) === 0;

  const tabBaseClass =
    "border-b-2 px-3 py-2 text-sm font-normal transition-colors focus:outline-none";
  const tabActiveClass = "border-(--oh-primary) text-contrast";
  const tabInactiveClass = "border-transparent text-muted hover:text-content";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label={t(I18nKey.AUTOMATIONS$DETAIL$LOGS_TITLE)}
    >
      <div
        className="absolute inset-0 bg-black/60"
        onClick={onClose}
        onKeyDown={(e) => {
          if (e.key === "Escape") onClose();
        }}
        role="presentation"
      />
      <div
        data-testid="run-logs-body"
        className="relative flex dialog-content-height w-full max-w-3xl flex-col overflow-y-auto overscroll-contain rounded-xl border border-border bg-surface"
      >
        <div className="sticky top-0 z-10 flex shrink-0 items-center justify-between gap-4 bg-surface px-6 pb-4 pt-6">
          <h2 className={modalTitleLgMediumClassName}>
            {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_TITLE)}
          </h2>
          <button
            type="button"
            onClick={onClose}
            className="text-muted hover:text-foreground"
            aria-label={t(I18nKey.AUTOMATIONS$CANCEL)}
          >
            <XMarkIcon className="size-5" />
          </button>
        </div>

        <div className="px-6 pb-6">
          <RunInspectionSummary run={run} />

          <h3 className="mt-5 text-sm font-medium text-content">
            {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_RUNNER_OUTPUT_TITLE)}
          </h3>
          <p className="mt-1 text-xs text-muted">
            {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_RUNNER_OUTPUT_HINT)}
          </p>

          <div
            role="tablist"
            aria-label={t(I18nKey.AUTOMATIONS$DETAIL$LOGS_TITLE)}
            className="mt-4 flex gap-1 border-b border-border"
          >
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "stdout"}
              aria-controls="run-logs-panel-stdout"
              id="run-logs-tab-stdout"
              tabIndex={activeTab === "stdout" ? 0 : -1}
              onClick={() => setActiveTab("stdout")}
              className={`${tabBaseClass} ${
                activeTab === "stdout" ? tabActiveClass : tabInactiveClass
              }`}
            >
              {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_TAB_OUTPUT)}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeTab === "stderr"}
              aria-controls="run-logs-panel-stderr"
              id="run-logs-tab-stderr"
              tabIndex={activeTab === "stderr" ? 0 : -1}
              onClick={() => setActiveTab("stderr")}
              className={`${tabBaseClass} ${
                activeTab === "stderr" ? tabActiveClass : tabInactiveClass
              }`}
            >
              {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_TAB_ERROR)}
            </button>
          </div>

          <div
            role="tabpanel"
            id={`run-logs-panel-${activeTab}`}
            aria-labelledby={`run-logs-tab-${activeTab}`}
            className="mt-3 automation-log-min-height rounded-lg border border-border bg-surface-deep dark:bg-black/40 p-4 font-mono text-xs"
          >
            {noBashCommand && (
              <p
                data-testid={
                  isRunActive
                    ? "run-logs-waiting-for-runner"
                    : "run-logs-no-command"
                }
                className="text-muted italic"
              >
                {t(
                  isRunActive
                    ? I18nKey.AUTOMATIONS$DETAIL$LOGS_WAITING_FOR_RUNNER
                    : I18nKey.AUTOMATIONS$DETAIL$LOGS_NO_COMMAND,
                )}
              </p>
            )}

            {!noBashCommand && conversationMissing && (
              <p className="text-muted italic">
                {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_CONVERSATION_MISSING)}
              </p>
            )}

            {!noBashCommand && !conversationMissing && sandboxIssue && (
              <p
                data-testid={`run-logs-sandbox-issue-${sandboxIssue}`}
                className="text-muted italic"
              >
                {t(SANDBOX_ISSUE_I18N[sandboxIssue])}
              </p>
            )}

            {!noBashCommand &&
              !conversationMissing &&
              !sandboxIssue &&
              loading && (
                <p className="text-muted italic">
                  {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_LOADING)}
                </p>
              )}

            {!noBashCommand &&
              !conversationMissing &&
              !sandboxIssue &&
              !loading &&
              error && (
                <p data-testid="run-logs-error" className="text-danger">
                  {isAuthError
                    ? t(I18nKey.AUTOMATIONS$DETAIL$LOGS_AUTH_ERROR)
                    : `${t(I18nKey.AUTOMATIONS$DETAIL$LOGS_ERROR)}: ${String(error)}`}
                </p>
              )}

            {!loading && !sandboxIssue && !error && outputs && isTruncated && (
              <p
                data-testid="run-logs-truncated"
                role="status"
                className="mb-3 font-sans text-muted"
              >
                {t(I18nKey.AUTOMATIONS$DETAIL$LOGS_TRUNCATED)}
              </p>
            )}

            {!loading && !sandboxIssue && !error && outputs && (
              <pre
                data-testid={`run-logs-output-${activeTab}`}
                className={`whitespace-pre-wrap break-words ${
                  activeTab === "stderr" ? "text-danger" : "text-content"
                }`}
              >
                {activeBody.length > 0 ? (
                  activeBody
                ) : (
                  <span
                    data-testid={
                      awaitingOutput
                        ? "run-logs-waiting-for-output"
                        : "run-logs-empty"
                    }
                    className="text-muted italic"
                  >
                    {t(
                      awaitingOutput
                        ? I18nKey.AUTOMATIONS$DETAIL$LOGS_WAITING_FOR_OUTPUT
                        : I18nKey.AUTOMATIONS$DETAIL$LOGS_EMPTY,
                    )}
                  </span>
                )}
              </pre>
            )}
          </div>

          {run?.status === AutomationRunStatus.FAILED && (
            <div className="mt-4 flex justify-end">
              <DebugAutomationButton
                run={run}
                automation={automation}
                stderr={stderr}
              />
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
