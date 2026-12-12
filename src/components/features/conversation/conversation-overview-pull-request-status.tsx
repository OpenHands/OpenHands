import {
  CircleCheck,
  CircleMinus,
  CircleX,
  Clock,
  GitMerge,
  GitPullRequest,
  GitPullRequestClosed,
  GitPullRequestDraft,
  type LucideIcon,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import type { PullRequestStatus } from "#/api/git-service/pull-request-status.api";
import { I18nKey } from "#/i18n/declaration";
import { statusToneBadgeClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

interface StatusDisplay {
  label: I18nKey;
  Icon: LucideIcon;
  className: string;
}

/** The state a row shows: an open draft reads as `draft`. */
type DisplayState = PullRequestStatus["state"] | "draft";

const STATE_DISPLAY: Record<DisplayState, StatusDisplay> = {
  open: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_OPEN,
    Icon: GitPullRequest,
    className: cn(
      statusToneBadgeClassName.success,
      "dark:bg-semantic-success/15 dark:text-semantic-success",
    ),
  },
  draft: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_DRAFT,
    Icon: GitPullRequestDraft,
    className: "bg-surface-raised text-muted",
  },
  merged: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_MERGED,
    Icon: GitMerge,
    className: cn(
      statusToneBadgeClassName.info,
      "dark:bg-info/15 dark:text-info",
    ),
  },
  closed: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_STATE_CLOSED,
    Icon: GitPullRequestClosed,
    className: cn(
      statusToneBadgeClassName.danger,
      "dark:bg-semantic-danger/15 dark:text-danger",
    ),
  },
};

const CHECKS_DISPLAY: Record<PullRequestStatus["checks"], StatusDisplay> = {
  success: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_SUCCESS,
    Icon: CircleCheck,
    className: "text-semantic-success",
  },
  failure: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_FAILURE,
    Icon: CircleX,
    className: "text-danger",
  },
  pending: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_PENDING,
    Icon: Clock,
    className: "text-warning",
  },
  none: {
    label: I18nKey.CONVERSATION$OVERVIEW_PULL_REQUEST_CHECKS_NONE,
    Icon: CircleMinus,
    className: "text-muted",
  },
};

interface ConversationOverviewPullRequestStatusProps {
  number: number;
  /** Missing while the state loads or when it cannot be read. */
  status: PullRequestStatus | undefined;
}

/**
 * State pill and CI mark for one Overview pull request row. Renders nothing
 * without a status, so the row keeps its plain link. Both labels are text in
 * the row, so they are part of the row link's accessible name.
 */
export function ConversationOverviewPullRequestStatus({
  number,
  status,
}: ConversationOverviewPullRequestStatusProps) {
  const { t } = useTranslation("openhands");

  if (!status) return null;

  // A newer server may report a value this Canvas has no label for.
  const state: StatusDisplay | undefined =
    STATE_DISPLAY[
      status.state === "open" && status.draft ? "draft" : status.state
    ];
  const checks: StatusDisplay | undefined = CHECKS_DISPLAY[status.checks];
  if (!state || !checks) return null;

  const checksLabel = t(checks.label);

  return (
    <span
      data-testid={`conversation-overview-pull_requests-status-${number}`}
      className="flex shrink-0 items-center gap-1.5"
    >
      <span
        className={cn(
          "inline-flex items-center gap-1 rounded-full py-0.5 pl-1 pr-1.5",
          "text-3xs font-medium leading-none",
          state.className,
        )}
      >
        <state.Icon className="size-3 shrink-0" aria-hidden />
        {t(state.label)}
      </span>
      <span
        title={checksLabel}
        className={cn("inline-flex items-center", checks.className)}
      >
        <checks.Icon className="size-3.5 shrink-0" aria-hidden />
        <span className="sr-only">{checksLabel}</span>
      </span>
    </span>
  );
}
