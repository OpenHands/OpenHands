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
import type {
  PullRequestChecksResult,
  PullRequestDisplayState,
} from "#/api/pull-request-status-service";
import { usePullRequestStatus } from "#/hooks/query/use-pull-request-status";
import { I18nKey } from "#/i18n/declaration";
import type { Provider } from "#/types/settings";
import { statusToneBadgeClassName } from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

interface StatusDisplay {
  label: I18nKey;
  Icon: LucideIcon;
  className: string;
}

const STATE_DISPLAY: Record<PullRequestDisplayState, StatusDisplay> = {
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

const CHECKS_DISPLAY: Record<PullRequestChecksResult, StatusDisplay> = {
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
  repository: string;
  provider: Provider;
  number: number;
}

/**
 * State pill and CI mark for one Overview pull request row. Renders nothing
 * while the status loads or when it is unavailable, so the row keeps its
 * plain link. Both labels are text in the row, so they are part of the
 * row link's accessible name.
 */
export function ConversationOverviewPullRequestStatus({
  repository,
  provider,
  number,
}: ConversationOverviewPullRequestStatusProps) {
  const { t } = useTranslation("openhands");
  const { data: status } = usePullRequestStatus(repository, provider, number);

  if (!status) return null;

  const state = STATE_DISPLAY[status.state];
  const checks = CHECKS_DISPLAY[status.checks];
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
