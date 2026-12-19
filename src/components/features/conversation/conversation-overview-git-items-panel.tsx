import { ExternalLink } from "lucide-react";
import { useTranslation } from "react-i18next";
import {
  GitProviderItemsService,
  type GitProviderItem,
} from "#/api/git-provider-items-service";
import {
  githubPullRequest,
  pullRequestRef,
  usePullRequestStatuses,
} from "#/hooks/query/use-pull-request-status";
import {
  useGitProviderHost,
  useRepositoryIssues,
  useRepositoryPullRequests,
} from "#/hooks/query/use-repository-git-items";
import { useConversationPrimaryRepository } from "#/hooks/use-conversation-primary-repository";
import { I18nKey } from "#/i18n/declaration";
import { cn, getProviderName } from "#/utils/utils";
import { extensionModuleEmptyStateClassName } from "#/utils/extension-module-card-classes";
import { CONVERSATION_OVERVIEW_DRAWER_SECTION } from "./conversation-overview-drawer.types";
import { ConversationOverviewPullRequestStatus } from "./conversation-overview-pull-request-status";

interface ConversationOverviewGitItemsPanelProps {
  kind: "pull_requests" | "issues";
}

const EXTERNAL_LINK_ICON_CLASSNAME = cn(
  "size-3.5 shrink-0 text-muted",
  "opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible:opacity-100",
);

function useGitItemsExternalListUrl(kind: "pull_requests" | "issues") {
  const { repository, provider, remoteHost } =
    useConversationPrimaryRepository();
  const { host } = useGitProviderHost(provider, remoteHost);

  if (!repository || !provider) {
    return null;
  }

  return kind === CONVERSATION_OVERVIEW_DRAWER_SECTION.pull_requests
    ? GitProviderItemsService.constructPullRequestsListUrl(
        provider,
        repository,
        host,
      )
    : GitProviderItemsService.constructIssuesListUrl(
        provider,
        repository,
        host,
      );
}

export function ConversationOverviewGitItemsHeaderLink({
  kind,
}: ConversationOverviewGitItemsPanelProps) {
  const { t } = useTranslation("openhands");
  const { provider } = useConversationPrimaryRepository();
  const externalListUrl = useGitItemsExternalListUrl(kind);

  if (!externalListUrl || !provider) {
    return null;
  }

  return (
    <a
      href={externalListUrl}
      target="_blank"
      rel="noreferrer"
      data-testid={`conversation-overview-${kind}-open-external`}
      className={cn(
        "inline-flex h-7 min-h-7 shrink-0 items-center gap-1.5 whitespace-nowrap",
        "px-1 text-xs text-muted transition-colors",
        "hover:text-foreground",
      )}
    >
      {t(I18nKey.CONVERSATION$OVERVIEW_VIEW_ON_PROVIDER, {
        provider: getProviderName(provider),
      })}
      <ExternalLink className="size-3.5" aria-hidden />
    </a>
  );
}

export function ConversationOverviewGitItemsPanel({
  kind,
}: ConversationOverviewGitItemsPanelProps) {
  const { t } = useTranslation("openhands");
  const { repository, provider, remoteHost, isConnected } =
    useConversationPrimaryRepository();
  const { host, isResolved } = useGitProviderHost(provider, remoteHost);

  const pullRequestsQuery = useRepositoryPullRequests(
    repository,
    provider,
    host,
    isResolved,
  );
  const issuesQuery = useRepositoryIssues(
    repository,
    provider,
    host,
    isResolved,
  );

  const query =
    kind === CONVERSATION_OVERVIEW_DRAWER_SECTION.pull_requests
      ? pullRequestsQuery
      : issuesQuery;

  // Only a GitHub pull request has a state to read; any other row keeps its
  // plain link.
  const pullRequestOf = (item: GitProviderItem) =>
    kind === CONVERSATION_OVERVIEW_DRAWER_SECTION.pull_requests &&
    repository &&
    provider
      ? githubPullRequest(repository, provider, item.number)
      : null;
  const statuses = usePullRequestStatuses(
    (pullRequestsQuery.data ?? []).flatMap((item) => pullRequestOf(item) ?? []),
  );
  const statusOf = (item: GitProviderItem) => {
    const pullRequest = pullRequestOf(item);
    return pullRequest ? statuses.get(pullRequestRef(pullRequest)) : undefined;
  };

  if (!isConnected || !repository || !provider) {
    return (
      <p
        data-testid="conversation-overview-git-items-unavailable"
        className={cn(
          extensionModuleEmptyStateClassName,
          "px-4 py-6 text-center text-sm",
        )}
      >
        {t(I18nKey.CONVERSATION$OVERVIEW_GIT_UNAVAILABLE)}
      </p>
    );
  }

  return (
    <div
      data-testid={`conversation-overview-${kind}-panel`}
      className="min-h-0 flex-1 overflow-y-auto px-2 py-2"
    >
      {query.isLoading ? (
        <p className="px-2 py-4 text-sm text-muted">
          {t(I18nKey.HOME$LOADING)}
        </p>
      ) : query.isError ? (
        <p
          data-testid={`conversation-overview-${kind}-error`}
          className={cn(
            extensionModuleEmptyStateClassName,
            "px-2 py-6 text-center text-sm",
          )}
        >
          {t(I18nKey.CONVERSATION$OVERVIEW_GIT_ITEMS_ERROR)}
        </p>
      ) : query.data && query.data.length > 0 ? (
        <ul className="flex flex-col gap-0.5">
          {query.data.map((item) => (
            <li key={item.id}>
              <a
                href={item.url}
                target="_blank"
                rel="noreferrer"
                data-testid={`conversation-overview-${kind}-item-${item.number}`}
                className={cn(
                  "group flex min-w-0 items-center gap-2 rounded-md px-2 py-2",
                  "transition-colors hover:bg-contrast/5",
                )}
              >
                <span className="shrink-0 text-sm tabular-nums text-muted">
                  #{item.number}
                </span>
                <span className="min-w-0 flex-1 truncate text-sm text-foreground">
                  {item.title}
                </span>
                <ConversationOverviewPullRequestStatus
                  number={item.number}
                  status={statusOf(item)}
                />
                <ExternalLink
                  className={EXTERNAL_LINK_ICON_CLASSNAME}
                  aria-hidden
                />
              </a>
            </li>
          ))}
        </ul>
      ) : (
        <p
          data-testid={`conversation-overview-${kind}-empty`}
          className={cn(
            extensionModuleEmptyStateClassName,
            "px-2 py-6 text-center text-sm",
          )}
        >
          {kind === CONVERSATION_OVERVIEW_DRAWER_SECTION.pull_requests
            ? t(I18nKey.CONVERSATION$OVERVIEW_PULL_REQUESTS_EMPTY)
            : t(I18nKey.CONVERSATION$OVERVIEW_ISSUES_EMPTY)}
        </p>
      )}
    </div>
  );
}
