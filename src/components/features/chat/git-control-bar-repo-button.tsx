import { Folder } from "lucide-react";
import { useTranslation } from "react-i18next";
import { constructRepositoryUrl, cn } from "#/utils/utils";
import { Provider } from "#/types/settings";
import { I18nKey } from "#/i18n/declaration";
import { GitProviderIcon } from "#/components/shared/git-provider-icon";
import { GitExternalLinkIcon } from "./git-external-link-icon";
import RepoForkedIcon from "#/icons/repo-forked.svg?react";
import { useSettings } from "#/hooks/query/use-settings";

interface GitControlBarRepoButtonProps {
  selectedRepository: string | null | undefined;
  gitProvider: Provider | null | undefined;
  workspaceName?: string | null;
  emptyStateLabel?: string;
  onClick?: () => void;
  disabled?: boolean;
}

export function GitControlBarRepoButton({
  selectedRepository,
  gitProvider,
  workspaceName,
  emptyStateLabel: _emptyStateLabel,
  onClick,
  disabled,
}: GitControlBarRepoButtonProps) {
  const { t } = useTranslation("openhands");
  const { data: settings } = useSettings();

  // Render as an external link only when we know both the repo and the
  // provider (so the URL is well-defined). Local-workspace fallbacks may
  // populate `selectedRepository` without a provider; in that case we still
  // show the repo name but keep the button non-link styling.
  const hasLinkableRepo = !!selectedRepository && !!gitProvider;

  // Get the host for the current provider from settings
  const providerHost = gitProvider
    ? settings?.provider_tokens_set[gitProvider]
    : null;

  const repositoryUrl = hasLinkableRepo
    ? constructRepositoryUrl(gitProvider, selectedRepository, providerHost)
    : undefined;

  const showConnectRepoCta = !selectedRepository && !workspaceName;
  const buttonText =
    selectedRepository || workspaceName || t(I18nKey.COMMON$CONNECT_REPO);

  if (hasLinkableRepo) {
    return (
      <a
        href={repositoryUrl}
        target="_blank"
        rel="noopener noreferrer"
        className={cn(
          "group flex h-6 flex-row items-center justify-between gap-1.5 px-2.5 rounded-pill flex-1 truncate relative",
          "border border-border-subtle bg-contrast/8 hover:border-border cursor-pointer",
        )}
      >
        <div className="flex size-3.5 items-center justify-center shrink-0">
          <GitProviderIcon
            gitProvider={gitProvider as Provider}
            className="size-3.5 inline-flex"
          />
        </div>
        <div
          className="font-normal text-contrast text-xs leading-5 truncate flex-1 min-w-0"
          title={buttonText}
        >
          {buttonText}
        </div>
        <GitExternalLinkIcon />
      </a>
    );
  }

  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={cn(
        "group flex h-6 flex-row items-center justify-between gap-1.5 px-2.5 rounded-pill truncate relative",
        "border border-border-subtle bg-contrast/8 dark:border-git-control text-contrast",
        disabled
          ? "cursor-default opacity-80"
          : "cursor-pointer hover:border-muted dark:hover:border-border-subtle",
      )}
    >
      <div className="flex size-3.5 items-center justify-center shrink-0 text-contrast">
        {showConnectRepoCta ? (
          <RepoForkedIcon
            width={14}
            height={14}
            aria-hidden
            data-testid="git-control-bar-connect-repo-icon"
          />
        ) : (
          <Folder className="size-3.5" strokeWidth={1.85} aria-hidden />
        )}
      </div>
      <div
        className="font-normal text-contrast text-xs leading-5 truncate flex-1 min-w-0"
        title={buttonText}
      >
        {buttonText}
      </div>
    </button>
  );
}
