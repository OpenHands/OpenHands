import { Folder } from "lucide-react";
import { useTranslation } from "react-i18next";
import { constructRepositoryUrl, cn } from "#/utils/utils";
import { Provider } from "#/types/settings";
import { I18nKey } from "#/i18n/declaration";
import { GitProviderIcon } from "#/components/shared/git-provider-icon";
import { GitExternalLinkIcon } from "./git-external-link-icon";
import { GitChipLockIcon } from "./git-chip-lock-icon";
import RepoForkedIcon from "#/icons/repo-forked.svg?react";
import { useSettings } from "#/hooks/query/use-settings";
import {
  composerChipDisabledClassName,
  composerChipLockedClassName,
  composerChipLockedLinkClassName,
  composerChipUnselectedClassName,
} from "#/utils/form-control-classes";

interface GitControlBarRepoButtonProps {
  selectedRepository: string | null | undefined;
  gitProvider: Provider | null | undefined;
  workspaceName?: string | null;
  emptyStateLabel?: string;
  onClick?: () => void;
  disabled?: boolean;
  /**
   * Instance the repository lives on (e.g. a self-hosted GitLab host). When
   * omitted, the host of the provider's cloud connection is used.
   */
  providerHost?: string | null;
}

export function GitControlBarRepoButton({
  selectedRepository,
  gitProvider,
  workspaceName,
  emptyStateLabel: _emptyStateLabel,
  onClick,
  disabled,
  providerHost: providerHostProp,
}: GitControlBarRepoButtonProps) {
  const { t } = useTranslation("openhands");
  const { data: settings } = useSettings();

  // Render as an external link only when we know both the repo and the
  // provider (so the URL is well-defined). Local-workspace fallbacks may
  // populate `selectedRepository` without a provider; in that case we still
  // show the repo name but keep the button non-link styling.
  const hasLinkableRepo = !!selectedRepository && !!gitProvider;

  // The caller's resolved host wins; otherwise use the provider's connection.
  const providerHost =
    providerHostProp !== undefined
      ? providerHostProp
      : gitProvider
        ? settings?.provider_tokens_set[gitProvider]
        : null;

  const repositoryUrl = hasLinkableRepo
    ? constructRepositoryUrl(gitProvider, selectedRepository, providerHost)
    : undefined;

  const showConnectRepoCta = !selectedRepository && !workspaceName;
  // A known workspace or repo that can't be changed here reads as the
  // Focus-Forward "locked" chip; the Connect Repo CTA stays an outlined action.
  const isLocked = !showConnectRepoCta && !!disabled;
  const buttonText =
    selectedRepository || workspaceName || t(I18nKey.COMMON$CONNECT_REPO);

  if (hasLinkableRepo) {
    return (
      <a
        href={repositoryUrl}
        target="_blank"
        rel="noopener noreferrer"
        className={cn(
          composerChipLockedLinkClassName,
          "group relative flex-1 truncate",
        )}
      >
        <div className="flex size-3.5 items-center justify-center shrink-0">
          <GitProviderIcon
            gitProvider={gitProvider as Provider}
            className="size-3.5 inline-flex"
          />
        </div>
        <div
          className="text-contrast truncate flex-1 min-w-0"
          title={buttonText}
        >
          {buttonText}
        </div>
        <GitChipLockIcon hideOnHover />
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
        "group relative truncate",
        isLocked && composerChipLockedClassName,
        !isLocked &&
          (disabled
            ? composerChipDisabledClassName
            : composerChipUnselectedClassName),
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
      <div className="text-contrast truncate flex-1 min-w-0" title={buttonText}>
        {buttonText}
      </div>
      {isLocked ? <GitChipLockIcon /> : null}
    </button>
  );
}
