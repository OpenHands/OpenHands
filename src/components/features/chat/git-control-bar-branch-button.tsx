import { useTranslation } from "react-i18next";
import BranchIcon from "#/icons/u-code-branch.svg?react";
import { constructBranchUrl, cn } from "#/utils/utils";
import { Provider } from "#/types/settings";
import { I18nKey } from "#/i18n/declaration";
import { GitExternalLinkIcon } from "./git-external-link-icon";
import { GitChipLockIcon } from "./git-chip-lock-icon";
import { useSettings } from "#/hooks/query/use-settings";
import {
  composerChipLockedClassName,
  composerChipLockedLinkClassName,
  composerChipSelectedClassName,
} from "#/utils/form-control-classes";

interface GitControlBarBranchButtonProps {
  selectedBranch: string | null | undefined;
  selectedRepository: string | null | undefined;
  gitProvider: Provider | null | undefined;
  /**
   * Render the Focus-Forward "locked" chip (with a trailing lock) used once a
   * conversation has started. Pre-conversation surfaces use "selected".
   */
  locked?: boolean;
  /**
   * Instance the repository lives on (e.g. a self-hosted GitLab host). When
   * omitted, the host of the provider's cloud connection is used.
   */
  providerHost?: string | null;
}

export function GitControlBarBranchButton({
  selectedBranch,
  selectedRepository,
  gitProvider,
  locked = false,
  providerHost: providerHostProp,
}: GitControlBarBranchButtonProps) {
  const { t } = useTranslation("openhands");
  const { data: settings } = useSettings();

  const providerHost =
    providerHostProp !== undefined
      ? providerHostProp
      : gitProvider
        ? settings?.provider_tokens_set[gitProvider]
        : null;

  // Render the linked styling only when we have enough info to build a URL.
  // Local-workspace fallbacks may give us a branch name without a known
  // provider — show the branch text in that case but skip the external link.
  const hasLinkableBranch =
    !!selectedBranch && !!selectedRepository && !!gitProvider;
  const branchUrl = hasLinkableBranch
    ? constructBranchUrl(
        gitProvider,
        selectedRepository,
        selectedBranch,
        providerHost,
      )
    : undefined;

  const buttonText = selectedBranch || t(I18nKey.COMMON$NO_BRANCH);

  return (
    <a
      href={hasLinkableBranch ? branchUrl : undefined}
      target="_blank"
      rel="noopener noreferrer"
      className={cn(
        locked
          ? hasLinkableBranch
            ? composerChipLockedLinkClassName
            : composerChipLockedClassName
          : cn(
              composerChipSelectedClassName,
              !hasLinkableBranch && "cursor-default",
            ),
        "group relative w-fit max-w-50 shrink-0 truncate",
      )}
    >
      <div className="flex size-3.5 items-center justify-center shrink-0 text-contrast">
        <BranchIcon width={14} height={14} />
      </div>
      <div className="text-contrast truncate" title={buttonText}>
        {buttonText}
      </div>
      {locked ? <GitChipLockIcon hideOnHover={hasLinkableBranch} /> : null}
      {hasLinkableBranch && <GitExternalLinkIcon />}
    </a>
  );
}
