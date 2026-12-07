import { useTranslation } from "react-i18next";
import BranchIcon from "#/icons/u-code-branch.svg?react";
import { constructBranchUrl, cn } from "#/utils/utils";
import { Provider } from "#/types/settings";
import { I18nKey } from "#/i18n/declaration";
import { GitExternalLinkIcon } from "./git-external-link-icon";
import { useSettings } from "#/hooks/query/use-settings";

interface GitControlBarBranchButtonProps {
  selectedBranch: string | null | undefined;
  selectedRepository: string | null | undefined;
  gitProvider: Provider | null | undefined;
  /**
   * Render the Focus-Forward "locked" chip (muted fill, subtle border) used
   * once a conversation has started. Pre-conversation surfaces keep the
   * "selected" tint.
   */
  locked?: boolean;
}

export function GitControlBarBranchButton({
  selectedBranch,
  selectedRepository,
  gitProvider,
  locked = false,
}: GitControlBarBranchButtonProps) {
  const { t } = useTranslation("openhands");
  const { data: settings } = useSettings();

  const providerHost = gitProvider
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
        "group flex h-6 flex-row items-center justify-between gap-1.5 px-2.5 rounded-pill w-fit shrink-0 max-w-50 truncate relative",
        !hasLinkableBranch
          ? "border border-border-subtle bg-contrast/8 dark:border-git-control cursor-default opacity-80 min-w-27"
          : locked
            ? "border border-border-subtle bg-contrast/8 hover:border-border cursor-pointer"
            : "border border-transparent bg-interactive-selected hover:bg-interactive-hover cursor-pointer",
      )}
    >
      <div className="flex size-3.5 items-center justify-center shrink-0 text-contrast">
        <BranchIcon width={14} height={14} />
      </div>
      <div
        className="font-normal text-contrast text-xs leading-5 truncate"
        title={buttonText}
      >
        {buttonText}
      </div>
      {hasLinkableBranch && <GitExternalLinkIcon />}
    </a>
  );
}
