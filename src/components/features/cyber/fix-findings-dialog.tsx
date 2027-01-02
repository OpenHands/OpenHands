import React from "react";
import { useTranslation } from "react-i18next";
import { ChevronDown, GitBranch, GitPullRequest } from "lucide-react";
import type { CyberFinding } from "#/api/cloud/cyber-service.api";
import { OpenRepositoryDialog } from "#/components/features/home/open-repository-dialog";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import { ModalBody } from "#/components/shared/modals/modal-body";
import { I18nKey } from "#/i18n/declaration";
import type { Branch, GitRepository } from "#/types/git";
import type { Provider } from "#/types/settings";
import { SeverityBadge } from "./finding-badges";

const TITLE_KEY = "CYBER$FIX_DIALOG_TITLE";

/** The repository, and the branch pull requests are opened against. */
export interface FixTarget {
  repository: GitRepository;
  branch: Branch;
  provider: Provider | null;
}

interface FixFindingsDialogProps {
  hostname: string;
  findings: CyberFinding[];
  onCancel: () => void;
  onStart: (target: FixTarget) => void;
}

/**
 * Fixing is a selection, then a promise: which findings, in which repository,
 * and what happens to each (its own agent, its own branch, a draft pull
 * request, nothing merged). Only repositories the user has connected can be
 * chosen.
 */
export function FixFindingsDialog({
  hostname,
  findings,
  onCancel,
  onStart,
}: FixFindingsDialogProps) {
  const { t } = useTranslation("openhands");
  const [target, setTarget] = React.useState<FixTarget | null>(null);
  const [isChoosing, setIsChoosing] = React.useState(false);

  if (isChoosing)
    return (
      <OpenRepositoryDialog
        isOpen
        onClose={() => setIsChoosing(false)}
        onConfirm={(selection) => {
          setTarget(selection);
          setIsChoosing(false);
        }}
      />
    );

  return (
    <ModalBackdrop onClose={onCancel}>
      <ModalBody width="lg" testID="cyber-fix-dialog" className="gap-4">
        <div className="flex w-full flex-col gap-1.5">
          <h2 className="text-lg font-semibold text-foreground">
            {t(TITLE_KEY, { count: findings.length })}
          </h2>
          <p className="text-sm text-muted">
            {t(I18nKey.CYBER$FIX_DIALOG_BODY)}
          </p>
        </div>

        <div className="flex w-full flex-col gap-1.5">
          <span className="text-sm text-muted">
            {t(I18nKey.CYBER$FIX_REPOSITORY_LABEL, { hostname })}
          </span>
          <button
            type="button"
            data-testid="cyber-fix-repository"
            className="flex h-9 w-full cursor-pointer items-center gap-2 rounded-lg border border-border bg-surface px-3 text-left text-sm text-foreground hover:bg-interactive-hover-low focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60"
            onClick={() => setIsChoosing(true)}
          >
            <GitBranch className="size-4 shrink-0 text-muted" aria-hidden />
            <span className="min-w-0 flex-1 truncate">
              {target
                ? target.repository.full_name
                : t(I18nKey.CYBER$FIX_CHOOSE_REPOSITORY)}
            </span>
            {target ? (
              <span className="shrink-0 text-xs text-muted">
                {t(I18nKey.CYBER$FIX_BASE_BRANCH, {
                  branch: target.branch.name,
                })}
              </span>
            ) : null}
            <ChevronDown className="size-4 shrink-0 text-muted" aria-hidden />
          </button>
        </div>

        <ul className="max-h-60 w-full divide-y divide-border overflow-y-auto rounded-xl border border-border">
          {findings.map((finding) => (
            <li key={finding.id} className="flex items-center gap-3 px-4 py-3">
              <SeverityBadge severity={finding.severity} />
              <span className="min-w-0 flex-1 truncate text-sm text-foreground">
                {finding.title}
              </span>
            </li>
          ))}
        </ul>

        <p className="w-full text-xs text-muted">
          {t(I18nKey.CYBER$FIX_DIALOG_NOTE, { hostname })}
        </p>

        <div className="flex w-full flex-wrap justify-end gap-2">
          <BrandButton type="button" variant="secondary" onClick={onCancel}>
            {t(I18nKey.BUTTON$CANCEL)}
          </BrandButton>
          <BrandButton
            type="button"
            variant="primary"
            testId="cyber-fix-start"
            isDisabled={!target}
            startContent={<GitPullRequest className="size-3.5" aria-hidden />}
            onClick={() => target && onStart(target)}
          >
            {t(I18nKey.CYBER$START_FIXING)}
          </BrandButton>
        </div>
      </ModalBody>
    </ModalBackdrop>
  );
}
