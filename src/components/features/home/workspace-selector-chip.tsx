import { useEffect, useRef, useState } from "react";
import { Check, Folder, FolderOpen, FolderPlus, Search } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import RepoForkedIcon from "#/icons/repo-forked.svg?react";
import { ComboboxCaretInline } from "#/ui/combobox-caret";
import { Divider } from "#/ui/divider";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { cn } from "#/utils/utils";
import {
  composerChipDisabledClassName,
  composerChipOpenClassName,
  composerChipSelectedClassName,
} from "#/utils/form-control-classes";
import type { GitRepository } from "#/types/git";
import type { LocalWorkspace } from "#/types/workspace";

const DEFAULT_FALLBACK_BRANCH = "main";

export interface WorkspaceSelectorChipProps {
  kind: "local" | "cloud";
  selectedWorkspace?: LocalWorkspace | null;
  selectedRepository?: GitRepository | null;
  recentWorkspaces?: LocalWorkspace[];
  recentRepositories?: GitRepository[];
  onSelectWorkspace?: (workspace: LocalWorkspace | null) => void;
  onSelectRepository?: (repository: GitRepository | null) => void;
  onBrowseModal: () => void;
  onNewFolderModal?: () => void;
  disabled?: boolean;
  disabledTooltip?: string | null;
}

/**
 * Focus-Forward (#5) below-composer selector chip for Workspace (Local) and
 * Repository (Cloud).
 *
 * - Both `No Workspace ▾` / `No Repository ▾` (deliberate conversation-only
 *   folder/sandbox) and a bound workspace/repository render with the Selected
 *   tinted chip treatment and chevron, matching `WorkspaceModeSelector`.
 * - Popover organizes choices into 3 groups:
 *   1. Conversation-only default (`No Workspace` + `New Folder…` / `No Repository`)
 *   2. `Recent Workspaces` / `Recent Repositories`
 *   3. Modal trigger (`Browse Workspace…` / `Search Repositories…`)
 */
export function WorkspaceSelectorChip({
  kind,
  selectedWorkspace = null,
  selectedRepository = null,
  recentWorkspaces = [],
  recentRepositories = [],
  onSelectWorkspace,
  onSelectRepository,
  onBrowseModal,
  onNewFolderModal,
  disabled = false,
  disabledTooltip,
}: WorkspaceSelectorChipProps) {
  const { t } = useTranslation("openhands");
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const isLocal = kind === "local";
  const testId = isLocal ? "open-workspace-button" : "open-repository-button";
  const isNoneSelected = isLocal ? !selectedWorkspace : !selectedRepository;

  const selectedLabel = isLocal
    ? selectedWorkspace
      ? selectedWorkspace.path.replace(/\/+$/, "").split("/").pop() ||
        selectedWorkspace.name
      : t(I18nKey.HOME$NO_WORKSPACE_OPTION)
    : (selectedRepository?.full_name ?? t(I18nKey.COMMON$NO_REPOSITORY));

  useEffect(() => {
    if (!open) return undefined;

    const onMouseDown = (event: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(event.target as Node)
      ) {
        setOpen(false);
      }
    };

    document.addEventListener("mousedown", onMouseDown);
    return () => document.removeEventListener("mousedown", onMouseDown);
  }, [open]);

  useEffect(() => {
    if (!open) return undefined;

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  const triggerButton = (
    <button
      type="button"
      data-testid={testId}
      aria-haspopup="menu"
      aria-expanded={open}
      aria-label={selectedLabel}
      title={selectedLabel}
      disabled={disabled}
      onClick={() => setOpen((next) => !next)}
      className={cn(
        disabled
          ? composerChipDisabledClassName
          : composerChipSelectedClassName,
        "max-w-52 pr-2",
        open && !disabled && composerChipOpenClassName,
      )}
    >
      <span className="flex size-3.5 shrink-0 items-center justify-center">
        {isLocal ? (
          <Folder
            className="size-3.5 shrink-0"
            strokeWidth={1.85}
            aria-hidden
          />
        ) : (
          <RepoForkedIcon
            width={14}
            height={14}
            className="shrink-0"
            aria-hidden
          />
        )}
      </span>
      <span className="min-w-0 flex-1 truncate">{selectedLabel}</span>
      <ComboboxCaretInline isOpen={open} />
    </button>
  );

  const wrappedTrigger = disabledTooltip ? (
    <StyledTooltip content={disabledTooltip} placement="top">
      <span className="inline-flex">{triggerButton}</span>
    </StyledTooltip>
  ) : (
    triggerButton
  );

  return (
    <div ref={containerRef} className="relative inline-flex">
      {wrappedTrigger}

      {open && !disabled ? (
        <div
          role="menu"
          data-testid={`${testId}-menu`}
          className="absolute bottom-full left-0 z-50 mb-1.5 w-72 rounded-xl border border-border bg-overlay p-1.5 text-xs text-foreground shadow-lg"
        >
          {/* Group 1: Conversation-only default (+ New Folder in Local) */}
          <div className="flex flex-col gap-0.5">
            <button
              type="button"
              role="menuitemradio"
              aria-checked={isNoneSelected}
              data-testid={
                isLocal ? "workspace-option-none" : "repository-option-none"
              }
              onClick={() => {
                if (isLocal) {
                  onSelectWorkspace?.(null);
                } else {
                  onSelectRepository?.(null);
                }
                setOpen(false);
              }}
              className={cn(
                "flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left transition-colors hover:bg-interactive-hover-low",
                isNoneSelected && "bg-interactive-selected text-contrast",
              )}
            >
              <span className="flex min-w-0 items-center gap-2">
                <span className="shrink-0 text-muted">
                  {isLocal ? (
                    <Folder
                      className="size-3.5"
                      strokeWidth={1.85}
                      aria-hidden
                    />
                  ) : (
                    <RepoForkedIcon width={14} height={14} aria-hidden />
                  )}
                </span>
                <span className="min-w-0">
                  <span className="block truncate font-medium">
                    {isLocal
                      ? t(I18nKey.HOME$NO_WORKSPACE_OPTION)
                      : t(I18nKey.COMMON$NO_REPOSITORY)}
                  </span>
                  <span className="block truncate text-2xs text-muted">
                    {isLocal
                      ? t(I18nKey.HOME$NO_WORKSPACE_DESCRIPTION)
                      : t(I18nKey.HOME$NO_REPOSITORY_DESCRIPTION)}
                  </span>
                </span>
              </span>
              {isNoneSelected ? (
                <Check
                  className="size-3.5 shrink-0 text-contrast"
                  strokeWidth={2.2}
                  aria-hidden
                />
              ) : null}
            </button>

            {isLocal ? (
              <button
                type="button"
                role="menuitem"
                data-testid="workspace-option-new-folder"
                onClick={() => {
                  setOpen(false);
                  (onNewFolderModal ?? onBrowseModal)();
                }}
                className="flex w-full cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-left text-text-secondary transition-colors hover:bg-interactive-hover-low hover:text-contrast"
              >
                <FolderPlus
                  className="size-3.5 shrink-0 text-muted"
                  strokeWidth={1.85}
                  aria-hidden
                />
                <span className="truncate font-medium">
                  {t(I18nKey.HOME$NEW_FOLDER)}
                </span>
              </button>
            ) : null}
          </div>

          {/* Group 2: Recent Workspaces / Recent Repositories */}
          {(isLocal && recentWorkspaces.length > 0) ||
          (!isLocal && recentRepositories.length > 0) ? (
            <div className="mt-1.5 pt-1">
              <Divider />
              <div className="px-2 pt-1.5 pb-1 menu-caption-text font-semibold uppercase tracking-wide text-muted">
                {isLocal
                  ? t(I18nKey.HOME$RECENT_WORKSPACES)
                  : t(I18nKey.HOME$RECENT_REPOSITORIES)}
              </div>
              <div className="custom-scrollbar-always flex max-h-48 flex-col gap-0.5 overflow-y-auto pr-0.5">
                {isLocal
                  ? recentWorkspaces.map((workspace) => {
                      const isSelected =
                        selectedWorkspace?.path === workspace.path;
                      return (
                        <button
                          key={workspace.id}
                          type="button"
                          role="menuitemradio"
                          aria-checked={isSelected}
                          data-testid={`workspace-recent-option-${workspace.name}`}
                          onClick={() => {
                            onSelectWorkspace?.(workspace);
                            setOpen(false);
                          }}
                          className={cn(
                            "flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left transition-colors hover:bg-interactive-hover-low",
                            isSelected &&
                              "bg-interactive-selected text-contrast",
                          )}
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <Folder
                              className="size-3.5 shrink-0 text-muted"
                              strokeWidth={1.85}
                              aria-hidden
                            />
                            <span className="min-w-0">
                              <span className="block truncate font-medium">
                                {workspace.name}
                              </span>
                              <span className="block truncate font-mono text-2xs text-muted">
                                {workspace.path}
                              </span>
                            </span>
                          </span>
                          {isSelected ? (
                            <Check
                              className="size-3.5 shrink-0 text-contrast"
                              strokeWidth={2.2}
                              aria-hidden
                            />
                          ) : null}
                        </button>
                      );
                    })
                  : recentRepositories.map((repo) => {
                      const isSelected =
                        selectedRepository?.id === repo.id &&
                        (selectedRepository?.git_provider_id ?? null) ===
                          (repo.git_provider_id ?? null);
                      return (
                        <button
                          key={`${repo.id}-${repo.git_provider_id ?? "default"}`}
                          type="button"
                          role="menuitemradio"
                          aria-checked={isSelected}
                          data-testid={`repository-recent-option-${repo.full_name}`}
                          onClick={() => {
                            onSelectRepository?.(repo);
                            setOpen(false);
                          }}
                          className={cn(
                            "flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2 py-1.5 text-left transition-colors hover:bg-interactive-hover-low",
                            isSelected &&
                              "bg-interactive-selected text-contrast",
                          )}
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <RepoForkedIcon
                              width={14}
                              height={14}
                              className="shrink-0 text-muted"
                              aria-hidden
                            />
                            <span className="min-w-0">
                              <span className="block truncate font-medium">
                                {repo.full_name}
                              </span>
                              <span className="block truncate font-mono text-2xs text-muted">
                                {repo.main_branch ?? DEFAULT_FALLBACK_BRANCH}
                              </span>
                            </span>
                          </span>
                          {isSelected ? (
                            <Check
                              className="size-3.5 shrink-0 text-contrast"
                              strokeWidth={2.2}
                              aria-hidden
                            />
                          ) : null}
                        </button>
                      );
                    })}
              </div>
            </div>
          ) : null}

          {/* Group 3: Browse Workspace / Search Repositories (Modal trigger) */}
          <div className="mt-1.5 pt-1">
            <Divider />
            <button
              type="button"
              role="menuitem"
              data-testid={
                isLocal ? "workspace-option-browse" : "repository-option-search"
              }
              onClick={() => {
                setOpen(false);
                onBrowseModal();
              }}
              className="mt-1 flex w-full cursor-pointer items-center gap-2 rounded-lg px-2 py-1.5 text-left font-medium text-contrast transition-colors hover:bg-interactive-hover-low"
            >
              {isLocal ? (
                <FolderOpen
                  className="size-3.5 shrink-0 text-accent"
                  strokeWidth={1.85}
                  aria-hidden
                />
              ) : (
                <Search
                  className="size-3.5 shrink-0 text-accent"
                  strokeWidth={1.85}
                  aria-hidden
                />
              )}
              <span className="truncate">
                {isLocal
                  ? t(I18nKey.HOME$BROWSE_WORKSPACE)
                  : t(I18nKey.COMMON$SEARCH_REPOSITORIES)}
              </span>
            </button>
          </div>
        </div>
      ) : null}
    </div>
  );
}
