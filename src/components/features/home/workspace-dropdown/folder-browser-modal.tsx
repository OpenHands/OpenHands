import { useEffect, useMemo, useState } from "react";
import { useTranslation } from "react-i18next";

import { BaseModalTitle } from "#/components/shared/modals/confirmation-modals/base-modal";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import {
  MODAL_MAX_WIDTH_VIEWPORT,
  modalWidthClassName,
} from "#/components/shared/modals/modal-body";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { LocalWorkspace, LocalWorkspaceParent } from "#/types/workspace";
import {
  type HomeDirectoryResponse,
  useHomeDirectory,
  useSearchSubdirs,
} from "#/hooks/query/use-search-subdirs";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { cn } from "#/utils/utils";
import { modalTitleSmClassName } from "#/utils/modal-classes";
import FolderIcon from "#/icons/folder.svg?react";
import ChevronLeft from "#/icons/chevron-left-small.svg?react";

const PROJECTS_PATH = "/projects";

// Shared by the column header and every entry row so the columns line up.
// Below md the Kind track is narrow and the name track may shrink to its
// share (the name truncates), so folder names stay visible at phone width.
const FOLDER_BROWSER_COLUMNS_CLASS_NAME =
  "grid workspace-folder-columns gap-x-2 md:workspace-folder-columns-desktop md:gap-x-0";

interface FolderBrowserModalProps {
  isOpen: boolean;
  title?: string;
  confirmLabel?: string;
  onClose: () => void;
  onAdd: (items: LocalWorkspace[]) => void;
  onAddParent?: (items: LocalWorkspaceParent[]) => void;
}

interface SidebarEntry {
  label: string;
  path: string;
}

interface SidebarSectionProps {
  label: string;
  entries: SidebarEntry[];
  currentPath: string | null;
  onPick: (path: string) => void;
}

function SidebarSection({
  label,
  entries,
  currentPath,
  onPick,
}: SidebarSectionProps) {
  if (entries.length === 0) return null;
  return (
    <div className="px-2 pb-3">
      <div className="px-2 pb-1 workspace-section-label uppercase tracking-wide text-muted font-semibold truncate">
        {label}
      </div>
      <ul>
        {entries.map((entry) => {
          const isActive = currentPath === entry.path;
          return (
            <li key={entry.path}>
              <button
                type="button"
                onClick={() => onPick(entry.path)}
                data-testid={`folder-browser-sidebar-${entry.label.toLowerCase()}`}
                className={cn(
                  "flex items-center gap-2 w-full px-2 py-1 rounded text-sm cursor-pointer",
                  isActive
                    ? "bg-tertiary text-contrast"
                    : "text-text-tertiary hover:bg-surface-raised",
                )}
              >
                <FolderIcon width={14} height={14} className="shrink-0" />
                <span className="truncate">{entry.label}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function getParentPath(path: string): string | null {
  const trimmed = trimTrailingSeparators(path);
  if (!trimmed || trimmed === "/" || isWindowsDriveRoot(trimmed)) return null;

  const idx = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
  if (idx < 0) return null;
  if (idx === 0) return "/";

  const parent = trimmed.slice(0, idx);
  if (/^[A-Za-z]:$/.test(parent)) {
    return `${parent}${trimmed[idx]}`;
  }

  return parent;
}

function isWindowsDriveRoot(path: string): boolean {
  return /^[A-Za-z]:[\\/]?$/.test(path);
}

function trimTrailingSeparators(path: string): string {
  const trimmed = path.replace(/[\\/]+$/, "");
  if (/^[A-Za-z]:$/.test(trimmed)) {
    const separator = path.includes("/") && !path.includes("\\") ? "/" : "\\";
    return `${trimmed}${separator}`;
  }
  return trimmed;
}

function shouldDefaultToProjectsPath(
  homeData: HomeDirectoryResponse | undefined,
): boolean {
  return homeData?.home === "/home/openhands";
}

export function FolderBrowserModal({
  isOpen,
  title,
  confirmLabel,
  onClose,
  onAdd,
  onAddParent,
}: FolderBrowserModalProps) {
  const { t } = useTranslation("openhands");
  const [currentPath, setCurrentPath] = useState<string | null>(null);
  const active = useActiveBackend();

  const { data: homeData, error: homeError } = useHomeDirectory();

  // Initialize / reset to home each time the modal is opened
  useEffect(() => {
    if (isOpen && homeData?.home && currentPath === null) {
      setCurrentPath(
        shouldDefaultToProjectsPath(homeData) ? PROJECTS_PATH : homeData.home,
      );
    }
    if (!isOpen) {
      setCurrentPath(null);
    }
  }, [isOpen, homeData?.home, currentPath]);

  // A backend switch or a connection edit invalidates the previous path —
  // clear it so the open/close effect can re-seed from the new
  // homeData.home. Editing a saved connection's host or API key keeps the
  // backend id (only `connectionRevision` moves), so the revision has to be
  // part of this trigger too.
  useEffect(() => {
    setCurrentPath(null);
  }, [active.backend.id, active.orgId, active.backend.connectionRevision]);

  const {
    data: listing,
    isLoading,
    error: listingError,
  } = useSearchSubdirs(isOpen ? currentPath : null);

  const heading = title ?? t(I18nKey.HOME$ADD_WORKSPACES_TITLE);
  const error = homeError ?? listingError;
  const isError = !!error;

  const favorites: SidebarEntry[] = useMemo(() => {
    if (!homeData?.home) return [];
    const trimmed = trimTrailingSeparators(homeData.home) || homeData.home;
    const backendFavorites = [
      { label: "Home", path: trimmed },
      ...(homeData.favorites ?? []),
    ];
    if (
      shouldDefaultToProjectsPath(homeData) &&
      !backendFavorites.some((entry) => entry.path === PROJECTS_PATH)
    ) {
      backendFavorites.push({
        label: PROJECTS_PATH,
        path: PROJECTS_PATH,
      });
    }

    return backendFavorites;
  }, [homeData]);

  const locations: SidebarEntry[] = homeData?.locations ?? [];

  if (!isOpen) return null;

  const subdirs = listing?.items ?? [];
  const parent = currentPath ? getParentPath(currentPath) : null;

  // Signal that we're inside a container environment without the host
  // home mounted: the agent server reports `/home/openhands` as home and
  // returns no favorites (the only contents are hidden credential dirs).
  // In that case there's nothing useful for the user to browse, so we
  // surface a hint instead of the generic empty state.
  const showHostHomeHint =
    homeData?.home === "/home/openhands" &&
    (homeData?.favorites?.length ?? 0) === 0 &&
    currentPath === homeData?.home &&
    !isLoading &&
    !isError &&
    subdirs.length === 0;

  const getBasename = (path: string): string => {
    const trimmed = trimTrailingSeparators(path);
    if (!trimmed) return "/";
    if (trimmed === "/" || isWindowsDriveRoot(trimmed)) return trimmed;
    const idx = Math.max(trimmed.lastIndexOf("/"), trimmed.lastIndexOf("\\"));
    return idx >= 0 ? trimmed.slice(idx + 1) || trimmed : trimmed;
  };

  const handleAddDirectory = () => {
    if (!currentPath) return;
    const item: LocalWorkspace = {
      id: currentPath,
      name: getBasename(currentPath),
      path: currentPath,
    };
    onAdd([item]);
    onClose();
  };

  const handleAddAllSubdirectories = () => {
    if (!currentPath || !onAddParent) return;
    onAddParent([
      {
        id: currentPath,
        name: getBasename(currentPath),
        path: currentPath,
      },
    ]);
    onClose();
  };

  return (
    <ModalBackdrop onClose={onClose} aria-label={heading}>
      <div
        data-testid="folder-browser-modal"
        className={cn(
          "flex flex-col bg-surface border border-border-input rounded-xl",
          modalWidthClassName("xl"),
          MODAL_MAX_WIDTH_VIEWPORT,
          "h-120",
        )}
      >
        {/* Title bar */}
        <div className="flex items-center justify-between px-5 py-3 border-b border-border-input">
          <BaseModalTitle className={modalTitleSmClassName} title={heading} />
        </div>

        {/* Body: sidebar + main */}
        <div className="flex flex-1 min-h-0">
          {/* Sidebar */}
          <aside
            data-testid="folder-browser-sidebar"
            className="w-28 md:w-45 shrink-0 border-r border-border-input bg-surface py-3 overflow-y-auto"
          >
            <SidebarSection
              label={t(I18nKey.HOME$FAVORITES)}
              entries={favorites}
              currentPath={currentPath}
              onPick={setCurrentPath}
            />
            <SidebarSection
              label={t(I18nKey.HOME$LOCATIONS)}
              entries={locations}
              currentPath={currentPath}
              onPick={setCurrentPath}
            />
          </aside>

          {/* Main */}
          <div className="flex-1 flex flex-col min-w-0">
            {/* Nav row */}
            <div className="flex items-center gap-2 px-4 py-2 border-b border-border-input">
              <button
                type="button"
                data-testid="folder-browser-up"
                onClick={() => parent && setCurrentPath(parent)}
                disabled={!parent}
                aria-label={t(I18nKey.COMMON$UP)}
                className="p-1 rounded hover:bg-interactive-hover text-contrast disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
              >
                <ChevronLeft width={16} height={16} />
              </button>
              <span
                className="text-xs text-muted truncate"
                data-testid="folder-browser-current-path"
              >
                {currentPath ?? ""}
              </span>
            </div>

            {/* Column headers */}
            <div
              data-testid="folder-browser-column-headers"
              className={cn(
                FOLDER_BROWSER_COLUMNS_CLASS_NAME,
                "px-4 py-1 border-b border-border-input text-xs text-text-secondary font-semibold",
              )}
            >
              <span>{t(I18nKey.HOME$NAME)}</span>
              <span>{t(I18nKey.HOME$KIND)}</span>
            </div>

            {/* List */}
            <ul
              className="flex-1 overflow-auto custom-scrollbar-always"
              data-testid="folder-browser-list"
            >
              {isLoading && (
                <li className="px-4 py-2 text-sm text-text-secondary">
                  {t(I18nKey.HOME$LOADING)}
                </li>
              )}
              {isError && (
                <li
                  className="px-4 py-2 text-sm text-feedback-error"
                  data-testid="folder-browser-error"
                >
                  {(error as Error | undefined)?.message ??
                    t(I18nKey.COMMON$FAILED_TO_LOAD)}
                </li>
              )}
              {!isLoading && !isError && subdirs.length === 0 && (
                <li
                  className="px-4 py-2 text-sm text-text-secondary"
                  data-testid={
                    showHostHomeHint
                      ? "folder-browser-host-home-hint"
                      : "folder-browser-empty"
                  }
                >
                  {showHostHomeHint
                    ? t(I18nKey.HOME$HOST_HOME_NOT_MOUNTED_HINT)
                    : t(I18nKey.HOME$NO_WORKSPACES)}
                </li>
              )}
              {subdirs.map((entry) => (
                <li key={entry.path}>
                  <button
                    type="button"
                    onClick={() => setCurrentPath(entry.path)}
                    className={cn(
                      FOLDER_BROWSER_COLUMNS_CLASS_NAME,
                      "items-center w-full text-left px-4 py-1.5 text-sm text-contrast hover:bg-interactive-hover cursor-pointer",
                    )}
                    data-testid={`folder-browser-entry-${entry.name}`}
                  >
                    <span className="flex items-center gap-2 min-w-0">
                      <FolderIcon width={16} height={16} className="shrink-0" />
                      <span className="truncate">{entry.name}</span>
                    </span>
                    <span className="text-text-secondary text-xs">
                      {t(I18nKey.HOME$FOLDER)}
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 px-5 py-3 border-t border-border-input">
          <BrandButton
            type="button"
            variant="secondary"
            onClick={onClose}
            testId="folder-browser-cancel"
          >
            {t(I18nKey.HOME$CANCEL)}
          </BrandButton>
          {onAddParent && (
            <BrandButton
              type="button"
              variant="secondary"
              onClick={handleAddAllSubdirectories}
              isDisabled={!currentPath || isLoading}
              testId="folder-browser-add-all-subdirs"
            >
              {t(I18nKey.HOME$ADD_ALL_SUBDIRECTORIES)}
            </BrandButton>
          )}
          <BrandButton
            type="button"
            variant="primary"
            onClick={handleAddDirectory}
            isDisabled={!currentPath || isLoading || isError}
            testId="folder-browser-use"
          >
            {confirmLabel ?? t(I18nKey.HOME$ADD_THIS_DIRECTORY)}
          </BrandButton>
        </div>
      </div>
    </ModalBackdrop>
  );
}
