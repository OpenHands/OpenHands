import type { BackendKind } from "#/api/backend-registry/types";
import type { WorkspaceMode } from "#/api/conversation-metadata-store";
import { I18nKey } from "#/i18n/declaration";

export const DEFAULT_WORKSPACE_MODE: WorkspaceMode = "local_repo";

const HOST_WORKSPACE_MODES: WorkspaceMode[] = ["local_repo", "new_worktree"];

export const ALL_LOCAL_WORKSPACE_MODES: WorkspaceMode[] = [
  "local_repo",
  "new_worktree",
  "docker_container",
];

/** Display form factor for the Environment chip alongside the Workspace chip. */
export type EnvironmentChipDisplay = "chip" | "icon-only";

export const DEFAULT_ENVIRONMENT_CHIP_DISPLAY: EnvironmentChipDisplay = "chip";

export const ENVIRONMENT_CHIP_DISPLAY_STORAGE_KEY =
  "openhands-environment-chip-display";

export function readStoredEnvironmentChipDisplay(): EnvironmentChipDisplay {
  if (typeof window === "undefined") return DEFAULT_ENVIRONMENT_CHIP_DISPLAY;

  try {
    const stored = window.localStorage.getItem(
      ENVIRONMENT_CHIP_DISPLAY_STORAGE_KEY,
    );
    return stored === "icon-only" ? "icon-only" : "chip";
  } catch {
    return DEFAULT_ENVIRONMENT_CHIP_DISPLAY;
  }
}

export function writeStoredEnvironmentChipDisplay(
  mode: EnvironmentChipDisplay,
): void {
  if (typeof window === "undefined") return;

  try {
    window.localStorage.setItem(ENVIRONMENT_CHIP_DISPLAY_STORAGE_KEY, mode);
  } catch {
    // Ignore storage failures; the selector still works for this render.
  }
}

export interface WorkspaceModeChoice {
  mode: WorkspaceMode;
  disabled: boolean;
  descriptionKey: I18nKey;
  disabledReasonKey?: I18nKey;
}

/**
 * Returns all environment strategies with contextual availability and helper
 * text so users always see what environments exist and why an option is
 * unavailable (e.g., Worktree requires a Git workspace, Docker requires daemon).
 */
export function getWorkspaceModeChoices({
  dockerSelectable,
  hasWorkspace,
  workspaceHasGit = true,
}: {
  dockerSelectable: boolean;
  hasWorkspace: boolean;
  workspaceHasGit?: boolean;
}): WorkspaceModeChoice[] {
  const worktreeDisabledReason = !hasWorkspace
    ? I18nKey.CHAT$ENVIRONMENT_WORKTREE_REQUIRES_WORKSPACE
    : workspaceHasGit === false
      ? I18nKey.CHAT$ENVIRONMENT_WORKTREE_NOT_GIT
      : undefined;

  return [
    {
      mode: "local_repo",
      disabled: false,
      descriptionKey: hasWorkspace
        ? I18nKey.CHAT$ENVIRONMENT_LOCAL_DESCRIPTION
        : I18nKey.CHAT$ENVIRONMENT_LOCAL_SCRATCH_DESCRIPTION,
    },
    {
      mode: "new_worktree",
      disabled: Boolean(worktreeDisabledReason),
      descriptionKey: I18nKey.CHAT$ENVIRONMENT_WORKTREE_DESCRIPTION,
      disabledReasonKey: worktreeDisabledReason,
    },
    {
      mode: "docker_container",
      disabled: !dockerSelectable,
      descriptionKey: I18nKey.CHAT$ENVIRONMENT_DOCKER_DESCRIPTION,
      disabledReasonKey: dockerSelectable
        ? undefined
        : I18nKey.CHAT$ENVIRONMENT_DOCKER_UNAVAILABLE,
    },
  ];
}

/**
 * The modes the launcher offers; Docker only when the server can run it.
 * Without a workspace there is no repo to work in or branch, so the only
 * choice left is where the conversation runs.
 */
export function getWorkspaceModeOptions(
  dockerSelectable: boolean,
  hasWorkspace: boolean,
): WorkspaceMode[] {
  if (!hasWorkspace) {
    return dockerSelectable ? ["local_repo", "docker_container"] : [];
  }
  return dockerSelectable
    ? [...HOST_WORKSPACE_MODES, "docker_container"]
    : HOST_WORKSPACE_MODES;
}

const MODE_BY_DEFAULT_RUNTIME: Record<string, WorkspaceMode> = {
  local: "local_repo",
  worktree: "new_worktree",
  docker: "docker_container",
};

/**
 * The mode the launcher starts on: the Settings → Runtime default
 * (`conversation_settings.default_runtime`), or the last one used on a server
 * whose settings have no such field.
 */
export function getDefaultWorkspaceMode(
  defaultRuntime: unknown,
  lastUsed: WorkspaceMode,
): WorkspaceMode {
  return typeof defaultRuntime === "string" &&
    defaultRuntime in MODE_BY_DEFAULT_RUNTIME
    ? MODE_BY_DEFAULT_RUNTIME[defaultRuntime]
    : lastUsed;
}

export const LAST_LOCAL_WORKSPACE_MODE_STORAGE_KEY =
  "openhands-last-local-workspace-mode";

function isWorkspaceMode(value: string | null): value is WorkspaceMode {
  return (
    value === "local_repo" ||
    value === "new_worktree" ||
    value === "docker_container"
  );
}

export function readStoredLocalWorkspaceMode(): WorkspaceMode {
  if (typeof window === "undefined") return DEFAULT_WORKSPACE_MODE;

  try {
    const stored = window.localStorage.getItem(
      LAST_LOCAL_WORKSPACE_MODE_STORAGE_KEY,
    );
    return isWorkspaceMode(stored) ? stored : DEFAULT_WORKSPACE_MODE;
  } catch {
    return DEFAULT_WORKSPACE_MODE;
  }
}

export function writeStoredLocalWorkspaceMode(mode: WorkspaceMode): void {
  if (typeof window === "undefined") return;

  try {
    window.localStorage.setItem(LAST_LOCAL_WORKSPACE_MODE_STORAGE_KEY, mode);
  } catch {
    // Ignore storage failures; the selector still works for this render.
  }
}

export function getWorkspaceModeI18nKey(
  mode: WorkspaceMode,
  backendKind: BackendKind,
): I18nKey {
  if (mode === "new_worktree") {
    return I18nKey.COMMON$WORKSPACE_MODE_NEW_WORKTREE;
  }
  if (mode === "docker_container") {
    return I18nKey.COMMON$WORKSPACE_MODE_DOCKER_CONTAINER;
  }
  return backendKind === "cloud"
    ? I18nKey.COMMON$WORKSPACE_MODE_CLOUD_REPO
    : I18nKey.COMMON$WORKSPACE_MODE_LOCAL_REPO;
}
