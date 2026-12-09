import { useQueries, useQuery } from "@tanstack/react-query";
import { HttpError } from "@openhands/typescript-client";

import ProjectsService, {
  projectIdKey,
  type Project,
  type ProjectConversation,
} from "#/api/projects-service/projects-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { needsUser } from "#/utils/project-conversation-state";
import { useIsExperimentalFeatureEnabled } from "./use-experimental-features";

/** The experimental feature that turns Projects on, per backend. */
export const PROJECTS_FEATURE_KEY = "projects";

/**
 * Every Projects query sits under ["projects", backend, revision], so one
 * invalidation of {@link projectsQueryRoot} refreshes them all, and switching
 * backends never shows the previous backend's projects.
 */
export const projectsQueryRoot = (backend: {
  id: string;
  connectionRevision?: number;
}) => ["projects", backend.id, backend.connectionRevision ?? 0] as const;

const isNotFound = (error: unknown) =>
  error instanceof HttpError && error.status === 404;

// An older Agent Server can match /summaries against /{project_id}
// and reject the non-UUID path segment with 422 instead of returning 404.
const summariesUnsupported = (error: unknown) =>
  error instanceof HttpError && (error.status === 404 || error.status === 422);

/**
 * Whether the active backend has Projects turned on (Settings › Experimental).
 * Everything project-related in Canvas hides while this is false.
 */
export function useProjectsEnabled(): boolean {
  const { backend } = useActiveBackend();
  const enabled = useIsExperimentalFeatureEnabled(PROJECTS_FEATURE_KEY);
  return backend.kind === "local" && enabled;
}

/** The active backend's projects, oldest first. */
export function useProjects() {
  const { backend } = useActiveBackend();
  const enabled = useProjectsEnabled();
  return useQuery({
    queryKey: [...projectsQueryRoot(backend), "list"],
    queryFn: () => ProjectsService.listProjects(),
    enabled,
    staleTime: 15_000,
    meta: { disableToast: true },
    retry: (count, error) => !isNotFound(error) && count < 2,
  });
}

export function useProject(projectId: string | undefined) {
  const { backend } = useActiveBackend();
  const enabled = useProjectsEnabled();
  return useQuery({
    queryKey: [...projectsQueryRoot(backend), "project", projectId],
    queryFn: () => ProjectsService.getProject(projectId!),
    enabled: enabled && !!projectId,
    meta: { disableToast: true },
    retry: (count, error) => !isNotFound(error) && count < 2,
  });
}

/**
 * The project's board: its coordinator and its other conversations, grouped
 * by what they need from the user. Polled, since workers change state on
 * their own.
 */
export function useProjectConversations(projectId: string | undefined) {
  const { backend } = useActiveBackend();
  const enabled = useProjectsEnabled();
  return useQuery({
    queryKey: [...projectsQueryRoot(backend), "conversations", projectId],
    queryFn: () => ProjectsService.listConversations(projectId!),
    enabled: enabled && !!projectId,
    refetchInterval: 5_000,
    refetchIntervalInBackground: false,
    meta: { disableToast: true },
  });
}

/** A project as the sidebar lists it. */
export interface ProjectNavItem {
  project: Project;
  /** How many of its conversations need the user, the coordinator included. */
  needsYou: number;
  /** Whether any of its conversations is working. */
  working: boolean;
  /** When its latest conversation last changed, else when the project did (ms). */
  lastActive: number;
}

type ProjectConversations = Awaited<
  ReturnType<typeof ProjectsService.listConversations>
>;

const timestamp = (iso: string) => Date.parse(iso) || 0;

const summarizeBoard = (
  project: Project,
  board: ProjectConversations | undefined,
): ProjectNavItem => {
  const conversations = board
    ? [board.coordinator, ...board.conversations].filter(
        (c): c is ProjectConversation => c !== null,
      )
    : [];
  const lastActive = Math.max(
    timestamp(project.updated_at),
    ...conversations.map((c) => timestamp(c.updated_at)),
  );
  return {
    project,
    needsYou: conversations.filter(needsUser).length,
    working: conversations.some((c) => c.attention === "working"),
    lastActive,
  };
};

/**
 * The active backend's projects for the sidebar: those that need the user
 * first, then the most recently active. Older servers fall back to the
 * per-project queries shared with the board pages.
 */
export function useProjectNavItems(): {
  items: ProjectNavItem[];
  isLoaded: boolean;
} {
  const { backend } = useActiveBackend();
  const enabled = useProjectsEnabled();
  const { data: projects, isSuccess } = useProjects();
  const summaries = useQuery({
    queryKey: [...projectsQueryRoot(backend), "summaries"],
    queryFn: async () => {
      try {
        return await ProjectsService.listSummaries();
      } catch (error) {
        // Cache an unsupported endpoint as data so a refetch keeps the
        // legacy boards subscribed while checking the endpoint again.
        if (summariesUnsupported(error)) return null;
        throw error;
      }
    },
    enabled: enabled && !!projects?.length,
    staleTime: 10_000,
    refetchInterval: (query) => (query.state.data === null ? false : 20_000),
    refetchIntervalInBackground: false,
    meta: { disableToast: true },
    retry: 2,
  });
  const useLegacyBoards = summaries.data === null;
  const boards = useQueries({
    queries: (useLegacyBoards ? (projects ?? []) : []).map((project) => ({
      queryKey: [...projectsQueryRoot(backend), "conversations", project.id],
      queryFn: () => ProjectsService.listConversations(project.id),
      enabled,
      staleTime: 10_000,
      refetchInterval: 20_000,
      refetchIntervalInBackground: false,
      meta: { disableToast: true },
    })),
  });
  const summariesById = new Map(
    summaries.data?.map((summary) => [
      projectIdKey(summary.project_id),
      summary,
    ]),
  );
  const items = (projects ?? [])
    .map((project, index): ProjectNavItem => {
      if (useLegacyBoards) return summarizeBoard(project, boards[index]?.data);
      const summary = summariesById.get(projectIdKey(project.id));
      return {
        project,
        needsYou: summary?.needs_you ?? 0,
        working: (summary?.working ?? 0) > 0,
        lastActive: Math.max(
          timestamp(project.updated_at),
          summary ? timestamp(summary.last_active_at) : 0,
        ),
      };
    })
    .sort(
      (a, b) =>
        Number(b.needsYou > 0) - Number(a.needsYou > 0) ||
        b.lastActive - a.lastActive,
    );
  return { items, isLoaded: isSuccess };
}

export function useProjectMemory(projectId: string | undefined) {
  const { backend } = useActiveBackend();
  const enabled = useProjectsEnabled();
  return useQuery({
    queryKey: [...projectsQueryRoot(backend), "memory", projectId],
    queryFn: () => ProjectsService.listMemory(projectId!),
    enabled: enabled && !!projectId,
    refetchInterval: 30_000,
    refetchIntervalInBackground: false,
    meta: { disableToast: true },
  });
}

export function useProjectMemoryFile(
  projectId: string | undefined,
  name: string | null,
  revision: string | undefined,
) {
  const { backend } = useActiveBackend();
  return useQuery({
    queryKey: [
      ...projectsQueryRoot(backend),
      "memory-file",
      projectId,
      name,
      revision,
    ],
    queryFn: () => ProjectsService.readMemory(projectId!, name!),
    enabled: !!projectId && !!name,
    staleTime: Infinity,
    meta: { disableToast: true },
  });
}

export function useProjectArtifacts(projectId: string | undefined) {
  const { backend } = useActiveBackend();
  const enabled = useProjectsEnabled();
  return useQuery({
    queryKey: [...projectsQueryRoot(backend), "artifacts", projectId],
    queryFn: () => ProjectsService.listArtifacts(projectId!),
    enabled: enabled && !!projectId,
    refetchInterval: 15_000,
    refetchIntervalInBackground: false,
    meta: { disableToast: true },
  });
}

export function useProjectArtifactText(
  projectId: string | undefined,
  name: string | null,
  updatedAt: string | undefined,
) {
  const { backend } = useActiveBackend();
  return useQuery({
    queryKey: [
      ...projectsQueryRoot(backend),
      "artifact-text",
      projectId,
      name,
      updatedAt,
    ],
    queryFn: () => ProjectsService.readArtifactText(projectId!, name!),
    enabled: !!projectId && !!name,
    staleTime: Infinity,
    meta: { disableToast: true },
  });
}

/** A file's bytes for an image or PDF preview; refetched when it changes. */
export function useProjectArtifactBlob(
  projectId: string | undefined,
  name: string | null,
  updatedAt: string | undefined,
) {
  const { backend } = useActiveBackend();
  return useQuery({
    queryKey: [
      ...projectsQueryRoot(backend),
      "artifact-blob",
      projectId,
      name,
      updatedAt,
    ],
    queryFn: () => ProjectsService.downloadArtifact(projectId!, name!),
    enabled: !!projectId && !!name,
    staleTime: Infinity,
    gcTime: 60_000,
    meta: { disableToast: true },
  });
}
