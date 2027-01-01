import { useMemo } from "react";
import { useQueries } from "@tanstack/react-query";
import { isAgentServerVersionError } from "@openhands/typescript-client/clients";

import { useLocalWorkspaces } from "#/hooks/query/use-local-workspaces";
import { searchAllSubdirectories } from "#/hooks/query/use-search-subdirs";
import { LocalWorkspace, LocalWorkspaceParent } from "#/types/workspace";

interface UseResolvedWorkspacesResult {
  workspaces: LocalWorkspace[];
  /**
   * The merged workspace parents that produced the dynamic children above:
   * the user's stored parents plus any implicit built-in parents (currently
   * `/projects` in dev). Consumers use this to label a child's group by its
   * parent's `name` — `parentPath` alone only yields a path. Includes the
   * implicit parents that `useLocalWorkspaces` does not expose on its own.
   */
  parents: LocalWorkspaceParent[];
  isLoading: boolean;
  /**
   * True when the workspace list request or an explicitly saved parent scan
   * failed. Excludes best-effort implicit dev probes (such as `/projects`) so
   * callers do not show false scan warnings on platforms where those paths do
   * not exist.
   */
  isError: boolean;
  /**
   * True when any discovery query failed, including best-effort implicit
   * parent probes. Callers should check this before assuming the resolved list
   * is complete enough to discard a persisted workspace selection.
   */
  hasDiscoveryError: boolean;
  error: unknown;
}

/**
 * Implicit workspace parents that are always considered when resolving
 * workspaces. `/projects` is a well-known directory that some agent-server
 * setups use as the projects root. We surface its immediate subdirectories
 * as workspaces automatically in dev mode.
 *
 * This is a development convenience only. Production previews may point at
 * arbitrary remote agent servers that do not expose the file-browser endpoint;
 * probing `/projects` there creates noisy 404s before the user has added any
 * workspace parent explicitly.
 */
const INCLUDE_IMPLICIT_WORKSPACE_PARENTS = import.meta.env.DEV;

const IMPLICIT_WORKSPACE_PARENTS: LocalWorkspaceParent[] = [
  { id: "implicit:/projects", name: "/projects", path: "/projects" },
];

/**
 * Returns the merged list of workspaces to display:
 *   - workspaces explicitly added by the user (from the persisted store),
 *   - the immediate subdirectories of every saved "workspace parent",
 *     fetched dynamically, and
 *   - the immediate subdirectories of any implicit, built-in parents
 *     (currently just `/projects`).
 *
 * Static workspaces always take precedence over a dynamic child with the
 * same path so that user-selected names/ids are preserved.
 */
export function useResolvedWorkspaces(): UseResolvedWorkspacesResult {
  const {
    data,
    isLoading: isLoadingList,
    isError: isErrorList,
    error: listError,
  } = useLocalWorkspaces();
  const workspacesUnsupported = isAgentServerVersionError(listError);
  const hasWorkspacesData = data !== undefined;
  const workspaces = data?.workspaces ?? [];
  const storedParents = data?.workspaceParents ?? [];

  // Merge stored parents with the implicit ones, deduping on path so a
  // user-added `/projects` doesn't trigger a second query. Wait until the
  // workspace list loads so unsupported agent servers are never probed.
  const workspaceParents = useMemo(() => {
    const seen = new Set(storedParents.map((p) => p.path));
    // Filter out implicit parents that conflict with user-added ones (by path)
    // so custom names/ids are preserved.
    const implicitParents =
      INCLUDE_IMPLICIT_WORKSPACE_PARENTS &&
      hasWorkspacesData &&
      !workspacesUnsupported
        ? IMPLICIT_WORKSPACE_PARENTS
        : [];
    const extras = implicitParents.filter((p) => !seen.has(p.path));
    return extras.length === 0 ? storedParents : [...storedParents, ...extras];
  }, [storedParents, hasWorkspacesData, workspacesUnsupported]);

  const parentQueries = useQueries({
    queries: workspacesUnsupported
      ? []
      : workspaceParents.map((parent) => ({
          queryKey: ["file", "search_subdirs", parent.path],
          queryFn: () => searchAllSubdirectories(parent.path),
          retry: false,
          meta: { disableToast: true },
        })),
  });

  const isLoading = isLoadingList || parentQueries.some((q) => q.isLoading);
  // Implicit dev-mode parents (appended after `storedParents`) are best-effort
  // probes such as `/projects` that fail on Windows; only errors from the list
  // endpoint or explicitly saved parents should surface as a scan error, while
  // any failed discovery query keeps persisted selections from being discarded.
  const isError =
    isErrorList ||
    parentQueries.some((q, index) => index < storedParents.length && q.isError);
  const hasDiscoveryError = isError || parentQueries.some((q) => q.isError);

  // Stable string fingerprint that changes whenever any parent's subdir
  // results change. Avoids spreading timestamps into the `useMemo` deps,
  // which would change the array length as parents are added/removed.
  const queriesFingerprint = parentQueries
    .map((q) => `${q.dataUpdatedAt ?? 0}:${q.status}`)
    .join("|");

  const merged = useMemo(() => {
    const byPath = new Map<string, LocalWorkspace>();
    const resultsByParent = new Map(
      workspaceParents.map((parent, index) => [
        parent.path,
        parentQueries[index],
      ]),
    );

    workspaceParents.forEach((parent) => {
      const result = resultsByParent.get(parent.path);
      const items = result?.data?.items ?? [];
      items.forEach((entry) => {
        if (byPath.has(entry.path)) return;
        byPath.set(entry.path, {
          id: entry.path,
          name: entry.name,
          path: entry.path,
          parentPath: parent.path,
        });
      });
    });

    // Static workspaces win on duplicate paths.
    workspaces.forEach((w) => {
      byPath.set(w.path, w);
    });

    return Array.from(byPath.values());
  }, [workspaces, workspaceParents, queriesFingerprint]);

  return {
    workspaces: merged,
    parents: workspaceParents,
    isLoading,
    isError,
    hasDiscoveryError,
    error: listError,
  };
}
