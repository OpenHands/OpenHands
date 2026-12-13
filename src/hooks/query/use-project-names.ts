import React from "react";
import { projectIdKey } from "#/api/projects-service/projects-service.api";
import type { ProjectNames } from "#/components/features/conversation-panel/conversation-card/conversation-tag-display";
import { useProjects, useProjectsEnabled } from "./use-projects";

/**
 * Names of the active backend's projects, keyed by {@link projectIdKey}, and
 * whether the backend has Projects turned on. While it is off, callers hide
 * project tags; while the names load or fail, they fall back to the raw id.
 */
export function useProjectNames(): ProjectNames {
  const enabled = useProjectsEnabled();
  const { data } = useProjects();
  // Stable while the list is unchanged, so memoized tag labels keep.
  const names = React.useMemo(
    () => new Map((data ?? []).map((p) => [projectIdKey(p.id), p.name])),
    [data],
  );
  return React.useMemo(() => ({ names, enabled }), [names, enabled]);
}
