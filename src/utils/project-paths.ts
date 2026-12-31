import { projectIdKey } from "#/api/projects-service/projects-service.api";

export const PROJECTS_PATH = "/projects";

/** A project's page; ids are written in their plain hex form. */
export const projectPath = (projectId: string) =>
  `${PROJECTS_PATH}/${encodeURIComponent(projectIdKey(projectId))}`;
