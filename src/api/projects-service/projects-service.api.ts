/**
 * ProjectsService talks to the agent-server's Projects API (`/api/projects`)
 * through the typed `ProjectsClient` of `@openhands/typescript-client`.
 *
 * A project is a named group of conversations led by an optional coordinator
 * conversation. Membership is the conversation's ``project`` tag, which holds
 * the project's id in plain hex. The whole API answers 404 while the
 * `projects` experimental feature is off, and on servers without Projects.
 */
import {
  AgentServerClient,
  ProjectsClient,
  projectIdKey,
  type CreateProjectRequest,
  type NewProjectCoordinator,
  type Project,
  type ProjectArtifact,
  type ProjectAttention,
  type ProjectConversation,
  type ProjectConversationsResponse,
  type ProjectMemoryFile,
  type ProjectMemoryFileContent,
  type ProjectPullRequest,
  type UpdateProjectRequest,
} from "@openhands/typescript-client/clients";

import { getAgentServerClientOptions } from "../agent-server-client-options";
import { artifactMediaType } from "#/utils/project-artifact-kind";

export { projectIdKey };
export type {
  Project,
  ProjectArtifact,
  ProjectAttention,
  ProjectConversation,
  ProjectMemoryFile,
  ProjectMemoryFileContent,
  ProjectPullRequest,
};

/**
 * The client types the coordinator's `confirmation_policy` and
 * `security_analyzer` from the generated schema, whose kind-tagged unions
 * accept no value (`{ kind: "NeverConfirm" }` included). Canvas sends them as
 * plain records, as it does for every conversation start.
 */
export type CreateProjectInput = Omit<CreateProjectRequest, "coordinator"> & {
  coordinator?: Omit<
    NewProjectCoordinator,
    "confirmation_policy" | "security_analyzer"
  > & {
    confirmation_policy?: Record<string, unknown>;
    security_analyzer?: Record<string, unknown>;
  };
};

/** Wire fields from the Agent Server's project summaries endpoint. */
export interface ProjectSummary {
  project_id: string;
  needs_you: number;
  working: number;
  last_active_at: string;
}

const client = () => new ProjectsClient(getAgentServerClientOptions());

class ProjectsService {
  static async listProjects(): Promise<Project[]> {
    return client().listProjects();
  }

  static async listSummaries(): Promise<ProjectSummary[]> {
    // The pinned SDK predates ProjectsClient.listSummaries().
    const response = await new AgentServerClient(
      getAgentServerClientOptions(),
    ).request<{ summaries: ProjectSummary[] }>({
      method: "GET",
      path: "/api/projects/summaries",
    });
    return response.summaries;
  }

  static async getProject(projectId: string): Promise<Project> {
    return client().getProject(projectId);
  }

  static async createProject(input: CreateProjectInput): Promise<Project> {
    return client().createProject(input as CreateProjectRequest);
  }

  static async updateProject(
    projectId: string,
    input: UpdateProjectRequest,
  ): Promise<Project> {
    return client().updateProject(projectId, input);
  }

  static async deleteProject(projectId: string): Promise<void> {
    await client().deleteProject(projectId);
  }

  static async listConversations(
    projectId: string,
  ): Promise<ProjectConversationsResponse> {
    return client().listConversations(projectId);
  }

  /**
   * Resolve or reopen a member through the server's own routes, which also
   * clear the resolve note. Throws an HttpError with status 404 when the
   * conversation is not a member.
   */
  static async setConversationResolved(
    projectId: string,
    conversationId: string,
    resolved: boolean,
  ): Promise<void> {
    if (resolved) {
      await client().resolveConversation(projectId, conversationId);
    } else {
      await client().reopenConversation(projectId, conversationId);
    }
  }

  static async removeConversation(
    projectId: string,
    conversationId: string,
  ): Promise<void> {
    await client().removeConversation(projectId, conversationId);
  }

  static async listArtifacts(projectId: string): Promise<ProjectArtifact[]> {
    return client().listArtifacts(projectId);
  }

  static async uploadArtifact(
    projectId: string,
    file: File,
  ): Promise<ProjectArtifact> {
    return client().uploadArtifact(projectId, file);
  }

  /** A text file's contents, for the preview. */
  static async readArtifactText(
    projectId: string,
    name: string,
  ): Promise<string> {
    return client().readArtifactText(projectId, name);
  }

  /**
   * A file's bytes. The server always answers `application/octet-stream`, so
   * the blob is re-typed from the file name for previews and attachments.
   */
  static async downloadArtifact(
    projectId: string,
    name: string,
  ): Promise<Blob> {
    const blob = await client().downloadArtifact(projectId, name);
    return new Blob([blob], { type: artifactMediaType(name) });
  }

  static async deleteArtifact(projectId: string, name: string): Promise<void> {
    await client().deleteArtifact(projectId, name);
  }

  /** The project's memory files, `MEMORY.md` first. */
  static async listMemory(projectId: string): Promise<ProjectMemoryFile[]> {
    return client().listMemory(projectId);
  }

  static async readMemory(projectId: string, name: string): Promise<string> {
    const file = await client().readMemory(projectId, name);
    return file.content;
  }
}

export default ProjectsService;
