import React from "react";
import {
  useMutation,
  useMutationState,
  useQueryClient,
} from "@tanstack/react-query";
import toast from "react-hot-toast";
import { useTranslation } from "react-i18next";
import ProjectsService, {
  projectIdKey,
  type Project,
} from "#/api/projects-service/projects-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import {
  getConversationServerInfo,
  resolveNewConversationWorkspace,
  usesIsolatedWorkspace,
} from "#/api/conversation-workspace";
import {
  TURNED_INTO_PROJECT_TAG_KEY,
  buildConversationLaunchPolicies,
} from "#/api/agent-server-adapter";
import { getStoredConversationMetadata } from "#/api/conversation-metadata-store";
import SettingsService from "#/api/settings-service/settings-service.api";
import { conversationMention } from "#/components/features/markdown/conversation-mention";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/contexts/navigation-context";
import {
  projectsQueryRoot,
  useProjects,
  useProjectsEnabled,
} from "#/hooks/query/use-projects";
import { I18nKey } from "#/i18n/declaration";
import {
  TOAST_OPTIONS,
  displayApiErrorToast,
} from "#/utils/custom-toast-handlers";
import { isEffectivelyArchivedConversation } from "#/utils/conversation-archive-status";
import {
  ARCHIVED_CONVERSATION_TAG_KEY,
  hasConversationTagFlag,
} from "#/utils/conversation-tag-flags";
import { projectPath } from "#/utils/project-paths";
import { randomUUID } from "#/utils/random-uuid";

/** What turning a conversation into a project needs to know about it. */
export type TurnIntoProjectSource = Pick<
  AppConversation,
  "id" | "title" | "tags" | "selected_workspace" | "workspace"
>;

const TURN_INTO_PROJECT_MUTATION_KEY = ["turn-into-project"];

/**
 * The host folder the conversation works in, for the coordinator to share:
 * the folder the user picked, else the folder the runtime made for it. A
 * container's or an isolated server's path is not a host folder, so those
 * start in a new folder like any new conversation.
 */
export async function sourceFolder(
  conversation: TurnIntoProjectSource,
): Promise<string | undefined> {
  if (conversation.selected_workspace) return conversation.selected_workspace;
  const runtimeDir = conversation.workspace?.working_dir;
  if (!runtimeDir) return undefined;
  const inContainer =
    getStoredConversationMetadata(conversation.id)?.workspace_mode ===
    "docker_container";
  if (inContainer) return undefined;
  if (usesIsolatedWorkspace(await getConversationServerInfo())) {
    return undefined;
  }
  return runtimeDir;
}

async function markTurnedIntoProject(
  conversation: TurnIntoProjectSource,
  projectId: string,
) {
  const [latest] =
    await AgentServerConversationService.batchGetAppConversations([
      conversation.id,
    ]);
  await AgentServerConversationService.updateConversationTags(conversation.id, {
    ...(latest?.tags ?? conversation.tags),
    [TURNED_INTO_PROJECT_TAG_KEY]: projectId,
  });
}

/**
 * The coordinator's first message: system information naming the
 * conversation the user started the project from. Same wording as Agent
 * Server's own, for servers that do not compose it yet.
 */
export function turnIntoProjectMessage(
  conversation: Pick<TurnIntoProjectSource, "id" | "title">,
) {
  const hex = conversation.id.toLowerCase().replace(/-/g, "");
  return (
    `[System: the user started this project from the conversation ` +
    `${conversationMention(conversation.title, conversation.id)}.] Read ` +
    `that conversation with read_conversation. If you need more of its ` +
    `history than that returns, look the conversation up on this server by ` +
    `its id, ${hex}, for example with the OpenHands SDK skill, or with ` +
    `the OpenHands API if you are running in a cloud sandbox. A ` +
    `suggestion for your first step: save what is useful there to project ` +
    `memory, such as the user's goal, preferences and decisions, so later ` +
    `conversations in the project start with it.`
  );
}

/**
 * What makes a new project start from a conversation: its coordinator's
 * first message names the conversation, and the conversation is marked with
 * the project. Returns the coordinator's id. Turn into project and the New
 * project dialog's "Start from a conversation" both end here.
 */
export async function introduceSourceConversation(
  project: Project,
  conversation: TurnIntoProjectSource,
): Promise<string> {
  const coordinatorId = project.coordinator_conversation_id;
  if (!coordinatorId) throw new Error("The project has no coordinator.");
  await AgentServerConversationService.sendMessage(coordinatorId, {
    role: "user",
    content: [{ type: "text", text: turnIntoProjectMessage(conversation) }],
  });
  // Best effort: the project stands without the mark. The tag PATCH
  // replaces the whole map, so start from the tags as they are now: the
  // user may have pinned or tagged the conversation meanwhile.
  await markTurnedIntoProject(conversation, project.id).catch(() => undefined);
  return coordinatorId;
}

/**
 * Turns a conversation into a project in one step: creates a project named
 * after it, starts its coordinator, sends the coordinator a first message
 * naming the conversation, marks the conversation with the project, and
 * opens the coordinator. The conversation itself stays outside the project;
 * the coordinator reads it through the mention.
 */
export function useTurnIntoProject() {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();
  const { backend } = useActiveBackend();
  const { navigate } = useNavigation();

  return useMutation({
    mutationKey: TURN_INTO_PROJECT_MUTATION_KEY,
    mutationFn: async (conversation: TurnIntoProjectSource) => {
      const [{ workingDir }, settings] = await Promise.all([
        sourceFolder(conversation).then((folder) =>
          resolveNewConversationWorkspace({
            conversationId: randomUUID(),
            workingDir: folder,
          }),
        ),
        SettingsService.getSettings(),
      ]);
      const name =
        conversation.title?.trim() || t(I18nKey.PROJECTS$UNTITLED_PROJECT);
      const project = await ProjectsService.createProject({
        name,
        coordinator: {
          working_dir: workingDir,
          title: name,
          ...buildConversationLaunchPolicies(settings),
        },
      });
      const coordinatorId = await introduceSourceConversation(
        project,
        conversation,
      );
      return coordinatorId;
    },
    meta: { disableToast: true },
    onMutate: () => ({
      toastId: toast.loading(t(I18nKey.PROJECTS$TURNING_INTO), TOAST_OPTIONS),
    }),
    onSettled: (_data, _error, _conversation, context) => {
      if (context?.toastId) toast.dismiss(context.toastId);
    },
    onSuccess: (coordinatorId, conversation) => {
      queryClient.invalidateQueries({ queryKey: projectsQueryRoot(backend) });
      queryClient.invalidateQueries({ queryKey: ["user", "conversations"] });
      queryClient.invalidateQueries({
        queryKey: ["user", "conversation", conversation.id],
      });
      navigate(`/conversations/${coordinatorId}`);
    },
    onError: (error) =>
      displayApiErrorToast(error, t(I18nKey.PROJECTS$TURN_INTO_FAILED)),
  });
}

export type TurnIntoProjectAction = "turn" | "open";

/** A conversation a menu offers the command for. */
export type TurnIntoProjectTarget = TurnIntoProjectSource &
  Partial<Pick<AppConversation, "sandbox_status">>;

const isArchived = (conversation: TurnIntoProjectTarget) =>
  isEffectivelyArchivedConversation(
    conversation.sandbox_status,
    hasConversationTagFlag(conversation.tags, ARCHIVED_CONVERSATION_TAG_KEY),
  );

/**
 * Whether a project can start from this conversation: it is outside any
 * project and not archived.
 */
export const canStartProjectFrom = (conversation: TurnIntoProjectTarget) =>
  !conversation.tags?.project && !isArchived(conversation);

/**
 * The project this conversation was turned into, while that project exists.
 * A deleted project frees the conversation to start another; while the list
 * loads, the project is taken to exist.
 */
export function linkedProjectId(
  conversation: TurnIntoProjectSource,
  projects: Pick<Project, "id">[] | undefined,
): string | undefined {
  const projectId = conversation.tags?.[TURNED_INTO_PROJECT_TAG_KEY];
  if (!projectId) return undefined;
  const exists =
    !projects ||
    projects.some((p) => projectIdKey(p.id) === projectIdKey(projectId));
  return exists ? projectId : undefined;
}

export interface TurnIntoProjectCommand {
  action: TurnIntoProjectAction;
  run: () => void;
}

/**
 * The Turn into project command of any conversation: undefined while
 * Projects is off, for an archived conversation and for a conversation that
 * is already in a project. A
 * conversation turned into a project earlier opens that project instead,
 * while the project exists. A second run while the first is under way does
 * nothing.
 */
export function useTurnIntoProjectCommands() {
  const enabled = useProjectsEnabled();
  const { navigate } = useNavigation();
  const { data: projects } = useProjects();
  const { mutate } = useTurnIntoProject();
  const pendingIds = useMutationState({
    filters: { mutationKey: TURN_INTO_PROJECT_MUTATION_KEY, status: "pending" },
    select: (mutation) =>
      (mutation.state.variables as TurnIntoProjectSource | undefined)?.id,
  });
  return React.useCallback(
    (
      conversation: TurnIntoProjectTarget | null | undefined,
    ): TurnIntoProjectCommand | undefined => {
      if (!enabled || !conversation || !canStartProjectFrom(conversation)) {
        return undefined;
      }
      const projectId = linkedProjectId(conversation, projects);
      if (projectId) {
        return { action: "open", run: () => navigate(projectPath(projectId)) };
      }
      return {
        action: "turn",
        run: () => {
          if (!pendingIds.includes(conversation.id)) mutate(conversation);
        },
      };
    },
    [enabled, navigate, projects, mutate, pendingIds],
  );
}

/** {@link useTurnIntoProjectCommands} for one conversation. */
export function useTurnIntoProjectCommand(
  conversation: TurnIntoProjectTarget | null | undefined,
) {
  return useTurnIntoProjectCommands()(conversation);
}

export const turnIntoProjectLabel = (action: TurnIntoProjectAction) =>
  action === "open"
    ? I18nKey.PROJECTS$OPEN_ITS_PROJECT
    : I18nKey.PROJECTS$TURN_INTO;
