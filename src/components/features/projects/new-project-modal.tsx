import React from "react";
import { randomUUID } from "#/utils/random-uuid";
import { useTranslation } from "react-i18next";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import {
  MODAL_MAX_HEIGHT_VIEWPORT,
  MODAL_MAX_WIDTH_VIEWPORT,
  ModalBody,
} from "#/components/shared/modals/modal-body";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import ProjectsService, {
  type Project,
} from "#/api/projects-service/projects-service.api";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useIsProjectAgentProfile } from "#/hooks/use-project-profiles";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import { projectsQueryRoot } from "#/hooks/query/use-projects";
import { displayApiErrorToast } from "#/utils/custom-toast-handlers";
import {
  formControlFieldClassName,
  formControlMultilineFieldClassName,
} from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";
import { useLocalWorkspaces } from "#/hooks/query/use-local-workspaces";
import { resolveNewConversationWorkspace } from "#/api/conversation-workspace";
import { buildConversationLaunchPolicies } from "#/api/agent-server-adapter";
import SettingsService from "#/api/settings-service/settings-service.api";
import { assertActiveEnvironment } from "#/utils/assert-active-environment";
import {
  introduceSourceConversation,
  sourceFolder,
  type TurnIntoProjectSource,
} from "#/hooks/mutation/use-turn-into-project";
import { useNavigation } from "#/context/navigation-context";
import { SourceConversationPicker } from "./source-conversation-picker";

interface NewProjectModalProps {
  onClose: () => void;
  onCreated: (project: Project) => void;
}

/**
 * New project: a name, a goal and an optional agent profile for the
 * conversations the coordinator starts. The Agent Server creates the
 * project's coordinator conversation with it. Started from a conversation,
 * the project begins like Turn into project: the coordinator's first
 * message names that conversation, and the dialog lands on the coordinator.
 */
export function NewProjectModal({ onClose, onCreated }: NewProjectModalProps) {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();
  const { data: profiles } = useAgentProfiles();
  const isProjectAgentProfile = useIsProjectAgentProfile();
  const [name, setName] = React.useState("");
  const [goal, setGoal] = React.useState("");
  const [workerProfileId, setWorkerProfileId] = React.useState("");
  const [workspace, setWorkspace] = React.useState("");
  const { data: workspaces } = useLocalWorkspaces();
  const [source, setSource] = React.useState<TurnIntoProjectSource | null>(
    null,
  );
  const { navigate } = useNavigation();

  // The folder a pick filled in, so clearing takes back only that.
  const pickedFolder = React.useRef<string | undefined>(undefined);
  const sourceId = React.useRef<string | undefined>(undefined);
  const pickSource = (picked: TurnIntoProjectSource | null) => {
    // Picking fills only what the user has not filled in, and shows it: the
    // conversation's folder (as Turn into project picks it) becomes the
    // selected workspace, and "A new folder" stays a real choice.
    setSource(picked);
    sourceId.current = picked?.id;
    if (!picked) {
      if (pickedFolder.current && workspace === pickedFolder.current) {
        setWorkspace("");
      }
      pickedFolder.current = undefined;
      return;
    }
    if (!name.trim()) setName(picked.title?.trim() ?? "");
    if (!workspace) {
      sourceFolder(picked).then((folder) => {
        // Too late once the pick was cleared or changed.
        if (!folder || sourceId.current !== picked.id) return;
        pickedFolder.current = folder;
        setWorkspace((current) => current || folder);
      });
    }
  };
  // The source's folder may not be among the listed workspaces.
  const workspaceOptions = (workspaces?.workspaces ?? []).map((w) => ({
    path: w.path,
    name: w.name,
  }));
  if (workspace && !workspaceOptions.some((w) => w.path === workspace)) {
    workspaceOptions.push({ path: workspace, name: workspace });
  }

  const { mutate: create, isPending } = useMutation({
    mutationFn: async () => {
      const environment = getActiveBackend();
      // The coordinator is a normal conversation, so it needs a workspace:
      // the one picked, or a new folder like any new conversation gets.
      // It also asks for approval as the user's settings say, like any chat;
      // the workers it starts inherit that from it.
      const [{ workingDir }, settings] = await Promise.all([
        resolveNewConversationWorkspace({
          conversationId: randomUUID(),
          workingDir: workspace || undefined,
        }),
        SettingsService.getSettings(),
      ]);
      assertActiveEnvironment(environment);
      const project = await ProjectsService.createProject({
        name: name.trim(),
        description: goal.trim(),
        coordinator: {
          working_dir: workingDir,
          title: name.trim(),
          ...buildConversationLaunchPolicies(settings),
        },
        ...(workerProfileId
          ? { worker_agent_profile_id: workerProfileId }
          : {}),
      });
      const coordinatorId = source
        ? await introduceSourceConversation(project, source)
        : null;
      return { project, environment, coordinatorId };
    },
    meta: { disableToast: true },
    onSuccess: ({ project, environment, coordinatorId }) => {
      queryClient.invalidateQueries({
        queryKey: projectsQueryRoot(environment.backend),
      });
      // The request may finish after the user has left this backend. Refresh
      // its list, but do not open its project in the newly selected backend.
      try {
        assertActiveEnvironment(environment);
      } catch {
        return;
      }
      if (!coordinatorId) {
        onCreated(project);
        return;
      }
      queryClient.invalidateQueries({ queryKey: ["user", "conversations"] });
      onClose();
      navigate(`/conversations/${coordinatorId}`);
    },
    onError: (error) =>
      displayApiErrorToast(error, t(I18nKey.PROJECTS$CREATE_FAILED)),
  });

  const canCreate = name.trim().length > 0 && !isPending;

  return (
    <ModalBackdrop onClose={onClose} aria-label={t(I18nKey.PROJECTS$NEW)}>
      <ModalBody
        width="md"
        testID="new-project-modal"
        className={cn(
          "items-stretch",
          MODAL_MAX_WIDTH_VIEWPORT,
          MODAL_MAX_HEIGHT_VIEWPORT,
        )}
      >
        <form
          className="flex flex-col gap-4"
          onSubmit={(event) => {
            event.preventDefault();
            if (canCreate) create();
          }}
        >
          <h2 className="text-lg font-medium text-foreground">
            {t(I18nKey.PROJECTS$NEW)}
          </h2>
          <label className="flex flex-col gap-1.5 text-sm text-foreground">
            {t(I18nKey.PROJECTS$NAME)}
            <input
              data-testid="new-project-name"
              className={formControlFieldClassName}
              value={name}
              maxLength={256}
              required
              // eslint-disable-next-line jsx-a11y/no-autofocus
              autoFocus
              onChange={(event) => setName(event.target.value)}
            />
          </label>
          <div className="flex flex-col gap-1.5 text-sm text-foreground">
            <span>{t(I18nKey.PROJECTS$SOURCE)}</span>
            <SourceConversationPicker
              value={source}
              onChange={pickSource}
              disabled={isPending}
            />
            <span className="text-xs text-muted">
              {t(I18nKey.PROJECTS$SOURCE_HINT)}
            </span>
          </div>
          <label className="flex flex-col gap-1.5 text-sm text-foreground">
            {t(I18nKey.PROJECTS$GOAL)}
            <textarea
              data-testid="new-project-goal"
              className={cn(
                formControlMultilineFieldClassName,
                "min-h-24 px-3 py-2 text-sm text-contrast",
              )}
              value={goal}
              maxLength={4096}
              placeholder={t(I18nKey.PROJECTS$GOAL_PLACEHOLDER)}
              onChange={(event) => setGoal(event.target.value)}
            />
          </label>
          <label className="flex flex-col gap-1.5 text-sm text-foreground">
            {t(I18nKey.PROJECTS$WORKER_PROFILE)}
            <select
              data-testid="new-project-worker-profile"
              className={formControlFieldClassName}
              value={workerProfileId}
              onChange={(event) => setWorkerProfileId(event.target.value)}
            >
              <option value="">
                {t(I18nKey.PROJECTS$WORKER_PROFILE_DEFAULT)}
              </option>
              {(profiles?.profiles ?? []).flatMap((profile) =>
                // An ACP agent builds its own prompt and takes no server
                // tools, so the server refuses it for a project. The
                // project-worker profile is what the default already uses,
                // and the coordinator's is not a worker's.
                profile.id &&
                profile.agent_kind !== "acp" &&
                !isProjectAgentProfile(profile)
                  ? [
                      <option key={profile.id} value={profile.id}>
                        {profile.name}
                      </option>,
                    ]
                  : [],
              )}
            </select>
            <span className="text-xs text-muted">
              {t(I18nKey.PROJECTS$WORKER_PROFILE_HINT)}
            </span>
          </label>
          <label className="flex flex-col gap-1.5 text-sm text-foreground">
            {t(I18nKey.PROJECTS$WORKSPACE)}
            <select
              data-testid="new-project-workspace"
              className={formControlFieldClassName}
              value={workspace}
              onChange={(event) => setWorkspace(event.target.value)}
            >
              <option value="">{t(I18nKey.PROJECTS$WORKSPACE_NEW)}</option>
              {workspaceOptions.map((w) => (
                <option key={w.path} value={w.path} title={w.path}>
                  {w.name}
                </option>
              ))}
            </select>
          </label>
          <p className="text-xs text-muted">
            {t(I18nKey.PROJECTS$COORDINATOR_CREATED_HINT)}
          </p>
          <div className="flex justify-end gap-2">
            <BrandButton type="button" variant="secondary" onClick={onClose}>
              {t(I18nKey.BUTTON$CANCEL)}
            </BrandButton>
            <BrandButton
              testId="new-project-create"
              type="submit"
              variant="primary"
              isDisabled={!canCreate}
              aria-busy={isPending}
            >
              {t(I18nKey.PROJECTS$CREATE)}
            </BrandButton>
          </div>
        </form>
      </ModalBody>
    </ModalBackdrop>
  );
}
