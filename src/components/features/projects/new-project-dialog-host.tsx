import { NewProjectModal } from "#/components/features/projects/new-project-modal";
import { useProjectsEnabled } from "#/hooks/query/use-projects";
import { useNavigation } from "#/contexts/navigation-context";
import { useProjectsNavStore } from "#/stores/projects-nav-store";
import { projectIdKey } from "#/api/projects-service/projects-service.api";
import { projectPath } from "#/utils/project-paths";

/**
 * The New project dialog, opened from the sidebar over whatever page is
 * showing. A new project lands on its coordinator, where the user talks to it.
 */
export function NewProjectDialogHost() {
  const enabled = useProjectsEnabled();
  const isCreating = useProjectsNavStore((state) => state.isCreating);
  const close = useProjectsNavStore((state) => state.closeNewProject);
  const { navigate } = useNavigation();
  if (!enabled || !isCreating) return null;
  return (
    <NewProjectModal
      onClose={close}
      onCreated={(project) => {
        close();
        navigate(
          project.coordinator_conversation_id
            ? `/conversations/${projectIdKey(project.coordinator_conversation_id)}`
            : projectPath(project.id),
        );
      }}
    />
  );
}
