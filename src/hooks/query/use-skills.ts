import { useQuery } from "@tanstack/react-query";
import SkillsService from "#/api/skills-service";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { SkillInfo } from "#/types/settings";
import { SKILLS_QUERY_KEYS } from "./query-keys";

/**
 * @param projectDir Workspace root to load project skills from. Conversation
 *   views pass the conversation's own workspace so the catalog matches the
 *   skills loaded into that conversation; the global Skills page omits it.
 *
 * Keyed on the active backend (and org, for Cloud) like the sibling
 * queries: each backend serves its own skills, so switching backends must not
 * be served from the previous backend's cached list.
 */
export const useSkills = (
  projectDir?: string,
  options: { enabled?: boolean } = {},
) => {
  const active = useActiveBackend();

  return useQuery<SkillInfo[]>({
    queryKey: SKILLS_QUERY_KEYS.list(
      active.backend.id,
      active.orgId,
      projectDir ?? null,
    ),
    queryFn: () => SkillsService.getSkills(projectDir),
    enabled: options.enabled ?? true,
    staleTime: 1000 * 60 * 10, // 10 minutes – skill list rarely changes
    refetchOnWindowFocus: false,
  });
};
