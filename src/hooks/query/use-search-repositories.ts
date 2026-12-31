import { useQuery } from "@tanstack/react-query";
import GitService from "#/api/git-service/git-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { GitRepository } from "#/types/git";
import { Provider } from "#/types/settings";

export function useSearchRepositories(
  query: string,
  selectedProvider?: Provider | null,
  disabled?: boolean,
  pageSize: number = 100,
  gitProviderId?: number | null,
) {
  const active = useActiveBackend();
  // For backward compatibility, return the items array directly
  return useQuery<GitRepository[]>({
    queryKey: [
      "repositories",
      "search",
      query,
      selectedProvider,
      pageSize,
      gitProviderId ?? null,
      active.backend.id,
      active.orgId,
    ],
    queryFn: async () => {
      if (!selectedProvider) {
        return [];
      }
      const response = await GitService.searchGitRepositories(
        query,
        selectedProvider, // provider (required)
        pageSize,
        undefined,
        undefined,
        gitProviderId,
      );
      return response.items;
    },
    enabled: !!query && !!selectedProvider && !disabled,
    staleTime: 1000 * 60 * 5, // 5 minutes
    gcTime: 1000 * 60 * 15, // 15 minutes
  });
}
