import { useState, useEffect } from "react";
import { Provider } from "#/types/settings";
import { GitRepository } from "#/types/git";
import GitService from "#/api/git-service/git-service.api";

export function useUrlSearch(
  inputValue: string,
  provider: Provider | null | undefined,
  gitProviderId?: number | null,
) {
  const [urlSearchResults, setUrlSearchResults] = useState<GitRepository[]>([]);
  const [isUrlSearchLoading, setIsUrlSearchLoading] = useState(false);

  useEffect(() => {
    // A superseded request must not write results or loading state back:
    // the input may have been cleared or changed while it was in flight.
    let superseded = false;

    const handleUrlSearch = async () => {
      // Guard against null/undefined provider to prevent sending
      // requests via the cloud proxy before providers have loaded
      if (!provider) {
        setUrlSearchResults([]);
        setIsUrlSearchLoading(false);
        return;
      }

      if (inputValue.startsWith("https://")) {
        const match = inputValue.match(/https:\/\/[^/]+\/([^/]+\/[^/]+)/);
        if (match) {
          const repoName = match[1];

          setIsUrlSearchLoading(true);
          try {
            const repositories = await GitService.searchGitRepositories(
              repoName,
              provider,
              3,
              undefined,
              undefined,
              gitProviderId,
            );

            if (!superseded) {
              setUrlSearchResults(repositories.items);
            }
          } catch {
            if (!superseded) {
              setUrlSearchResults([]);
            }
          } finally {
            if (!superseded) {
              setIsUrlSearchLoading(false);
            }
          }
          return;
        }
      }

      setUrlSearchResults([]);
      setIsUrlSearchLoading(false);
    };

    handleUrlSearch();

    return () => {
      superseded = true;
    };
  }, [inputValue, provider, gitProviderId]);

  return { urlSearchResults, isUrlSearchLoading };
}
