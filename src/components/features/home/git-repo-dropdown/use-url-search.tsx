import { useState, useEffect, useRef } from "react";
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
  // The run the current input started. A search that settles after the input
  // changed belongs to a superseded run and must not write state.
  const runRef = useRef(0);

  useEffect(() => {
    const run = ++runRef.current;
    const isCurrent = () => runRef.current === run;

    const handleUrlSearch = async () => {
      // Guard against null/undefined provider to prevent sending
      // requests via the cloud proxy before providers have loaded
      if (!provider) {
        setUrlSearchResults([]);
        setIsUrlSearchLoading(false);
        return;
      }

      const match = inputValue.match(/https:\/\/[^/]+\/([^/]+\/[^/]+)/);
      if (!inputValue.startsWith("https://") || !match) {
        setUrlSearchResults([]);
        setIsUrlSearchLoading(false);
        return;
      }

      setIsUrlSearchLoading(true);
      try {
        const repositories = await GitService.searchGitRepositories(
          match[1],
          provider,
          3,
          undefined,
          undefined,
          gitProviderId,
        );

        if (!isCurrent()) return;
        setUrlSearchResults(repositories.items);
      } catch {
        if (!isCurrent()) return;
        setUrlSearchResults([]);
      } finally {
        if (isCurrent()) setIsUrlSearchLoading(false);
      }
    };

    handleUrlSearch();
  }, [inputValue, provider, gitProviderId]);

  return { urlSearchResults, isUrlSearchLoading };
}
