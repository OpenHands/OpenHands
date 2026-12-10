import { renderHook, waitFor, act } from "@testing-library/react";
import { describe, expect, vi, beforeEach, it, afterEach } from "vitest";
import { useUrlSearch } from "#/components/features/home/git-repo-dropdown/use-url-search";
import GitService from "#/api/git-service/git-service.api";
import type { GitRepository, RepositoryPage } from "#/types/git";

vi.mock("#/api/git-service/git-service.api", () => ({
  default: {
    searchGitRepositories: vi.fn(),
  },
}));

const mockSearchGitRepositories = vi.mocked(GitService.searchGitRepositories);

describe("useUrlSearch", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  describe("null/undefined provider guard", () => {
    it("should not call GitService when provider is null", async () => {
      const { result } = renderHook(() =>
        useUrlSearch("https://github.com/owner/repo", null),
      );

      // Wait a tick for the effect to run
      await act(async () => {
        await new Promise((resolve) => {
          setTimeout(resolve, 10);
        });
      });

      expect(mockSearchGitRepositories).not.toHaveBeenCalled();
      expect(result.current.urlSearchResults).toEqual([]);
      expect(result.current.isUrlSearchLoading).toBe(false);
    });

    it("should not call GitService when provider is undefined", async () => {
      const { result } = renderHook(() =>
        useUrlSearch("https://github.com/owner/repo", undefined),
      );

      // Wait a tick for the effect to run
      await act(async () => {
        await new Promise((resolve) => {
          setTimeout(resolve, 10);
        });
      });

      expect(mockSearchGitRepositories).not.toHaveBeenCalled();
      expect(result.current.urlSearchResults).toEqual([]);
      expect(result.current.isUrlSearchLoading).toBe(false);
    });

    it("should clear results when provider becomes null", async () => {
      mockSearchGitRepositories.mockResolvedValue({
        items: [
          {
            id: "1",
            full_name: "owner/repo",
            git_provider: "github",
            is_public: true,
          },
        ],
        next_page_id: null,
      });

      type TestProps = { inputValue: string; provider: "github" | null };

      const { result, rerender } = renderHook(
        ({ inputValue, provider }: TestProps) =>
          useUrlSearch(inputValue, provider),
        {
          initialProps: {
            inputValue: "https://github.com/owner/repo",
            provider: "github",
          } as TestProps,
        },
      );

      // Wait for initial search to complete
      await waitFor(() => {
        expect(result.current.urlSearchResults).toHaveLength(1);
      });

      // Change provider to null
      rerender({
        inputValue: "https://github.com/owner/repo",
        provider: null,
      });

      // Results should be cleared
      await waitFor(() => {
        expect(result.current.urlSearchResults).toEqual([]);
      });
    });
  });

  describe("URL search behavior", () => {
    it("should call GitService when input is a valid URL and provider is set", async () => {
      mockSearchGitRepositories.mockResolvedValue({
        items: [
          {
            id: "1",
            full_name: "owner/repo",
            git_provider: "github",
            is_public: true,
          },
        ],
        next_page_id: null,
      });

      const { result } = renderHook(() =>
        useUrlSearch("https://github.com/owner/repo", "github"),
      );

      await waitFor(() => {
        expect(mockSearchGitRepositories).toHaveBeenCalledWith(
          "owner/repo",
          "github",
          3,
          undefined,
          undefined,
          undefined,
        );
      });

      await waitFor(() => {
        expect(result.current.urlSearchResults).toHaveLength(1);
        expect(result.current.urlSearchResults[0].full_name).toBe("owner/repo");
      });
    });

    it("searches the chosen git provider connection", async () => {
      mockSearchGitRepositories.mockResolvedValue({
        items: [],
        next_page_id: null,
      });

      renderHook(() =>
        useUrlSearch("https://gitlab.example.com/owner/repo", "gitlab", 9),
      );

      await waitFor(() => {
        expect(mockSearchGitRepositories).toHaveBeenCalledWith(
          "owner/repo",
          "gitlab",
          3,
          undefined,
          undefined,
          9,
        );
      });
    });

    it("should not call GitService when input is not a URL", async () => {
      const { result } = renderHook(() =>
        useUrlSearch("some search query", "github"),
      );

      // Wait a tick for the effect to run
      await act(async () => {
        await new Promise((resolve) => {
          setTimeout(resolve, 10);
        });
      });

      expect(mockSearchGitRepositories).not.toHaveBeenCalled();
      expect(result.current.urlSearchResults).toEqual([]);
    });

    it("should not call GitService when URL does not match repo pattern", async () => {
      const { result } = renderHook(() =>
        useUrlSearch("https://github.com/", "github"),
      );

      // Wait a tick for the effect to run
      await act(async () => {
        await new Promise((resolve) => {
          setTimeout(resolve, 10);
        });
      });

      expect(mockSearchGitRepositories).not.toHaveBeenCalled();
      expect(result.current.urlSearchResults).toEqual([]);
    });

    it("should handle API errors gracefully", async () => {
      mockSearchGitRepositories.mockRejectedValue(new Error("API Error"));

      const { result } = renderHook(() =>
        useUrlSearch("https://github.com/owner/repo", "github"),
      );

      await waitFor(() => {
        expect(mockSearchGitRepositories).toHaveBeenCalled();
      });

      // Should return empty results on error
      await waitFor(() => {
        expect(result.current.urlSearchResults).toEqual([]);
        expect(result.current.isUrlSearchLoading).toBe(false);
      });
    });

    it("should set loading state correctly during search", async () => {
      let resolveSearch: (value: unknown) => void;
      const searchPromise = new Promise((resolve) => {
        resolveSearch = resolve;
      });

      mockSearchGitRepositories.mockReturnValue(
        searchPromise as Promise<{
          items: [];
          next_page_id: null;
        }>,
      );

      const { result } = renderHook(() =>
        useUrlSearch("https://github.com/owner/repo", "github"),
      );

      // Should be loading
      await waitFor(() => {
        expect(result.current.isUrlSearchLoading).toBe(true);
      });

      // Resolve the search
      await act(async () => {
        resolveSearch!({ items: [], next_page_id: null });
      });

      // Should no longer be loading
      await waitFor(() => {
        expect(result.current.isUrlSearchLoading).toBe(false);
      });
    });
  });

  describe("superseded searches", () => {
    const repo = (full_name: string): GitRepository => ({
      id: full_name,
      full_name,
      git_provider: "github",
      is_public: true,
    });

    it("drops results that resolve after the input was cleared", async () => {
      let resolveSearch: (value: RepositoryPage) => void;
      const searchPromise = new Promise<RepositoryPage>((resolve) => {
        resolveSearch = resolve;
      });
      mockSearchGitRepositories.mockReturnValue(searchPromise);

      const { result, rerender } = renderHook(
        ({ inputValue, provider }) => useUrlSearch(inputValue, provider),
        {
          initialProps: {
            inputValue: "https://github.com/owner/repo",
            provider: "github" as const,
          },
        },
      );

      await waitFor(() => {
        expect(result.current.isUrlSearchLoading).toBe(true);
      });

      // The user clears the field while the request is still in flight.
      rerender({ inputValue: "", provider: "github" as const });

      await act(async () => {
        resolveSearch!({
          items: [repo("owner/repo")],
          next_page_id: null,
        });
      });

      expect(result.current.urlSearchResults).toEqual([]);
      expect(result.current.isUrlSearchLoading).toBe(false);
    });

    it("keeps the newest results when an older search resolves last", async () => {
      const resolvers: Array<(value: RepositoryPage) => void> = [];
      mockSearchGitRepositories.mockImplementation(
        () =>
          new Promise<RepositoryPage>((resolve) => {
            resolvers.push(resolve);
          }),
      );

      const { result, rerender } = renderHook(
        ({ inputValue, provider }) => useUrlSearch(inputValue, provider),
        {
          initialProps: {
            inputValue: "https://github.com/owner/first",
            provider: "github" as const,
          },
        },
      );

      await waitFor(() => {
        expect(resolvers).toHaveLength(1);
      });

      rerender({
        inputValue: "https://github.com/owner/second",
        provider: "github" as const,
      });

      await waitFor(() => {
        expect(resolvers).toHaveLength(2);
      });

      // The newer search resolves first, then the stale one lands.
      await act(async () => {
        resolvers[1]({ items: [repo("owner/second")], next_page_id: null });
      });
      await act(async () => {
        resolvers[0]({ items: [repo("owner/first")], next_page_id: null });
      });

      expect(result.current.urlSearchResults.map((r) => r.full_name)).toEqual([
        "owner/second",
      ]);
      expect(result.current.isUrlSearchLoading).toBe(false);
    });
  });

  describe("clear results on non-URL input", () => {
    it("should clear results when input changes from URL to non-URL", async () => {
      mockSearchGitRepositories.mockResolvedValue({
        items: [
          {
            id: "1",
            full_name: "owner/repo",
            git_provider: "github",
            is_public: true,
          },
        ],
        next_page_id: null,
      });

      const { result, rerender } = renderHook(
        ({ inputValue, provider }) => useUrlSearch(inputValue, provider),
        {
          initialProps: {
            inputValue: "https://github.com/owner/repo",
            provider: "github" as const,
          },
        },
      );

      // Wait for initial search to complete
      await waitFor(() => {
        expect(result.current.urlSearchResults).toHaveLength(1);
      });

      // Change to non-URL input
      rerender({
        inputValue: "some search",
        provider: "github" as const,
      });

      // Results should be cleared
      await waitFor(() => {
        expect(result.current.urlSearchResults).toEqual([]);
      });
    });
  });
  it("should clear prior results when an HTTPS URL does not match repo pattern", async () => {
    mockSearchGitRepositories.mockResolvedValue({
      items: [
        {
          id: "1",
          full_name: "owner/repo",
          git_provider: "github",
          is_public: true,
        },
      ],
      next_page_id: null,
    });

    const { result, rerender } = renderHook(
      ({ inputValue, provider }) => useUrlSearch(inputValue, provider),
      {
        initialProps: {
          inputValue: "https://github.com/owner/repo",
          provider: "github" as const,
        },
      },
    );

    await waitFor(() => {
      expect(result.current.urlSearchResults).toHaveLength(1);
    });

    rerender({
      inputValue: "https://example.com/",
      provider: "github" as const,
    });

    await waitFor(() => {
      expect(result.current.urlSearchResults).toEqual([]);
    });

    // Only the initial search for owner/repo should have triggered a call;
    // the non-matching HTTPS URL must not issue a second request.
    expect(mockSearchGitRepositories).toHaveBeenCalledTimes(1);
  });
});
