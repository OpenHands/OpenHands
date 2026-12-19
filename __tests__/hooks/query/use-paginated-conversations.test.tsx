import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import React from "react";
import { act, renderHook, waitFor } from "@testing-library/react";
import {
  QueryClient,
  QueryClientProvider,
  useQueryClient,
} from "@tanstack/react-query";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { NavigationProvider } from "#/context/navigation-context";
import { usePaginatedConversations } from "#/hooks/query/use-paginated-conversations";
import type { AppConversationPage } from "#/api/conversation-service/agent-server-conversation-service.types";
import {
  CONVERSATION_QUERY_KEYS,
  DEFAULT_CONVERSATION_PAGE_SIZE,
} from "#/hooks/query/query-keys";

const { useActiveBackendMock } = vi.hoisted(() => ({
  useActiveBackendMock: vi.fn(),
}));

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      searchConversations: vi.fn(),
    },
  }),
);

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: useActiveBackendMock,
}));

const emptyPage: AppConversationPage = { items: [], next_page_id: null };

function createWrapper(currentPath: string) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const navigation = {
    currentPath,
    conversationId: null,
    isNavigating: false,
    navigate: () => {},
  };
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>
      <NavigationProvider value={navigation}>{children}</NavigationProvider>
    </QueryClientProvider>
  );
}

/** Flush timers and the promise work they unblock inside act. */
async function flushAsync(ms = 0) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
  });
}

describe("usePaginatedConversations — interval polling", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.mocked(AgentServerConversationService.searchConversations).mockReset();
    vi.mocked(
      AgentServerConversationService.searchConversations,
    ).mockResolvedValue(emptyPage);
    useActiveBackendMock.mockReset();
    useActiveBackendMock.mockReturnValue({
      backend: { id: "test-backend", kind: "local" },
      orgId: null,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("fetches once but does not interval-poll while an automations route is open", async () => {
    // Arrange & Act — mount the sidebar list on the automations route.
    renderHook(() => usePaginatedConversations(), {
      wrapper: createWrapper("/automations"),
    });
    await flushAsync();
    await flushAsync();

    // Assert — the initial fetch happened, and a full poll window later no
    // further request has fired.
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);
    await flushAsync(31_000);
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);
  });

  it("keeps the 30s poll on routes outside the automation surface", async () => {
    // Arrange & Act
    renderHook(() => usePaginatedConversations(), {
      wrapper: createWrapper("/"),
    });
    await flushAsync();
    await flushAsync();
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(1);

    // Assert — one poll window later the list refreshed.
    await flushAsync(31_000);
    expect(
      AgentServerConversationService.searchConversations,
    ).toHaveBeenCalledTimes(2);
  });

  it("does not search Cloud conversations before an org is selected", async () => {
    useActiveBackendMock.mockReturnValue({
      backend: { id: "cloud-backend", kind: "cloud" },
      orgId: null,
    });

    renderHook(() => usePaginatedConversations(), {
      wrapper: createWrapper("/"),
    });
    await flushAsync();

    expect(
      AgentServerConversationService.searchConversations,
    ).not.toHaveBeenCalled();
  });
});

describe("usePaginatedConversations — scope", () => {
  const scopeA = {
    backend: { id: "local-a", kind: "local", host: "http://a", apiKey: "" },
    orgId: null,
  };
  const scopeB = {
    backend: { id: "local-b", kind: "local", host: "http://b", apiKey: "b" },
    orgId: null,
  };
  const page = (id: string, next: string | null): AppConversationPage => ({
    items: [{ id } as AppConversationPage["items"][number]],
    next_page_id: next,
  });

  beforeEach(() => {
    vi.mocked(AgentServerConversationService.searchConversations).mockReset();
    useActiveBackendMock.mockReset();
    useActiveBackendMock.mockReturnValue(scopeA);
  });

  it("reads every page of a two-page refetch from the scope of its cache entry, even after a switch", async () => {
    const search = vi.mocked(
      AgentServerConversationService.searchConversations,
    );
    let holdFirstPage: Promise<void> | null = null;
    search.mockImplementation(async (_limit, pageId, scope) => {
      if (scope?.backend.id === scopeB.backend.id) return page("b1", null);
      if (pageId === "p2") return page("a2", null);
      await holdFirstPage;
      return page("a1", "p2");
    });
    const { result, rerender } = renderHook(
      () => ({ list: usePaginatedConversations(), client: useQueryClient() }),
      { wrapper: createWrapper("/automations") },
    );
    await waitFor(() => expect(result.current.list.isSuccess).toBe(true));
    await act(() => result.current.list.fetchNextPage());

    let releaseFirstPage!: () => void;
    holdFirstPage = new Promise((resolve) => {
      releaseFirstPage = resolve;
    });
    let refetch!: Promise<unknown>;
    act(() => {
      refetch = result.current.list.refetch();
    });
    // The user switches backends while the refetch's first page is pending.
    useActiveBackendMock.mockReturnValue(scopeB);
    rerender();
    await act(async () => {
      releaseFirstPage();
      await refetch;
    });

    // Both reads of each page, the load and the refetch, used scope A.
    const scopeAReads = search.mock.calls.filter(
      ([, , scope]) => scope?.backend.id !== scopeB.backend.id,
    );
    expect(scopeAReads.map(([, pageId, scope]) => [pageId, scope])).toEqual([
      [undefined, scopeA],
      ["p2", scopeA],
      [undefined, scopeA],
      ["p2", scopeA],
    ]);
    const scopeAKey = CONVERSATION_QUERY_KEYS.paginated(
      DEFAULT_CONVERSATION_PAGE_SIZE,
      scopeA.backend.id,
      null,
    );
    const scopeAData = result.current.client.getQueryData<{
      pages: AppConversationPage[];
    }>(scopeAKey);
    expect(
      scopeAData?.pages.flatMap((p) => p.items.map(({ id }) => id)),
    ).toEqual(["a1", "a2"]);
  });
});
