import { renderHook, waitFor } from "@testing-library/react";
import {
  onlineManager,
  QueryClient,
  QueryClientProvider,
  useQuery,
} from "@tanstack/react-query";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { useUpdateConversationTags } from "#/hooks/mutation/use-update-conversation-tags";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import {
  __resetActiveStoreForTests,
  getActiveBackend,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { CONVERSATION_QUERY_KEYS } from "#/hooks/query/query-keys";
import { I18nKey } from "#/i18n/declaration";

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      saveConversationTagEdits: vi.fn(),
    },
  }),
);

const cloudBackend: Backend = {
  id: "production",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-token",
  kind: "cloud",
};

const conversationId = "conv-1";
const currentTags = { team: "web", acpserver: "codex" };
const savedTags = { team: "core", acpserver: "codex" };

const detailKey = (orgId: string) =>
  CONVERSATION_QUERY_KEYS.detail(conversationId, cloudBackend.id, orgId);
const listKey = (orgId: string) =>
  CONVERSATION_QUERY_KEYS.paginated(20, cloudBackend.id, orgId);

function seedCaches(client: QueryClient) {
  for (const orgId of ["org-a", "org-b"]) {
    client.setQueryData(detailKey(orgId), {
      id: conversationId,
      tags: currentTags,
    });
    client.setQueryData(listKey(orgId), {
      pages: [
        {
          items: [
            { id: conversationId, tags: currentTags },
            { id: "conv-2", tags: { team: "other" } },
          ],
          next_page_id: null,
        },
      ],
      pageParams: [null],
    });
  }
}

function renderUpdateHook() {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  seedCaches(client);
  const { result } = renderHook(() => useUpdateConversationTags(), {
    wrapper: ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  });
  return { client, result };
}

const listTags = (client: QueryClient, orgId: string) =>
  client
    .getQueryData<{ pages: { items: AppConversation[] }[] }>(listKey(orgId))
    ?.pages[0].items.map((item) => item.tags);

describe("useUpdateConversationTags", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-a" });
  });

  afterEach(() => {
    onlineManager.setOnline(true);
  });

  it("saves to the scope the editor opened in and updates only that scope's caches", async () => {
    vi.mocked(
      AgentServerConversationService.saveConversationTagEdits,
    ).mockResolvedValue({
      id: conversationId,
      tags: savedTags,
    } as unknown as AppConversation);
    const scope = getActiveBackend();
    const { client, result } = renderUpdateHook();

    await result.current.mutateAsync({
      conversationId,
      currentTags,
      tags: savedTags,
      scope,
    });

    expect(
      AgentServerConversationService.saveConversationTagEdits,
    ).toHaveBeenCalledWith(conversationId, currentTags, savedTags, scope);
    expect(
      client.getQueryData<AppConversation>(detailKey("org-a"))?.tags,
    ).toEqual(savedTags);
    expect(listTags(client, "org-a")).toEqual([savedTags, { team: "other" }]);
    expect(client.getQueryState(listKey("org-a"))?.isInvalidated).toBe(true);
    // The other organization's caches hold another scope's data.
    expect(
      client.getQueryData<AppConversation>(detailKey("org-b"))?.tags,
    ).toEqual(currentTags);
    expect(listTags(client, "org-b")).toEqual([currentTags, { team: "other" }]);
    expect(client.getQueryState(listKey("org-b"))?.isInvalidated).toBe(false);
  });

  it("refuses a save after the organization switched, writing nothing", async () => {
    const scope = getActiveBackend();
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-b" });
    const { client, result } = renderUpdateHook();

    await expect(
      result.current.mutateAsync({
        conversationId,
        currentTags,
        tags: savedTags,
        scope,
      }),
    ).rejects.toThrow(I18nKey.CONVERSATION$START_ENVIRONMENT_CHANGED);

    expect(
      AgentServerConversationService.saveConversationTagEdits,
    ).not.toHaveBeenCalled();
    expect(listTags(client, "org-a")?.[0]).toEqual(currentTags);
    expect(listTags(client, "org-b")?.[0]).toEqual(currentTags);
  });

  it("leaves the cached tags unchanged when the server rejects the save", async () => {
    vi.mocked(
      AgentServerConversationService.saveConversationTagEdits,
    ).mockRejectedValue(new Error("Tag key is managed by the server"));
    const { client, result } = renderUpdateHook();

    await expect(
      result.current.mutateAsync({
        conversationId,
        currentTags,
        tags: savedTags,
        scope: getActiveBackend(),
      }),
    ).rejects.toThrow("Tag key is managed by the server");
    // The editor shows the error inline; the global error toast stays off.
    expect(client.getMutationCache().getAll()[0]?.options.meta).toEqual({
      disableToast: true,
    });

    expect(
      client.getQueryData<AppConversation>(detailKey("org-a"))?.tags,
    ).toEqual(currentTags);
    expect(listTags(client, "org-a")?.[0]).toEqual(currentTags);
  });

  it("settles an offline save as an error and does not replay it on reconnect", async () => {
    vi.mocked(
      AgentServerConversationService.saveConversationTagEdits,
    ).mockRejectedValue(new TypeError("Failed to fetch"));
    // Library defaults, as the app's client inherits them for mutations.
    const client = new QueryClient();
    seedCaches(client);
    // An open conversation: its invalidation refetch pauses while offline.
    const readDetail = vi.fn(async () => ({
      id: conversationId,
      tags: currentTags,
    }));
    const { result } = renderHook(
      () => {
        useQuery({
          queryKey: detailKey("org-a"),
          queryFn: readDetail,
          staleTime: Infinity,
        });
        return useUpdateConversationTags();
      },
      {
        wrapper: ({ children }: { children: React.ReactNode }) => (
          <QueryClientProvider client={client}>{children}</QueryClientProvider>
        ),
      },
    );
    onlineManager.setOnline(false);

    await expect(
      result.current.mutateAsync({
        conversationId,
        currentTags,
        tags: savedTags,
        scope: getActiveBackend(),
      }),
    ).rejects.toThrow("Failed to fetch");

    onlineManager.setOnline(true);
    await waitFor(() => expect(readDetail).toHaveBeenCalled());
    expect(
      AgentServerConversationService.saveConversationTagEdits,
    ).toHaveBeenCalledTimes(1);
  });
});
