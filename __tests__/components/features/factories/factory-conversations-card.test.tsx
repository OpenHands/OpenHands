import {
  QueryClient,
  QueryClientProvider,
  type InfiniteData,
} from "@tanstack/react-query";
import { act, render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type {
  AppConversation,
  AppConversationPage,
} from "#/api/conversation-service/agent-server-conversation-service.types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { FactoryConversationsCard } from "#/components/features/factories/factory-conversations-card";
import { CONVERSATION_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useIsAuthed } from "#/hooks/query/use-is-authed";
import { useNavigation } from "#/context/navigation-context";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { I18nKey } from "#/i18n/declaration";

vi.mock("#/hooks/query/use-is-authed", () => ({
  useIsAuthed: vi.fn(),
}));

vi.mock("#/context/navigation-context", () => ({
  useNavigation: vi.fn(),
}));

const BACKEND: Backend = {
  id: "local-1",
  name: "Local",
  kind: "local",
  host: "localhost:3000",
  apiKey: "",
};

function makeConversation(
  overrides: Partial<AppConversation> = {},
): AppConversation {
  return {
    id: "conv-1",
    created_by_user_id: null,
    selected_repository: null,
    selected_branch: null,
    git_provider: null,
    title: "Daily triage",
    trigger: null,
    pr_number: [],
    llm_model: null,
    metrics: null,
    created_at: "2026-12-23T10:00:00Z",
    updated_at: "2026-12-23T10:05:00Z",
    execution_status: ExecutionStatus.RUNNING,
    sandbox_status: "RUNNING",
    conversation_url: null,
    session_api_key: null,
    sandbox_id: null,
    sub_conversation_ids: [],
    tags: { automationid: "auto-1" },
    ...overrides,
  };
}

function createQueryClient(pages: AppConversationPage[]) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const key = CONVERSATION_QUERY_KEYS.paginated(20, BACKEND.id, null);
  client.setQueryData<InfiniteData<AppConversationPage>>(key, {
    pages,
    pageParams: [undefined],
  });
  return { client, key };
}

function renderCard(
  client: QueryClient,
  {
    automationIds = ["auto-1"],
    size = "tall" as const,
  }: {
    automationIds?: string[];
    size?: "small" | "tall" | "large" | "full";
  } = {},
) {
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ActiveBackendProvider>
          <FactoryConversationsCard
            automationIds={automationIds}
            size={size}
            testId="factory-card-value-conversations"
          />
        </ActiveBackendProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

describe("FactoryConversationsCard", () => {
  beforeEach(() => {
    setRegisteredBackends([BACKEND]);
    setActiveSelection({ backendId: BACKEND.id });
    vi.mocked(useIsAuthed).mockReturnValue({ data: true } as ReturnType<
      typeof useIsAuthed
    >);
    vi.mocked(useNavigation).mockReturnValue({
      currentPath: "/factories/f-1/overview",
      navigate: vi.fn(),
    } as unknown as ReturnType<typeof useNavigation>);
  });

  afterEach(() => {
    __resetActiveStoreForTests();
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.clearAllMocks();
  });

  it("filters by automationid tag, orders most recently updated first, and links to /conversations/:id", () => {
    const older = makeConversation({
      id: "conv-old",
      title: "Older run",
      updated_at: "2026-12-23T09:00:00Z",
      execution_status: ExecutionStatus.FINISHED,
      tags: { automationid: "auto-1" },
    });
    const newer = makeConversation({
      id: "conv-new",
      title: "Newer run",
      updated_at: "2026-12-23T11:00:00Z",
      execution_status: ExecutionStatus.RUNNING,
      tags: { automationid: "auto-2" },
    });
    const unrelated = makeConversation({
      id: "conv-other",
      title: "Unrelated chat",
      updated_at: "2026-12-23T12:00:00Z",
      tags: { automationid: "other-auto" },
    });

    const { client } = createQueryClient([
      { items: [older, newer, unrelated], next_page_id: null },
    ]);
    renderCard(client, { automationIds: ["auto-1", "auto-2"], size: "tall" });

    const list = screen.getByTestId("factory-conversations-list");
    const rows = within(list).getAllByTestId("factory-conversation-row");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent("Newer run");
    expect(rows[1]).toHaveTextContent("Older run");
    expect(screen.queryByText("Unrelated chat")).not.toBeInTheDocument();

    expect(
      screen.getByTestId("factory-conversation-link-conv-new"),
    ).toHaveAttribute(
      "href",
      expect.stringContaining("/conversations/conv-new"),
    );
  });

  it("shows only the conversation count on small size", () => {
    const { client } = createQueryClient([
      {
        items: [
          makeConversation({ id: "c1", title: "Run 1" }),
          makeConversation({ id: "c2", title: "Run 2" }),
        ],
        next_page_id: null,
      },
    ]);
    renderCard(client, { size: "small" });

    expect(
      screen.getByTestId("factory-card-value-conversations"),
    ).toHaveTextContent("2");
    expect(
      screen.getByTestId("factory-conversations-card-count"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("factory-conversations-list"),
    ).not.toBeInTheDocument();
  });

  it("shows empty state when no conversations match", () => {
    const { client } = createQueryClient([{ items: [], next_page_id: null }]);
    renderCard(client, { automationIds: ["auto-1"], size: "large" });

    expect(screen.getByTestId("factory-conversations-empty")).toHaveTextContent(
      I18nKey.FACTORIES$CONVERSATIONS_EMPTY,
    );
  });

  it('updates rows immediately when a cache patch updates ["user","conversations"]', async () => {
    const { client, key } = createQueryClient([
      {
        items: [
          makeConversation({
            id: "conv-1",
            title: "Initial title",
            execution_status: ExecutionStatus.RUNNING,
          }),
        ],
        next_page_id: null,
      },
    ]);
    renderCard(client, { size: "tall" });
    expect(screen.getByText("Initial title")).toBeInTheDocument();

    act(() => {
      client.setQueryData<InfiniteData<AppConversationPage>>(key, (prev) => {
        if (!prev) return prev;
        return {
          ...prev,
          pages: prev.pages.map((page) => ({
            ...page,
            items: page.items.map((item) =>
              item.id === "conv-1"
                ? {
                    ...item,
                    title: "Retitled run",
                    execution_status: ExecutionStatus.PAUSED,
                  }
                : item,
            ),
          })),
        };
      });
    });

    expect(await screen.findByText("Retitled run")).toBeInTheDocument();
    expect(screen.queryByText("Initial title")).not.toBeInTheDocument();
  });

  it("deduplicates overlapping pages and excludes explicitly archived runs while keeping missing-sandbox runs", () => {
    const active = makeConversation({
      id: "conv-dup",
      title: "Duplicated active run",
      updated_at: "2026-12-23T11:00:00Z",
    });
    const missingSandbox = makeConversation({
      id: "conv-missing",
      title: "Finished enterprise run",
      sandbox_status: "MISSING",
      updated_at: "2026-12-23T10:00:00Z",
    });
    const explicitlyArchived = makeConversation({
      id: "conv-archived",
      title: "Archived by user",
      tags: { automationid: "auto-1", archived: "true" },
      updated_at: "2026-12-23T12:00:00Z",
    });

    const { client } = createQueryClient([
      { items: [active, explicitlyArchived], next_page_id: "p2" },
      { items: [active, missingSandbox], next_page_id: null },
    ]);
    renderCard(client, { size: "tall" });

    const rows = within(
      screen.getByTestId("factory-conversations-list"),
    ).getAllByTestId("factory-conversation-row");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent("Duplicated active run");
    expect(rows[1]).toHaveTextContent("Finished enterprise run");
    expect(screen.queryByText("Archived by user")).not.toBeInTheDocument();
  });

  it("shows an error state instead of 0 or empty copy when loading conversations fails", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "searchConversations",
    ).mockRejectedValue(new Error("500 Internal Server Error"));

    const client = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const { unmount } = renderCard(client, { size: "small" });

    expect(
      await screen.findByTestId("factory-conversations-error"),
    ).toHaveTextContent(I18nKey.FACTORIES$CONVERSATIONS_ERROR);
    expect(
      screen.getByTestId("factory-card-value-conversations"),
    ).toHaveTextContent("\u2014");

    unmount();

    const clientTall = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    renderCard(clientTall, { size: "tall" });

    expect(
      await screen.findByTestId("factory-conversations-error"),
    ).toHaveTextContent(I18nKey.FACTORIES$CONVERSATIONS_ERROR);
    expect(
      screen.queryByTestId("factory-conversations-empty"),
    ).not.toBeInTheDocument();
  });

  it("remeasures fitting rows when resized from small to tall", () => {
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}
        disconnect() {}
      },
    );
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(50);
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockReturnValue({
      height: 24,
    } as DOMRect);

    const { client } = createQueryClient([
      {
        items: [
          makeConversation({ id: "c1", title: "Run 1" }),
          makeConversation({ id: "c2", title: "Run 2" }),
          makeConversation({ id: "c3", title: "Run 3" }),
        ],
        next_page_id: null,
      },
    ]);

    const { rerender } = render(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <ActiveBackendProvider>
            <FactoryConversationsCard
              automationIds={["auto-1"]}
              size="small"
              testId="factory-card-value-conversations"
            />
          </ActiveBackendProvider>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    expect(
      screen.queryByTestId("factory-conversations-list"),
    ).not.toBeInTheDocument();

    rerender(
      <QueryClientProvider client={client}>
        <MemoryRouter>
          <ActiveBackendProvider>
            <FactoryConversationsCard
              automationIds={["auto-1"]}
              size="tall"
              testId="factory-card-value-conversations"
            />
          </ActiveBackendProvider>
        </MemoryRouter>
      </QueryClientProvider>,
    );

    const rows = within(
      screen.getByTestId("factory-conversations-list"),
    ).getAllByTestId("factory-conversation-row");
    expect(rows).toHaveLength(2);
  });

  it("updates relative timestamps when a poll returns unchanged data", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const baseTime = new Date("2026-12-23T10:05:29Z");
    vi.setSystemTime(baseTime);

    const conv = makeConversation({
      id: "conv-time",
      title: "Timed run",
      updated_at: "2026-12-23T10:05:00Z",
    });
    vi.spyOn(
      AgentServerConversationService,
      "searchConversations",
    ).mockResolvedValue({
      items: [conv],
      next_page_id: null,
    });

    const { client, key } = createQueryClient([
      { items: [conv], next_page_id: null },
    ]);
    renderCard(client, { size: "tall" });
    expect(screen.getByText("29s")).toBeInTheDocument();

    vi.setSystemTime(new Date(baseTime.getTime() + 60_000));
    await act(async () => {
      await client.refetchQueries({ queryKey: key });
    });

    expect(await screen.findByText("1m")).toBeInTheDocument();
  });
});
