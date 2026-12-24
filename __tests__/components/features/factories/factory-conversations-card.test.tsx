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
});
