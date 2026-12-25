import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes, useLocation } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { BACKEND_QUERY_PARAM } from "#/api/backend-registry/url-selection";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { ConversationsCard } from "#/components/features/factories/conversations-card";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { I18nKey } from "#/i18n/declaration";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import type { CardSize } from "#/types/factory-cards";
import { formatTimeDelta } from "#/utils/format-time-delta";

function makeConversation(
  overrides: Partial<AppConversation> & { id: string },
): AppConversation {
  return {
    created_by_user_id: null,
    selected_repository: "acme/frontend-app",
    selected_branch: "main",
    git_provider: "github",
    title: `Conversation ${overrides.id}`,
    trigger: null,
    pr_number: [],
    llm_model: null,
    metrics: null,
    created_at: "2026-12-23T10:00:00Z",
    updated_at: "2026-12-23T10:00:00Z",
    execution_status: ExecutionStatus.FINISHED,
    conversation_url: `http://localhost:3000/api/conversations/${overrides.id}`,
    session_api_key: null,
    sandbox_id: null,
    sub_conversation_ids: [],
    ...overrides,
  };
}

function LocationProbe() {
  const location = useLocation();
  return (
    <div data-testid="conversation-destination">
      {`${location.pathname}${location.search}`}
    </div>
  );
}

function renderCard(
  size: CardSize,
  conversations: AppConversation[],
  { isLoading = false }: { isLoading?: boolean } = {},
) {
  return render(
    <ActiveBackendProvider>
      <MemoryRouter basename="/canvas" initialEntries={["/canvas/factories"]}>
        <Routes>
          <Route
            path="/factories"
            element={
              <ConversationsCard
                conversations={conversations}
                size={size}
                isLoading={isLoading}
                testId="value"
              />
            }
          />
          <Route path="/conversations/:id" element={<LocationProbe />} />
        </Routes>
      </MemoryRouter>
    </ActiveBackendProvider>,
  );
}

function stubLayout(boxHeight: number, rowHeight = 28) {
  let observed: (() => void) | undefined;
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback: () => void) {
        observed = callback;
      }

      observe() {}

      disconnect() {}
    },
  );
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(
    boxHeight,
  );
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    function rect(this: Element) {
      return { height: this.tagName === "LI" ? rowHeight : 0 } as DOMRect;
    },
  );
  return () => observed;
}

const cloudBackend: Backend = {
  id: "prod",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-key",
  kind: "cloud",
};

afterEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
  __resetActiveStoreForTests();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ConversationsCard", () => {
  it("renders status dots, titles, and relative times ordered most recently updated first without sidebar actions or footers", () => {
    // Arrange
    const olderFinished = makeConversation({
      id: "conv-finished",
      title: "Finished run",
      execution_status: ExecutionStatus.FINISHED,
      updated_at: "2026-12-23T08:00:00Z",
    });
    const newestRunning = makeConversation({
      id: "conv-running",
      title: "Running triage",
      execution_status: ExecutionStatus.RUNNING,
      updated_at: "2026-12-23T10:59:00Z",
    });
    const middleError = makeConversation({
      id: "conv-error",
      title: "Errored run",
      execution_status: ExecutionStatus.ERROR,
      updated_at: "2026-12-23T09:30:00Z",
    });

    // Act
    renderCard("large", [olderFinished, newestRunning, middleError]);

    // Assert: ordered newest updated_at first
    const items = within(
      screen.getByTestId("conversations-card-list"),
    ).getAllByRole("listitem");
    expect(items).toHaveLength(3);

    expect(
      within(items[0]).getByTestId("conversation-card-title"),
    ).toHaveTextContent("Running triage");
    expect(
      within(items[0]).getByTestId("conversation-status-working"),
    ).toBeInTheDocument();
    expect(items[0]).toHaveTextContent(
      formatTimeDelta(newestRunning.updated_at),
    );

    expect(
      within(items[1]).getByTestId("conversation-card-title"),
    ).toHaveTextContent("Errored run");
    expect(
      within(items[1]).getByTestId("conversation-status-error"),
    ).toBeInTheDocument();

    expect(
      within(items[2]).getByTestId("conversation-card-title"),
    ).toHaveTextContent("Finished run");
    expect(
      within(items[2]).getByTestId("conversation-status-check"),
    ).toBeInTheDocument();

    // No pin, menu, or footer chrome from the sidebar card
    expect(screen.queryByTestId("conversation-card-hover-actions")).toBeNull();
    expect(
      screen.queryByTestId("conversation-card-selected-repository"),
    ).toBeNull();
  });

  it("shows only the conversation count on a small card", () => {
    // Arrange
    const items = [
      makeConversation({ id: "c-1" }),
      makeConversation({ id: "c-2" }),
      makeConversation({ id: "c-3" }),
    ];

    // Act
    renderCard("small", items);

    // Assert
    expect(screen.getByTestId("conversations-card-count")).toHaveTextContent(
      "3",
    );
    expect(screen.getByTestId("value")).toHaveTextContent("3");
    expect(screen.queryByTestId("conversations-card-list")).toBeNull();
    expect(screen.queryByTestId("conversations-card-empty")).toBeNull();
  });

  it("shows count 0 on a small card when there are no conversations", () => {
    // Act
    renderCard("small", []);

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("0");
    expect(screen.queryByTestId("conversations-card-empty")).toBeNull();
  });

  it.each<CardSize>(["tall", "large", "full"])(
    "shows the centered empty state on a %s card when no conversation matches",
    (size) => {
      // Act
      renderCard(size, []);

      // Assert
      const empty = screen.getByTestId("conversations-card-empty");
      expect(empty).toHaveTextContent(
        I18nKey.FACTORY_CARDS$CONVERSATIONS_EMPTY,
      );
      expect(empty.parentElement).toHaveClass(
        "items-center",
        "justify-center",
        "text-center",
      );
      expect(screen.queryByTestId("conversations-card-list")).toBeNull();
    },
  );

  it.each<CardSize>(["tall", "large", "full"])(
    "clips visible rows to those that fit on a %s card using the shared fit hook",
    (size) => {
      // Arrange: 90px box with 28px rows holds 3 rows out of 5.
      const getObserver = stubLayout(90, 28);
      const conversations = Array.from({ length: 5 }, (_, index) =>
        makeConversation({
          id: `c-${index + 1}`,
          updated_at: `2026-12-23T10:0${5 - index}:00Z`,
        }),
      );

      // Act
      renderCard(size, conversations);

      // Assert
      expect(getObserver()).toBeDefined();
      expect(
        within(screen.getByTestId("conversations-card-list")).getAllByRole(
          "listitem",
        ),
      ).toHaveLength(3);
    },
  );

  it("shows every row when the card has no layout to measure", () => {
    // Arrange
    const conversations = Array.from({ length: 5 }, (_, index) =>
      makeConversation({ id: `c-${index + 1}` }),
    );

    // Act
    renderCard("full", conversations);

    // Assert
    expect(
      within(screen.getByTestId("conversations-card-list")).getAllByRole(
        "listitem",
      ),
    ).toHaveLength(5);
  });

  it("shows a loading placeholder while loading", () => {
    // Act
    renderCard("large", [], { isLoading: true });

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("…");
    expect(screen.queryByTestId("conversations-card-empty")).toBeNull();
    expect(screen.queryByTestId("conversations-card-list")).toBeNull();
  });

  it("navigates to /conversations/:id when a row is clicked and pins active cloud backend scope", async () => {
    // Arrange
    const user = userEvent.setup();
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-3" });
    const conv = makeConversation({
      id: "abc123",
      title: "Review PR #42",
    });

    // Act
    renderCard("large", [conv]);
    const link = screen.getByRole("link", { name: /Review PR #42/ });

    // Assert link href pins active backend & org
    expect(link).toHaveAttribute(
      "href",
      `/canvas/conversations/abc123?${BACKEND_QUERY_PARAM}=prod&org=org-3`,
    );

    // Act: click navigates to /conversations/:id
    await user.click(link);

    // Assert
    expect(screen.getByTestId("conversation-destination")).toHaveTextContent(
      `/conversations/abc123?${BACKEND_QUERY_PARAM}=prod&org=org-3`,
    );
  });

  it("falls back to untitled and shows archived presentation for archived rows", () => {
    // Arrange
    const archived = makeConversation({
      id: "archived-1",
      title: "",
      execution_status: ExecutionStatus.FINISHED,
      tags: { archived: "true" },
    });

    // Act
    renderCard("large", [archived]);

    // Assert
    const title = screen.getByTestId("conversation-card-title");
    expect(title).toHaveTextContent(I18nKey.CONVERSATION$UNTITLED);
    expect(title).toHaveClass("opacity-60");
    expect(
      screen.getByTestId("conversation-status-archived"),
    ).toBeInTheDocument();
  });
});
