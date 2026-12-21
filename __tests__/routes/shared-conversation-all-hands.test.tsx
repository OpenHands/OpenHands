import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  HttpError,
  type SharedConversation as SharedConversationData,
} from "@openhands/typescript-client";

import SharedConversation from "#/routes/shared-conversation";
import { I18nKey } from "#/i18n/declaration";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  getCloudSharedConversation,
  searchCloudSharedEvents,
} from "#/api/cloud/shared-conversation-service.api";
import { getCloudOrganizationMember } from "#/api/cloud/organization-service.api";
import {
  getAllHandsAuditLog,
  sendAllHandsHeartbeat,
  sendAllHandsMessage,
  type AllHandsMessage,
  type AllHandsState,
} from "#/api/cloud/all-hands-service.api";
import { ALL_HANDS_HEARTBEAT_INTERVAL_MS } from "#/hooks/query/use-all-hands";
import type { MessageEvent } from "#/types/agent-server/core";

// The cloud services the shared page depends on. The page, its hooks and the
// message list are real.
vi.mock("#/api/cloud/shared-conversation-service.api", () => ({
  getCloudSharedConversation: vi.fn(),
  searchCloudSharedEvents: vi.fn(),
}));
vi.mock("#/api/cloud/all-hands-service.api", () => ({
  sendAllHandsHeartbeat: vi.fn(),
  sendAllHandsMessage: vi.fn(),
  getAllHandsAuditLog: vi.fn(),
}));
vi.mock("#/api/cloud/organization-service.api", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/api/cloud/organization-service.api")
  >()),
  getCloudOrganizationMember: vi.fn(),
}));

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-key",
  kind: "cloud",
};
const CONVERSATION_ID = "conv-automation-1";

const sharedConversation: SharedConversationData = {
  id: CONVERSATION_ID,
  created_by_user_id: "service-account-1",
  selected_repository: "OpenHands/agent-canvas",
  selected_branch: "main",
  git_provider: "github",
  title: "Nightly triage",
  pr_number: [],
  llm_model: "openhands/claude-haiku-4-5-20251001",
  metrics: null,
  parent_conversation_id: null,
  sub_conversation_ids: [],
  created_at: "2026-11-24T12:00:00.000Z",
  updated_at: "2026-11-24T12:30:00.000Z",
};

const userMessage = (id: string, text: string): MessageEvent =>
  ({
    id,
    timestamp: "2026-11-24T12:00:00.000Z",
    source: "user",
    llm_message: { role: "user", content: [{ type: "text", text }] },
    activated_skills: [],
    extended_content: [],
  }) as MessageEvent;

const followUp = (
  overrides: Partial<AllHandsMessage> = {},
): AllHandsMessage => ({
  id: "message-1",
  user_id: "user-1",
  email: "dev@example.com",
  status: "queued",
  content: "Open a PR for finding 2",
  created_at: "2026-11-24T12:31:00.000Z",
  started_at: null,
  event_id: null,
  ...overrides,
});

/** What the heartbeat answers for a conversation with All Hands Mode on. */
const allHandsState = (
  overrides: Partial<AllHandsState> = {},
): AllHandsState => ({
  enabled: true,
  can_send: true,
  blocked_reason: null,
  can_view_audit: false,
  viewers: [],
  messages: [],
  ...overrides,
});

function renderSharedConversation() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <MemoryRouter initialEntries={[`/shared/conversations/${CONVERSATION_ID}`]}>
      <QueryClientProvider client={queryClient}>
        <ActiveBackendProvider>
          <Routes>
            <Route
              path="/shared/conversations/:conversationId"
              element={<SharedConversation />}
            />
          </Routes>
        </ActiveBackendProvider>
      </QueryClientProvider>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  vi.mocked(getCloudSharedConversation).mockResolvedValue(sharedConversation);
  vi.mocked(searchCloudSharedEvents).mockResolvedValue({
    items: [userMessage("event-prompt", "Triage the new issues")],
    next_page_id: null,
  });
  vi.mocked(getCloudOrganizationMember).mockRejectedValue(
    new Error("no member"),
  );
  vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(allHandsState());
});

afterEach(() => {
  vi.resetAllMocks();
  window.localStorage.clear();
  __resetActiveStoreForTests();
});

describe("shared conversation — All Hands Mode", () => {
  it("queues a follow-up a member sends and shows it as queued", async () => {
    // Arrange
    const queued = followUp();
    vi.mocked(sendAllHandsMessage).mockImplementation(async () => {
      vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
        allHandsState({ messages: [queued] }),
      );
      return queued;
    });
    const user = userEvent.setup();
    renderSharedConversation();

    // Act
    await user.type(
      await screen.findByTestId("all-hands-message-input"),
      "Open a PR for finding 2",
    );
    await user.click(screen.getByTestId("submit-button"));

    // Assert
    expect(sendAllHandsMessage).toHaveBeenCalledWith(
      CONVERSATION_ID,
      "Open a PR for finding 2",
    );
    const pending = await screen.findByTestId("all-hands-pending-message");
    expect(pending).toHaveTextContent("Open a PR for finding 2");
    expect(pending).toHaveTextContent("dev@example.com");
    expect(pending).toHaveTextContent(I18nKey.ALL_HANDS$QUEUED);
    expect(screen.getByTestId("all-hands-message-input")).toHaveValue("");
  });

  it("keeps the text in the composer when the follow-up cannot be sent", async () => {
    // Arrange
    vi.mocked(sendAllHandsMessage).mockRejectedValue(new Error("unavailable"));
    const user = userEvent.setup();
    renderSharedConversation();
    const input = await screen.findByTestId("all-hands-message-input");

    // Act
    await user.type(input, "Open a PR for finding 2");
    await user.click(screen.getByTestId("submit-button"));

    // Assert
    await waitFor(() => expect(sendAllHandsMessage).toHaveBeenCalled());
    expect(input).toHaveValue("Open a PR for finding 2");
  });

  it("shows who sent each user message, and the automation for the rest", async () => {
    // Arrange
    vi.mocked(searchCloudSharedEvents).mockResolvedValue({
      items: [
        userMessage("event-prompt", "Triage the new issues"),
        userMessage("event-1", "Open a PR for finding 2"),
      ],
      next_page_id: null,
    });
    vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
      allHandsState({
        messages: [
          followUp({ status: "started", content: null, event_id: "event-1" }),
        ],
      }),
    );

    // Act
    renderSharedConversation();

    // Assert
    await waitFor(() =>
      expect(
        screen.getAllByTestId("all-hands-author").map((el) => el.textContent),
      ).toEqual([I18nKey.WORKLOGS$AUTHOR_AUTOMATION, "dev@example.com"]),
    );
    // Shown in the conversation now, so no longer among the pending ones.
    expect(
      screen.queryByTestId("all-hands-pending-message"),
    ).not.toBeInTheDocument();
  });

  it("shows a follow-up once, under its sender, as soon as its event arrives", async () => {
    // Arrange
    vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
      allHandsState({ messages: [followUp()] }),
    );
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      renderSharedConversation();
      await screen.findByTestId("all-hands-pending-message");
      // The message starts between two heartbeats.
      vi.mocked(searchCloudSharedEvents).mockResolvedValue({
        items: [
          userMessage("event-prompt", "Triage the new issues"),
          userMessage("event-1", "Open a PR for finding 2"),
        ],
        next_page_id: null,
      });
      vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
        allHandsState({
          messages: [
            followUp({ status: "started", content: null, event_id: "event-1" }),
          ],
        }),
      );

      // Act: the events are refreshed, well before the next heartbeat is due.
      await vi.advanceTimersByTimeAsync(5_000);

      // Assert
      await waitFor(() =>
        expect(
          screen.getAllByTestId("all-hands-author").map((el) => el.textContent),
        ).toEqual([I18nKey.WORKLOGS$AUTHOR_AUTOMATION, "dev@example.com"]),
      );
      expect(
        screen.queryByTestId("all-hands-pending-message"),
      ).not.toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it("lists everyone who has the conversation open", async () => {
    // Arrange
    vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
      allHandsState({
        viewers: [
          { user_id: "user-1", email: "dev@example.com" },
          { user_id: "user-2", email: "lead@example.com" },
        ],
      }),
    );

    // Act
    renderSharedConversation();

    // Assert
    expect(await screen.findByTestId("all-hands-viewers")).toHaveTextContent(
      "dev@example.com, lead@example.com",
    );
  });

  it("keeps the heartbeat going after a server error", async () => {
    // Arrange
    vi.mocked(sendAllHandsHeartbeat)
      .mockResolvedValueOnce(allHandsState())
      .mockRejectedValueOnce(new HttpError(502, "Bad Gateway"));
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      renderSharedConversation();
      await screen.findByTestId("all-hands-composer");

      // Act: the second heartbeat fails, and a third one is due.
      await vi.advanceTimersByTimeAsync(2 * ALL_HANDS_HEARTBEAT_INTERVAL_MS);

      // Assert
      await waitFor(() =>
        expect(sendAllHandsHeartbeat).toHaveBeenCalledTimes(3),
      );
    } finally {
      vi.useRealTimers();
    }
  });

  it("stops the heartbeat for a conversation members cannot follow up on", async () => {
    // Arrange
    vi.mocked(sendAllHandsHeartbeat).mockRejectedValue(
      new HttpError(404, "Not Found"),
    );
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      renderSharedConversation();
      await screen.findByText("Triage the new issues");
      await waitFor(() => expect(sendAllHandsHeartbeat).toHaveBeenCalled());

      // Act
      await vi.advanceTimersByTimeAsync(2 * ALL_HANDS_HEARTBEAT_INTERVAL_MS);

      // Assert
      expect(sendAllHandsHeartbeat).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });

  it.each([
    ["run_active", I18nKey.ALL_HANDS$BLOCKED_RUN_ACTIVE],
    ["archived", I18nKey.ALL_HANDS$BLOCKED_ARCHIVED],
  ] as const)(
    "says why a follow-up cannot be sent yet (%s)",
    async (blockedReason, explanation) => {
      // Arrange
      vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
        allHandsState({ can_send: false, blocked_reason: blockedReason }),
      );

      // Act
      renderSharedConversation();

      // Assert
      expect(await screen.findByTestId("all-hands-blocked")).toHaveTextContent(
        explanation,
      );
      expect(screen.getByTestId("all-hands-message-input")).toBeDisabled();
    },
  );

  it.each([
    [
      "All Hands Mode is off",
      () =>
        vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
          allHandsState({
            enabled: false,
            can_send: false,
            blocked_reason: "disabled",
          }),
        ),
    ],
    [
      "the conversation is not one members can follow up on",
      () =>
        vi
          .mocked(sendAllHandsHeartbeat)
          .mockRejectedValue(new Error("Conversation not found")),
    ],
  ])("stays read-only when %s", async (_reason, arrange) => {
    // Arrange
    arrange();

    // Act
    renderSharedConversation();

    // Assert
    await screen.findByText("Triage the new issues");
    await waitFor(() => expect(sendAllHandsHeartbeat).toHaveBeenCalled());
    expect(screen.queryByTestId("all-hands-composer")).not.toBeInTheDocument();
    expect(screen.queryByTestId("all-hands-author")).not.toBeInTheDocument();
  });

  it("shows an admin the audit log", async () => {
    // Arrange
    vi.mocked(sendAllHandsHeartbeat).mockResolvedValue(
      allHandsState({ can_view_audit: true }),
    );
    vi.mocked(getAllHandsAuditLog).mockResolvedValue({
      items: [
        {
          id: 1,
          type: "opened",
          user_id: "user-2",
          email: "lead@example.com",
          message_id: null,
          event_id: null,
          created_at: "2026-11-24T12:30:00.000Z",
        },
        {
          id: 2,
          type: "message_started",
          user_id: "user-1",
          email: "dev@example.com",
          message_id: "message-1",
          event_id: "event-1",
          created_at: "2026-11-24T12:31:00.000Z",
        },
      ],
      next_page_id: null,
    });
    const user = userEvent.setup();
    renderSharedConversation();

    // Act
    await user.click(await screen.findByTestId("all-hands-audit-toggle"));

    // Assert
    const [opened, started] = await screen.findAllByTestId(
      "all-hands-audit-event",
    );
    expect(opened).toHaveTextContent(I18nKey.ALL_HANDS$AUDIT_OPENED);
    expect(opened).toHaveTextContent("lead@example.com");
    expect(started).toHaveTextContent(I18nKey.ALL_HANDS$AUDIT_MESSAGE_STARTED);
    expect(within(started).getByText("event-1")).toBeInTheDocument();
  });

  it("offers a member no audit log", async () => {
    // Arrange / Act
    renderSharedConversation();

    // Assert
    await screen.findByTestId("all-hands-composer");
    expect(
      screen.queryByTestId("all-hands-audit-toggle"),
    ).not.toBeInTheDocument();
  });
});
