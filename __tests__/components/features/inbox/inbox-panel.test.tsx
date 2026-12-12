import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { HttpError } from "@openhands/typescript-client";
import { SidebarConversationList } from "#/components/features/sidebar/sidebar-conversation-list";
import { NavigationProvider } from "#/context/navigation-context";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import {
  InboxService,
  type InboxConversation,
  type InboxGroup,
  type InboxPage,
} from "#/api/inbox-service/inbox-service.api";

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({ data: undefined }),
}));
vi.mock("#/components/features/conversation-panel/conversation-panel", () => ({
  ConversationPanel: () => <div data-testid="conversation-panel" />,
}));
vi.mock(
  "#/components/features/conversation-panel/conversation-panel-new-thread-picker",
  () => ({ ConversationPanelNewThreadPicker: () => null }),
);

const NOW = new Date().toISOString();

const item = (
  n: number,
  fields: Partial<InboxConversation> = {},
): InboxConversation => ({
  conversation_id: `${n}`.padStart(32, "0"),
  title: `Conversation ${n}`,
  execution_status: "finished",
  attention: "idle",
  ask: null,
  resolved: null,
  resolve_note: null,
  project_id: null,
  parent_conversation_id: null,
  tags: {},
  created_at: NOW,
  updated_at: NOW,
  ...fields,
});

const ASKING = item(1, {
  title: "Pick a logo",
  attention: "asking",
  ask: "Should the logo be red or blue?",
});
const APPROVAL = item(2, {
  title: "Delete old branches",
  execution_status: "waiting_for_confirmation",
  attention: "needs_you",
});
const RUNNING = item(3, {
  title: "Run the tests",
  execution_status: "running",
  attention: "working",
});
const IDLE = Array.from({ length: 21 }, (_, i) => item(10 + i));
const RESOLVED = item(5, {
  title: "What is 2+2",
  attention: "resolved",
  resolved: "auto",
  resolve_note: "1.00 nothing",
});

const GROUPS: Record<InboxGroup, InboxConversation[]> = {
  needs_you: [ASKING, APPROVAL],
  working: [RUNNING],
  idle: IDLE,
  resolved: [RESOLVED],
};
const COUNTS = {
  needs_you: 2,
  working: 1,
  idle: IDLE.length,
  resolved: 1,
};

function mockInbox(inboxOn = true) {
  vi.spyOn(
    experimentalFeaturesService,
    "listExperimentalFeatures",
  ).mockResolvedValue([
    { key: "inbox", label: "Inbox", description: "", enabled: inboxOn },
  ] as Awaited<
    ReturnType<typeof experimentalFeaturesService.listExperimentalFeatures>
  >);
  vi.spyOn(InboxService, "getInbox").mockImplementation(
    async (_backend, { group, pageId } = {}): Promise<InboxPage> => {
      if (!group)
        return { counts: COUNTS, group: null, items: [], next_page_id: null };
      const all = GROUPS[group];
      const start = pageId
        ? all.findIndex((c) => c.conversation_id === pageId)
        : 0;
      return {
        counts: COUNTS,
        group,
        items: all.slice(start, start + 20),
        next_page_id: all[start + 20]?.conversation_id ?? null,
      };
    },
  );
  vi.spyOn(InboxService, "resolveConversation").mockResolvedValue();
  vi.spyOn(InboxService, "reopenConversation").mockResolvedValue();
}

function renderSidebar(conversationId: string | null = null) {
  const path = conversationId ? `/conversations/${conversationId}` : "/";
  return render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <MemoryRouter initialEntries={[path]}>
        <NavigationProvider
          value={{
            currentPath: path,
            conversationId,
            isNavigating: false,
            navigate: () => {},
          }}
        >
          <SidebarConversationList collapsed={false} />
        </NavigationProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const group = (id: InboxGroup) => screen.findByTestId(`inbox-group-${id}`);

describe("Sidebar inbox", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    localStorage.clear();
    mockInbox();
  });

  it("keeps the ordinary list while the inbox is off", async () => {
    mockInbox(false);
    renderSidebar();
    expect(await screen.findByTestId("conversation-panel")).toBeInTheDocument();
    expect(screen.queryByTestId("inbox-panel")).toBeNull();
  });

  it("groups every conversation by what it needs, with counts, Resolved folded", async () => {
    renderSidebar();
    const needsYou = await group("needs_you");
    await waitFor(() =>
      expect(
        within(needsYou).getAllByTestId("inbox-conversation"),
      ).toHaveLength(2),
    );
    expect(
      within(needsYou).getByTestId("inbox-group-needs_you-toggle"),
    ).toHaveTextContent("PROJECTS$GROUP_NEEDS_YOU · 2");
    expect(
      within(needsYou).getAllByTestId("inbox-conversation-status")[0],
    ).toHaveTextContent("PROJECTS$ASKS Should the logo be red or blue?");
    expect(
      within(needsYou).getAllByTestId("inbox-conversation-status")[1],
    ).toHaveTextContent("PROJECTS$STATE_WAITING_APPROVAL");
    // A question is the user's to settle; an approval is not, until answered.
    const [question, approval] =
      within(needsYou).getAllByTestId("inbox-conversation");
    expect(within(question).getByTestId("inbox-resolve")).toBeInTheDocument();
    expect(within(approval).queryByTestId("inbox-resolve")).toBeNull();

    const resolved = await group("resolved");
    expect(
      within(resolved).getByTestId("inbox-group-resolved-toggle"),
    ).toHaveAttribute("aria-expanded", "false");
    expect(within(resolved).queryByTestId("inbox-conversation")).toBeNull();
    expect(InboxService.getInbox).not.toHaveBeenCalledWith(
      expect.anything(),
      expect.objectContaining({ group: "resolved" }),
    );

    await userEvent.click(
      within(resolved).getByTestId("inbox-group-resolved-toggle"),
    );
    expect(
      await within(resolved).findByTestId("inbox-conversation"),
    ).toHaveTextContent("What is 2+2");
  });

  it("loads a group's next page on Load more", async () => {
    renderSidebar();
    const idle = await group("idle");
    await waitFor(() =>
      expect(within(idle).getAllByTestId("inbox-conversation")).toHaveLength(
        20,
      ),
    );
    await userEvent.click(
      within(idle).getByTestId("inbox-group-idle-load-more"),
    );
    await waitFor(() =>
      expect(within(idle).getAllByTestId("inbox-conversation")).toHaveLength(
        21,
      ),
    );
    expect(within(idle).queryByTestId("inbox-group-idle-load-more")).toBeNull();
  });

  it("resolves an idle conversation, reopens a resolved one, and offers neither while it works", async () => {
    renderSidebar();
    const idle = await group("idle");
    const first = (await within(idle).findAllByTestId("inbox-conversation"))[0];
    await userEvent.click(within(first).getByTestId("inbox-resolve"));
    expect(InboxService.resolveConversation).toHaveBeenCalledWith(
      expect.objectContaining({ kind: "local" }),
      IDLE[0].conversation_id,
    );

    const working = await group("working");
    const running = await within(working).findByTestId("inbox-conversation");
    expect(within(running).queryByTestId("inbox-resolve")).toBeNull();

    const resolved = await group("resolved");
    await userEvent.click(
      within(resolved).getByTestId("inbox-group-resolved-toggle"),
    );
    await userEvent.click(await within(resolved).findByTestId("inbox-reopen"));
    expect(InboxService.reopenConversation).toHaveBeenCalledWith(
      expect.objectContaining({ kind: "local" }),
      RESOLVED.conversation_id,
    );
  });

  it("keeps a group open or folded as the user left it", async () => {
    const { unmount } = renderSidebar();
    await userEvent.click(
      within(await group("resolved")).getByTestId(
        "inbox-group-resolved-toggle",
      ),
    );
    await userEvent.click(
      within(await group("idle")).getByTestId("inbox-group-idle-toggle"),
    );
    unmount();

    renderSidebar();
    expect(
      within(await group("resolved")).getByTestId(
        "inbox-group-resolved-toggle",
      ),
    ).toHaveAttribute("aria-expanded", "true");
    expect(
      within(await group("idle")).getByTestId("inbox-group-idle-toggle"),
    ).toHaveAttribute("aria-expanded", "false");
  });

  it("goes back to the ordinary list when the inbox was turned off elsewhere", async () => {
    // Another tab turned the inbox off: this tab still has it on, and the
    // server now answers 404 and lists the switch off.
    const features = vi.mocked(
      experimentalFeaturesService.listExperimentalFeatures,
    );
    const on = await features({} as never);
    features.mockReset();
    features
      .mockResolvedValueOnce(on)
      .mockResolvedValue(on.map((f) => ({ ...f, enabled: false })));
    vi.mocked(InboxService.getInbox).mockRejectedValue(
      new HttpError(404, "Not Found"),
    );

    renderSidebar();

    expect(await screen.findByTestId("conversation-panel")).toBeInTheDocument();
    expect(screen.queryByTestId("inbox-panel")).toBeNull();
  });

  it("says when a group fails to load, and retries", async () => {
    const getInbox = vi.mocked(InboxService.getInbox);
    const answer = getInbox.getMockImplementation()!;
    let failIdle = true;
    getInbox.mockImplementation(async (backend, query = {}) => {
      if (query.group === "idle" && failIdle)
        throw new HttpError(503, "Service Unavailable");
      return answer(backend, query);
    });
    renderSidebar();
    const idle = await group("idle");
    expect(
      await within(idle).findByTestId("inbox-group-idle-error"),
    ).toHaveTextContent("INBOX$LOAD_FAILED");

    failIdle = false;
    await userEvent.click(within(idle).getByTestId("inbox-group-idle-retry"));

    await waitFor(() =>
      expect(within(idle).getAllByTestId("inbox-conversation")).toHaveLength(
        20,
      ),
    );
    expect(within(idle).queryByTestId("inbox-group-idle-error")).toBeNull();
  });

  it("marks the open conversation", async () => {
    renderSidebar(RUNNING.conversation_id);
    const working = await group("working");
    const row = await within(working).findByTestId("inbox-conversation");
    expect(within(row).getByRole("link")).toHaveAttribute(
      "aria-current",
      "page",
    );
  });
});
