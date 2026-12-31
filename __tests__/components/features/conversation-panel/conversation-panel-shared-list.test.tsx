import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  setupConversationPanelTest,
  cloudBackend,
  createMockConversation,
  renderConversationPanel,
} from "./conversation-panel-test-utils";
import { ConversationPanel } from "#/components/features/conversation-panel/conversation-panel";
import { NavigationProvider } from "#/context/navigation-context";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import {
  getCloudOrganizationMe,
  getCloudOrganizationMember,
  getCloudOrganizations,
} from "#/api/cloud/organization-service.api";
import { updateCloudConversationPublicFlag } from "#/api/cloud/conversation-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { searchCloudSharedConversations } from "#/api/cloud/shared-conversation-service.api";
import { useConversationPanelPreferencesStore } from "#/stores/conversation-panel-preferences-store";

vi.mock("#/api/cloud/organization-service.api", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  getCloudOrganizationMe: vi.fn(),
  getCloudOrganizationMember: vi.fn(),
  getCloudOrganizations: vi.fn(),
}));
vi.mock("#/api/cloud/conversation-service.api", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  updateCloudConversationPublicFlag: vi.fn(),
}));
vi.mock(
  "#/api/cloud/shared-conversation-service.api",
  async (importOriginal) => ({
    ...(await importOriginal<object>()),
    searchCloudSharedConversations: vi.fn(),
  }),
);

const TEAM_ORG_ID = "org-team";

const sharedConversation = (id: string, title: string) => ({
  id,
  title,
  created_by_user_id: "teammate",
  selected_repository: null,
  selected_branch: null,
  git_provider: null,
  pr_number: [],
  llm_model: null,
  metrics: null,
  parent_conversation_id: null,
  sub_conversation_ids: [],
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
});

const teamOrg = (overrides = {}) => ({
  items: [{ id: TEAM_ORG_ID, name: "Team", is_personal: false, ...overrides }],
  currentOrgId: TEAM_ORG_ID,
});

const DAY_MS = 24 * 60 * 60 * 1000;

// The caller is a member of the team org: their user id is not the org id.
// Every member of the org resolves to an email at acme.com.
const signInAsTeamOrgMember = () => {
  vi.mocked(getCloudOrganizationMe).mockResolvedValue({
    orgId: TEAM_ORG_ID,
    userId: "user-1",
    role: "member",
    permissions: null,
  });
  vi.mocked(getCloudOrganizations).mockResolvedValue(teamOrg());
  vi.mocked(getCloudOrganizationMember).mockImplementation(
    async (orgId, userId) => ({
      org_id: orgId,
      user_id: userId,
      email: `${userId}@acme.com`,
    }),
  );
};

const renderCloudPanel = (orgId: string) => {
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id, orgId });
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <NavigationProvider
          value={{
            currentPath: "/conversations",
            conversationId: null,
            navigate: vi.fn(),
            isNavigating: false,
          }}
        >
          <ConversationPanel />
        </NavigationProvider>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
};

const selectSharedList = async (user: ReturnType<typeof userEvent.setup>) =>
  user.click(
    await screen.findByTestId("conversation-list-scope-option-shared"),
  );

describe("ConversationPanel shared list", () => {
  setupConversationPanelTest();

  // The shared setup leaves the layout as the previous test set it.
  beforeEach(() => {
    useConversationPanelPreferencesStore.setState({
      organizeMode: "chronological",
      groupBy: "location",
      conversationSort: "updated",
      threadScope: "all",
    });
  });

  it("lists the conversations shared with a team org when Shared is selected", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    const row = await screen.findByRole("link", { name: /Teammate handoff/ });
    expect(row).toHaveAttribute(
      "href",
      expect.stringContaining("/conversations/shared-1"),
    );
  });

  it("loads the next page of shared conversations on request", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockImplementation(
      async ({ pageId }) =>
        pageId === "20"
          ? {
              items: [sharedConversation("shared-2", "Older handoff")],
              next_page_id: null,
            }
          : {
              items: [sharedConversation("shared-1", "Teammate handoff")],
              next_page_id: "20",
            },
    );
    renderCloudPanel(TEAM_ORG_ID);
    await selectSharedList(user);

    // Act
    await user.click(
      await screen.findByTestId("load-more-shared-conversations"),
    );

    // Assert
    expect(await screen.findByText("Older handoff")).toBeInTheDocument();
    expect(screen.getByText("Teammate handoff")).toBeInTheDocument();
  });

  it("shows a conversation once when it comes back on the next page", async () => {
    // Arrange — the conversation moved down the list between the two loads.
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockImplementation(
      async ({ pageId }) =>
        pageId === "20"
          ? {
              items: [
                sharedConversation("shared-1", "Teammate handoff"),
                sharedConversation("shared-2", "Older handoff"),
              ],
              next_page_id: null,
            }
          : {
              items: [sharedConversation("shared-1", "Teammate handoff")],
              next_page_id: "20",
            },
    );
    renderCloudPanel(TEAM_ORG_ID);
    await selectSharedList(user);

    // Act
    await user.click(
      await screen.findByTestId("load-more-shared-conversations"),
    );

    // Assert
    await screen.findByText("Older handoff");
    expect(
      screen.getAllByRole("link", { name: /Teammate handoff/ }),
    ).toHaveLength(1);
  });

  it("lets the creator stop sharing their conversation from its menu", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations)
      .mockResolvedValueOnce({
        items: [
          {
            ...sharedConversation("shared-1", "My handoff"),
            created_by_user_id: "user-1",
          },
        ],
        next_page_id: null,
      })
      .mockResolvedValue({ items: [], next_page_id: null });
    vi.mocked(updateCloudConversationPublicFlag).mockResolvedValue(
      createMockConversation({ id: "shared-1", public: false }),
    );
    renderCloudPanel(TEAM_ORG_ID);
    await selectSharedList(user);
    const row = await screen.findByRole("link", { name: /My handoff/ });

    // Act
    await user.click(within(row).getByTestId("ellipsis-button"));
    await user.click(await screen.findByTestId("toggle-shared-button"));

    // Assert
    expect(updateCloudConversationPublicFlag).toHaveBeenCalledWith(
      "shared-1",
      false,
    );
    await waitFor(() =>
      expect(screen.queryByText("My handoff")).not.toBeInTheDocument(),
    );
  });

  it("does not offer a menu on a conversation a teammate shared", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    const row = await screen.findByRole("link", { name: /Teammate handoff/ });
    expect(
      within(row).queryByTestId("ellipsis-button"),
    ).not.toBeInTheDocument();
  });

  it("lets a member share their conversation with the org from the Private list", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(updateCloudConversationPublicFlag).mockResolvedValue(
      createMockConversation({ id: "1", public: true }),
    );
    renderCloudPanel(TEAM_ORG_ID);
    const row = await screen.findByRole("link", { name: /Conversation 1/ });

    // Act
    await user.click(within(row).getByTestId("ellipsis-button"));
    await user.click(await screen.findByTestId("toggle-shared-button"));

    // Assert
    expect(updateCloudConversationPublicFlag).toHaveBeenCalledWith("1", true);
  });

  it("lets a member stop sharing their conversation from the Private list", async () => {
    // Arrange — the member's own listing says the conversation is shared.
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.spyOn(
      AgentServerConversationService,
      "searchConversations",
    ).mockResolvedValue({
      items: [
        createMockConversation({
          id: "1",
          title: "Conversation 1",
          public: true,
        }),
      ],
      next_page_id: null,
    });
    vi.mocked(updateCloudConversationPublicFlag).mockResolvedValue(
      createMockConversation({ id: "1", public: false }),
    );
    renderCloudPanel(TEAM_ORG_ID);
    const row = await screen.findByRole("link", { name: /Conversation 1/ });

    // Act
    await user.click(within(row).getByTestId("ellipsis-button"));
    await user.click(await screen.findByTestId("toggle-shared-button"));

    // Assert
    expect(updateCloudConversationPublicFlag).toHaveBeenCalledWith("1", false);
  });

  it("offers sharing from the Private list when an Org Admin turned discovery off", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(getCloudOrganizations).mockResolvedValue(
      teamOrg({ enable_shared_conversation_discovery: false }),
    );
    renderCloudPanel(TEAM_ORG_ID);
    const row = await screen.findByRole("link", { name: /Conversation 1/ });

    // Act
    await user.click(within(row).getByTestId("ellipsis-button"));

    // Assert
    expect(
      await screen.findByTestId("toggle-shared-button"),
    ).toBeInTheDocument();
  });

  it("does not offer sharing from the Private list in a personal workspace", async () => {
    // Arrange — a personal workspace is the org whose id is the user's id.
    const user = userEvent.setup();
    vi.mocked(getCloudOrganizationMe).mockResolvedValue({
      orgId: "org-personal",
      userId: "org-personal",
      role: "owner",
      permissions: null,
    });
    renderCloudPanel("org-personal");
    const row = await screen.findByRole("link", { name: /Conversation 1/ });
    await waitFor(() => expect(getCloudOrganizationMe).toHaveBeenCalled());

    // Act
    await user.click(within(row).getByTestId("ellipsis-button"));

    // Assert
    await screen.findByTestId("delete-button");
    expect(
      screen.queryByTestId("toggle-shared-button"),
    ).not.toBeInTheDocument();
  });

  it("says no conversations were found when nothing is shared with the org", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    expect(
      await screen.findByTestId("shared-conversation-list-empty-state"),
    ).toBeInTheDocument();
  });

  it("names the creator of a shared conversation under its title", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    const row = await screen.findByRole("link", { name: /Teammate handoff/ });
    expect(
      await within(row).findByText("teammate@acme.com"),
    ).toBeInTheDocument();
  });

  it("shows the creator's id when the member can no longer be looked up", async () => {
    // Arrange — the creator left the org, so the lookup answers 404.
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(getCloudOrganizationMember).mockRejectedValue(
      new Error("Member not found in this organization"),
    );
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    const row = await screen.findByRole("link", { name: /Teammate handoff/ });
    expect(await within(row).findByText("teammate")).toBeInTheDocument();
  });

  it("offers the View menu without Delete all while Shared is selected", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);
    await selectSharedList(user);
    await screen.findByText("Teammate handoff");

    // Act
    await user.click(screen.getByTestId("conversation-layouts-toggle"));

    // Assert
    expect(
      screen.getByTestId("layout-preset-recent-activity"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("delete-all-conversations"),
    ).not.toBeInTheDocument();
  });

  it("narrows the shared list to a tag chosen in the View menu", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        {
          ...sharedConversation("shared-1", "API handoff"),
          tags: { team: "core" },
        },
        {
          ...sharedConversation("shared-2", "Web handoff"),
          tags: { team: "web" },
        },
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);
    await selectSharedList(user);
    await screen.findByText("Web handoff");

    // Act
    await user.click(screen.getByTestId("conversation-layouts-toggle"));
    await user.click(screen.getByTestId("tag-filters-section"));
    await user.click(screen.getByTestId("tag-facet-row-team=core"));

    // Assert
    await waitFor(() =>
      expect(screen.queryByText("Web handoff")).not.toBeInTheDocument(),
    );
    expect(screen.getByText("API handoff")).toBeInTheDocument();
  });

  it("lets the user clear a tag filter from above the shared list", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({
      selectedTagFacets: ["team=core"],
    });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        {
          ...sharedConversation("shared-1", "API handoff"),
          tags: { team: "core" },
        },
        {
          ...sharedConversation("shared-2", "Web handoff"),
          tags: { team: "web" },
        },
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);
    await selectSharedList(user);
    await screen.findByText("API handoff");

    // Act
    await user.click(screen.getByTestId("active-tag-filter-team=core"));

    // Assert
    expect(await screen.findByText("Web handoff")).toBeInTheDocument();
  });

  it("groups shared conversations into a folder for each repository", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({ organizeMode: "grouped" });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        {
          ...sharedConversation("shared-1", "API handoff"),
          selected_repository: "acme/api",
        },
        {
          ...sharedConversation("shared-2", "Web handoff"),
          selected_repository: "acme/web",
        },
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    const apiFolder = await screen.findByTestId("thread-folder-repo-acme-api");
    expect(within(apiFolder).getByText("API handoff")).toBeInTheDocument();
    const webFolder = screen.getByTestId("thread-folder-repo-acme-web");
    expect(within(webFolder).getByText("Web handoff")).toBeInTheDocument();
  });

  it("does not offer to start a conversation from a shared folder", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({ organizeMode: "grouped" });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        {
          ...sharedConversation("shared-1", "API handoff"),
          selected_repository: "acme/api",
        },
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    await screen.findByTestId("thread-folder-repo-acme-api");
    expect(
      screen.queryByTestId("add-conversation-to-group-repo-acme-api"),
    ).not.toBeInTheDocument();
  });

  it("groups shared conversations into a folder for each tag", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({
      organizeMode: "grouped",
      groupBy: "tag",
    });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        {
          ...sharedConversation("shared-1", "API handoff"),
          tags: { team: "core" },
        },
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    const folder = await screen.findByTestId("thread-folder-tag-team-core");
    expect(within(folder).getByText("API handoff")).toBeInTheDocument();
  });

  it("lists shared conversations by when they were created when the View sorts by created", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({
      conversationSort: "created",
    });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        {
          ...sharedConversation("shared-1", "Updated last"),
          created_at: new Date(Date.now() - 2 * DAY_MS).toISOString(),
        },
        {
          ...sharedConversation("shared-2", "Created last"),
          updated_at: new Date(Date.now() - DAY_MS).toISOString(),
        },
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    await screen.findByText("Created last");
    const titles = within(screen.getByTestId("shared-conversation-list"))
      .getAllByRole("link")
      .map((row) => row.textContent);
    expect(titles).toEqual([
      expect.stringContaining("Created last"),
      expect.stringContaining("Updated last"),
    ]);
  });

  it("hides shared conversations older than the cutoff when the View hides older ones", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({
      showOlderConversations: false,
    });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        sharedConversation("shared-1", "Fresh handoff"),
        {
          ...sharedConversation("shared-2", "Stale handoff"),
          updated_at: new Date(Date.now() - 30 * DAY_MS).toISOString(),
        },
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    expect(await screen.findByText("Fresh handoff")).toBeInTheDocument();
    expect(screen.queryByText("Stale handoff")).not.toBeInTheDocument();
  });

  it("keeps shared conversations listed when the View shows only active threads", async () => {
    // Arrange — the listing has no runtime status to tell an active thread by.
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({ threadScope: "relevant" });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    expect(
      await screen.findByRole("link", { name: /Teammate handoff/ }),
    ).toBeInTheDocument();
  });

  it("hides shared automation runs when the View hides automations", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({
      automationFilterMode: "hide-automations",
    });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [
        {
          ...sharedConversation("shared-1", "Nightly triage"),
          tags: { automationid: "automation-1" },
        },
        sharedConversation("shared-2", "Teammate handoff"),
      ],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    expect(await screen.findByText("Teammate handoff")).toBeInTheDocument();
    expect(screen.queryByText("Nightly triage")).not.toBeInTheDocument();
  });

  it("says no automation runs match when the View shows only automations and none is shared", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    useConversationPanelPreferencesStore.setState({
      automationFilterMode: "only-automations",
    });
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);

    // Act
    await selectSharedList(user);

    // Assert
    expect(
      await screen.findByTestId("shared-conversation-list-empty-state"),
    ).toHaveTextContent("CONVERSATION_PANEL$NO_AUTOMATION_MATCHES");
  });

  it("goes back to the user's own conversations when Private is selected again", async () => {
    // Arrange
    const user = userEvent.setup();
    signInAsTeamOrgMember();
    vi.mocked(searchCloudSharedConversations).mockResolvedValue({
      items: [sharedConversation("shared-1", "Teammate handoff")],
      next_page_id: null,
    });
    renderCloudPanel(TEAM_ORG_ID);
    await selectSharedList(user);
    await screen.findByText("Teammate handoff");

    // Act
    await user.click(
      screen.getByTestId("conversation-list-scope-option-private"),
    );

    // Assert
    expect(screen.queryByText("Teammate handoff")).not.toBeInTheDocument();
    expect(screen.getByText("Conversation 1")).toBeInTheDocument();
    expect(
      screen.getByTestId("conversation-layouts-toggle"),
    ).toBeInTheDocument();
  });

  it("does not offer the Shared list in a personal workspace", async () => {
    // Arrange — a personal workspace is the org whose id is the user's id.
    vi.mocked(getCloudOrganizationMe).mockResolvedValue({
      orgId: "org-personal",
      userId: "org-personal",
      role: "owner",
      permissions: null,
    });

    // Act
    renderCloudPanel("org-personal");
    await screen.findByText("Conversation 1");
    await waitFor(() => expect(getCloudOrganizationMe).toHaveBeenCalled());

    // Assert
    expect(
      screen.queryByTestId("conversation-list-scope"),
    ).not.toBeInTheDocument();
  });

  it("does not offer the Shared list when an Org Admin turned discovery off", async () => {
    // Arrange
    signInAsTeamOrgMember();
    vi.mocked(getCloudOrganizations).mockResolvedValue(
      teamOrg({ enable_shared_conversation_discovery: false }),
    );

    // Act
    renderCloudPanel(TEAM_ORG_ID);
    await screen.findByText("Conversation 1");
    await waitFor(() => expect(getCloudOrganizations).toHaveBeenCalled());

    // Assert
    expect(
      screen.queryByTestId("conversation-list-scope"),
    ).not.toBeInTheDocument();
  });

  it("does not offer the Shared list on a local backend", async () => {
    // Act
    renderConversationPanel();
    await screen.findByText("Conversation 1");

    // Assert
    expect(
      screen.queryByTestId("conversation-list-scope"),
    ).not.toBeInTheDocument();
  });
});
