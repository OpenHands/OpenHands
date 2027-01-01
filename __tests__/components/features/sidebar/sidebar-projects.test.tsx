import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import {
  focusManager,
  notifyManager,
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query";
import { HttpError } from "@openhands/typescript-client";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  SidebarProjectsNavItem,
  SidebarProjectsSection,
} from "#/components/features/sidebar/sidebar-projects";
import { NavigationProvider } from "#/context/navigation-context";
import ProjectsService, {
  type Project,
  type ProjectConversation,
} from "#/api/projects-service/projects-service.api";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import { useProjectsNavStore } from "#/stores/projects-nav-store";
import { I18nKey } from "#/i18n/declaration";

const OLD = "2026-11-09T10:00:00Z";
const NEW = "2026-11-09T12:00:00Z";

const project = (
  id: string,
  name: string,
  coordinator: string | null = null,
): Project => ({
  id,
  name,
  description: "",
  coordinator_conversation_id: coordinator,
  worker_agent_profile_id: null,
  created_at: OLD,
  updated_at: OLD,
});

let nextId = 0;
const member = (
  attention: ProjectConversation["attention"],
  updatedAt = OLD,
): ProjectConversation => ({
  conversation_id: `c${(nextId += 1)}`,
  title: attention,
  execution_status: "finished",
  attention,
  resolved: null,
  turn: null,
  ask: null,
  pull_requests: [],
  automation_id: null,
  parent_conversation_id: null,
  created_at: OLD,
  updated_at: updatedAt,
});

const navigate = vi.fn();

function renderSidebar(
  collapsed = false,
  client = new QueryClient({
    defaultOptions: { queries: { retry: false, retryDelay: 0 } },
  }),
) {
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={["/conversations"]}>
        <NavigationProvider
          value={{
            currentPath: "/conversations",
            conversationId: null,
            isNavigating: false,
            navigate,
          }}
        >
          <SidebarProjectsNavItem collapsed={collapsed} />
          {collapsed ? null : <SidebarProjectsSection />}
        </NavigationProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  );
}

const QUIET = "aa000000000040008000000000000001";
const BUSY = "bb000000000040008000000000000001";
const RECENT = "cc000000000040008000000000000001";
const COORDINATOR = "dd000000000040008000000000000001";

describe("Projects in the sidebar", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    navigate.mockReset();
    vi.spyOn(ProjectsService, "listSummaries").mockResolvedValue([]);
    useProjectsNavStore.setState({
      isCreating: false,
      sectionCollapsed: false,
    });
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockResolvedValue([
      { key: "projects", label: "Projects", description: "", enabled: true },
    ] as Awaited<
      ReturnType<typeof experimentalFeaturesService.listExperimentalFeatures>
    >);
  });

  it("with no projects, Projects opens New project", async () => {
    vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([]);
    renderSidebar();

    await userEvent.click(await screen.findByTestId("sidebar-projects-button"));

    expect(useProjectsNavStore.getState().isCreating).toBe(true);
    expect(screen.queryByTestId("sidebar-projects")).toBeNull();
  });

  it("uses one summaries request to render the sidebar counts and ordering", async () => {
    vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([
      project(QUIET, "Quiet"),
      project(BUSY, "Busy", COORDINATOR),
      project(RECENT, "Recent"),
      project("ee000000000040008000000000000001", "No summary"),
    ]);
    const summaries = vi.mocked(ProjectsService.listSummaries);
    summaries.mockResolvedValue([
      { project_id: QUIET, needs_you: 0, working: 0, last_active_at: OLD },
      { project_id: BUSY, needs_you: 2, working: 0, last_active_at: OLD },
      { project_id: RECENT, needs_you: 0, working: 2, last_active_at: NEW },
    ]);
    const fetchBoard = vi.spyOn(ProjectsService, "listConversations");
    renderSidebar();

    expect(
      await screen.findByTestId("sidebar-project-needs-you"),
    ).toHaveTextContent("2");
    const rows = screen.getAllByTestId("sidebar-project");
    expect(rows.map((row) => row.textContent)).toEqual([
      expect.stringContaining("Busy"),
      expect.stringContaining("Recent"),
      expect.stringContaining("Quiet"),
      expect.stringContaining("No summary"),
    ]);
    expect(
      within(rows[1]).getByTestId("sidebar-project-working"),
    ).toBeInTheDocument();
    expect(summaries).toHaveBeenCalledOnce();
    expect(fetchBoard).not.toHaveBeenCalled();
  });

  it.each([404, 422])(
    "falls back to board requests when the summary endpoint returns %s",
    async (status) => {
      vi.mocked(ProjectsService.listSummaries).mockRejectedValue(
        new HttpError(status, "Summary endpoint unavailable"),
      );
      vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([
        project(QUIET, "Quiet"),
        project(BUSY, "Busy", COORDINATOR),
        project(RECENT, "Recent"),
      ]);
      vi.spyOn(ProjectsService, "listConversations").mockImplementation(
        async (projectId) => {
          if (projectId === BUSY) {
            return {
              project_id: projectId,
              coordinator: member("needs_you"),
              conversations: [member("asking"), member("resolved")],
            };
          }
          return {
            project_id: projectId,
            coordinator: member("idle"),
            conversations: [
              member("working", projectId === RECENT ? NEW : OLD),
            ],
          };
        },
      );
      renderSidebar();

      const busy = await screen.findByTestId("sidebar-project-needs-you");
      expect(busy).toHaveTextContent("2");
      const rows = screen.getAllByTestId("sidebar-project");
      expect(rows.map((row) => row.textContent)).toEqual([
        expect.stringContaining("Busy"),
        expect.stringContaining("Recent"),
        expect.stringContaining("Quiet"),
      ]);
      expect(screen.queryByTestId("sidebar-projects-button")).toBeNull();
      // A project opens on its coordinator; without one, on its board.
      expect(
        within(rows[0]).getByTestId("sidebar-project-link"),
      ).toHaveAttribute("href", `/conversations/${COORDINATOR}`);
      expect(
        within(rows[2]).getByTestId("sidebar-project-link"),
      ).toHaveAttribute("href", `/projects/${QUIET}`);
      expect(
        within(rows[1]).getByTestId("sidebar-project-working"),
      ).toBeInTheDocument();
    },
  );

  it.each([404, 422])(
    "keeps fallback badges and order during a focus refetch after %s",
    async (status) => {
      vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([
        project(QUIET, "Quiet"),
        project(BUSY, "Busy"),
      ]);
      const unsupported = new HttpError(status, "Summary endpoint unavailable");
      let rejectRecheck!: () => void;
      const recheck = new Promise<never>((_, reject) => {
        rejectRecheck = () => reject(unsupported);
      });
      const summaries = vi.mocked(ProjectsService.listSummaries);
      summaries.mockRejectedValueOnce(unsupported).mockReturnValueOnce(recheck);
      vi.spyOn(ProjectsService, "listConversations").mockImplementation(
        async (projectId) => ({
          project_id: projectId,
          coordinator: null,
          conversations: [member(projectId === BUSY ? "needs_you" : "working")],
        }),
      );
      const client = new QueryClient({
        defaultOptions: { queries: { refetchOnWindowFocus: "always" } },
      });
      const sidebar = renderSidebar(false, client);

      try {
        expect(
          await screen.findByTestId("sidebar-project-needs-you"),
        ).toHaveTextContent("1");
        await screen.findByTestId("sidebar-project-working");

        await act(async () => {
          focusManager.setFocused(false);
          focusManager.setFocused(true);
        });
        await waitFor(() => expect(summaries).toHaveBeenCalledTimes(2));
        // Flush the observer notification while the second response is pending.
        await act(
          () => new Promise<void>((done) => notifyManager.schedule(done)),
        );
        const assertBadgesAndOrder = () => {
          const rows = screen.getAllByTestId("sidebar-project");
          expect(rows[0]).toHaveTextContent("Busy");
          expect(
            within(rows[0]).getByTestId("sidebar-project-needs-you"),
          ).toHaveTextContent("1");
          expect(
            within(rows[1]).getByTestId("sidebar-project-working"),
          ).toBeInTheDocument();
        };
        assertBadgesAndOrder();

        await act(async () => {
          rejectRecheck();
          await recheck.catch(() => undefined);
        });
        assertBadgesAndOrder();
      } finally {
        sidebar.unmount();
        focusManager.setFocused(undefined);
      }
    },
  );

  it("keeps projects visible without loading each board when summaries fail", async () => {
    vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([
      project(QUIET, "Quiet"),
    ]);
    const summaries = vi.mocked(ProjectsService.listSummaries);
    summaries.mockRejectedValue(new HttpError(503, "Service Unavailable"));
    const fetchBoard = vi.spyOn(ProjectsService, "listConversations");
    renderSidebar();

    await waitFor(() => expect(summaries).toHaveBeenCalledTimes(3));
    expect(screen.getByTestId("sidebar-project")).toHaveTextContent("Quiet");
    expect(fetchBoard).not.toHaveBeenCalled();
  });

  it("shows five projects until Show all", async () => {
    vi.spyOn(ProjectsService, "listProjects").mockResolvedValue(
      Array.from({ length: 7 }, (_, i) =>
        project(`a${i}000000000040008000000000000001`, `P${i}`),
      ),
    );
    vi.spyOn(ProjectsService, "listConversations").mockImplementation(
      async (projectId) => ({
        project_id: projectId,
        coordinator: null,
        conversations: [],
      }),
    );
    renderSidebar();

    expect(await screen.findAllByTestId("sidebar-project")).toHaveLength(5);
    await userEvent.click(screen.getByTestId("sidebar-projects-show-all"));
    expect(screen.getAllByTestId("sidebar-project")).toHaveLength(7);

    await userEvent.click(screen.getByTestId("sidebar-projects-toggle"));
    expect(screen.queryByTestId("sidebar-project")).toBeNull();
  });

  it("a right click offers Board, Rename and Delete", async () => {
    vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([
      project(QUIET, "Quiet"),
    ]);
    vi.spyOn(ProjectsService, "listConversations").mockResolvedValue({
      project_id: QUIET,
      coordinator: null,
      conversations: [],
    });
    const remove = vi
      .spyOn(ProjectsService, "deleteProject")
      .mockResolvedValue(undefined);
    renderSidebar();

    const row = await screen.findByTestId("sidebar-project");
    fireEvent.contextMenu(row);
    await userEvent.click(screen.getByTestId("sidebar-project-board"));
    expect(navigate).toHaveBeenCalledWith(`/projects/${QUIET}`);

    fireEvent.contextMenu(row);
    await userEvent.click(screen.getByTestId("sidebar-project-rename"));
    expect(await screen.findByTestId("edit-project-modal")).toBeInTheDocument();
    await userEvent.click(screen.getByText(I18nKey.BUTTON$CANCEL));

    fireEvent.contextMenu(row);
    await userEvent.click(screen.getByTestId("sidebar-project-delete"));
    expect(screen.queryByTestId("edit-project-modal")).toBeNull();
    await userEvent.click(screen.getByText(I18nKey.BUTTON$DELETE));
    expect(remove).toHaveBeenCalledWith(QUIET);
  });

  it("in the collapsed rail, the Projects icon shows them in a popover", async () => {
    vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([
      project(QUIET, "Quiet"),
    ]);
    vi.spyOn(ProjectsService, "listConversations").mockResolvedValue({
      project_id: QUIET,
      coordinator: null,
      conversations: [],
    });
    renderSidebar(true);

    await userEvent.click(await screen.findByTestId("sidebar-projects-button"));

    const popover = screen.getByTestId("sidebar-projects-popover");
    expect(within(popover).getByText("Quiet")).toBeInTheDocument();
    expect(useProjectsNavStore.getState().isCreating).toBe(false);
  });
});
