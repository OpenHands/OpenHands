import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { http, HttpResponse } from "msw";
import { NewProjectModal } from "#/components/features/projects/new-project-modal";
import ProjectsService, {
  type Project,
} from "#/api/projects-service/projects-service.api";
import SettingsService from "#/api/settings-service/settings-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { NavigationProvider } from "#/context/navigation-context";
import { DEFAULT_SETTINGS } from "#/services/settings";
import { server } from "#/mocks/node";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import * as conversationWorkspace from "#/api/conversation-workspace";
import { clearCachedAgentServerInfo } from "#/api/agent-server-compatibility";
import { clearAgentServerHomeDirCache } from "#/api/agent-server-home";
import WorkspacesService from "#/api/workspaces-service/workspaces-service.api";
import { resetMockWorkspaces } from "#/mocks/workspaces-handlers";
import * as toastHandlers from "#/utils/custom-toast-handlers";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";

const agentProfiles = { profiles: [] as object[] };

const PROJECT = { id: "aa", name: "Tools" } as Project;
const BACKENDS = [
  {
    id: "project-a",
    name: "A",
    host: "http://project-a.test",
    kind: "local",
    apiKey: "",
  },
  {
    id: "project-b",
    name: "B",
    host: "http://project-b.test",
    kind: "local",
    apiKey: "",
  },
] as const;

function renderModal({
  client = new QueryClient(),
  onCreated = vi.fn(),
  onClose = vi.fn(),
}: {
  client?: QueryClient;
  onCreated?: (project: Project) => void;
  onClose?: () => void;
} = {}) {
  return render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <NewProjectModal onClose={onClose} onCreated={onCreated} />
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

function withConversationSettings(conversationSettings: object) {
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
    ...DEFAULT_SETTINGS,
    conversation_settings: conversationSettings,
  } as Awaited<ReturnType<typeof SettingsService.getSettings>>);
}

async function createProject() {
  const create = vi
    .spyOn(ProjectsService, "createProject")
    .mockResolvedValue(PROJECT);
  renderModal();
  await userEvent.type(screen.getByTestId("new-project-name"), "Tools");
  await userEvent.click(screen.getByTestId("new-project-create"));
  await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
  return create.mock.calls[0][0].coordinator;
}

describe("NewProjectModal", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    agentProfiles.profiles = [];
    clearCachedAgentServerInfo();
    clearAgentServerHomeDirCache();
    resetMockWorkspaces();
    server.use(
      http.get("*/api/agent-profiles", () => HttpResponse.json(agentProfiles)),
      http.get("*/api/settings/experimental", () =>
        HttpResponse.json([{ key: "projects", enabled: true }]),
      ),
      http.get("*/api/projects", () => HttpResponse.json({ projects: [] })),
    );
    __resetActiveStoreForTests();
    setRegisteredBackends([...BACKENDS]);
    setActiveSelection({ backendId: BACKENDS[0].id });
  });

  afterEach(() => __resetActiveStoreForTests());

  it("does not create on another backend after workspace resolution", async () => {
    withConversationSettings({ confirmation_mode: false });
    let release!: (
      value: Awaited<
        ReturnType<typeof conversationWorkspace.resolveNewConversationWorkspace>
      >,
    ) => void;
    vi.spyOn(
      conversationWorkspace,
      "resolveNewConversationWorkspace",
    ).mockReturnValueOnce(
      new Promise((resolve) => {
        release = resolve;
      }),
    );
    const requests: string[] = [];
    server.use(
      http.post("*/api/projects", ({ request }) => {
        requests.push(request.url);
        return HttpResponse.json(PROJECT);
      }),
    );
    const reportError = vi
      .spyOn(toastHandlers, "displayApiErrorToast")
      .mockImplementation(() => undefined);
    const onCreated = vi.fn();
    const view = renderModal({ onCreated });
    await userEvent.type(screen.getByTestId("new-project-name"), "Tools");
    await userEvent.click(screen.getByTestId("new-project-create"));
    view.unmount();

    await act(async () => {
      setActiveSelection({ backendId: BACKENDS[1].id });
      release({
        workingDir: "/work/backend-a",
        hooksProjectDir: null,
        isolated: false,
        runtimeSelectable: false,
      });
    });

    await waitFor(() => expect(reportError).toHaveBeenCalledOnce());
    expect(requests).toEqual([]);
    expect(onCreated).not.toHaveBeenCalled();
  });

  it("does not navigate on another backend when creation finishes", async () => {
    withConversationSettings({ confirmation_mode: false });
    let complete!: (project: Project) => void;
    const create = vi.spyOn(ProjectsService, "createProject").mockReturnValue(
      new Promise((resolve) => {
        complete = resolve;
      }),
    );
    const client = new QueryClient();
    const invalidate = vi.spyOn(client, "invalidateQueries");
    const onCreated = vi.fn();
    renderModal({ client, onCreated });
    await userEvent.type(screen.getByTestId("new-project-name"), "Tools");
    await userEvent.click(screen.getByTestId("new-project-create"));
    await waitFor(() => expect(create).toHaveBeenCalledOnce());

    await act(async () => {
      setActiveSelection({ backendId: BACKENDS[1].id });
      complete(PROJECT);
    });

    await waitFor(() => expect(invalidate).toHaveBeenCalledOnce());
    expect(invalidate).toHaveBeenCalledWith({
      queryKey: ["projects", BACKENDS[0].id, 0],
    });
    expect(onCreated).not.toHaveBeenCalled();
  });

  it("keeps the form reachable on a narrow phone screen", () => {
    renderModal();
    expect(screen.getByTestId("new-project-modal")).toHaveClass(
      "dialog-viewport-width",
      "max-h-dvh",
      "overflow-y-auto",
    );
  });

  it("offers no ACP profile for the workers, since the server refuses one", async () => {
    agentProfiles.profiles = [
      { id: "p1", name: "Builder", agent_kind: "openhands" },
      { id: "p2", name: "Claude Code", agent_kind: "acp" },
    ];
    renderModal();
    await screen.findByRole("option", { name: "Builder" });
    const options = Array.from(
      screen
        .getByTestId("new-project-worker-profile")
        .querySelectorAll("option"),
    ).map((option) => option.textContent);
    expect(options).toContain("Builder");
    expect(options).not.toContain("Claude Code");
  });

  it("offers neither project profile: the default already runs project-worker", async () => {
    agentProfiles.profiles = [
      { id: "p1", name: "Builder", agent_kind: "openhands" },
      { id: "p2", name: "project-coordinator", agent_kind: "openhands" },
      { id: "p3", name: "project-worker", agent_kind: "openhands" },
    ];
    renderModal();
    await screen.findByRole("option", { name: "Builder" });
    const options = Array.from(
      screen
        .getByTestId("new-project-worker-profile")
        .querySelectorAll("option"),
    ).map((option) => option.textContent);
    expect(options).toContain("Builder");
    expect(options).not.toContain("project-coordinator");
    expect(options).not.toContain("project-worker");
  });

  it("starts the coordinator with the user's approval settings", async () => {
    withConversationSettings({
      confirmation_mode: true,
      security_analyzer: null,
      max_iterations: 80,
    });

    expect(await createProject()).toEqual({
      working_dir: expect.stringMatching(
        /^\/home\/openhands\/workspace\/project\/[^/]+$/,
      ),
      title: "Tools",
      confirmation_policy: { kind: "AlwaysConfirm" },
      max_iterations: 80,
    });
  });

  it("passes the risk analyzer along when the user picked it", async () => {
    withConversationSettings({
      confirmation_mode: true,
      security_analyzer: "llm",
    });

    expect(await createProject()).toMatchObject({
      confirmation_policy: { kind: "ConfirmRisky" },
      security_analyzer: { kind: "LLMSecurityAnalyzer" },
    });
  });

  it("never asks when the user turned approval off", async () => {
    withConversationSettings({ confirmation_mode: false });

    expect(await createProject()).toMatchObject({
      confirmation_policy: { kind: "NeverConfirm" },
    });
  });

  describe("Browse server folders", () => {
    const folder = "/projects/unregistered";
    const registered = {
      id: "registered",
      name: "Registered",
      path: "/projects/registered",
    };
    const requests: {
      url: string;
      body: {
        coordinator: { working_dir: string };
        name: string;
        description: string;
        worker_agent_profile_id?: string;
      };
    }[] = [];
    const listings: string[] = [];
    let registrations = 0;

    beforeEach(async () => {
      requests.length = 0;
      listings.length = 0;
      registrations = 0;
      agentProfiles.profiles = [
        { id: "builder", name: "Builder", agent_kind: "openhands" },
      ];
      await WorkspacesService.addWorkspaces([registered]);
      server.use(
        http.get("*/api/file/search_subdirs", ({ request }) => {
          listings.push(request.url);
          const path = new URL(request.url).searchParams.get("path");
          return HttpResponse.json({
            items:
              path === "/projects"
                ? [
                    { name: "unregistered", path: folder },
                    { name: "registered", path: registered.path },
                  ]
                : [],
            next_page_id: null,
          });
        }),
        http.post("*/api/workspaces", () => {
          registrations += 1;
          return HttpResponse.json({ workspaces: [], workspaceParents: [] });
        }),
        http.post("*/api/projects", async ({ request }) => {
          requests.push({
            url: request.url,
            body: (await request.json()) as (typeof requests)[number]["body"],
          });
          return HttpResponse.json(PROJECT, { status: 201 });
        }),
      );
    });

    async function browse(entry = "unregistered") {
      const button = screen.getByRole("button", {
        name: "PROJECTS$BROWSE_SERVER_FOLDERS",
      });
      await waitFor(() => expect(button).toBeEnabled());
      await userEvent.click(button);
      await userEvent.click(
        await screen.findByTestId(`folder-browser-entry-${entry}`),
      );
      await waitFor(() =>
        expect(screen.getByTestId("folder-browser-use")).toBeEnabled(),
      );
      await userEvent.click(
        screen.getByRole("button", { name: "PROJECTS$USE_FOLDER" }),
      );
    }

    it("keeps the form, picks without registration, and creates on the browsed backend", async () => {
      // A server offering both runtimes still permits host folders.
      server.use(
        http.get("*/server_info", () =>
          HttpResponse.json({
            version: "1.71.1",
            conversation_runtime: "docker",
            available_conversation_runtimes: ["docker", "local"],
          }),
        ),
      );
      const onCreated = vi.fn();
      renderModal({ onCreated });
      await userEvent.type(screen.getByTestId("new-project-name"), "Tools");
      await userEvent.type(
        screen.getByTestId("new-project-goal"),
        "Build a CLI",
      );
      await screen.findByRole("option", { name: "Builder" });
      await userEvent.selectOptions(
        screen.getByTestId("new-project-worker-profile"),
        "builder",
      );

      await browse();

      expect(screen.getByTestId("new-project-name")).toHaveValue("Tools");
      expect(screen.getByTestId("new-project-goal")).toHaveValue("Build a CLI");
      expect(screen.getByTestId("new-project-worker-profile")).toHaveValue(
        "builder",
      );
      expect(screen.getByTestId("new-project-workspace")).toHaveValue(folder);
      expect(screen.getByRole("option", { name: folder })).toBeInTheDocument();
      expect((await WorkspacesService.listWorkspaces()).workspaces).toEqual([
        registered,
      ]);
      expect(registrations).toBe(0);
      expect(listings.length).toBeGreaterThan(0);
      expect(
        listings.every((url) => new URL(url).origin === BACKENDS[0].host),
      ).toBe(true);

      await userEvent.click(screen.getByTestId("new-project-create"));
      await waitFor(() => expect(onCreated).toHaveBeenCalledOnce());
      expect(requests).toEqual([
        {
          url: `${BACKENDS[0].host}/api/projects`,
          body: expect.objectContaining({
            name: "Tools",
            description: "Build a CLI",
            worker_agent_profile_id: "builder",
            coordinator: expect.objectContaining({ working_dir: folder }),
          }),
        },
      ]);
    });

    it("removes the temporary option on a new-folder or registered selection, and reuses registered folders", async () => {
      renderModal();
      await browse();
      await userEvent.selectOptions(
        screen.getByTestId("new-project-workspace"),
        "",
      );
      expect(
        screen.queryByRole("option", { name: folder }),
      ).not.toBeInTheDocument();
      await browse();
      await userEvent.selectOptions(
        screen.getByTestId("new-project-workspace"),
        registered.path,
      );
      expect(
        screen.queryByRole("option", { name: folder }),
      ).not.toBeInTheDocument();
      await browse("registered");
      expect(screen.getByTestId("new-project-workspace")).toHaveValue(
        registered.path,
      );
      expect(
        screen.getAllByRole("option", { name: "Registered" }),
      ).toHaveLength(1);
      expect(
        screen.queryByRole("option", { name: registered.path }),
      ).not.toBeInTheDocument();
      expect(registrations).toBe(0);
    });

    it("preserves a source conversation and clearing it does not undo an explicit folder pick", async () => {
      server.use(
        http.get("*/api/conversations/search", () =>
          HttpResponse.json({
            items: [
              {
                id: "5490d31ab85b49a3a447f027d73b77ea",
                title: "CLI research",
                tags: {},
                workspace: { working_dir: folder },
              },
            ],
            next_page_id: null,
          }),
        ),
      );
      renderModal();
      await userEvent.click(screen.getByTestId("new-project-source-search"));
      await userEvent.click(
        (await screen.findAllByTestId("new-project-source-option"))[0],
      );
      await waitFor(() =>
        expect(screen.getByTestId("new-project-workspace")).toHaveValue(folder),
      );

      await browse();

      expect(screen.getByTestId("new-project-source-picked")).toHaveTextContent(
        "CLI research",
      );
      await userEvent.click(screen.getByTestId("new-project-source-clear"));
      expect(screen.getByTestId("new-project-workspace")).toHaveValue(folder);
    });

    it.each(["search_subdirs", "home"])(
      "shows a %s error, cancels without losing the form, and can create in a new folder",
      async (endpoint) => {
        server.use(
          http.get(`*/api/file/${endpoint}`, () =>
            HttpResponse.json(
              { detail: "Folder listing unavailable" },
              { status: 403 },
            ),
          ),
        );
        const onClose = vi.fn();
        renderModal({ onClose });
        await userEvent.type(screen.getByTestId("new-project-name"), "Tools");
        await userEvent.type(
          screen.getByTestId("new-project-goal"),
          "Keep my goal",
        );
        await userEvent.selectOptions(
          screen.getByTestId("new-project-workspace"),
          registered.path,
        );
        const button = screen.getByRole("button", {
          name: "PROJECTS$BROWSE_SERVER_FOLDERS",
        });
        await waitFor(() => expect(button).toBeEnabled());
        await userEvent.click(button);
        await screen.findByTestId("folder-browser-error");
        expect(screen.getByTestId("folder-browser-use")).toBeDisabled();
        if (endpoint === "home") await userEvent.keyboard("{Escape}");
        else await userEvent.click(screen.getByTestId("folder-browser-cancel"));
        expect(onClose).not.toHaveBeenCalled();
        expect(screen.getByTestId("new-project-name")).toHaveValue("Tools");
        expect(screen.getByTestId("new-project-goal")).toHaveValue(
          "Keep my goal",
        );
        expect(screen.getByTestId("new-project-workspace")).toHaveValue(
          registered.path,
        );
        await userEvent.selectOptions(
          screen.getByTestId("new-project-workspace"),
          "",
        );
        // Browsing is optional; a recovered home endpoint can resolve a new workspace.
        server.use(
          http.get("*/api/file/home", () =>
            HttpResponse.json({ home: "/home/openhands" }),
          ),
        );
        await userEvent.click(screen.getByTestId("new-project-create"));
        await waitFor(() => expect(requests).toHaveLength(1));
        expect(requests[0].body.coordinator.working_dir).toMatch(
          /^\/home\/openhands\/workspace\/project\/[^/]+$/,
        );
      },
    );

    it("explains isolation, prevents host picks and creates an isolated coordinator", async () => {
      server.use(
        http.get("*/server_info", () =>
          HttpResponse.json({
            version: "1.71.1",
            conversation_runtime: "docker",
            available_conversation_runtimes: ["docker"],
          }),
        ),
      );
      renderModal();
      await screen.findByText("HOME$ISOLATED_WORKSPACE_NOTICE");
      expect(
        screen.getByRole("button", { name: "PROJECTS$BROWSE_SERVER_FOLDERS" }),
      ).toBeDisabled();
      expect(screen.getByTestId("new-project-workspace")).toHaveValue("");
      await userEvent.type(screen.getByTestId("new-project-name"), "Isolated");
      await userEvent.click(screen.getByTestId("new-project-create"));
      await waitFor(() => expect(requests).toHaveLength(1));
      expect(requests[0].body.coordinator.working_dir).toBe("/workspace");
      expect(listings).toEqual([]);
    });

    it.each([false, true])(
      "discards backend A's folder when switching backends (browser open: %s)",
      async (open) => {
        renderModal();
        await browse();
        if (open)
          await userEvent.click(
            screen.getByRole("button", {
              name: "PROJECTS$BROWSE_SERVER_FOLDERS",
            }),
          );
        await act(async () => {
          setActiveSelection({ backendId: BACKENDS[1].id });
        });
        expect(
          screen.queryByTestId("folder-browser-modal"),
        ).not.toBeInTheDocument();
        expect(screen.getByTestId("new-project-workspace")).toHaveValue("");
        expect(
          screen.queryByRole("option", { name: folder }),
        ).not.toBeInTheDocument();
        await userEvent.type(
          screen.getByTestId("new-project-name"),
          "Backend B",
        );
        await userEvent.click(screen.getByTestId("new-project-create"));
        await waitFor(() => expect(requests).toHaveLength(1));
        expect(requests[0].url).toBe(`${BACKENDS[1].host}/api/projects`);
        expect(requests[0].body.coordinator.working_dir).not.toBe(folder);
      },
    );
  });

  describe("Start from a conversation", () => {
    const SOURCE = {
      id: "5490d31a-b85b-49a3-a447-f027d73b77ea",
      title: "Markdown notes to static site CLI",
      tags: { color: "blue" },
      selected_workspace: "/work/notes",
    };

    function renderWithConversations() {
      vi.spyOn(
        AgentServerConversationService,
        "searchConversations",
      ).mockResolvedValue({
        items: [
          SOURCE,
          { id: "w1", title: "Markdown worker", tags: { project: "p0" } },
          { id: "b1", title: "Markdown broken", broken_reason: "gone" },
          { id: "a1", title: "Markdown archived", tags: { archived: "true" } },
          { id: "m1", title: "Markdown gone", sandbox_status: "MISSING" },
          {
            id: "t1",
            title: "Markdown turned",
            tags: { turnedintoproject: "live" },
          },
          {
            id: "t2",
            title: "Markdown freed",
            tags: { turnedintoproject: "deleted" },
          },
          { id: "o1", title: "Release notes", tags: {} },
        ],
        next_page_id: null,
      } as never);
      withConversationSettings({ confirmation_mode: false });
      vi.spyOn(ProjectsService, "listProjects").mockResolvedValue([
        { id: "live" } as Project,
      ]);
      const create = vi
        .spyOn(ProjectsService, "createProject")
        .mockResolvedValue({
          id: "p1",
          name: SOURCE.title,
          coordinator_conversation_id: "c0ffee",
        } as Project);
      const send = vi
        .spyOn(AgentServerConversationService, "sendMessage")
        .mockResolvedValue({ role: "user", content: [] });
      // The mark starts from the tags as they are now.
      vi.spyOn(
        AgentServerConversationService,
        "batchGetAppConversations",
      ).mockResolvedValue([
        { ...SOURCE, tags: { color: "blue", pinned: "true" } },
      ] as never);
      const tag = vi
        .spyOn(AgentServerConversationService, "updateConversationTags")
        .mockResolvedValue({} as never);
      const navigate = vi.fn();
      const onCreated = vi.fn();
      render(
        <QueryClientProvider client={new QueryClient()}>
          <ActiveBackendProvider>
            <NavigationProvider
              value={{
                currentPath: "/projects",
                conversationId: null,
                isNavigating: false,
                navigate,
              }}
            >
              <NewProjectModal onClose={vi.fn()} onCreated={onCreated} />
            </NavigationProvider>
          </ActiveBackendProvider>
        </QueryClientProvider>,
      );
      return { create, send, tag, navigate, onCreated };
    }

    it("offers the conversations Turn into project would turn, matching the search", async () => {
      renderWithConversations();

      await userEvent.type(
        screen.getByTestId("new-project-source-search"),
        "markdown",
      );

      // Not in a project, not broken or archived, and not linked to a
      // project that still exists.
      await waitFor(() =>
        expect(
          screen
            .getAllByTestId("new-project-source-option")
            .map((option) => option.textContent),
        ).toEqual([SOURCE.title, "Markdown freed"]),
      );
    });

    it("never submits the dialog on Enter in the search", async () => {
      const { create } = renderWithConversations();

      await userEvent.type(screen.getByTestId("new-project-name"), "Site");
      await userEvent.type(
        screen.getByTestId("new-project-source-search"),
        "no such conversation{Enter}",
      );

      expect(create).not.toHaveBeenCalled();
      expect(screen.getByTestId("new-project-modal")).toBeInTheDocument();
    });

    it("shows the picked conversation's folder, and a new folder stays a choice", async () => {
      const { create } = renderWithConversations();

      await userEvent.click(screen.getByTestId("new-project-source-search"));
      await userEvent.click(
        (await screen.findAllByTestId("new-project-source-option"))[0],
      );
      const workspace = screen.getByTestId("new-project-workspace");
      await waitFor(() =>
        expect(workspace).toHaveValue(SOURCE.selected_workspace),
      );
      await userEvent.selectOptions(workspace, "");
      await userEvent.click(screen.getByTestId("new-project-create"));

      await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
      expect(create.mock.calls[0][0].coordinator?.working_dir).toMatch(
        /^\/home\/openhands\/workspace\/project\/[^/]+$/,
      );
    });

    it("starts the project from the picked conversation and opens its coordinator", async () => {
      const { create, send, tag, navigate, onCreated } =
        renderWithConversations();

      await userEvent.click(screen.getByTestId("new-project-source-search"));
      await userEvent.click(
        (await screen.findAllByTestId("new-project-source-option"))[0],
      );
      await userEvent.click(screen.getByTestId("new-project-create"));

      await waitFor(() =>
        expect(navigate).toHaveBeenCalledWith("/conversations/c0ffee"),
      );
      expect(create.mock.calls[0][0]).toMatchObject({
        name: SOURCE.title,
        coordinator: { working_dir: "/work/notes", title: SOURCE.title },
      });
      expect(send).toHaveBeenCalledWith("c0ffee", {
        role: "user",
        content: [
          {
            type: "text",
            text: expect.stringContaining(`[${SOURCE.title}](conversation:`),
          },
        ],
      });
      expect(tag).toHaveBeenCalledWith(SOURCE.id, {
        color: "blue",
        pinned: "true",
        turnedintoproject: "p1",
      });
      expect(onCreated).not.toHaveBeenCalled();
    });

    it("keeps the user's name and creates a plain project once cleared", async () => {
      const { create, send, onCreated } = renderWithConversations();

      await userEvent.type(screen.getByTestId("new-project-name"), "Site");
      await userEvent.click(screen.getByTestId("new-project-source-search"));
      await userEvent.click(
        (await screen.findAllByTestId("new-project-source-option"))[0],
      );
      expect(screen.getByTestId("new-project-name")).toHaveValue("Site");
      await userEvent.click(screen.getByTestId("new-project-source-clear"));
      await userEvent.click(screen.getByTestId("new-project-create"));

      await waitFor(() => expect(onCreated).toHaveBeenCalledTimes(1));
      expect(create.mock.calls[0][0].coordinator?.working_dir).toMatch(
        /^\/home\/openhands\/workspace\/project\/[^/]+$/,
      );
      expect(send).not.toHaveBeenCalled();
    });
  });
});
