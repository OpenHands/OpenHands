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
import { resolveNewConversationWorkspace } from "#/api/conversation-workspace";
import * as toastHandlers from "#/utils/custom-toast-handlers";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";

vi.mock("#/api/conversation-workspace", () => ({
  resolveNewConversationWorkspace: vi.fn(
    async ({ workingDir }: { workingDir?: string }) => ({
      workingDir: workingDir ?? "/work/new",
    }),
  ),
}));
const { agentProfiles } = vi.hoisted(() => ({
  agentProfiles: { profiles: [] as object[] },
}));
vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => ({ data: agentProfiles }),
}));
vi.mock("#/hooks/query/use-local-workspaces", () => ({
  useLocalWorkspaces: () => ({ data: [] }),
}));
vi.mock("#/hooks/query/use-experimental-features", () => ({
  useIsExperimentalFeatureEnabled: (key: string) => key === "projects",
  useExperimentalFeatures: () => ({
    data: [{ key: "projects", enabled: true }],
  }),
}));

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
}: { client?: QueryClient; onCreated?: (project: Project) => void } = {}) {
  return render(
    <QueryClientProvider client={client}>
      <ActiveBackendProvider>
        <NewProjectModal onClose={vi.fn()} onCreated={onCreated} />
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
    __resetActiveStoreForTests();
    setRegisteredBackends([...BACKENDS]);
    setActiveSelection({ backendId: BACKENDS[0].id });
  });

  afterEach(() => __resetActiveStoreForTests());

  it("does not create on another backend after workspace resolution", async () => {
    withConversationSettings({ confirmation_mode: false });
    let release!: (
      value: Awaited<ReturnType<typeof resolveNewConversationWorkspace>>,
    ) => void;
    vi.mocked(resolveNewConversationWorkspace).mockReturnValueOnce(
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

  it("caps its width to the viewport so it fits a phone screen", () => {
    renderModal();
    expect(screen.getByTestId("new-project-modal")).toHaveClass(
      "dialog-viewport-width",
    );
  });

  it("caps its height to the viewport and scrolls, so a short phone reaches every field", () => {
    renderModal();
    expect(screen.getByTestId("new-project-modal")).toHaveClass(
      "dialog-viewport-height",
      "overflow-y-auto",
    );
  });

  it("offers no ACP profile for the workers, since the server refuses one", () => {
    agentProfiles.profiles = [
      { id: "p1", name: "Builder", agent_kind: "openhands" },
      { id: "p2", name: "Claude Code", agent_kind: "acp" },
    ];
    renderModal();
    const options = Array.from(
      screen
        .getByTestId("new-project-worker-profile")
        .querySelectorAll("option"),
    ).map((option) => option.textContent);
    expect(options).toContain("Builder");
    expect(options).not.toContain("Claude Code");
  });

  it("offers neither project profile: the default already runs project-worker", () => {
    agentProfiles.profiles = [
      { id: "p1", name: "Builder", agent_kind: "openhands" },
      { id: "p2", name: "project-coordinator", agent_kind: "openhands" },
      { id: "p3", name: "project-worker", agent_kind: "openhands" },
    ];
    renderModal();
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
      working_dir: "/work/new",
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
      expect(create.mock.calls[0][0].coordinator?.working_dir).toBe(
        "/work/new",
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
      expect(create.mock.calls[0][0].coordinator?.working_dir).toBe(
        "/work/new",
      );
      expect(send).not.toHaveBeenCalled();
    });
  });
});
