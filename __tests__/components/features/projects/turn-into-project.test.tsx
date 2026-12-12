import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";
import ProjectsService, {
  type Project,
} from "#/api/projects-service/projects-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import SettingsService from "#/api/settings-service/settings-service.api";
import { NavigationProvider } from "#/contexts/navigation-context";
import { DEFAULT_SETTINGS } from "#/services/settings";
import {
  turnIntoProjectLabel,
  useTurnIntoProjectCommand,
} from "#/hooks/mutation/use-turn-into-project";

const { state } = vi.hoisted(() => ({
  state: {
    projectsOn: true,
    projects: undefined as undefined | { id: string; name: string }[],
    conversation: null as null | {
      id: string;
      title: string | null;
      tags: Record<string, string>;
      selected_workspace: string | null;
      workspace?: { working_dir: string | null };
      sandbox_status?: "RUNNING" | "MISSING";
    },
    isolatedServer: false,
    metadata: null as null | { workspace_mode: string },
  },
}));

vi.mock("#/api/conversation-workspace", () => ({
  getConversationServerInfo: vi.fn(async () => null),
  usesIsolatedWorkspace: () => state.isolatedServer,
  resolveNewConversationWorkspace: vi.fn(
    async ({ workingDir }: { workingDir?: string }) => ({
      workingDir: workingDir ?? "/work/new",
    }),
  ),
}));
vi.mock("#/api/conversation-metadata-store", () => ({
  getStoredConversationMetadata: () => state.metadata,
}));
vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({ backend: { id: "local", kind: "local" } }),
}));
vi.mock("#/hooks/query/use-experimental-features", () => ({
  useIsExperimentalFeatureEnabled: (key: string) =>
    key === "projects" && state.projectsOn,
}));
vi.mock("#/hooks/query/use-projects", async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useProjects: () => ({ data: state.projects }),
}));

/** A menu item the way the conversation menus and Ctrl+K render one. */
function TurnIntoProjectItem() {
  const command = useTurnIntoProjectCommand(state.conversation);
  if (!command) return null;
  return (
    <button type="button" data-testid="turn-into-project" onClick={command.run}>
      {turnIntoProjectLabel(command.action)}
    </button>
  );
}

const CONVERSATION_ID = "5490d31a-b85b-49a3-a447-f027d73b77ea";
const TITLE = "Markdown notes to static site CLI";

function renderConversation() {
  const navigate = vi.fn();
  render(
    <QueryClientProvider client={new QueryClient()}>
      <NavigationProvider
        value={{
          currentPath: `/conversations/${CONVERSATION_ID}`,
          conversationId: CONVERSATION_ID,
          isNavigating: false,
          navigate,
        }}
      >
        <TurnIntoProjectItem />
      </NavigationProvider>
    </QueryClientProvider>,
  );
  return navigate;
}

function mockServer() {
  const create = vi.spyOn(ProjectsService, "createProject").mockResolvedValue({
    id: "p1",
    coordinator_conversation_id: "c0ffee",
  } as Project);
  const send = vi
    .spyOn(AgentServerConversationService, "sendMessage")
    .mockResolvedValue({ role: "user", content: [] });
  const tag = vi
    .spyOn(AgentServerConversationService, "updateConversationTags")
    .mockResolvedValue({} as never);
  const latest = vi
    .spyOn(AgentServerConversationService, "batchGetAppConversations")
    .mockResolvedValue([]);
  return { create, send, tag, latest };
}

describe("Turn into project", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    state.projectsOn = true;
    state.projects = undefined;
    state.isolatedServer = false;
    state.metadata = null;
    state.conversation = {
      id: CONVERSATION_ID,
      title: TITLE,
      tags: { pinned: "true" },
      selected_workspace: "/work/notes",
    };
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
      ...DEFAULT_SETTINGS,
      conversation_settings: { confirmation_mode: false },
    } as Awaited<ReturnType<typeof SettingsService.getSettings>>);
  });

  it("starts a coordinator told which conversation the project came from, in one click, then opens it", async () => {
    const { create, send, tag } = mockServer();
    const navigate = renderConversation();

    await userEvent.click(screen.getByTestId("turn-into-project"));

    await waitFor(() =>
      expect(navigate).toHaveBeenCalledWith("/conversations/c0ffee"),
    );
    expect(create).toHaveBeenCalledTimes(1);
    expect(create).toHaveBeenCalledWith({
      name: TITLE,
      coordinator: expect.objectContaining({
        working_dir: "/work/notes",
        title: TITLE,
      }),
    });
    expect(send).toHaveBeenCalledTimes(1);
    const [coordinatorId, message] = send.mock.calls[0];
    expect(coordinatorId).toBe("c0ffee");
    expect(message.role).toBe("user");
    expect(message.content).toEqual([
      {
        type: "text",
        text: expect.stringContaining(
          `[System: the user started this project from the conversation [${TITLE}](conversation:5490d31ab85b49a3a447f027d73b77ea).]`,
        ),
      },
    ]);
    expect(JSON.stringify(message.content)).toContain(
      "look the conversation up on this server by its id, 5490d31ab85b49a3a447f027d73b77ea, for example with the OpenHands SDK skill, or with the OpenHands API if you are running in a cloud sandbox.",
    );
    // The conversation keeps its tags and remembers its project.
    expect(tag).toHaveBeenCalledWith(CONVERSATION_ID, {
      pinned: "true",
      turnedintoproject: "p1",
    });
  });

  it("keeps tags the user changed while the project was starting", async () => {
    const { tag, latest } = mockServer();
    latest.mockResolvedValue([
      { id: CONVERSATION_ID, tags: { pinned: "true", idea: "" } },
    ] as never);
    const navigate = renderConversation();

    await userEvent.click(screen.getByTestId("turn-into-project"));

    await waitFor(() => expect(navigate).toHaveBeenCalled());
    expect(tag).toHaveBeenCalledWith(CONVERSATION_ID, {
      pinned: "true",
      idea: "",
      turnedintoproject: "p1",
    });
  });

  it("starts the coordinator in the folder a conversation without a picked folder works in", async () => {
    const { create } = mockServer();
    state.conversation!.selected_workspace = null;
    state.conversation!.workspace = { working_dir: "/home/u/.openhands/c1" };
    const navigate = renderConversation();

    await userEvent.click(screen.getByTestId("turn-into-project"));

    await waitFor(() => expect(navigate).toHaveBeenCalled());
    expect(create).toHaveBeenCalledWith(
      expect.objectContaining({
        coordinator: expect.objectContaining({
          working_dir: "/home/u/.openhands/c1",
        }),
      }),
    );
  });

  it.each([
    [
      "in its own container",
      () => {
        state.metadata = { workspace_mode: "docker_container" };
      },
    ],
    [
      "on an isolated server",
      () => {
        state.isolatedServer = true;
      },
    ],
  ])(
    "starts the coordinator in a new folder for a conversation %s",
    async (_label, arrange) => {
      const { create } = mockServer();
      state.conversation!.selected_workspace = null;
      state.conversation!.workspace = { working_dir: "/workspace" };
      arrange();
      const navigate = renderConversation();

      await userEvent.click(screen.getByTestId("turn-into-project"));

      await waitFor(() => expect(navigate).toHaveBeenCalled());
      expect(create).toHaveBeenCalledWith(
        expect.objectContaining({
          coordinator: expect.objectContaining({ working_dir: "/work/new" }),
        }),
      );
    },
  );

  it("starts one project when clicked again while the first is starting", async () => {
    const { create } = mockServer();
    let finish: (project: Project) => void = () => undefined;
    create.mockImplementation(
      () =>
        new Promise<Project>((resolve) => {
          finish = resolve;
        }),
    );
    const navigate = renderConversation();

    await userEvent.click(screen.getByTestId("turn-into-project"));
    await waitFor(() => expect(create).toHaveBeenCalledTimes(1));
    await userEvent.click(screen.getByTestId("turn-into-project"));
    finish({ id: "p1", coordinator_conversation_id: "c0ffee" } as Project);

    await waitFor(() => expect(navigate).toHaveBeenCalledTimes(1));
    expect(create).toHaveBeenCalledTimes(1);
  });

  it("sends nothing and stays on the conversation when the project cannot be created", async () => {
    const { create, send } = mockServer();
    create.mockRejectedValue(new Error("boom"));
    const navigate = renderConversation();

    await userEvent.click(screen.getByTestId("turn-into-project"));

    await waitFor(() => expect(create).toHaveBeenCalled());
    expect(send).not.toHaveBeenCalled();
    expect(navigate).not.toHaveBeenCalled();
  });

  it("opens the project a conversation was already turned into", async () => {
    const { create } = mockServer();
    state.conversation!.tags = { turnedintoproject: "p1" };
    state.projects = [{ id: "p1", name: TITLE }];
    const navigate = renderConversation();

    expect(screen.getByTestId("turn-into-project")).toHaveTextContent(
      "PROJECTS$OPEN_ITS_PROJECT",
    );
    await userEvent.click(screen.getByTestId("turn-into-project"));

    expect(navigate).toHaveBeenCalledWith("/projects/p1");
    expect(create).not.toHaveBeenCalled();
  });

  it("offers to turn it again once that project was deleted", () => {
    state.conversation!.tags = { turnedintoproject: "p1" };
    state.projects = [];
    renderConversation();
    expect(screen.getByTestId("turn-into-project")).toHaveTextContent(
      "PROJECTS$TURN_INTO",
    );
  });

  it("is not offered in a conversation that already belongs to a project", () => {
    state.conversation!.tags = { project: "p1" };
    renderConversation();
    expect(screen.queryByTestId("turn-into-project")).toBeNull();
  });

  it("is not offered for an archived conversation, even with its runtime still up", () => {
    state.conversation!.tags = { archived: "true" };
    state.conversation!.sandbox_status = "RUNNING";
    renderConversation();
    expect(screen.queryByTestId("turn-into-project")).toBeNull();
  });

  it("is not offered once the conversation's runtime is gone for good", () => {
    state.conversation!.sandbox_status = "MISSING";
    renderConversation();
    expect(screen.queryByTestId("turn-into-project")).toBeNull();
  });

  it("is not offered while Projects is off", () => {
    state.projectsOn = false;
    renderConversation();
    expect(screen.queryByTestId("turn-into-project")).toBeNull();
  });
});
