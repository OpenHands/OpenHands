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
  resolveNewConversationWorkspace: vi.fn(async () => ({
    workingDir: "/work/new",
  })),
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
});
