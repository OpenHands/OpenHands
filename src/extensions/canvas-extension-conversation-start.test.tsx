import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  getActiveBackend,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import {
  createCloudAppConversation,
  getCloudAppConversationStartTask,
} from "#/api/cloud/conversation-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversationStartTask } from "#/api/conversation-service/agent-server-conversation-service.types";
import { useCreateConversation } from "#/hooks/mutation/use-create-conversation";
import { createCanvasExtensionConversationHost } from "./canvas-extension-conversation-host";

// The create mutation New Chat uses runs for real below; only its data
// sources are replaced, as in use-create-conversation.test.tsx.
vi.mock("#/hooks/use-tracking", () => ({
  useTracking: () => ({ trackConversationCreated: vi.fn() }),
}));
vi.mock("#/contexts/active-backend-context", async () => {
  const store = await vi.importActual<
    typeof import("#/api/backend-registry/active-store")
  >("#/api/backend-registry/active-store");
  return { useActiveBackend: () => store.getActiveBackend() };
});
vi.mock("#/hooks/query/use-llm-profiles", () => ({
  useLlmProfiles: () => ({ data: undefined }),
}));
vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => ({ data: undefined }),
}));
vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => ({ data: undefined }),
}));
vi.mock("#/hooks/query/use-meta-profiles", () => ({
  useMetaProfiles: () => ({ data: undefined }),
}));

const PROFILE = {
  id: "profile-game",
  name: "game-dev",
  agent_kind: "openhands",
  revision: 1,
  llm_profile_ref: "sonnet",
  mcp_server_refs: null,
};
const { listAgentProfilesMock } = vi.hoisted(() => ({
  listAgentProfilesMock: vi.fn(),
}));
vi.mock("#/api/agent-profiles-service/agent-profiles-service.api", () => ({
  __esModule: true,
  default: {
    listProfiles: listAgentProfilesMock,
    getProfile: vi.fn().mockResolvedValue({ name: "game-dev", profile: {} }),
  },
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME: "default",
}));
vi.mock(
  "#/hooks/use-migrate-default-agent-profile",
  async (importOriginal) => ({
    ...(await importOriginal<
      typeof import("#/hooks/use-migrate-default-agent-profile")
    >()),
    ensureDefaultAgentProfileMigrated: vi.fn().mockResolvedValue(true),
  }),
);
vi.mock("#/api/profiles-service/profiles-service.api", () => ({
  __esModule: true,
  default: {
    listProfiles: vi.fn().mockResolvedValue({
      profiles: [{ name: "sonnet" }],
      active_profile: "sonnet",
    }),
    getProfile: vi.fn().mockResolvedValue({ config: {} }),
  },
}));
vi.mock("#/api/cloud/conversation-service.api", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/api/cloud/conversation-service.api")
  >()),
  createCloudAppConversation: vi.fn(),
  getCloudAppConversationStartTask: vi.fn(),
}));

const localBackend: Backend = {
  id: "local-backend",
  name: "Local",
  host: "http://127.0.0.1:8000",
  apiKey: "local-key",
  kind: "local",
};
const cloudBackend: Backend = {
  id: "cloud-backend",
  name: "Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "cloud-key",
  kind: "cloud",
};

const MESSAGE = "Make a space shooter";

function startTask(
  overrides: Partial<AppConversationStartTask>,
): AppConversationStartTask {
  return {
    id: "task-1",
    created_by_user_id: null,
    status: "READY",
    detail: null,
    app_conversation_id: "conv-new",
    agent_server_url: "http://127.0.0.1:8000",
    request: {},
    created_at: "2026-12-03T12:00:00Z",
    updated_at: "2026-12-03T12:00:00Z",
    ...overrides,
  } as AppConversationStartTask;
}

/** The App's host, creating conversations through New Chat's mutation. */
function setUp(backend: Backend) {
  setRegisteredBackends([localBackend, cloudBackend]);
  setActiveSelection({ backendId: backend.id });
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const { result } = renderHook(
    () => useCreateConversation({ disableToast: true }),
    {
      wrapper: ({ children }) => (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      ),
    },
  );
  const host = createCanvasExtensionConversationHost({
    extensionName: "game-studio",
    environment: getActiveBackend(),
    createConversation: (variables) => result.current.mutateAsync(variables),
  });
  /** What the home composer sends for the same text with nothing selected. */
  const sendFromHome = () =>
    result.current.mutateAsync({
      query: MESSAGE,
      automationSetup: false,
      entryPoint: "home_chat_launcher",
    });
  return { host, sendFromHome };
}

describe("host.conversation.start", () => {
  beforeEach(() => {
    listAgentProfilesMock.mockReset();
    listAgentProfilesMock.mockResolvedValue({
      profiles: [PROFILE],
      active_agent_profile_id: PROFILE.id,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    vi.mocked(createCloudAppConversation).mockReset();
    vi.mocked(getCloudAppConversationStartTask).mockReset();
    setActiveSelection(null);
    setRegisteredBackends([]);
  });

  it("creates a local conversation as the home composer does and sends the message", async () => {
    // Arrange
    const create = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(startTask({}));
    const { host, sendFromHome } = setUp(localBackend);
    await sendFromHome();
    const [fromHome] = create.mock.calls[0];

    // Act
    const started = await host.conversation.start!({
      message: `  ${MESSAGE}\n`,
    });

    // Assert
    expect(started).toEqual({ conversationId: "conv-new" });
    const [fromApp] = create.mock.calls[1];
    // The home composer says `automationSetup: false` outright; the App
    // leaves it unset. Every other option is the same.
    expect(fromHome?.automationSetup).toBe(false);
    expect({ ...fromApp, automationSetup: false }).toEqual(fromHome);
    expect(fromApp).toMatchObject({
      initialUserMsg: MESSAGE,
      agentProfileId: PROFILE.id,
      agentLlmProfileRef: "sonnet",
    });
  });

  it("creates a Cloud conversation as the home composer does and waits for it to exist", async () => {
    // Arrange
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.mocked(createCloudAppConversation).mockResolvedValue(
      startTask({ status: "WORKING", app_conversation_id: null }),
    );
    const { host, sendFromHome } = setUp(cloudBackend);
    await sendFromHome();
    vi.mocked(getCloudAppConversationStartTask)
      .mockResolvedValueOnce(
        startTask({ status: "WAITING_FOR_SANDBOX", app_conversation_id: null }),
      )
      .mockResolvedValueOnce(startTask({ app_conversation_id: "conv-cloud" }));

    // Act
    const started = host.conversation.start!({ message: MESSAGE });
    await vi.advanceTimersByTimeAsync(4_000);

    // Assert
    await expect(started).resolves.toEqual({ conversationId: "conv-cloud" });
    const [fromHome, fromApp] = vi
      .mocked(createCloudAppConversation)
      .mock.calls.map(([request]) => request);
    expect(fromApp).toEqual(fromHome);
    expect(fromApp).toMatchObject({
      initial_message: {
        role: "user",
        content: [{ type: "text", text: MESSAGE }],
      },
      agent_profile_id: PROFILE.id,
      trigger: "gui",
    });
    expect(getCloudAppConversationStartTask).toHaveBeenCalledTimes(2);
    expect(getCloudAppConversationStartTask).toHaveBeenCalledWith("task-1");
  });

  it("rejects when the Cloud conversation fails to start", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.mocked(createCloudAppConversation).mockResolvedValue(
      startTask({ status: "WORKING", app_conversation_id: null }),
    );
    vi.mocked(getCloudAppConversationStartTask).mockResolvedValue(
      startTask({
        status: "ERROR",
        detail: "Sandbox quota exceeded",
        app_conversation_id: null,
      }),
    );
    const { host } = setUp(cloudBackend);

    const started = host.conversation.start!({ message: MESSAGE });
    const assertion = expect(started).rejects.toThrow("Sandbox quota exceeded");
    await vi.advanceTimersByTimeAsync(2_000);

    await assertion;
  });

  it.each([
    ["an empty message", { message: "" }],
    ["a whitespace-only message", { message: " \n\t " }],
    ["no message", {}],
  ])("rejects %s without creating anything", async (_label, options) => {
    const create = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );
    const { host } = setUp(localBackend);

    await expect(
      host.conversation.start!(options as { message: string }),
    ).rejects.toThrow("first message");
    expect(create).not.toHaveBeenCalled();
  });

  it("rejects after the App is deactivated, without creating anything", async () => {
    const create = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );
    const { host } = setUp(localBackend);

    host.dispose();

    await expect(
      host.conversation.start!({ message: MESSAGE }),
    ).rejects.toThrow("no longer active");
    expect(create).not.toHaveBeenCalled();
  });

  it("creates nothing when the App is deactivated while the launch resolves", async () => {
    // Arrange: hold the agent-profile lookup the launch waits on.
    let releaseProfiles!: () => void;
    listAgentProfilesMock.mockReturnValue(
      new Promise((resolve) => {
        releaseProfiles = () =>
          resolve({ profiles: [PROFILE], active_agent_profile_id: PROFILE.id });
      }),
    );
    const create = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );
    const { host } = setUp(localBackend);

    // Act
    const started = host.conversation.start!({ message: MESSAGE });
    await vi.waitFor(() => expect(listAgentProfilesMock).toHaveBeenCalled());
    host.dispose();
    releaseProfiles();

    // Assert
    await expect(started).rejects.toThrow("no longer active");
    expect(create).not.toHaveBeenCalled();
  });

  it("passes a failed create on to the App", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockRejectedValue(new Error("Agent server is unreachable"));
    const { host } = setUp(localBackend);

    await expect(
      host.conversation.start!({ message: MESSAGE }),
    ).rejects.toThrow("Agent server is unreachable");
  });

  it("is absent when the host has no way to create conversations", () => {
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });

    const host = createCanvasExtensionConversationHost({
      extensionName: "game-studio",
      environment: getActiveBackend(),
    });

    expect(host.conversation.start).toBeUndefined();
    expect(typeof host.conversation.watch).toBe("function");
  });
});
