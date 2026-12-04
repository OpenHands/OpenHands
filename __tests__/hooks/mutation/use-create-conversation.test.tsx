import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { useCreateConversation } from "#/hooks/mutation/use-create-conversation";
import { SuggestedTask } from "#/utils/types";
import {
  getStoredConversationMetadata,
  removeStoredConversationMetadata,
} from "#/api/conversation-metadata-store";
import { AGENT_PROFILES_QUERY_KEYS } from "#/hooks/query/query-keys";
import {
  clearPendingHomeModelPick,
  hasPendingHomeModelPick,
  markHomeModelPick,
} from "#/stores/home-model-pick";

vi.mock("#/hooks/use-tracking", () => ({
  useTracking: () => ({
    trackConversationCreated: vi.fn(),
  }),
}));

// The default→agent_settings downgrade is local-only (#1571 review); default
// to local so the existing (pre-review) assertions below are unaffected, and
// override per-test to exercise the cloud path.
interface MockActiveBackend {
  backend: { id: string; kind: "local" | "cloud" };
  orgId: string | null;
}
const mockUseActiveBackend = vi.fn<() => MockActiveBackend>(() => ({
  backend: { id: "local-1", kind: "local" },
  orgId: null,
}));
vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => mockUseActiveBackend(),
}));

// The hook stamps the active LLM profile onto the conversation (#1082).
// Mock it so the captured value is deterministic — the real hook fires a
// query the global MSW layer would answer non-deterministically under test
// timing.
const { useLlmProfilesMock } = vi.hoisted(() => ({
  useLlmProfilesMock: vi.fn(() => ({
    data: { active_profile: null as string | null },
  })),
}));
vi.mock("#/hooks/query/use-llm-profiles", () => ({
  useLlmProfiles: () => useLlmProfilesMock(),
}));

// The hook warms the agent-profiles cache; the launch path itself awaits the
// list via ensureQueryData (so it can't race a cold cache). Mock the hook to a
// no-op and drive launches through the service mock below.
vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => ({ data: undefined }),
}));

// Settings + meta-profiles: default to "Run on first message" OFF so the
// existing payload-snapshot assertions are unaffected. Per-test overrides
// flip the toggle on to exercise the route-at-start stamp / suppression.
const { useSettingsMock, useMetaProfilesMock } = vi.hoisted(() => ({
  useSettingsMock: vi.fn<() => { data: unknown }>(() => ({ data: undefined })),
  useMetaProfilesMock: vi.fn<() => { data: unknown }>(() => ({
    data: undefined,
  })),
}));
vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => useSettingsMock(),
}));
vi.mock("#/hooks/query/use-meta-profiles", () => ({
  useMetaProfiles: () => useMetaProfilesMock(),
}));

// The launch path resolves the active AgentProfile by awaiting
// `AgentProfilesService.listProfiles` through the query cache (#3727).
// Default: the seeded `default` profile is active, as a server keeps it.
const DEFAULT_PROFILE = {
  id: "profile-default",
  name: "default",
  agent_kind: "openhands",
  revision: 1,
  llm_profile_ref: "default",
  mcp_server_refs: null,
};
const { listAgentProfilesMock, getAgentProfileMock } = vi.hoisted(() => ({
  listAgentProfilesMock: vi.fn(),
  getAgentProfileMock: vi.fn(),
}));
vi.mock("#/api/agent-profiles-service/agent-profiles-service.api", () => ({
  __esModule: true,
  default: {
    listProfiles: listAgentProfilesMock,
    getProfile: getAgentProfileMock,
  },
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME: "default",
}));
listAgentProfilesMock.mockResolvedValue({
  profiles: [DEFAULT_PROFILE],
  active_agent_profile_id: DEFAULT_PROFILE.id,
});
getAgentProfileMock.mockResolvedValue({
  name: "default",
  profile: DEFAULT_PROFILE,
});

vi.mock(
  "#/hooks/use-migrate-default-agent-profile",
  async (importOriginal) => ({
    ...(await importOriginal<
      typeof import("#/hooks/use-migrate-default-agent-profile")
    >()),
    ensureDefaultAgentProfileMigrated: vi.fn().mockResolvedValue(true),
  }),
);

// LLM-profile service: real listProfiles calls (the llmProfileExists
// validation — see use-create-conversation.ts) so it can be asserted per-test.
const listLlmProfilesMock = vi.fn();
vi.mock("#/api/profiles-service/profiles-service.api", () => ({
  __esModule: true,
  default: {
    listProfiles: (...args: unknown[]) => listLlmProfilesMock(...args),
  },
}));
listLlmProfilesMock.mockResolvedValue({ profiles: [], active_profile: null });

describe("useCreateConversation", () => {
  afterEach(() => {
    // Restore the default (`default` active) so the overrides below don't
    // leak into the other create-call assertions.
    mockUseActiveBackend.mockReturnValue({
      backend: { id: "local-1", kind: "local" as const },
      orgId: null,
    });
    listAgentProfilesMock.mockReset();
    listAgentProfilesMock.mockResolvedValue({
      profiles: [DEFAULT_PROFILE],
      active_agent_profile_id: DEFAULT_PROFILE.id,
    });
    getAgentProfileMock.mockReset();
    getAgentProfileMock.mockResolvedValue({
      name: "default",
      profile: DEFAULT_PROFILE,
    });
    listLlmProfilesMock.mockReset();
    listLlmProfilesMock.mockResolvedValue({
      profiles: [],
      active_profile: null,
    });
    useLlmProfilesMock.mockReturnValue({ data: { active_profile: null } });
    useSettingsMock.mockReturnValue({ data: undefined });
    useMetaProfilesMock.mockReturnValue({ data: undefined });
    clearPendingHomeModelPick("local-1", null);
    clearPendingHomeModelPick("cloud-1", null);
    removeStoredConversationMetadata("conv-with-plugins");
    removeStoredConversationMetadata("conv-ref-stamp");
    removeStoredConversationMetadata("conv-dropdown-override");
  });

  it("passes suggested tasks to the V1 create conversation API", async () => {
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        created_by_user_id: null,
        status: "READY",
        detail: null,
        app_conversation_id: null,
        agent_server_url: "http://agent-server.local",
        request: {
          initial_message: {
            role: "user",
            content: [{ type: "text", text: "Please address the comments" }],
          },
          processors: [],
          llm_model: null,
          selected_repository: null,
          selected_branch: null,
          git_provider: "github",
          suggested_task: null,
          title: null,
          trigger: null,
          pr_number: [],
          parent_conversation_id: null,
          agent_type: "default",
        },
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      });

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    const suggestedTask: SuggestedTask = {
      git_provider: "github",
      issue_number: 42,
      repo: "owner/repo",
      title: "Resolve comments",
      task_type: "UNRESOLVED_COMMENTS",
    };

    await result.current.mutateAsync({
      query: "Please address the comments",
      repository: {
        name: "owner/repo",
        gitProvider: "github",
        branch: "main",
      },
      conversationInstructions: "Focus on review comments",
      suggestedTask,
    });

    await waitFor(() => {
      expect(createConversationSpy).toHaveBeenCalledWith({
        initialUserMsg: "Please address the comments",
        conversationInstructions: "Focus on review comments",
        plugins: undefined,
        metadata: {
          selected_repository: "owner/repo",
          selected_branch: "main",
          git_provider: "github",
        },
        workingDirOverride: undefined,
        workspaceMode: undefined,
        parentConversationId: undefined,
        agentType: undefined,
        agentProfileId: DEFAULT_PROFILE.id,
        agentProfileKind: "openhands",
        agentLlmProfileRef: "default",
      });
    });
  });

  it.each([
    {
      case: "names the git provider connection the repository came from",
      repository: {
        name: "team/app",
        gitProvider: "gitlab" as const,
        branch: "main",
        gitProviderId: 9,
      },
      expected: {
        selected_repository: "team/app",
        selected_branch: "main",
        git_provider: "gitlab",
        git_provider_id: 9,
      },
    },
    {
      case: "sends no connection when none was picked",
      repository: {
        name: "team/app",
        gitProvider: "gitlab" as const,
        branch: "main",
      },
      expected: {
        selected_repository: "team/app",
        selected_branch: "main",
        git_provider: "gitlab",
      },
    },
  ])("$case", async ({ repository, expected }) => {
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        status: "READY",
        app_conversation_id: null,
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hello", repository });

    await waitFor(() => {
      expect(createConversationSpy.mock.lastCall?.[0]?.metadata).toStrictEqual(
        expected,
      );
    });
  });

  it("suppresses route-at-start on cloud when suppressRouterAtStart is passed by the home launcher", async () => {
    // "Run on first message" is on and a router is active, so a plain launch
    // would stamp the suffix — but the home launcher explicitly passes
    // `suppressRouterAtStart: true` when a home model pick was made.
    mockUseActiveBackend.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    useSettingsMock.mockReturnValue({
      data: { run_router_at_conversation_start: true },
    });
    useMetaProfilesMock.mockReturnValue({
      data: { active_meta_profile: "balanced" },
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: null,
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({
      query: "hi",
      suppressRouterAtStart: true,
    });

    const call = createConversationSpy.mock.lastCall?.[0] ?? {};
    expect(call).not.toHaveProperty("runRouterAtConversationStart");
    expect(call).not.toHaveProperty("hasActiveMetaProfile");
    expect(call.suppressRouterAtStart).toBe(true);
  });

  it("stamps route-at-start on cloud when no home pick was made", async () => {
    mockUseActiveBackend.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    useSettingsMock.mockReturnValue({
      data: { run_router_at_conversation_start: true },
    });
    useMetaProfilesMock.mockReturnValue({
      data: { active_meta_profile: "balanced" },
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: null,
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hi" });

    const call = createConversationSpy.mock.lastCall?.[0] ?? {};
    expect(call.runRouterAtConversationStart).toBe(true);
    expect(call.hasActiveMetaProfile).toBe(true);
  });

  it("does not suppress route-at-start or consume a pending home pick on a non-home launch (#19138)", async () => {
    // A pending home model pick is owned by the home composer. A non-home
    // launch (sidebar "New conversation", task-row launch, planning chat) calls
    // `createConversation` without `suppressRouterAtStart` and must neither
    // suppress route-at-start nor consume the pending home pick.
    mockUseActiveBackend.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    useSettingsMock.mockReturnValue({
      data: { run_router_at_conversation_start: true },
    });
    useMetaProfilesMock.mockReturnValue({
      data: { active_meta_profile: "balanced" },
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: null,
        agent_server_url: "http://agent-server.local",
      } as never);

    markHomeModelPick("cloud-1", null, "fast");
    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    // Non-home caller launches without `suppressRouterAtStart`.
    await result.current.mutateAsync({ query: "from-sidebar" });

    const nonHomeCall = createConversationSpy.mock.lastCall?.[0] ?? {};
    expect(nonHomeCall.runRouterAtConversationStart).toBe(true);
    expect(nonHomeCall).not.toHaveProperty("suppressRouterAtStart");
    // The home composer's pending pick is still intact for the actual home send.
    expect(hasPendingHomeModelPick("cloud-1", null)).toBe(true);
  });

  it("launches new local conversations from the active AgentProfile (#3727)", async () => {
    listAgentProfilesMock.mockResolvedValue({
      profiles: [],
      active_agent_profile_id: "profile-abc",
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-1",
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hello" });

    await waitFor(() => {
      const call = createConversationSpy.mock.lastCall;
      expect(call?.[0]?.sandboxId).toBeUndefined();
      expect(call?.[0]?.agentProfileId).toBe("profile-abc");
    });
  });

  it("awaits the profiles fetch so an early send still launches from the active profile", async () => {
    // A send fired before the home profiles query resolves must block on the
    // fetch, not fall through to the agent_settings path (#1571 review F2).
    let resolveList: (value: unknown) => void = () => {};
    listAgentProfilesMock.mockReturnValue(
      new Promise((resolve) => {
        resolveList = resolve;
      }),
    );
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-1",
        agent_server_url: "http://agent-server.local",
      } as never);
    // Spies persist across tests in this file; drop earlier calls so the
    // not-yet-called assertion below sees only this launch.
    createConversationSpy.mockClear();

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    const pending = result.current.mutateAsync({ query: "hello" });
    expect(createConversationSpy).not.toHaveBeenCalled();

    resolveList({ profiles: [], active_agent_profile_id: "profile-late" });
    await pending;

    const call = createConversationSpy.mock.lastCall;
    expect(call?.[0]?.agentProfileId).toBe("profile-late");
  });

  it("does not downgrade when the profiles fetch fails", async () => {
    const profileError = new Error("profile endpoint unavailable");
    listAgentProfilesMock.mockRejectedValue(profileError);
    const createConversationSpy = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );
    createConversationSpy.mockClear();

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await expect(result.current.mutateAsync({ query: "hello" })).rejects.toBe(
      profileError,
    );
    expect(createConversationSpy).not.toHaveBeenCalled();
  });

  it("invalidates the conversation list and start-tasks queries on success", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockResolvedValue({
      id: "task-id",
      created_by_user_id: null,
      status: "READY",
      detail: null,
      app_conversation_id: "conv-1",
      agent_server_url: "http://agent-server.local",
      request: {
        initial_message: null,
        processors: [],
        llm_model: null,
        selected_repository: null,
        selected_branch: null,
        git_provider: "github",
        suggested_task: null,
        title: null,
        trigger: null,
        pr_number: [],
        parent_conversation_id: null,
        agent_type: "default",
      },
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    });

    const queryClient = new QueryClient();
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={queryClient}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({});

    await waitFor(() => {
      expect(invalidateSpy).toHaveBeenCalledWith({
        queryKey: ["user", "conversations"],
      });
      expect(invalidateSpy).toHaveBeenCalledWith({
        queryKey: ["start-tasks"],
      });
    });
  });

  it("persists explicitly-attached plugins (coordinates only) to conversation metadata at creation", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockResolvedValue({
      id: "task-id",
      created_by_user_id: null,
      status: "READY",
      detail: null,
      app_conversation_id: "conv-with-plugins",
      agent_server_url: "http://agent-server.local",
      request: {
        initial_message: null,
        processors: [],
        llm_model: null,
        selected_repository: null,
        selected_branch: null,
        git_provider: "github",
        suggested_task: null,
        title: null,
        trigger: null,
        pr_number: [],
        parent_conversation_id: null,
        agent_type: "default",
      },
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
    });

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({
      plugins: [
        {
          source: "github:o/a",
          ref: null,
          repo_path: "plugins/a",
          parameters: { token: "secret" },
        },
      ],
    });

    await waitFor(() =>
      expect(
        getStoredConversationMetadata("conv-with-plugins")?.plugins,
      ).toEqual([{ source: "github:o/a", ref: null, repo_path: "plugins/a" }]),
    );
  });

  it("keeps the profile path for an ACP `default` profile (agent_settings can't carry ACP config)", async () => {
    // The default→agent_settings shortcut is OpenHands-only: activation is
    // pointer-only, so global agent_settings is stale (still OpenHands) for an
    // active ACP profile — routing it via agent_settings would launch the wrong
    // agent. An ACP `default` must resolve server-side via agent_profile_id.
    listAgentProfilesMock.mockResolvedValue({
      profiles: [
        {
          id: "profile-acp-default",
          name: "default",
          agent_kind: "acp",
          revision: 1,
          llm_profile_ref: null,
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: "profile-acp-default",
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-1",
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hello" });

    const call = createConversationSpy.mock.lastCall;
    expect(call?.[0]?.agentProfileId).toBe("profile-acp-default");
    expect(call?.[0]?.agentProfileKind).toBe("acp");
  });

  it("launches the seeded `default` profile from its resolved id on cloud (no agent_settings fallback exists there) (#1571)", async () => {
    // The local-only downgrade exists to preserve canvas-only enrichments that
    // only ride the agent_settings path; cloud has no such payload, so the
    // seeded `default` must always launch via agent_profile_id there — a
    // downgrade there would send agent_profile_id: null and the conversation
    // would never get `launched_agent_profile` stamped.
    mockUseActiveBackend.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    listAgentProfilesMock.mockResolvedValue({
      profiles: [
        {
          id: "profile-default",
          name: "default",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: "gpt",
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: "profile-default",
    });
    listLlmProfilesMock.mockResolvedValue({
      profiles: [{ name: "gpt" }],
      active_profile: "gpt",
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-1",
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hello" });

    const call = createConversationSpy.mock.lastCall;
    expect(call?.[0]?.agentProfileId).toBe("profile-default");
  });

  it("stamps the launched openhands profile's llm_profile_ref into conversation metadata (#1082)", async () => {
    // A named (non-default) profile launches via the profile path when no
    // dropdown selection exists (active_profile null — a differing selection
    // would win the launch instead, #16539) and runs its own llm_profile_ref,
    // so the switcher pill must name the ref, not the hook's stale cached
    // active profile.
    useLlmProfilesMock.mockReturnValue({
      data: { active_profile: "standalone-active" },
    });
    listAgentProfilesMock.mockResolvedValue({
      profiles: [
        {
          id: "profile-custom",
          name: "My Profile",
          agent_kind: "openhands",
          revision: 2,
          llm_profile_ref: "claude",
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: "profile-custom",
    });
    listLlmProfilesMock.mockResolvedValue({
      profiles: [{ name: "claude" }],
      active_profile: null,
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-ref-stamp",
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hello" });

    const call = createConversationSpy.mock.lastCall;
    expect(call?.[0]?.agentProfileId).toBe("profile-custom");
    await waitFor(() =>
      expect(
        getStoredConversationMetadata("conv-ref-stamp")?.active_profile,
      ).toBe("claude"),
    );
  });

  it("keeps the named profile path when the dropdown selection matches its pinned ref (#16539)", async () => {
    listAgentProfilesMock.mockResolvedValue({
      profiles: [
        {
          id: "profile-luna",
          name: "openhands-luna",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: "pinned-model",
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: "profile-luna",
    });
    listLlmProfilesMock.mockResolvedValue({
      profiles: [{ name: "pinned-model" }],
      active_profile: "pinned-model",
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-1",
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hello" });

    const call = createConversationSpy.mock.lastCall;
    expect(call?.[0]?.agentProfileId).toBe("profile-luna");
  });

  it("keeps an explicitly-picked agent profile over the dropdown selection (#16539)", async () => {
    // An explicit `agentProfileId` (the in-conversation profile picker) is a
    // deliberate profile pick — its pinned ref stays authoritative even when
    // the account-wide active LLM profile differs.
    listAgentProfilesMock.mockResolvedValue({
      profiles: [
        {
          id: "profile-luna",
          name: "openhands-luna",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: "pinned-model",
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: null,
    });
    listLlmProfilesMock.mockResolvedValue({
      profiles: [{ name: "pinned-model" }, { name: "selected-model" }],
      active_profile: "selected-model",
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-1",
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({
      query: "hello",
      agentProfileId: "profile-luna",
    });

    const call = createConversationSpy.mock.lastCall;
    expect(call?.[0]?.agentProfileId).toBe("profile-luna");
  });

  it("keeps the named profile path on cloud regardless of the active LLM profile (#16539)", async () => {
    // The dropdown override is local-only, like the other downgrades: cloud
    // has no agent_settings payload to fall back to.
    mockUseActiveBackend.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    listAgentProfilesMock.mockResolvedValue({
      profiles: [
        {
          id: "profile-luna",
          name: "openhands-luna",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: "pinned-model",
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: "profile-luna",
    });
    listLlmProfilesMock.mockResolvedValue({
      profiles: [{ name: "pinned-model" }, { name: "selected-model" }],
      active_profile: "selected-model",
    });
    const createConversationSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue({
        id: "task-id",
        app_conversation_id: "conv-1",
        agent_server_url: "http://agent-server.local",
      } as never);

    const { result } = renderHook(() => useCreateConversation(), {
      wrapper: ({ children }) => (
        <QueryClientProvider client={new QueryClient()}>
          {children}
        </QueryClientProvider>
      ),
    });

    await result.current.mutateAsync({ query: "hello" });

    const call = createConversationSpy.mock.lastCall;
    expect(call?.[0]?.agentProfileId).toBe("profile-luna");
  });

  describe("the home LLM selection", () => {
    const luna = {
      id: "profile-luna",
      name: "openhands-luna",
      agent_kind: "openhands",
      revision: 1,
      llm_profile_ref: "pinned-model",
      mcp_server_refs: null,
    };

    async function launch(
      variables: { agentProfileId?: string; llmProfile?: string } = {},
    ) {
      const createConversationSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockResolvedValue({
          id: "task-id",
          app_conversation_id: "conv-dropdown-override",
          agent_server_url: "http://agent-server.local",
        } as never);
      const { result } = renderHook(() => useCreateConversation(), {
        wrapper: ({ children }) => (
          <QueryClientProvider client={new QueryClient()}>
            {children}
          </QueryClientProvider>
        ),
      });
      await result.current.mutateAsync({ query: "hello", ...variables });
      return createConversationSpy.mock.lastCall?.[0];
    }

    it("runs a named profile's own LLM over the active LLM profile", async () => {
      listAgentProfilesMock.mockResolvedValue({
        profiles: [luna],
        active_agent_profile_id: "profile-luna",
      });
      listLlmProfilesMock.mockResolvedValue({
        profiles: [{ name: "pinned-model" }, { name: "selected-model" }],
        active_profile: "selected-model",
      });

      const call = await launch();

      expect(call?.agentProfileId).toBe("profile-luna");
      expect(call?.agentLlmProfileOverride).toBeUndefined();
      expect(call?.agentLlmProfileRef).toBe("pinned-model");
      await waitFor(() =>
        expect(
          getStoredConversationMetadata("conv-dropdown-override")
            ?.active_profile,
        ).toBe("pinned-model"),
      );
    });

    it("runs the active LLM profile when the profile's ref is missing", async () => {
      listAgentProfilesMock.mockResolvedValue({
        profiles: [luna],
        active_agent_profile_id: null,
      });
      listLlmProfilesMock.mockResolvedValue({
        profiles: [{ name: "selected-model" }],
        active_profile: "selected-model",
      });

      const call = await launch({ agentProfileId: "profile-luna" });

      expect(call?.agentProfileId).toBe("profile-luna");
      expect(call?.agentLlmProfileOverride).toBe("selected-model");
    });

    it("leaves a missing ref with no LLM selected for the server to report", async () => {
      listAgentProfilesMock.mockResolvedValue({
        profiles: [luna],
        active_agent_profile_id: "profile-luna",
      });
      listLlmProfilesMock.mockResolvedValue({
        profiles: [],
        active_profile: null,
      });

      const call = await launch();

      expect(call?.agentProfileId).toBe("profile-luna");
      expect(call).not.toHaveProperty("agentLlmProfileOverride");
    });

    it("keeps an explicit pick on its pinned ref", async () => {
      listAgentProfilesMock.mockResolvedValue({
        profiles: [luna],
        active_agent_profile_id: null,
      });
      listLlmProfilesMock.mockResolvedValue({
        profiles: [{ name: "pinned-model" }, { name: "selected-model" }],
        active_profile: "selected-model",
      });

      const call = await launch({ agentProfileId: "profile-luna" });

      expect(call?.agentProfileId).toBe("profile-luna");
      expect(call).not.toHaveProperty("agentLlmProfileOverride");
      expect(call?.agentLlmProfileRef).toBe("pinned-model");
    });

    it("launches the seeded `default` by id like any other profile", async () => {
      listLlmProfilesMock.mockResolvedValue({
        profiles: [{ name: "default" }, { name: "selected-model" }],
        active_profile: "selected-model",
      });

      const call = await launch();

      expect(call?.agentProfileId).toBe(DEFAULT_PROFILE.id);
      expect(call?.agentLlmProfileOverride).toBe("selected-model");
    });

    it("sends no override to cloud", async () => {
      mockUseActiveBackend.mockReturnValue({
        backend: { id: "cloud-1", kind: "cloud" },
        orgId: null,
      });
      listAgentProfilesMock.mockResolvedValue({
        profiles: [luna],
        active_agent_profile_id: "profile-luna",
      });
      listLlmProfilesMock.mockResolvedValue({
        profiles: [{ name: "pinned-model" }, { name: "selected-model" }],
        active_profile: "selected-model",
      });

      const call = await launch();

      expect(call?.agentProfileId).toBe("profile-luna");
      expect(call).not.toHaveProperty("agentLlmProfileOverride");
    });

    it.each([
      {
        backend: "local",
        picked: { agentLlmProfileOverride: "fast-pick" },
        saved: { agentLlmProfileRef: "pinned-model" },
      },
      {
        backend: "cloud",
        picked: { llmProfile: "fast-pick" },
        saved: {},
      },
    ] as const)(
      "runs a Home model pick on the same $backend agent profile once, then its saved LLM",
      async ({ backend, picked, saved }) => {
        mockUseActiveBackend.mockReturnValue({
          backend: { id: `${backend}-1`, kind: backend },
          orgId: null,
        });
        listAgentProfilesMock.mockResolvedValue({
          profiles: [luna],
          active_agent_profile_id: "profile-luna",
        });
        listLlmProfilesMock.mockResolvedValue({
          profiles: [{ name: "pinned-model" }, { name: "fast-pick" }],
          active_profile: "pinned-model",
        });

        const pickedCall = await launch({ llmProfile: "fast-pick" });
        const nextCall = await launch();

        expect(pickedCall).toMatchObject({
          agentProfileId: "profile-luna",
          ...picked,
        });
        expect(nextCall).toMatchObject({
          agentProfileId: "profile-luna",
          ...saved,
        });
        expect(nextCall).not.toHaveProperty("llmProfile");
        expect(nextCall).not.toHaveProperty("agentLlmProfileOverride");
      },
    );

    it("keeps the picked cloud agent profile when its own LLM profile is gone", async () => {
      mockUseActiveBackend.mockReturnValue({
        backend: { id: "cloud-1", kind: "cloud" },
        orgId: null,
      });
      listAgentProfilesMock.mockResolvedValue({
        profiles: [luna],
        active_agent_profile_id: "profile-luna",
      });
      listLlmProfilesMock.mockResolvedValue({
        profiles: [{ name: "fast-pick" }],
        active_profile: "fast-pick",
      });

      const call = await launch({ llmProfile: "fast-pick" });

      expect(call).toMatchObject({
        agentProfileId: "profile-luna",
        llmProfile: "fast-pick",
      });
    });

    it("never sends an LLM profile with a cloud ACP agent profile", async () => {
      mockUseActiveBackend.mockReturnValue({
        backend: { id: "cloud-1", kind: "cloud" },
        orgId: null,
      });
      listAgentProfilesMock.mockResolvedValue({
        profiles: [
          {
            ...luna,
            id: "profile-acp",
            agent_kind: "acp",
            llm_profile_ref: null,
          },
        ],
        active_agent_profile_id: "profile-acp",
      });

      const call = await launch({ llmProfile: "fast-pick" });

      expect(call?.agentProfileId).toBe("profile-acp");
      expect(call).not.toHaveProperty("llmProfile");
    });
  });
});
