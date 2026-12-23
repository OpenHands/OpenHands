import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  getStoredConversationMetadata,
  setStoredConversationMetadata,
} from "#/api/conversation-metadata-store";
import { CONVERSATION_CONFIGURATION_QUERY_KEYS } from "#/hooks/query/query-keys";

const useOptionalConversationIdMock = vi.fn();
const useActiveConversationMock = vi.fn();
const useLlmProfilesMock = vi.fn();
const listConversationLlmProfilesMock = vi.hoisted(() => vi.fn());
const getModelRouterMock = vi.hoisted(() => vi.fn());
vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      listConversationLlmProfiles: listConversationLlmProfilesMock,
      getModelRouter: getModelRouterMock,
    },
  }),
);
const switchAndLog = vi.fn();
const setHomeLlmProfile = vi.fn();
const setHomeReasoningSelection = vi.fn();
const clearActiveProfile = vi.fn((id: string) => {
  delete modelStoreState.activeProfileByConversation[id];
});

const freshModelStoreState = () => ({
  activeProfileByConversation: {} as Record<string, string>,
  homeLlmProfile: null as string | null,
  homeReasoningSelection: null as {
    profileName: string;
    effort: string;
  } | null,
  setHomeLlmProfile,
  setHomeReasoningSelection,
  clearActiveProfile,
});

let modelStoreState: ReturnType<typeof freshModelStoreState> =
  freshModelStoreState();

const useIsMutatingMock = vi.fn().mockReturnValue(0);
vi.mock("@tanstack/react-query", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@tanstack/react-query")>();
  return {
    ...actual,
    useIsMutating: (...args: unknown[]) => useIsMutatingMock(...args),
  };
});

vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => useOptionalConversationIdMock(),
}));
vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => useActiveConversationMock(),
}));
vi.mock("#/hooks/query/use-llm-profiles", () => ({
  useLlmProfiles: () => useLlmProfilesMock(),
}));
vi.mock("#/hooks/mutation/use-switch-llm-profile-and-log", () => ({
  useSwitchLlmProfileAndLog: () => ({ switchAndLog, isPending: false }),
}));
vi.mock("#/stores/model-store", () => ({
  // `selectProfile` and the reconciliation effect write via getState()
  // (the synchronous, non-reactive path); the hook subscription form is
  // still used for reactive reads elsewhere.
  useModelStore: Object.assign(
    (selector: (s: typeof modelStoreState) => unknown) =>
      selector(modelStoreState),
    { getState: () => modelStoreState },
  ),
}));
// The org-permission check reads the active backend from a context this
// wrapper-less harness doesn't provide; drive it per test instead.
const useCanManageOrgProfilesMock = vi.fn();
vi.mock("#/hooks/use-can-manage-org-profiles", () => ({
  useCanManageOrgProfiles: () => useCanManageOrgProfilesMock(),
}));

const useAgentProfilesMock = vi.fn();
vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => useAgentProfilesMock(),
}));
const backendKind = vi.hoisted(() => ({
  id: "b1",
  kind: "local",
  orgId: null as string | null,
}));
vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: { id: backendKind.id, kind: backendKind.kind },
    orgId: backendKind.orgId,
  }),
}));
const updateAgentProfileMock = vi.hoisted(() => vi.fn());
vi.mock("#/hooks/mutation/sync-agent-profiles", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/hooks/mutation/sync-agent-profiles")
  >()),
  updateAgentProfile: updateAgentProfileMock,
}));
// The instance config a cloud backend reports, mocked at the service: it is
// what tells a self-hosted instance with Agent Profiles off from OpenHands Cloud.
const fetchCloudIntegrationsConfigMock = vi.hoisted(() => vi.fn());
vi.mock("#/api/cloud/settings-service.api", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/api/cloud/settings-service.api")
  >()),
  fetchCloudIntegrationsConfig: fetchCloudIntegrationsConfigMock,
}));

const projects = vi.hoisted(() => ({ enabled: false }));
vi.mock("#/hooks/query/use-experimental-features", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/hooks/query/use-experimental-features")
  >()),
  useExperimentalFeatures: () => ({
    data: [{ key: "projects", enabled: projects.enabled }],
  }),
}));

// eslint-disable-next-line import/first
import {
  clearPendingHomeModelPick,
  hasPendingHomeModelPick,
  useChatInputLlmProfileState,
} from "#/hooks/use-chat-input-llm-profile-state";

// The hook reads the switch's pending state via `useIsMutating`, which needs a
// QueryClient in context (the switch mutation itself is mocked out above).
const renderState = () => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  const rendered = renderHook(() => useChatInputLlmProfileState(), {
    wrapper: ({ children }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
  return { ...rendered, queryClient };
};

const PROFILES = [
  { name: "Fast", model: "gpt-4o-mini", base_url: null, api_key_set: true },
  { name: "Smart", model: "claude-opus", base_url: null, api_key_set: true },
];

describe("useChatInputLlmProfileState", () => {
  beforeEach(() => {
    switchAndLog.mockReset();
    setHomeLlmProfile.mockReset();
    setHomeReasoningSelection.mockReset();
    modelStoreState = freshModelStoreState();
    useOptionalConversationIdMock.mockReturnValue({ conversationId: "c1" });
    useActiveConversationMock.mockReturnValue({ data: undefined });
    useLlmProfilesMock.mockReturnValue({
      data: { profiles: PROFILES, active_profile: "Fast" },
      isLoading: false,
    });
    listConversationLlmProfilesMock.mockReset();
    listConversationLlmProfilesMock.mockResolvedValue({
      profiles: PROFILES,
      active_profile: "Fast",
    });
    getModelRouterMock.mockReset();
    getModelRouterMock.mockResolvedValue({
      enabled: true,
      routes: PROFILES.map((profile) => ({
        name: profile.name,
        model: profile.model,
      })),
      selection: null,
      last_route_name: null,
    });
    useCanManageOrgProfilesMock.mockReset();
    // Local backends always own their profiles.
    useCanManageOrgProfilesMock.mockReturnValue(true);
    useAgentProfilesMock.mockReturnValue({ data: undefined });
    updateAgentProfileMock.mockReset();
    fetchCloudIntegrationsConfigMock.mockReset();
    // OpenHands Cloud, which runs agent profiles.
    fetchCloudIntegrationsConfigMock.mockResolvedValue({
      deploymentMode: "cloud",
      isAgentProfilesEnabled: false,
    });
    backendKind.id = "b1";
    backendKind.kind = "local";
    backendKind.orgId = null;
    clearPendingHomeModelPick();
    useIsMutatingMock.mockReturnValue(0);
    window.localStorage.clear();
    projects.enabled = false;
  });

  const activeAgent = (
    name: string,
    llmProfileRef: string,
    overrides: Record<string, unknown> = {},
  ) =>
    useAgentProfilesMock.mockReturnValue({
      data: {
        profiles: [
          {
            id: `id-${name}`,
            name,
            agent_kind: "openhands",
            llm_profile_ref: llmProfileRef,
            ...overrides,
          },
        ],
        active_agent_profile_id: `id-${name}`,
      },
    });

  it("shows the active agent profile's own LLM on the home page", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    activeAgent("reviewer", "Smart");

    const { result } = renderState();

    expect(result.current.currentProfileName).toBe("Smart");
  });

  it("scopes home LLM choices to the active agent profile access list", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    activeAgent("reviewer", "Smart", {
      available_llm_profile_refs: ["Smart"],
    });

    const { result } = renderState();

    expect(result.current.profiles.map((profile) => profile.name)).toEqual([
      "Smart",
    ]);
    expect(result.current.currentProfileName).toBe("Smart");
  });

  it("allows every home LLM profile when the active agent profile says all", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    activeAgent("reviewer", "Smart", {
      available_llm_profile_refs: "all",
    });

    const { result } = renderState();

    expect(result.current.profiles.map((profile) => profile.name)).toEqual([
      "Fast",
      "Smart",
    ]);
  });

  it("exposes all home LLM profiles when available_llm_profile_refs is unset (server-seeded default)", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    activeAgent("default", "default", {
      available_llm_profile_refs: null,
    });

    const { result } = renderState();

    expect(result.current.profiles.map((profile) => profile.name)).toEqual([
      "Fast",
      "Smart",
    ]);
    expect(result.current.currentProfileName).toBe("Fast");
  });

  it("saves a home pick as a named agent profile's own LLM", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    activeAgent("reviewer", "Smart");

    const { result } = renderState();
    result.current.selectProfile("Fast");

    expect(switchAndLog).not.toHaveBeenCalled();
    const [, name, change] = updateAgentProfileMock.mock.calls[0];
    expect(name).toBe("reviewer");
    expect(
      change({ agent_kind: "openhands", llm_profile_ref: "Smart" }),
    ).toEqual({ llm_profile_ref: "Fast" });
  });

  it("activates a home pick account-wide while default is active", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    activeAgent("default", "Fast");

    const { result } = renderState();
    result.current.selectProfile("Smart");

    expect(updateAgentProfileMock).not.toHaveBeenCalled();
    expect(switchAndLog).toHaveBeenCalledWith(null, "Smart");
  });

  it("treats a cloud profile named default like any other profile", async () => {
    backendKind.kind = "cloud";
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    activeAgent("default", "Smart");

    const { result } = renderState();
    await waitFor(() =>
      expect(result.current.currentProfileName).toBe("Smart"),
    );
    result.current.selectProfile("Fast");

    expect(switchAndLog).not.toHaveBeenCalled();
    expect(updateAgentProfileMock.mock.calls[0][1]).toBe("default");
  });

  describe("on a self-hosted instance with Agent Profiles turned off", () => {
    beforeEach(() => {
      backendKind.kind = "cloud";
      useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
      fetchCloudIntegrationsConfigMock.mockResolvedValue({
        deploymentMode: "self_hosted",
        isAgentProfilesEnabled: false,
      });
      // Activated before the feature was turned off.
      activeAgent("reviewer", "Smart");
    });

    it("names the active LLM profile, not the activated agent profile's", async () => {
      const { result } = renderState();

      await waitFor(() =>
        expect(result.current.currentProfileName).toBe("Fast"),
      );
    });

    it("holds an owner's home pick for the next launch instead of activating it org-wide", async () => {
      const { result } = renderState();
      // Until the instance config arrives the pill still names "Smart".
      await waitFor(() =>
        expect(result.current.currentProfileName).toBe("Fast"),
      );

      result.current.selectProfile("Smart");

      expect(setHomeLlmProfile).toHaveBeenCalledWith("Smart");
      expect(switchAndLog).not.toHaveBeenCalled();
      expect(updateAgentProfileMock).not.toHaveBeenCalled();
    });
  });

  it("uses model-router routes as the conversation profile dropdown", async () => {
    const runtimeOnlyProfile = {
      name: "RuntimeOnly",
      model: "openhands/glm-5.2",
      base_url: null,
      api_key_set: true,
    };
    const notRoutedProfile = {
      name: "NotRouted",
      model: "openai/gpt-5",
      base_url: null,
      api_key_set: true,
    };
    const duplicateRuntimeProfile = {
      name: "RuntimeOnlyCopy",
      model: "openhands/glm-5.2",
      base_url: null,
      api_key_set: true,
    };
    useLlmProfilesMock.mockReturnValue({
      data: { profiles: [PROFILES[0]], active_profile: "Fast" },
      isLoading: false,
    });
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "c1",
        conversation_url: "https://runtime.example.com",
        session_api_key: "runtime-session-key",
        llm_model: null,
      },
      isFetching: false,
    });
    listConversationLlmProfilesMock.mockResolvedValue({
      profiles: [
        PROFILES[0],
        runtimeOnlyProfile,
        duplicateRuntimeProfile,
        notRoutedProfile,
      ],
      active_profile: "Fast",
    });
    getModelRouterMock.mockResolvedValue({
      enabled: true,
      routes: [
        { name: "Fast", model: "gpt-4o-mini" },
        { name: "managed-glm", model: "glm-5.2" },
        { name: "route-only-gpt-sol-6", model: "openhands/gpt-sol-6" },
      ],
      selection: { mode: "manual", manual_route_name: "route-only-gpt-sol-6" },
      last_route_name: null,
    });

    const { result } = renderState();

    await waitFor(() =>
      expect(result.current.profiles.map((profile) => profile.name)).toEqual([
        "Fast",
        "managed-glm",
        "route-only-gpt-sol-6",
      ]),
    );
    expect(result.current.currentProfileName).toBe("route-only-gpt-sol-6");
    expect(listConversationLlmProfilesMock).toHaveBeenCalledWith("c1", {
      conversationUrl: "https://runtime.example.com",
      sessionApiKey: "runtime-session-key",
    });
  });

  it("shows the router base route default once model routing is enabled", async () => {
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "c1",
        llm_model: "openhands/gpt-6.2-sol",
      },
      isFetching: false,
    });
    listConversationLlmProfilesMock.mockResolvedValue({
      profiles: [
        {
          name: "gpt-6.2-sol",
          model: "openhands/gpt-6.2-sol",
          base_url: null,
          api_key_set: true,
        },
        {
          name: "glm-5.2",
          model: "openhands/glm-5.2",
          base_url: null,
          api_key_set: true,
        },
      ],
      active_profile: "gpt-6.2-sol",
    });
    getModelRouterMock.mockResolvedValue({
      enabled: true,
      routes: [
        { name: "default", model: "openhands/gpt-6.2-sol" },
        { name: "gpt-6.2-sol", model: "openhands/gpt-6.2-sol" },
        { name: "glm-5.2", model: "openhands/glm-5.2" },
      ],
      selection: { mode: "manual", manual_route_name: "default" },
      last_route_name: null,
    });

    const { result } = renderState();

    await waitFor(() =>
      expect(result.current.profiles.map((profile) => profile.name)).toEqual([
        "default",
        "gpt-6.2-sol",
        "glm-5.2",
      ]),
    );
    expect(result.current.currentProfileName).toBe("default");
  });

  it("keeps the launched LLM visible before any router routes exist", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "gpt-4o-mini" },
      isFetching: false,
    });
    getModelRouterMock.mockResolvedValue({
      enabled: false,
      routes: [],
      selection: null,
      last_route_name: null,
    });

    const { result } = renderState();

    await waitFor(() =>
      expect(result.current.profiles.map((profile) => profile.name)).toEqual([
        "Fast",
      ]),
    );
    expect(result.current.currentProfileName).toBe("Fast");
  });

  it("keeps one option when a routed profile and stamped profile share a model", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "gpt-sol", llm_model: "openhands/gpt-6-sol" },
      isFetching: false,
    });
    listConversationLlmProfilesMock.mockResolvedValue({
      profiles: [
        {
          name: "gpt-6-sol",
          model: "openhands/gpt-6-sol",
          base_url: null,
          api_key_set: true,
        },
        {
          name: "gpt-sol",
          model: "openhands/gpt-6-sol",
          base_url: null,
          api_key_set: true,
        },
      ],
      active_profile: "gpt-sol",
    });
    getModelRouterMock.mockResolvedValue({
      enabled: true,
      routes: [{ name: "gpt-6-sol", model: "openhands/gpt-6-sol" }],
      selection: { mode: "manual", manual_route_name: "gpt-6-sol" },
      last_route_name: null,
    });

    const { result } = renderState();

    await waitFor(() =>
      expect(result.current.profiles.map((profile) => profile.name)).toEqual([
        "gpt-6-sol",
      ]),
    );
    expect(result.current.currentProfileName).toBe("gpt-6-sol");
  });

  it("keeps distinct routed profile names that share a model", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "gpt-6-sol", llm_model: "openhands/gpt-6-sol" },
      isFetching: false,
    });
    listConversationLlmProfilesMock.mockResolvedValue({
      profiles: [
        {
          name: "gpt-6-sol",
          model: "openhands/gpt-6-sol",
          base_url: null,
          api_key_set: true,
        },
        {
          name: "gpt-sol",
          model: "openhands/gpt-6-sol",
          base_url: null,
          api_key_set: true,
        },
      ],
      active_profile: "gpt-6-sol",
    });
    getModelRouterMock.mockResolvedValue({
      enabled: true,
      routes: [
        { name: "gpt-6-sol", model: "openhands/gpt-6-sol" },
        { name: "gpt-sol", model: "openhands/gpt-6-sol" },
      ],
      selection: { mode: "manual", manual_route_name: "gpt-6-sol" },
      last_route_name: null,
    });

    const { result } = renderState();

    await waitFor(() =>
      expect(result.current.profiles.map((profile) => profile.name)).toEqual([
        "gpt-6-sol",
        "gpt-sol",
      ]),
    );
    expect(result.current.currentProfileName).toBe("gpt-6-sol");
  });

  it("falls back to model-matching when stamped profile's model differs from llm_model", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Smart", llm_model: "gpt-4o-mini" },
    });
    const { result } = renderState();
    // Stamped profile "Smart" has model "claude-opus" != "gpt-4o-mini".
    // Backend llm_model "gpt-4o-mini" matches "Fast", which wins once the
    // conversation profile list has loaded.
    await waitFor(() => expect(result.current.currentProfileName).toBe("Fast"));
  });

  it("preserves exact identity when stamped profile's model matches llm_model", () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "gpt-4o-mini" },
    });
    const { result } = renderState();
    expect(result.current.currentProfileName).toBe("Fast");
  });

  it("disambiguates two profiles sharing the same model using the stamp", () => {
    const PROFILES_WITH_SHARED_MODEL = [
      {
        name: "Fast-A",
        model: "gpt-4o-mini",
        base_url: null,
        api_key_set: true,
      },
      {
        name: "Fast-B",
        model: "gpt-4o-mini",
        base_url: null,
        api_key_set: true,
      },
    ];
    useLlmProfilesMock.mockReturnValue({
      data: { profiles: PROFILES_WITH_SHARED_MODEL, active_profile: "Fast-A" },
      isLoading: false,
    });
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast-B", llm_model: "gpt-4o-mini" },
    });
    const { result } = renderState();
    // Both profiles have model "gpt-4o-mini", stamp "Fast-B" matches model so it wins.
    expect(result.current.currentProfileName).toBe("Fast-B");
  });

  it("uses the active model-router route over stale conversation fields", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "gpt-4o-mini" },
      isFetching: false,
    });
    getModelRouterMock.mockResolvedValue({
      enabled: true,
      selection: { mode: "manual", manual_route_name: "Smart" },
      routes: [{ name: "Smart", model: "claude-opus" }],
    });

    const { result } = renderState();

    await waitFor(() => {
      expect(result.current.currentProfileName).toBe("Smart");
    });
  });

  it("falls back to the profile whose model matches the running llm_model", () => {
    useActiveConversationMock.mockReturnValue({
      data: { llm_model: "claude-opus" },
    });
    const { result } = renderState();
    expect(result.current.currentProfileName).toBe("Smart");
  });

  describe("with the judge's LLM profile saved", () => {
    const JUDGE = {
      name: "resolution_judge",
      model: "gpt-6-luna",
      base_url: null,
      api_key_set: true,
    };
    beforeEach(() => {
      useLlmProfilesMock.mockReturnValue({
        data: { profiles: [...PROFILES, JUDGE], active_profile: "Fast" },
        isLoading: false,
      });
      useActiveConversationMock.mockReturnValue({
        data: { llm_model: "gpt-6-luna" },
      });
    });

    it("names a conversation after the judge's profile while Projects is off", () => {
      const { result } = renderState();
      expect(result.current.currentProfileName).toBe("resolution_judge");
    });

    it("names it by its model, not the judge's profile, while Projects is on", () => {
      projects.enabled = true;
      const { result } = renderState();
      expect(result.current.currentProfileName).toBe("gpt-6-luna");
    });

    it("names a bridged model match ahead of the judge's exact one", () => {
      projects.enabled = true;
      useLlmProfilesMock.mockReturnValue({
        data: {
          profiles: [
            ...PROFILES,
            { ...PROFILES[0], name: "Bridged", model: "gpt-6-luna" },
            { ...JUDGE, model: "openai/gpt-6-luna" },
          ],
          active_profile: "Fast",
        },
        isLoading: false,
      });
      useActiveConversationMock.mockReturnValue({
        data: { llm_model: "openai/gpt-6-luna" },
      });
      const { result } = renderState();
      expect(result.current.currentProfileName).toBe("Bridged");
    });

    it.each([false, true])(
      "does not repair a stale stamp to the judge by model alone (router: %s)",
      async (routerEnabled) => {
        projects.enabled = true;
        const ordinary = {
          ...PROFILES[0],
          name: "ordinary",
          model: "gpt-6-luna",
        };
        const judge = { ...JUDGE, model: "openai/gpt-6-luna" };
        const profiles = [PROFILES[1], judge, ordinary];
        listConversationLlmProfilesMock.mockResolvedValue({
          profiles,
          active_profile: "Smart",
        });
        getModelRouterMock.mockResolvedValue({
          enabled: routerEnabled,
          routes: profiles,
          selection: null,
          last_route_name: null,
        });
        setStoredConversationMetadata("c1", {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          active_profile: "Smart",
        });
        useActiveConversationMock.mockReturnValue({
          data: { active_profile: "Smart", llm_model: judge.model },
          isFetching: false,
        });
        renderState();
        await waitFor(() =>
          expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
            "ordinary",
          ),
        );
      },
    );

    it.each([false, true])(
      "clears a stale stamp if only the judge matches (router: %s)",
      async (routerEnabled) => {
        projects.enabled = true;
        const profiles = [PROFILES[1], JUDGE];
        listConversationLlmProfilesMock.mockResolvedValue({
          profiles,
          active_profile: "Smart",
        });
        getModelRouterMock.mockResolvedValue({
          enabled: routerEnabled,
          routes: profiles,
          selection: null,
          last_route_name: null,
        });
        setStoredConversationMetadata("c1", {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          active_profile: "Smart",
        });
        useActiveConversationMock.mockReturnValue({
          data: { active_profile: "Smart", llm_model: JUDGE.model },
          isFetching: false,
        });
        renderState();
        await waitFor(() =>
          expect(
            getStoredConversationMetadata("c1")?.active_profile,
          ).toBeNull(),
        );
      },
    );

    it("may repair to the same profile when Projects is off", async () => {
      const profiles = [PROFILES[1], JUDGE];
      listConversationLlmProfilesMock.mockResolvedValue({
        profiles,
        active_profile: "Smart",
      });
      getModelRouterMock.mockResolvedValue({
        enabled: false,
        routes: [],
        selection: null,
        last_route_name: null,
      });
      setStoredConversationMetadata("c1", {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        active_profile: "Smart",
      });
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: "Smart", llm_model: JUDGE.model },
        isFetching: false,
      });
      renderState();
      await waitFor(() =>
        expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
          JUDGE.name,
        ),
      );
    });

    it("keeps the judge's row checked when the conversation chose it", () => {
      projects.enabled = true;
      useLlmProfilesMock.mockReturnValue({
        data: {
          profiles: [{ ...JUDGE, name: "luna" }, JUDGE],
          active_profile: "luna",
        },
        isLoading: false,
      });
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: "resolution_judge", llm_model: "gpt-6-luna" },
      });
      const { result } = renderState();
      expect(result.current.currentProfileName).toBe("resolution_judge");
      expect(result.current.profiles.map((p) => p.name)).toEqual([
        "resolution_judge",
      ]);
    });

    it("names a routed conversation by a route other than the judge's", async () => {
      projects.enabled = true;
      const luna = { ...JUDGE, name: "luna" };
      listConversationLlmProfilesMock.mockResolvedValue({
        profiles: [JUDGE, luna],
        active_profile: null,
      });
      getModelRouterMock.mockResolvedValue({
        enabled: true,
        routes: [
          { name: "resolution_judge", model: "gpt-6-luna" },
          { name: "luna", model: "gpt-6-luna" },
        ],
        selection: null,
        last_route_name: null,
      });
      const { result } = renderState();
      await waitFor(() =>
        expect(result.current.profiles.map((p) => p.name)).toEqual([
          "resolution_judge",
          "luna",
        ]),
      );
      expect(result.current.currentProfileName).toBe("luna");
    });

    it("shows the running model when only the unselected judge route matches", async () => {
      projects.enabled = true;
      const routes = [PROFILES[0], JUDGE];
      listConversationLlmProfilesMock.mockResolvedValue({
        profiles: routes,
        active_profile: null,
      });
      getModelRouterMock.mockResolvedValue({
        enabled: true,
        routes,
        selection: { mode: "auto" },
        last_route_name: null,
      });

      const { result } = renderState();
      await waitFor(() =>
        expect(result.current.profiles.map((profile) => profile.name)).toEqual([
          "Fast",
          JUDGE.name,
        ]),
      );
      expect(result.current.currentProfileName).toBe(JUDGE.model);
    });

    it("still offers the judge's profile, a normal LLM profile, on the home menu", () => {
      projects.enabled = true;
      useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
      const { result } = renderState();
      expect(result.current.profiles.map((p) => p.name)).toContain(
        "resolution_judge",
      );
    });
  });

  it("falls back to the account active_profile when there is no conversation model", () => {
    useActiveConversationMock.mockReturnValue({ data: { llm_model: null } });
    const { result } = renderState();
    expect(result.current.currentProfileName).toBe("Fast");
  });

  it("does not let a stale optimistic profile override conflicting confirmed data outside switch window", async () => {
    modelStoreState = {
      ...freshModelStoreState(),
      activeProfileByConversation: { c1: "Smart" },
    };
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "gpt-4o-mini" },
    });
    // isSwitching is 0 (outside switch window)
    useIsMutatingMock.mockReturnValue(0);
    const { result } = renderState();
    // Confirmed data has model "gpt-4o-mini" (Fast), conflicting optimistic "Smart" (claude-opus) is ignored
    await waitFor(() => expect(result.current.currentProfileName).toBe("Fast"));
  });

  it("allows in-flight switch optimistic profile to win during the pending switch window", () => {
    modelStoreState = {
      ...freshModelStoreState(),
      activeProfileByConversation: { c1: "Smart" },
    };
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "gpt-4o-mini" },
    });
    // In-flight switch is active
    useIsMutatingMock.mockReturnValue(1);
    const { result } = renderState();
    expect(result.current.currentProfileName).toBe("Smart");
  });

  it("does not drop the optimistic entry or rewrite a fresh stamp while the post-switch refetch is still in flight", () => {
    // Race window identified in review: onSuccess has run (mutation done,
    // isSwitching=0; the new stamp + optimistic entry are written), but
    // invalidateQueries' refetch hasn't landed, so the query still serves the
    // stale pre-switch llm_model. The repair effect must not run against that
    // stale model.
    setStoredConversationMetadata("c1", {
      selected_repository: "owner/repo",
      selected_branch: "feat",
      git_provider: null,
      active_profile: "Smart",
      stamped_at: "2026-11-09T00:00:00.000Z",
    });
    modelStoreState = {
      ...freshModelStoreState(),
      activeProfileByConversation: { c1: "Smart" },
    };
    // Stale cached conversation: backend already switched to Smart (claude-opus)
    // but the refetch hasn't landed, so llm_model is still the pre-switch
    // gpt-4o-mini (Fast). isFetching=true signals the refetch is pending.
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Smart", llm_model: "gpt-4o-mini" },
      isFetching: true,
    });
    useIsMutatingMock.mockReturnValue(0);
    const { result } = renderState();
    // The optimistic entry (Smart) survives — the pill does NOT snap back to
    // the pre-switch profile (Fast) while the refetch is pending.
    expect(result.current.currentProfileName).toBe("Smart");
    // The just-persisted Smart stamp is NOT rewritten back to Fast, and its
    // stamped_at is NOT refreshed (which would suppress
    // seedModelSwitchesFromHistory's corrective re-stamp on reload).
    const stored = getStoredConversationMetadata("c1");
    expect(stored?.active_profile).toBe("Smart");
    expect(stored?.stamped_at).toBe("2026-11-09T00:00:00.000Z");
    expect(stored?.selected_repository).toBe("owner/repo");
    // The optimistic entry is NOT cleared.
    expect(modelStoreState.activeProfileByConversation.c1).toBe("Smart");
  });

  it("runs the repair once the post-switch refetch lands and the stamp still conflicts", async () => {
    // Same setup as above, but now the refetch has landed: isFetching=false and
    // the confirmed llm_model is gpt-4o-mini (Fast) while the browser stamp is
    // still Smart (claude-opus). This is the genuine stale-stamp case the PR
    // targets — the repair should now run.
    setStoredConversationMetadata("c1", {
      selected_repository: "owner/repo",
      selected_branch: "feat",
      git_provider: null,
      active_profile: "Smart",
      stamped_at: "2026-11-09T00:00:00.000Z",
    });
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Smart", llm_model: "gpt-4o-mini" },
      isFetching: false,
    });
    useIsMutatingMock.mockReturnValue(0);
    renderState();
    // Confirmed model is gpt-4o-mini (Fast); the Smart stamp is repaired to
    // Fast with a fresh stamped_at, and other metadata fields are preserved.
    await waitFor(() =>
      expect(getStoredConversationMetadata("c1")?.active_profile).toBe("Fast"),
    );
    const stored = getStoredConversationMetadata("c1");
    expect(stored?.active_profile).toBe("Fast");
    expect(stored?.stamped_at).not.toBe("2026-11-09T00:00:00.000Z");
    expect(stored?.selected_repository).toBe("owner/repo");
  });

  it("repairs conflicting stamp in conversation metadata store without dropping other fields", async () => {
    setStoredConversationMetadata("c1", {
      selected_repository: "owner/repo",
      selected_branch: "feat",
      git_provider: null,
      selected_workspace: "/workspace",
      plugins: [],
      local_planning_conversation_id: "plan-123",
      active_profile: "Smart",
    });

    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Smart", llm_model: "gpt-4o-mini" },
    });

    renderState();
    await waitFor(() =>
      expect(getStoredConversationMetadata("c1")?.active_profile).toBe("Fast"),
    );

    const stored = getStoredConversationMetadata("c1");
    expect(stored?.active_profile).toBe("Fast");
    expect(stored?.selected_repository).toBe("owner/repo");
    expect(stored?.selected_branch).toBe("feat");
    expect(stored?.selected_workspace).toBe("/workspace");
    expect(stored?.plugins).toEqual([]);
    expect(stored?.local_planning_conversation_id).toBe("plan-123");
  });

  describe("provider-prefixed running model (#20053)", () => {
    // The agent server reports the running model as the LiteLLM-style route it
    // resolved (`openai/gpt-6.2-sol`), while a profile can store the bare
    // model id the user picked (`gpt-6.2-sol`). Exact string equality then
    // rejects the profile the conversation is actually running, so the picker
    // falls back to "Select a model" and the repair effect rewrites a valid
    // stamp. Only a leading segment of the reported route is bridged — the
    // profile's own saved id is never stripped, so profiles from distinct
    // providers that merely share an unqualified model id stay distinct.
    const BARE_PROFILE = {
      name: "ChatGPT.6.2.Sol",
      model: "gpt-6.2-sol",
      base_url: null,
      api_key_set: true,
    };

    const mockBareProfile = () =>
      mockProfileLists([BARE_PROFILE], "ChatGPT.6.2.Sol");

    // Since #20055 the hook resolves the conversation-scoped profile list and
    // the model-router routes separately from the global list. Keep all three
    // consistent so the block exercises the resolution a live conversation
    // gets once those queries have landed.
    const mockProfileLists = (list: typeof PROFILES, activeProfile: string) => {
      const data = { profiles: list, active_profile: activeProfile };
      useLlmProfilesMock.mockReturnValue({ data, isLoading: false });
      listConversationLlmProfilesMock.mockResolvedValue(data);
      getModelRouterMock.mockResolvedValue({
        enabled: true,
        routes: list.map((profile) => ({
          name: profile.name,
          model: profile.model,
        })),
        selection: null,
        last_route_name: null,
      });
    };
    const mockRouterDisabled = () =>
      getModelRouterMock.mockResolvedValue({
        enabled: false,
        routes: [],
        selection: null,
        last_route_name: null,
      });
    // The routed list only appears once the router query has landed; until
    // then the hook resolves through the pre-router path.
    const renderSettled = async (list: typeof PROFILES) => {
      const rendered = renderState();
      await waitFor(() => {
        expect(rendered.queryClient.isFetching()).toBe(0);
        expect(
          rendered.result.current.profiles.map((profile) => profile.name),
        ).toEqual(list.map((profile) => profile.name));
      });
      return rendered;
    };

    it("keeps the stamped profile whose model differs from llm_model only by the provider prefix", async () => {
      mockBareProfile();
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: "ChatGPT.6.2.Sol",
          llm_model: "openai/gpt-6.2-sol",
        },
      });
      const { result } = await renderSettled([BARE_PROFILE]);
      expect(result.current.currentProfileName).toBe("ChatGPT.6.2.Sol");
    });

    it("does not rewrite that stamp in the conversation metadata store", async () => {
      setStoredConversationMetadata("c1", {
        selected_repository: "owner/repo",
        selected_branch: "feat",
        git_provider: null,
        active_profile: "ChatGPT.6.2.Sol",
        stamped_at: "2026-11-24T00:00:00.000Z",
      });
      mockBareProfile();
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: "ChatGPT.6.2.Sol",
          llm_model: "openai/gpt-6.2-sol",
        },
      });
      await renderSettled([BARE_PROFILE]);
      const stored = getStoredConversationMetadata("c1");
      expect(stored?.active_profile).toBe("ChatGPT.6.2.Sol");
      expect(stored?.stamped_at).toBe("2026-11-24T00:00:00.000Z");
      expect(stored?.selected_repository).toBe("owner/repo");
    });

    it("keeps the optimistic entry after the switch once the refetched model lands with the prefix", async () => {
      // The reported scenario: the switch landed, isSwitching is done, and the
      // refetched conversation reports the resolved route. Before the shared
      // comparison the optimistic entry was dropped as conflicting and no
      // model matched, leaving the picker on "Select a model".
      modelStoreState = {
        ...freshModelStoreState(),
        activeProfileByConversation: { c1: "ChatGPT.6.2.Sol" },
      };
      mockBareProfile();
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: "ChatGPT.6.2.Sol",
          llm_model: "openai/gpt-6.2-sol",
        },
        isFetching: false,
      });
      useIsMutatingMock.mockReturnValue(0);
      const { result } = await renderSettled([BARE_PROFILE]);
      expect(result.current.currentProfileName).toBe("ChatGPT.6.2.Sol");
      expect(modelStoreState.activeProfileByConversation.c1).toBe(
        "ChatGPT.6.2.Sol",
      );
    });

    it("still invalidates a stale selection when the running model genuinely differs", async () => {
      setStoredConversationMetadata("c1", {
        selected_repository: "owner/repo",
        selected_branch: "feat",
        git_provider: null,
        active_profile: "ChatGPT.6.2.Sol",
        stamped_at: "2026-11-24T00:00:00.000Z",
      });
      mockBareProfile();
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: "ChatGPT.6.2.Sol",
          llm_model: "anthropic/claude-sonnet-4-5-20250929",
        },
      });
      const { result } = await renderSettled([BARE_PROFILE]);
      expect(result.current.currentProfileName).toBeNull();
      const stored = getStoredConversationMetadata("c1");
      // The stale stamp is still repaired away — prefix equivalence must not
      // swallow a genuine model change.
      expect(stored?.active_profile).toBeNull();
    });

    it.each([
      { withBareProfile: true, expected: BARE_PROFILE.name },
      { withBareProfile: false, expected: null },
    ])(
      "rejects the conflicting provider stamp (bare profile present: $withBareProfile)",
      async ({ withBareProfile, expected }) => {
        const azureProfile = {
          ...BARE_PROFILE,
          name: "Azure-Sol",
          model: "azure/gpt-6.2-sol",
        };
        const accountDefault = PROFILES[1];
        setStoredConversationMetadata("c1", {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          active_profile: azureProfile.name,
        });
        mockProfileLists(
          [
            azureProfile,
            ...(withBareProfile ? [BARE_PROFILE] : []),
            accountDefault,
          ],
          accountDefault.name,
        );
        useActiveConversationMock.mockReturnValue({
          data: {
            active_profile: azureProfile.name,
            llm_model: "openai/gpt-6.2-sol",
          },
        });

        const { result } = await renderSettled([
          azureProfile,
          ...(withBareProfile ? [BARE_PROFILE] : []),
          accountDefault,
        ]);

        expect(result.current.currentProfileName).toBe(expected);
        expect(getStoredConversationMetadata("c1")?.active_profile).not.toBe(
          azureProfile.name,
        );
      },
    );

    it("keeps the user's stamped profile when several profiles share an equivalent model", async () => {
      mockProfileLists(
        [
          {
            name: "Sol-Plus",
            model: "openai/gpt-6.2-sol",
            base_url: null,
            api_key_set: true,
          },
          BARE_PROFILE,
        ],
        "Sol-Plus",
      );
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: "ChatGPT.6.2.Sol",
          llm_model: "openai/gpt-6.2-sol",
        },
      });
      const { result } = await renderSettled([
        {
          name: "Sol-Plus",
          model: "openai/gpt-6.2-sol",
          base_url: null,
          api_key_set: true,
        },
        BARE_PROFILE,
      ]);
      expect(result.current.currentProfileName).toBe("ChatGPT.6.2.Sol");
    });

    it("treats re-selecting the running profile as already running under the shared comparison", async () => {
      mockBareProfile();
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: "ChatGPT.6.2.Sol",
          llm_model: "openai/gpt-6.2-sol",
        },
      });
      const { result } = await renderSettled([BARE_PROFILE]);
      result.current.selectProfile("ChatGPT.6.2.Sol");
      expect(switchAndLog).not.toHaveBeenCalled();
    });

    it("prefers a bridged account default over another bridged profile when nothing is stamped", async () => {
      const otherBareProfile = {
        ...BARE_PROFILE,
        name: "Other-Sol",
      };
      mockProfileLists([otherBareProfile, BARE_PROFILE], BARE_PROFILE.name);
      mockRouterDisabled();
      useActiveConversationMock.mockReturnValue({
        data: { llm_model: "openai/gpt-6.2-sol" },
      });

      const { result } = await renderSettled([BARE_PROFILE]);
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
    });

    it("does not fall back to the account default profile for a prefix-only mismatch", async () => {
      mockProfileLists(
        [
          BARE_PROFILE,
          {
            name: "Account-Default",
            model: "claude-opus",
            base_url: null,
            api_key_set: true,
          },
        ],
        "Account-Default",
      );
      useActiveConversationMock.mockReturnValue({
        data: { llm_model: "openai/gpt-6.2-sol" },
      });
      const { result } = await renderSettled([
        BARE_PROFILE,
        {
          name: "Account-Default",
          model: "claude-opus",
          base_url: null,
          api_key_set: true,
        },
      ]);
      expect(result.current.currentProfileName).toBe("ChatGPT.6.2.Sol");
    });

    it.each([
      ["openai/gpt-4o", "litellm_proxy/openai/gpt-4o", "Candidate"],
      ["gpt-4o", "litellm_proxy/openai/gpt-4o", null],
      ["openai/gpt-4o", "gpt-4o", null],
      ["gpt-4o", "/gpt-4o", null],
    ])(
      "resolves saved model %s against reported model %s to %s",
      async (model, llmModel, expected) => {
        mockProfileLists(
          [{ ...BARE_PROFILE, name: "Candidate", model }],
          "Candidate",
        );
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: llmModel },
        });
        const { result } = await renderSettled([
          { ...BARE_PROFILE, name: "Candidate", model },
        ]);
        expect(result.current.currentProfileName).toBe(expected);
      },
    );

    it("repairs a conflicting stamp through the prefix bridge if there is no exact model match", async () => {
      setStoredConversationMetadata("c1", {
        selected_repository: "owner/repo",
        selected_branch: "feat",
        git_provider: null,
        active_profile: "Smart",
      });
      mockProfileLists([BARE_PROFILE, PROFILES[1]], "Smart");
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: "Smart", llm_model: "openai/gpt-6.2-sol" },
      });

      const { result } = await renderSettled([BARE_PROFILE, PROFILES[1]]);

      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
        BARE_PROFILE.name,
      );
    });

    it("still switches to a different named profile on an equivalent model", async () => {
      const qualified = {
        ...BARE_PROFILE,
        name: "Sol-Plus",
        model: "openai/gpt-6.2-sol",
      };
      mockProfileLists([BARE_PROFILE, qualified], qualified.name);
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: BARE_PROFILE.name, llm_model: qualified.model },
      });

      const { result } = await renderSettled([BARE_PROFILE, qualified]);
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);

      result.current.selectProfile(qualified.name);

      expect(switchAndLog).toHaveBeenCalledExactlyOnceWith(
        "c1",
        qualified.name,
      );
    });

    it.each([undefined, "Deleted"])(
      "prefers an exact match with stamp %s",
      async (stamp) => {
        // The bare-id profile is first and the account default is unrelated.
        // Neither should shadow the exact match when no stamp resolves.
        mockProfileLists(
          [
            BARE_PROFILE,
            {
              ...BARE_PROFILE,
              name: "Sol-Plus",
              model: "openai/gpt-6.2-sol",
            },
            PROFILES[1],
          ],
          "Smart",
        );
        useActiveConversationMock.mockReturnValue({
          data: { active_profile: stamp, llm_model: "openai/gpt-6.2-sol" },
        });
        const { result } = await renderSettled([
          BARE_PROFILE,
          {
            ...BARE_PROFILE,
            name: "Sol-Plus",
            model: "openai/gpt-6.2-sol",
          },
          PROFILES[1],
        ]);
        expect(result.current.currentProfileName).toBe("Sol-Plus");
      },
    );

    it("repairs a conflicting stamp to the exact model match, not the first prefix-equivalent profile", async () => {
      setStoredConversationMetadata("c1", {
        selected_repository: "owner/repo",
        selected_branch: "feat",
        git_provider: null,
        active_profile: "Other",
        stamped_at: "2026-11-24T00:00:00.000Z",
      });
      mockProfileLists(
        [
          BARE_PROFILE,
          {
            name: "Sol-Plus",
            model: "openai/gpt-6.2-sol",
            base_url: null,
            api_key_set: true,
          },
          {
            name: "Other",
            model: "claude-opus",
            base_url: null,
            api_key_set: true,
          },
          PROFILES[0],
        ],
        "Fast",
      );
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: "Other", llm_model: "openai/gpt-6.2-sol" },
      });
      await renderSettled([
        BARE_PROFILE,
        {
          name: "Sol-Plus",
          model: "openai/gpt-6.2-sol",
          base_url: null,
          api_key_set: true,
        },
        {
          name: "Other",
          model: "claude-opus",
          base_url: null,
          api_key_set: true,
        },
        PROFILES[0],
      ]);
      const stored = getStoredConversationMetadata("c1");
      expect(stored?.active_profile).toBe("Sol-Plus");
    });

    it("repairs to an exact match in the wider profile list before a bridged routed profile", async () => {
      const exactProfile = {
        name: "Sol-Plus",
        model: "openai/gpt-6.2-sol",
        base_url: null,
        api_key_set: true,
      };
      const conflictingProfile = {
        name: "Other",
        model: "claude-opus",
        base_url: null,
        api_key_set: true,
      };
      setStoredConversationMetadata("c1", {
        selected_repository: "owner/repo",
        selected_branch: "feat",
        git_provider: null,
        active_profile: conflictingProfile.name,
        stamped_at: "2026-11-24T00:00:00.000Z",
      });
      mockProfileLists(
        [BARE_PROFILE, exactProfile, conflictingProfile],
        conflictingProfile.name,
      );
      // The exact match is saved on the conversation but is not a router route.
      // A bridged match in the routed subset must not shadow it.
      getModelRouterMock.mockResolvedValue({
        enabled: true,
        routes: [{ name: BARE_PROFILE.name, model: BARE_PROFILE.model }],
        selection: null,
        last_route_name: null,
      });
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: conflictingProfile.name,
          llm_model: exactProfile.model,
        },
      });

      const { result } = await renderSettled([BARE_PROFILE]);

      expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
        exactProfile.name,
      );
      expect(result.current.currentProfileName).toBe(exactProfile.name);
    });

    it("names the bare profile, not the raw route, with the model router disabled and nothing stamped", async () => {
      // Without a stamp and with the router off, #20055 resolves the
      // conversation profile from the running route alone.
      mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
      mockRouterDisabled();
      useActiveConversationMock.mockReturnValue({
        data: { llm_model: "openai/gpt-6.2-sol" },
      });

      const { result } = await renderSettled([BARE_PROFILE]);
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
    });

    it("prefers the exact route to a bridged account default when routing is disabled and there is no stamp", async () => {
      const exact = {
        ...BARE_PROFILE,
        name: "Sol-Plus",
        model: "openai/gpt-6.2-sol",
      };
      mockProfileLists([BARE_PROFILE, exact], BARE_PROFILE.name);
      mockRouterDisabled();
      useActiveConversationMock.mockReturnValue({
        data: { llm_model: exact.model },
      });

      const { result } = await renderSettled([exact]);

      expect(result.current.currentProfileName).toBe(exact.name);
    });

    it("keeps the stamped bare profile with the model router disabled when another profile holds the exact route", async () => {
      mockProfileLists(
        [
          { ...BARE_PROFILE, name: "Sol-Plus", model: "openai/gpt-6.2-sol" },
          BARE_PROFILE,
        ],
        "Sol-Plus",
      );
      mockRouterDisabled();
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: BARE_PROFILE.name,
          llm_model: "openai/gpt-6.2-sol",
        },
      });

      const { result } = await renderSettled([BARE_PROFILE]);
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(result.current.currentProfileModel).toBe(BARE_PROFILE.model);
      result.current.selectProfile(BARE_PROFILE.name);
      expect(switchAndLog).not.toHaveBeenCalled();
    });

    it("keeps the confirmed optimistic profile in the sole row before the server exposes its stamp", async () => {
      const exactProfile = {
        ...BARE_PROFILE,
        name: "Sol-Plus",
        model: "openai/gpt-6.2-sol",
      };
      mockProfileLists([exactProfile, BARE_PROFILE], exactProfile.name);
      mockRouterDisabled();
      modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
      useActiveConversationMock.mockReturnValue({
        data: { llm_model: exactProfile.model },
      });

      const { result } = await renderSettled([BARE_PROFILE]);

      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
    });

    it("does not replace a fresh stored pick when the cached conversation still names a different profile", async () => {
      const exact = {
        ...BARE_PROFILE,
        name: "Sol-Plus",
        model: "openai/gpt-6.2-sol",
      };
      mockProfileLists([PROFILES[1], BARE_PROFILE, exact], exact.name);
      mockRouterDisabled();
      const stored = {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        active_profile: BARE_PROFILE.name,
        stamped_at: "2026-11-24T00:00:00.000Z",
      };
      setStoredConversationMetadata("c1", stored);
      modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: PROFILES[1].name, llm_model: exact.model },
        isFetching: false,
      });

      const { result } = await renderSettled([BARE_PROFILE]);

      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(getStoredConversationMetadata("c1")).toMatchObject(stored);
    });

    it.each(["azure/gpt-6.2-sol", "claude-opus"])(
      "does not pass off a conflicting stamp on %s as a model match when routing is disabled",
      async (savedModel) => {
        const runningModel = "openai/gpt-6.2-sol";
        const stale = { ...BARE_PROFILE, model: savedModel };
        mockProfileLists([stale], stale.name);
        mockRouterDisabled();
        useActiveConversationMock.mockReturnValue({
          data: { active_profile: stale.name, llm_model: runningModel },
        });
        setStoredConversationMetadata("c1", {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          active_profile: stale.name,
        });

        const { result } = renderState();

        await waitFor(() => {
          expect(result.current.profiles.map((p) => p.name)).toEqual([
            runningModel,
          ]);
          expect(result.current.currentProfileName).toBe(runningModel);
          expect(
            getStoredConversationMetadata("c1")?.active_profile,
          ).toBeNull();
        });
      },
    );

    it.each([false, true])(
      "keeps the picked row while the conversation still reports its pre-switch model (pick in cached list: %s)",
      async (pickInList) => {
        mockProfileLists(
          pickInList ? [BARE_PROFILE, PROFILES[1]] : [PROFILES[1]],
          PROFILES[1].name,
        );
        mockRouterDisabled();
        modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
        useActiveConversationMock.mockReturnValue({
          data: { active_profile: "Smart", llm_model: "claude-opus" },
          isFetching: true,
        });

        const { queryClient, result, rerender } = renderState();
        await waitFor(() => expect(queryClient.isFetching()).toBe(0));
        expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
        expect(result.current.profiles.map((profile) => profile.name)).toEqual([
          BARE_PROFILE.name,
        ]);
        result.current.selectProfile(BARE_PROFILE.name);
        expect(switchAndLog).not.toHaveBeenCalled();

        useActiveConversationMock.mockReturnValue({
          data: { active_profile: "Smart", llm_model: "claude-opus" },
          isFetching: false,
        });
        rerender();
        expect(result.current.currentProfileName).toBe("Smart");
        expect(result.current.profiles).toEqual([PROFILES[1]]);
        expect(modelStoreState.activeProfileByConversation.c1).toBeUndefined();
      },
    );

    it.each([null, ""])(
      "keeps a missing optimistic pick as the only row without a model (%j)",
      async (llmModel) => {
        mockProfileLists([PROFILES[1]], PROFILES[1].name);
        mockRouterDisabled();
        modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: llmModel },
          isFetching: false,
        });
        const { queryClient, result } = renderState();
        await waitFor(() => expect(queryClient.isFetching()).toBe(0));
        expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
        expect(result.current.profiles.map((p) => p.name)).toEqual([
          BARE_PROFILE.name,
        ]);
        result.current.selectProfile(BARE_PROFILE.name);
        expect(switchAndLog).not.toHaveBeenCalled();
      },
    );

    it.each([
      { isFetching: true, isError: false, fetchStatus: "fetching" },
      { isFetching: false, isError: true, fetchStatus: "idle" },
      { isFetching: false, isError: false, fetchStatus: "paused" },
    ])(
      "keeps an optimistic pick over a router selection while conversation is unsettled: $fetchStatus $isError",
      async (queryState) => {
        mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
        modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: PROFILES[1].model },
          ...queryState,
        });
        getModelRouterMock.mockResolvedValue({
          enabled: true,
          routes: [BARE_PROFILE, PROFILES[1]],
          selection: { mode: "manual", manual_route_name: PROFILES[1].name },
          last_route_name: null,
        });
        const { queryClient, result, rerender } = renderState();
        await waitFor(() => expect(queryClient.isFetching()).toBe(0));
        expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
        expect(modelStoreState.activeProfileByConversation.c1).toBe(
          BARE_PROFILE.name,
        );
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: PROFILES[1].model },
          isFetching: false,
          isError: false,
          fetchStatus: "idle",
        });
        rerender();
        await waitFor(() =>
          expect(result.current.currentProfileName).toBe(PROFILES[1].name),
        );
        expect(modelStoreState.activeProfileByConversation.c1).toBeUndefined();
      },
    );

    it("does not reconcile the old model when the post-switch refetch fails", async () => {
      mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
      mockRouterDisabled();
      modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
      const stamp = {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        active_profile: BARE_PROFILE.name,
        stamped_at: "2026-11-24T00:00:00.000Z",
      };
      setStoredConversationMetadata("c1", stamp);
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: BARE_PROFILE.name, llm_model: "claude-opus" },
        isFetching: false,
        isError: true,
      });

      const { queryClient, result, rerender } = renderState();
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);
      expect(modelStoreState.activeProfileByConversation.c1).toBe(
        BARE_PROFILE.name,
      );

      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: BARE_PROFILE.name,
          llm_model: "openai/gpt-6.2-sol",
        },
        isFetching: false,
        isError: false,
      });
      rerender();
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(result.current.profiles).toEqual([BARE_PROFILE]);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);
    });

    it("keeps a cloud launched profile ahead of an exact-model sibling", async () => {
      const exact = {
        ...BARE_PROFILE,
        name: "Exact",
        model: "openai/gpt-6.2-sol",
      };
      backendKind.kind = "cloud";
      activeAgent("reviewer", BARE_PROFILE.name);
      mockProfileLists([exact, BARE_PROFILE], exact.name);
      mockRouterDisabled();
      useActiveConversationMock.mockReturnValue({
        data: {
          llm_model: exact.model,
          launched_agent_profile: { agent_profile_id: "id-reviewer" },
        },
        isFetching: false,
      });
      const { result } = await renderSettled([BARE_PROFILE]);
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
    });

    it.each([true, false])(
      "clears a different confirmed router pick, even when its model matches: %s",
      async (sameModel) => {
        const other = {
          ...BARE_PROFILE,
          name: "Other",
          model: sameModel ? BARE_PROFILE.model : "claude-opus",
        };
        mockProfileLists([BARE_PROFILE, other], BARE_PROFILE.name);
        modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: "openai/gpt-6.2-sol" },
          isFetching: false,
        });
        getModelRouterMock.mockResolvedValue({
          enabled: true,
          routes: [BARE_PROFILE, other],
          selection: { mode: "manual", manual_route_name: other.name },
          last_route_name: null,
        });

        const { queryClient, result } = renderState();
        await waitFor(() => {
          expect(queryClient.isFetching()).toBe(0);
          expect(result.current.currentProfileName).toBe(other.name);
          expect(
            modelStoreState.activeProfileByConversation.c1,
          ).toBeUndefined();
        });
      },
    );

    it.each([true, false])(
      "reconciles a confirmed router selection without a reported model (same pick: %s)",
      async (samePick) => {
        const other = { ...BARE_PROFILE, name: "Other" };
        mockProfileLists([BARE_PROFILE, other], BARE_PROFILE.name);
        modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: null },
          isFetching: false,
        });
        getModelRouterMock.mockResolvedValue({
          enabled: true,
          routes: [BARE_PROFILE, other],
          selection: {
            mode: "manual",
            manual_route_name: samePick ? BARE_PROFILE.name : other.name,
          },
          last_route_name: null,
        });

        const { queryClient, result } = renderState();
        await waitFor(() => {
          expect(queryClient.isFetching()).toBe(0);
          expect(result.current.currentProfileName).toBe(
            samePick ? BARE_PROFILE.name : other.name,
          );
          expect(modelStoreState.activeProfileByConversation.c1).toBe(
            samePick ? BARE_PROFILE.name : undefined,
          );
        });
      },
    );

    it.each([true, false])(
      "re-selecting under a confirmed router selection without a reported model (current row: %s)",
      async (currentRow) => {
        const other = { ...BARE_PROFILE, name: "Other" };
        mockProfileLists([BARE_PROFILE, other], BARE_PROFILE.name);
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: null },
          isFetching: false,
        });
        getModelRouterMock.mockResolvedValue({
          enabled: true,
          routes: [BARE_PROFILE, other],
          selection: { mode: "manual", manual_route_name: BARE_PROFILE.name },
          last_route_name: null,
        });

        const { queryClient, result } = renderState();
        await waitFor(() => {
          expect(queryClient.isFetching()).toBe(0);
          expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
        });
        result.current.selectProfile(
          currentRow ? BARE_PROFILE.name : other.name,
        );

        expect(switchAndLog).toHaveBeenCalledTimes(currentRow ? 0 : 1);
      },
    );

    it("does not repair a stamp from a lagging model while a router route is selected", async () => {
      const stamp = {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        active_profile: BARE_PROFILE.name,
        stamped_at: "2026-11-24T00:00:00.000Z",
      };
      mockProfileLists(
        [BARE_PROFILE, PROFILES[0], PROFILES[1]],
        PROFILES[1].name,
      );
      setStoredConversationMetadata("c1", stamp);
      useActiveConversationMock.mockReturnValue({
        data: {
          active_profile: BARE_PROFILE.name,
          llm_model: PROFILES[0].model,
        },
        isFetching: false,
      });
      getModelRouterMock.mockResolvedValue({
        enabled: true,
        routes: [BARE_PROFILE, PROFILES[0], PROFILES[1]],
        selection: { mode: "manual", manual_route_name: PROFILES[1].name },
        last_route_name: null,
      });
      const { queryClient, result } = renderState();
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));
      expect(result.current.currentProfileName).toBe(PROFILES[1].name);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);
    });

    it("keeps the stored pick when a confirmed router selection identifies it but the reported model lags", async () => {
      mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
      const stamp = {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        active_profile: BARE_PROFILE.name,
        stamped_at: "2026-11-24T00:00:00.000Z",
      };
      setStoredConversationMetadata("c1", stamp);
      modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: BARE_PROFILE.name, llm_model: "claude-opus" },
        isFetching: false,
      });
      let resolveRouter: (value: unknown) => void = () => {};
      getModelRouterMock.mockReturnValue(
        new Promise((resolve) => {
          resolveRouter = resolve;
        }),
      );

      const { queryClient, result } = renderState();
      // The list has arrived, but the old model cannot resolve the pick while
      // the independent router request is still pending.
      await waitFor(() => expect(queryClient.isFetching()).toBe(1));
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(result.current.profiles).toEqual([BARE_PROFILE]);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);

      resolveRouter({
        enabled: true,
        routes: [BARE_PROFILE, PROFILES[1]],
        selection: { mode: "manual", manual_route_name: BARE_PROFILE.name },
        last_route_name: null,
      });
      await waitFor(() =>
        expect(result.current.profiles).toEqual([BARE_PROFILE, PROFILES[1]]),
      );
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);
      expect(modelStoreState.activeProfileByConversation.c1).toBe(
        BARE_PROFILE.name,
      );
      result.current.selectProfile(BARE_PROFILE.name);
      expect(switchAndLog).not.toHaveBeenCalled();
    });

    it("does not reconcile the old model when the router status request fails", async () => {
      mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
      const stamp = {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        active_profile: BARE_PROFILE.name,
        stamped_at: "2026-11-24T00:00:00.000Z",
      };
      setStoredConversationMetadata("c1", stamp);
      modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
      useActiveConversationMock.mockReturnValue({
        data: { active_profile: BARE_PROFILE.name, llm_model: "claude-opus" },
        isFetching: false,
      });
      getModelRouterMock.mockRejectedValue(new Error("router unavailable"));

      const { queryClient, result } = renderState();
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));

      // A failed router request cannot confirm that the lagging model is
      // authoritative. Keep the picked row, its stamp, and its optimistic
      // entry instead of reconciling them back to the previous model.
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(result.current.profiles).toEqual([BARE_PROFILE]);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);
      expect(modelStoreState.activeProfileByConversation.c1).toBe(
        BARE_PROFILE.name,
      );
    });

    it.each([null, ""])(
      "does not invalidate a named profile when the reported model is missing (%j)",
      async (llmModel) => {
        mockBareProfile();
        mockRouterDisabled();
        const stamp = {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          active_profile: BARE_PROFILE.name,
          stamped_at: "2026-11-24T00:00:00.000Z",
        };
        setStoredConversationMetadata("c1", stamp);
        modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
        useActiveConversationMock.mockReturnValue({
          data: { active_profile: BARE_PROFILE.name, llm_model: llmModel },
        });

        const { result } = await renderSettled([BARE_PROFILE]);
        expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
        expect(getStoredConversationMetadata("c1")).toEqual(stamp);
        expect(modelStoreState.activeProfileByConversation.c1).toBe(
          BARE_PROFILE.name,
        );
      },
    );

    it.each([false, true])(
      "does not show a deleted stamp as the running profile (optimistic entry: %s)",
      async (withOptimisticEntry) => {
        const runningModel = "openai/gpt-6.2-sol";
        mockProfileLists([PROFILES[1]], PROFILES[1].name);
        mockRouterDisabled();
        if (withOptimisticEntry) {
          modelStoreState.activeProfileByConversation.c1 = "Deleted";
        }
        useActiveConversationMock.mockReturnValue({
          data: { active_profile: "Deleted", llm_model: runningModel },
        });

        const { queryClient, result } = renderState();
        await waitFor(() => expect(queryClient.isFetching()).toBe(0));

        expect(result.current.currentProfileName).toBe(runningModel);
        expect(result.current.profiles.map((profile) => profile.name)).toEqual([
          runningModel,
        ]);
        expect(modelStoreState.activeProfileByConversation.c1).toBeUndefined();
      },
    );

    it("does not repair a stamp against a cached list while its refresh is pending or failed", async () => {
      const runningModel = "openai/gpt-6.2-sol";
      const cached = { ...BARE_PROFILE, model: "azure/gpt-6.2-sol" };
      const stamp = {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        active_profile: BARE_PROFILE.name,
        stamped_at: "2026-11-24T00:00:00.000Z",
      };
      mockProfileLists([PROFILES[1], cached], PROFILES[1].name);
      mockRouterDisabled();
      setStoredConversationMetadata("c1", stamp);
      modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
      const data = {
        active_profile: BARE_PROFILE.name,
        llm_model: runningModel,
      };
      useActiveConversationMock.mockReturnValue({ data, isFetching: true });
      const { result, queryClient, rerender } = await renderSettled([cached]);

      let rejectList: (error: Error) => void = () => {};
      listConversationLlmProfilesMock.mockReturnValueOnce(
        new Promise((_, reject) => {
          rejectList = reject;
        }),
      );
      const queryKey = CONVERSATION_CONFIGURATION_QUERY_KEYS.llmProfiles(
        backendKind.id,
        undefined,
        "c1",
        null,
      );
      const refresh = queryClient.refetchQueries({ queryKey });
      useActiveConversationMock.mockReturnValue({ data, isFetching: false });
      rerender();
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);

      rejectList(new Error("profiles unavailable"));
      await refresh;
      await waitFor(() => expect(queryClient.isFetching()).toBe(0));
      rerender();
      expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);
      expect(modelStoreState.activeProfileByConversation.c1).toBe(
        BARE_PROFILE.name,
      );

      listConversationLlmProfilesMock.mockResolvedValue({
        profiles: [PROFILES[1], BARE_PROFILE],
        active_profile: PROFILES[1].name,
      });
      await queryClient.refetchQueries({ queryKey });
      await waitFor(() =>
        expect(result.current.profiles).toEqual([BARE_PROFILE]),
      );
      expect(getStoredConversationMetadata("c1")).toEqual(stamp);
    });

    describe("while the conversation profile list is still loading", () => {
      const RUNNING = "openai/gpt-6.2-sol";
      const PICKED = { ...BARE_PROFILE, name: "Picked" };
      // The account cache can save another model under the same profile name.
      const ACCOUNT_PICKED = {
        ...PICKED,
        model: "azure/gpt-6.2-sol",
      };
      const EXACT = { ...BARE_PROFILE, name: "Sol-Plus", model: RUNNING };
      const STAMPED_AT = "2026-11-24T00:00:00.000Z";

      const mockPendingConversationList = () => {
        let resolveList: (value: unknown) => void = () => {};
        const pending = new Promise<unknown>((resolve) => {
          resolveList = resolve;
        });
        useLlmProfilesMock.mockReturnValue({
          data: {
            profiles: [ACCOUNT_PICKED, EXACT],
            active_profile: EXACT.name,
          },
          isLoading: false,
        });
        listConversationLlmProfilesMock.mockReturnValue(pending);
        getModelRouterMock.mockResolvedValue({
          enabled: false,
          routes: [],
          selection: null,
          last_route_name: null,
        });
        return (list: typeof PROFILES) =>
          resolveList({ profiles: list, active_profile: EXACT.name });
      };

      it.each([null, ""])(
        "keeps a runtime-only stamp without a model while the list loads (%j)",
        async (llmModel) => {
          const resolveList = mockPendingConversationList();
          useActiveConversationMock.mockReturnValue({
            data: {
              id: "c1",
              active_profile: PICKED.name,
              llm_model: llmModel,
            },
            isFetching: false,
          });
          const { result } = renderState();
          expect(result.current.currentProfileName).toBe(PICKED.name);
          expect(result.current.profiles.map((p) => p.name)).toEqual([
            PICKED.name,
          ]);
          result.current.selectProfile(PICKED.name);
          expect(switchAndLog).not.toHaveBeenCalled();
          resolveList([PICKED, EXACT]);
          await waitFor(() =>
            expect(result.current.profiles).toEqual([PICKED]),
          );
        },
      );

      it("keeps a stamped profile and its timestamp until the list has loaded", async () => {
        const resolveList = mockPendingConversationList();
        useActiveConversationMock.mockReturnValue({
          data: { id: "c1", active_profile: PICKED.name, llm_model: RUNNING },
          isFetching: false,
        });
        setStoredConversationMetadata("c1", {
          selected_repository: "owner/repo",
          selected_branch: "feat",
          git_provider: null,
          active_profile: PICKED.name,
          stamped_at: STAMPED_AT,
        });

        const { result } = renderState();
        expect(result.current.currentProfileName).toBe(PICKED.name);
        expect(result.current.profiles).toEqual([
          expect.objectContaining({ name: PICKED.name, model: RUNNING }),
        ]);
        result.current.selectProfile(PICKED.name);
        expect(switchAndLog).not.toHaveBeenCalled();
        expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
          PICKED.name,
        );
        expect(getStoredConversationMetadata("c1")?.stamped_at).toBe(
          STAMPED_AT,
        );

        resolveList([PICKED, EXACT]);
        await waitFor(() => expect(result.current.profiles).toEqual([PICKED]));
        expect(result.current.currentProfileName).toBe(PICKED.name);
        expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
          PICKED.name,
        );
        expect(getStoredConversationMetadata("c1")?.stamped_at).toBe(
          STAMPED_AT,
        );
        expect(getStoredConversationMetadata("c1")?.selected_repository).toBe(
          "owner/repo",
        );
      });

      it("keeps a compatible optimistic entry until the list has loaded", async () => {
        const resolveList = mockPendingConversationList();
        modelStoreState.activeProfileByConversation.c1 = PICKED.name;
        useActiveConversationMock.mockReturnValue({
          data: { id: "c1", llm_model: RUNNING },
          isFetching: false,
        });

        const { result } = renderState();
        expect(result.current.currentProfileName).toBe(PICKED.name);
        expect(result.current.profiles).toEqual([
          expect.objectContaining({ name: PICKED.name, model: RUNNING }),
        ]);
        expect(modelStoreState.activeProfileByConversation.c1).toBe(
          PICKED.name,
        );

        resolveList([PICKED, EXACT]);
        await waitFor(() => expect(result.current.profiles).toEqual([PICKED]));
        expect(result.current.currentProfileName).toBe(PICKED.name);
        expect(modelStoreState.activeProfileByConversation.c1).toBe(
          PICKED.name,
        );
      });

      it("keeps a runtime-only stamp visible before the list arrives", async () => {
        const resolveList = mockPendingConversationList();
        const runtimeOnly = { ...PICKED, name: "Runtime-only" };
        useActiveConversationMock.mockReturnValue({
          data: {
            id: "c1",
            active_profile: runtimeOnly.name,
            llm_model: RUNNING,
          },
          isFetching: false,
        });

        const { result } = renderState();
        expect(result.current.currentProfileName).toBe(runtimeOnly.name);
        expect(result.current.profiles).toEqual([
          expect.objectContaining({ name: runtimeOnly.name, model: RUNNING }),
        ]);
        result.current.selectProfile(runtimeOnly.name);
        expect(switchAndLog).not.toHaveBeenCalled();

        resolveList([runtimeOnly, EXACT]);
        await waitFor(() =>
          expect(result.current.profiles).toEqual([runtimeOnly]),
        );
        expect(result.current.currentProfileName).toBe(runtimeOnly.name);
      });

      it("repairs a genuinely conflicting stamp once the list has loaded", async () => {
        const stale = { ...BARE_PROFILE, name: "Stale", model: "claude-opus" };
        const resolveList = mockPendingConversationList();
        useActiveConversationMock.mockReturnValue({
          data: { id: "c1", active_profile: stale.name, llm_model: RUNNING },
          isFetching: false,
        });
        setStoredConversationMetadata("c1", {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          active_profile: stale.name,
          stamped_at: STAMPED_AT,
        });

        const { result } = renderState();
        expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
          stale.name,
        );
        expect(getStoredConversationMetadata("c1")?.stamped_at).toBe(
          STAMPED_AT,
        );

        resolveList([stale, BARE_PROFILE]);
        await waitFor(() =>
          expect(getStoredConversationMetadata("c1")?.active_profile).toBe(
            BARE_PROFILE.name,
          ),
        );
        expect(getStoredConversationMetadata("c1")?.stamped_at).not.toBe(
          STAMPED_AT,
        );
        expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
      });
    });

    describe("before the conversation reports a model", () => {
      // Cells of the "no reported model yet" dimension. With routing off the
      // pill can only name what the browser itself recorded (the optimistic
      // pick or the stamp), else it falls back to the account default; the
      // single row, the stored pick/stamp and re-selection have to agree with
      // whichever of those it names.
      const stampedAt = "2026-11-24T00:00:00.000Z";

      it.each([null, ""])(
        "does not switch on re-selecting the stamped profile a settled list still holds (%j)",
        async (llmModel) => {
          const stamp = {
            selected_repository: null,
            selected_branch: null,
            git_provider: null,
            active_profile: BARE_PROFILE.name,
            stamped_at: stampedAt,
          };
          mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
          mockRouterDisabled();
          setStoredConversationMetadata("c1", stamp);
          useActiveConversationMock.mockReturnValue({
            data: { active_profile: BARE_PROFILE.name, llm_model: llmModel },
            isFetching: false,
          });

          const { result } = await renderSettled([BARE_PROFILE]);
          expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
          expect(getStoredConversationMetadata("c1")).toEqual(stamp);
          expect(
            modelStoreState.activeProfileByConversation.c1,
          ).toBeUndefined();
          result.current.selectProfile(BARE_PROFILE.name);
          expect(switchAndLog).not.toHaveBeenCalled();
        },
      );

      it.each([null, ""])(
        "falls back to the account default once the stamped profile is gone from the settled list, and still switches on re-select (%j)",
        async (llmModel) => {
          // The stamp only records the user's last pick. Once the settled list
          // shows that profile deleted it names nothing the conversation can
          // run, so the account default is a guess rather than a confirmed
          // running profile, and re-selecting it still switches.
          mockProfileLists([PROFILES[1]], PROFILES[1].name);
          mockRouterDisabled();
          useActiveConversationMock.mockReturnValue({
            data: { active_profile: "Deleted", llm_model: llmModel },
            isFetching: false,
          });

          const { result } = await renderSettled([PROFILES[1]]);
          expect(result.current.currentProfileName).toBe(PROFILES[1].name);
          result.current.selectProfile(PROFILES[1].name);
          expect(switchAndLog).toHaveBeenCalledTimes(1);
          expect(switchAndLog).toHaveBeenCalledWith("c1", PROFILES[1].name);
        },
      );

      it.each([null, ""])(
        "names the account default with nothing stamped or picked, and still switches on re-select (%j)",
        async (llmModel) => {
          mockProfileLists([PROFILES[1]], PROFILES[1].name);
          mockRouterDisabled();
          useActiveConversationMock.mockReturnValue({
            data: { llm_model: llmModel },
            isFetching: false,
          });

          const { result } = await renderSettled([PROFILES[1]]);
          expect(result.current.currentProfileName).toBe(PROFILES[1].name);
          result.current.selectProfile(PROFILES[1].name);
          expect(switchAndLog).toHaveBeenCalledTimes(1);
          expect(switchAndLog).toHaveBeenCalledWith("c1", PROFILES[1].name);
        },
      );

      it.each([null, ""])(
        "keeps the picked row a confirmed router selection names, and does not switch on re-select (%j)",
        async (llmModel) => {
          mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
          modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
          useActiveConversationMock.mockReturnValue({
            data: { llm_model: llmModel },
            isFetching: false,
          });
          getModelRouterMock.mockResolvedValue({
            enabled: true,
            routes: [BARE_PROFILE, PROFILES[1]],
            selection: { mode: "manual", manual_route_name: BARE_PROFILE.name },
            last_route_name: null,
          });

          const { queryClient, result } = renderState();
          await waitFor(() => expect(queryClient.isFetching()).toBe(0));
          expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
          expect(result.current.profiles.map((p) => p.name)).toEqual([
            BARE_PROFILE.name,
            PROFILES[1].name,
          ]);
          expect(modelStoreState.activeProfileByConversation.c1).toBe(
            BARE_PROFILE.name,
          );
          result.current.selectProfile(BARE_PROFILE.name);
          expect(switchAndLog).not.toHaveBeenCalled();
          result.current.selectProfile(PROFILES[1].name);
          expect(switchAndLog).toHaveBeenCalledTimes(1);
          expect(switchAndLog).toHaveBeenCalledWith("c1", PROFILES[1].name);
        },
      );

      it.each([
        { outcome: "still pending", rejected: false },
        { outcome: "failed", rejected: true },
      ])(
        "keeps the picked row while the router status is $outcome without a model, and does not switch on re-select",
        async ({ rejected }) => {
          // Without a router status routing counts as off, so the picked row
          // is the pill's own provisional name and re-selecting it is a no-op.
          mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
          modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
          useActiveConversationMock.mockReturnValue({
            data: { llm_model: null },
            isFetching: false,
          });
          if (rejected) {
            getModelRouterMock.mockRejectedValue(
              new Error("router unavailable"),
            );
          } else {
            getModelRouterMock.mockReturnValue(new Promise(() => {}));
          }

          const { result } = renderState();
          await waitFor(() =>
            expect(result.current.profiles).toEqual([BARE_PROFILE]),
          );
          expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
          expect(modelStoreState.activeProfileByConversation.c1).toBe(
            BARE_PROFILE.name,
          );
          result.current.selectProfile(BARE_PROFILE.name);
          expect(switchAndLog).not.toHaveBeenCalled();
        },
      );

      it("keeps the picked row while the router status refetches with a stale route, but still switches on re-select", async () => {
        // Until the router settles, a stale route cannot confirm that the
        // picked row is the running profile, so re-selecting it is honoured
        // as a switch instead of being swallowed as a no-op.
        mockProfileLists([BARE_PROFILE, PROFILES[1]], PROFILES[1].name);
        modelStoreState.activeProfileByConversation.c1 = BARE_PROFILE.name;
        useActiveConversationMock.mockReturnValue({
          data: { llm_model: null },
          isFetching: false,
        });
        const routerKey = CONVERSATION_CONFIGURATION_QUERY_KEYS.modelRouter(
          backendKind.id,
          undefined,
          "c1",
          null,
        );

        const { queryClient, result, rerender } = renderState();
        queryClient.setQueryData(routerKey, {
          enabled: true,
          routes: [BARE_PROFILE, PROFILES[1]],
          selection: { mode: "manual", manual_route_name: PROFILES[1].name },
          last_route_name: null,
        });
        getModelRouterMock.mockReturnValue(new Promise(() => {}));
        const refetch = queryClient.refetchQueries({ queryKey: routerKey });
        rerender();
        await waitFor(() => expect(queryClient.isFetching()).toBe(1));
        expect(result.current.currentProfileName).toBe(BARE_PROFILE.name);
        expect(result.current.profiles.map((p) => p.name)).toEqual([
          BARE_PROFILE.name,
          PROFILES[1].name,
        ]);
        expect(modelStoreState.activeProfileByConversation.c1).toBe(
          BARE_PROFILE.name,
        );
        result.current.selectProfile(BARE_PROFILE.name);
        expect(switchAndLog).toHaveBeenCalledTimes(1);
        expect(switchAndLog).toHaveBeenCalledWith("c1", BARE_PROFILE.name);
        void refetch;
      });
    });
  });

  it("issues a switch when re-selecting the backend-consistent profile instead of falsely no-oping", async () => {
    // Backend is running claude-opus, but local stamp was Fast (gpt-4o-mini).
    // Now currentProfileName resolves to Smart. Selecting Fast should switch cleanly.
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "claude-opus" },
    });
    const { result } = renderState();
    await waitFor(() =>
      expect(result.current.currentProfileName).toBe("Smart"),
    );

    result.current.selectProfile("Fast");
    expect(switchAndLog).toHaveBeenCalledWith("c1", "Fast");
  });

  it("ignores a stamped profile that is no longer in the list", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Deleted", llm_model: "claude-opus" },
    });
    const { result } = renderState();
    // Once the conversation list excludes Deleted, use the model match.
    await waitFor(() =>
      expect(result.current.currentProfileName).toBe("Smart"),
    );
  });

  it("passes active runtime context when switching conversation-scoped profiles", () => {
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "c1",
        conversation_url: "https://runtime.example/api/conversations/c1",
        session_api_key: "runtime-key",
        llm_model: "openai/gpt-4o-mini",
      },
      isFetching: false,
    });
    const { result } = renderState();

    result.current.selectProfile("Smart");

    expect(switchAndLog).toHaveBeenCalledWith("c1", "Smart", {
      conversationUrl: "https://runtime.example/api/conversations/c1",
      sessionApiKey: "runtime-key",
    });
  });

  it("live-switches a different profile against the conversation id", () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "gpt-4o-mini" },
    });
    const { result } = renderState();
    result.current.selectProfile("Smart");
    expect(switchAndLog).toHaveBeenCalledWith("c1", "Smart");
  });

  it("does not switch when the current profile is re-selected", () => {
    useActiveConversationMock.mockReturnValue({
      data: { active_profile: "Fast", llm_model: "gpt-4o-mini" },
    });
    const { result } = renderState();
    result.current.selectProfile("Fast");
    expect(switchAndLog).not.toHaveBeenCalled();
  });

  it("activates the picked profile account-wide from the home page", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });

    const { result } = renderState();
    result.current.selectProfile("Smart");

    // No conversation → the switch activates the profile globally so the next
    // conversation launches with it.
    expect(switchAndLog).toHaveBeenCalledWith(null, "Smart");
  });

  it("holds a member's home pick for the next launch instead of activating it", () => {
    // A home activate hits the org-gated endpoint, which a cloud member could
    // only 403 on; the pick is sent with the next home launch instead.
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    useCanManageOrgProfilesMock.mockReturnValue(false);

    const { result } = renderState();
    result.current.selectProfile("Smart");

    expect(result.current.canSwitchProfile).toBe(true);
    expect(setHomeLlmProfile).toHaveBeenCalledWith("Smart");
    expect(switchAndLog).not.toHaveBeenCalled();
  });

  it("holds a member's home pick instead of editing the org's agent profile", () => {
    backendKind.kind = "cloud";
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    useCanManageOrgProfilesMock.mockReturnValue(false);
    activeAgent("reviewer", "Fast");

    const { result } = renderState();
    result.current.selectProfile("Smart");

    expect(setHomeLlmProfile).toHaveBeenCalledWith("Smart");
    expect(updateAgentProfileMock).not.toHaveBeenCalled();
  });

  it("marks a home pick scoped to the current backend/org so the next home launch suppresses route-at-start (every pick path)", () => {
    // The pending pick is recorded at the UI chokepoint (selectProfile) so
    // every home pick path is covered — a cloud member's held pick, an
    // agent-profile-owned LLM pick, and a global activate — and is scoped to
    // (backendId, orgId) so it never leaks to another backend or org.
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });

    // 1. Cloud member (held pick) — can't manage org profiles.
    useCanManageOrgProfilesMock.mockReturnValue(false);
    const { result: memberResult } = renderState();
    memberResult.current.selectProfile("Smart");
    expect(hasPendingHomeModelPick("b1", null)).toBe(true);
    expect(hasPendingHomeModelPick("b2", null)).toBe(false);
    expect(hasPendingHomeModelPick("b1", "org-other")).toBe(false);

    // 2. Admin with an agent-profile-owned LLM — edits the agent profile.
    clearPendingHomeModelPick();
    useCanManageOrgProfilesMock.mockReturnValue(true);
    backendKind.kind = "local";
    activeAgent("reviewer", "Fast");
    const { result: adminResult } = renderState();
    adminResult.current.selectProfile("Smart");
    expect(hasPendingHomeModelPick("b1", null)).toBe(true);

    // 3. Global activate — default active, no agent-profile ownership.
    clearPendingHomeModelPick();
    const { result: activateResult } = renderState();
    activateResult.current.selectProfile("Smart");
    expect(hasPendingHomeModelPick("b1", null)).toBe(true);
  });

  it("does not mark a pick made inside an existing conversation", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: "c1" });

    const { result } = renderState();
    result.current.selectProfile("Smart");

    expect(hasPendingHomeModelPick("b1", null)).toBe(false);
    expect(switchAndLog).toHaveBeenCalledWith("c1", "Smart");
  });

  it.each([
    {
      description: "names a member's home pick on the home page",
      conversationId: null,
      pick: "Smart",
      expected: "Smart",
    },
    {
      description: "names a member's home pick while its start task runs",
      conversationId: "task-abc",
      pick: "Smart",
      expected: "Smart",
    },
    {
      description:
        "falls back to the active profile when the picked one is gone",
      conversationId: null,
      pick: "Deleted",
      expected: "Fast",
    },
  ])("$description", ({ conversationId, pick, expected }) => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId });
    modelStoreState = { ...modelStoreState, homeLlmProfile: pick };

    const { result } = renderState();

    expect(result.current.currentProfileName).toBe(expected);
  });

  it("keeps the picker read-only while a cloud start task is provisioning", () => {
    // `task-…` is not a real conversation id yet, so /switch_profile would 404.
    useOptionalConversationIdMock.mockReturnValue({
      conversationId: "task-abc",
    });

    const { result } = renderState();
    result.current.selectProfile("Smart");

    expect(result.current.canSwitchProfile).toBe(false);
    expect(switchAndLog).not.toHaveBeenCalled();
  });
});
