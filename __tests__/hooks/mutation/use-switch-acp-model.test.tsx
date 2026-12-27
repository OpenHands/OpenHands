import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { useSwitchAcpModel } from "#/hooks/mutation/use-switch-acp-model";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import AgentProfilesService from "#/api/agent-profiles-service/agent-profiles-service.api";
import SettingsService from "#/api/settings-service/settings-service.api";
import { SETTINGS_QUERY_KEYS } from "#/hooks/query/query-keys";
import { useModelStore } from "#/stores/model-store";
import {
  clearPendingHomeModelPick,
  hasPendingHomeModelPick,
} from "#/hooks/use-chat-input-llm-profile-state";

const useActiveBackendMock = vi.fn();

vi.mock("#/contexts/active-backend-context", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/contexts/active-backend-context")>();
  return { ...actual, useActiveBackend: () => useActiveBackendMock() };
});

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      switchAcpModel: vi.fn(),
    },
  }),
);

vi.mock("#/api/agent-profiles-service/agent-profiles-service.api", () => ({
  default: {
    listProfiles: vi.fn(),
    getProfile: vi.fn(),
    saveProfile: vi.fn(),
  },
}));

vi.mock("#/api/settings-service/settings-service.api", () => ({
  default: {
    saveSettings: vi.fn(),
    invalidateCache: vi.fn(),
  },
}));

const renderSwitchHook = () => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  const invalidateQueriesSpy = vi.spyOn(queryClient, "invalidateQueries");
  const { result } = renderHook(() => useSwitchAcpModel(), {
    wrapper: ({ children }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
  return { result, invalidateQueriesSpy };
};

describe("useSwitchAcpModel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    useActiveBackendMock.mockReturnValue({
      backend: { id: "local-1", kind: "local" },
      orgId: null,
    });
    useModelStore.getState().clearHomeLaunchSelections();
    clearPendingHomeModelPick("local", null);
  });

  it("live-switches the ACP model for an active conversation and invalidates conversation queries", async () => {
    vi.mocked(AgentServerConversationService.switchAcpModel).mockResolvedValue(
      undefined,
    );

    const { result, invalidateQueriesSpy } = renderSwitchHook();

    result.current.mutate({
      conversationId: "conv-1",
      model: "claude-sonnet-4-6",
    });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(AgentServerConversationService.switchAcpModel).toHaveBeenCalledWith(
      "conv-1",
      "claude-sonnet-4-6",
    );
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
    expect(SettingsService.invalidateCache).not.toHaveBeenCalled();
    expect(invalidateQueriesSpy).toHaveBeenCalledWith({
      queryKey: ["user", "conversation", "conv-1"],
    });
    expect(invalidateQueriesSpy).toHaveBeenCalledWith({
      queryKey: ["user", "conversations"],
    });
  });

  it("holds a home-page model pick for the next launch on a local backend", async () => {
    const { result, invalidateQueriesSpy } = renderSwitchHook();

    result.current.mutate({ conversationId: null, model: "gemini-2.5-pro" });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(useModelStore.getState().homeAcpSelection).toEqual({
      model: "gemini-2.5-pro",
    });
    expect(AgentProfilesService.saveProfile).not.toHaveBeenCalled();
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
    expect(
      AgentServerConversationService.switchAcpModel,
    ).not.toHaveBeenCalled();
    expect(invalidateQueriesSpy).not.toHaveBeenCalled();
  });

  it("holds an explicit Agent default pick as a clear override", async () => {
    const { result } = renderSwitchHook();

    result.current.mutate({ conversationId: null, model: null });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(useModelStore.getState().homeAcpSelection).toEqual({
      model: null,
    });
  });

  it("persists the model into the active ACP profile on a cloud home page", async () => {
    useActiveBackendMock.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: "org-1",
    });
    vi.mocked(AgentProfilesService.listProfiles).mockResolvedValue({
      profiles: [{ id: "id-claude", name: "claude", agent_kind: "acp" }],
      active_agent_profile_id: "id-claude",
    } as never);
    vi.mocked(AgentProfilesService.getProfile).mockResolvedValue({
      profile: {
        id: "id-claude",
        name: "claude",
        revision: 3,
        agent_kind: "acp",
        acp_server: "claude-code",
        acp_model: "claude-sonnet-4-6",
        acp_session_mode: "default",
      },
    } as never);
    vi.mocked(AgentProfilesService.saveProfile).mockResolvedValue({
      name: "claude",
      message: "saved",
    } as never);

    const { result, invalidateQueriesSpy } = renderSwitchHook();

    result.current.mutate({ conversationId: null, model: "claude-opus-4-6" });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(AgentProfilesService.saveProfile).toHaveBeenCalledWith("claude", {
      agent_kind: "acp",
      acp_server: "claude-code",
      acp_model: "claude-opus-4-6",
      acp_session_mode: "default",
    });
    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
    expect(invalidateQueriesSpy).toHaveBeenCalledWith({
      queryKey: ["agent-profiles"],
    });
  });

  it("persists the model as the agent-settings default on a cloud home page when no ACP profile is active", async () => {
    useActiveBackendMock.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    vi.mocked(AgentProfilesService.listProfiles).mockResolvedValue({
      profiles: [
        { id: "id-default", name: "default", agent_kind: "openhands" },
      ],
      active_agent_profile_id: "id-default",
    } as never);
    vi.mocked(SettingsService.saveSettings).mockResolvedValue(true);

    const { result, invalidateQueriesSpy } = renderSwitchHook();

    result.current.mutate({ conversationId: null, model: "gemini-2.5-pro" });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(SettingsService.saveSettings).toHaveBeenCalledWith({
      agent_settings_diff: { acp_model: "gemini-2.5-pro" },
    });
    expect(AgentProfilesService.saveProfile).not.toHaveBeenCalled();
    expect(SettingsService.invalidateCache).toHaveBeenCalled();
    expect(invalidateQueriesSpy).toHaveBeenCalledWith({
      queryKey: SETTINGS_QUERY_KEYS.personal(),
    });
  });

  it("does not persist to agent_settings on cloud when the profiles fetch fails", async () => {
    useActiveBackendMock.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    vi.mocked(AgentProfilesService.listProfiles).mockRejectedValue(
      new Error("profile endpoint unavailable"),
    );

    const { result } = renderSwitchHook();

    result.current.mutate({ conversationId: null, model: "gemini-2.5-pro" });

    await waitFor(() => {
      expect(result.current.isError).toBe(true);
    });

    expect(SettingsService.saveSettings).not.toHaveBeenCalled();
    expect(AgentProfilesService.saveProfile).not.toHaveBeenCalled();
  });

  it("does not invalidate caches when the live switch fails", async () => {
    vi.mocked(AgentServerConversationService.switchAcpModel).mockRejectedValue(
      new Error("boom"),
    );

    const { result, invalidateQueriesSpy } = renderSwitchHook();

    result.current.mutate({ conversationId: "conv-1", model: "x" });

    await waitFor(() => {
      expect(result.current.isError).toBe(true);
    });

    expect(invalidateQueriesSpy).not.toHaveBeenCalledWith({
      queryKey: ["user", "conversation", "conv-1"],
    });
  });

  it("does not set the home-pick flag for an ACP model pick", async () => {
    const { result } = renderSwitchHook();
    result.current.mutate({ conversationId: null, model: "claude-sonnet" });

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(hasPendingHomeModelPick("local", null)).toBe(false);
  });

  it("does not mark a pick made inside an existing conversation", async () => {
    vi.mocked(AgentServerConversationService.switchAcpModel).mockResolvedValue(
      undefined,
    );
    const { result } = renderSwitchHook();
    result.current.mutate({ conversationId: "conv-1", model: "claude-sonnet" });

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(hasPendingHomeModelPick("local", null)).toBe(false);
  });
});
