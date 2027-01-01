import { fireEvent, screen, waitFor } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderWithProviders } from "test-utils";
import { setStoredConversationMetadata } from "#/api/conversation-metadata-store";

const useAgentProfilesMock = vi.fn();
const useActiveConversationMock = vi.fn();
const useActiveBackendMock = vi.fn();
const activateProfileMutate = vi.fn();
const createConversationMutate = vi.fn();

vi.mock("#/contexts/active-backend-context", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/contexts/active-backend-context")>();
  return { ...actual, useActiveBackend: () => useActiveBackendMock() };
});

const projects = vi.hoisted(() => ({ enabled: false }));
vi.mock("#/hooks/query/use-experimental-features", async (importOriginal) => ({
  ...(await importOriginal<
    typeof import("#/hooks/query/use-experimental-features")
  >()),
  useExperimentalFeatures: () => ({
    data: [{ key: "projects", enabled: projects.enabled }],
  }),
}));

vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => useAgentProfilesMock(),
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => useActiveConversationMock(),
}));

vi.mock("#/hooks/mutation/use-create-conversation", () => ({
  useCreateConversation: () => ({ mutateAsync: createConversationMutate }),
  CREATE_CONVERSATION_MUTATION_KEY: ["create-conversation"],
}));

vi.mock("#/hooks/mutation/use-activate-agent-profile", () => ({
  useActivateAgentProfile: () => ({
    mutate: activateProfileMutate,
    isPending: false,
  }),
  ACTIVATE_AGENT_PROFILE_MUTATION_KEY: ["activate-agent-profile"],
}));

import { useChatInputProfileState } from "#/hooks/use-chat-input-profile-state";
import { useModelStore } from "#/stores/model-store";

const PROFILES = [
  { id: "id-default", name: "Default", agent_kind: "openhands" },
  { id: "id-codex", name: "Codex", agent_kind: "acp" },
];

// Reads the hook the way the composer's agent/model picker does.
function ProfileSwitcher() {
  const { profiles, currentProfileName, selectProfile } =
    useChatInputProfileState();
  return (
    <>
      <p data-testid="current-profile">{currentProfileName}</p>
      {profiles.map((profile) => (
        <button
          key={profile.id}
          type="button"
          onClick={() => selectProfile(profile)}
        >
          {profile.name}
        </button>
      ))}
    </>
  );
}

const renderSwitcher = (navigation: object = { conversationId: null }) =>
  renderWithProviders(<ProfileSwitcher />, { navigation });

describe("useChatInputProfileState", () => {
  beforeEach(() => {
    useAgentProfilesMock.mockReset();
    useActiveConversationMock.mockReset();
    activateProfileMutate.mockReset();
    createConversationMutate.mockReset();
    useActiveBackendMock.mockReset();
    useActiveBackendMock.mockReturnValue({
      backend: { id: "local-1", kind: "local" },
      orgId: null,
    });
    useModelStore.getState().clearHomeLaunchSelections();
    // selectProfile chains .then off mutateAsync — keep a resolved default.
    createConversationMutate.mockResolvedValue({ conversation_id: "conv-x" });
    localStorage.clear();

    useAgentProfilesMock.mockReturnValue({
      data: { profiles: PROFILES, active_agent_profile_id: "id-default" },
      isLoading: false,
    });
    useActiveConversationMock.mockReturnValue({
      data: undefined,
      isLoading: false,
    });
  });

  it("holds the picked profile for the next launch on the home page without activating", () => {
    renderSwitcher();
    fireEvent.click(screen.getByRole("button", { name: "Codex" }));

    expect(activateProfileMutate).not.toHaveBeenCalled();
    expect(useModelStore.getState().homeAgentProfileId).toBe("id-codex");
    expect(screen.getByTestId("current-profile")).toHaveTextContent("Codex");
  });

  it("does not activate when the active profile is re-selected", () => {
    renderSwitcher();
    fireEvent.click(screen.getByRole("button", { name: "Default" }));

    expect(activateProfileMutate).not.toHaveBeenCalled();
  });

  it("clears the held pick when the active profile is selected again", () => {
    renderSwitcher();
    fireEvent.click(screen.getByRole("button", { name: "Codex" }));
    fireEvent.click(screen.getByRole("button", { name: "Default" }));

    expect(useModelStore.getState().homeAgentProfileId).toBeNull();
    expect(screen.getByTestId("current-profile")).toHaveTextContent("Default");
    expect(activateProfileMutate).not.toHaveBeenCalled();
  });

  it("clears a held ACP model or effort pick when another profile is chosen", () => {
    useModelStore.getState().setHomeAcpModel("opus");
    renderSwitcher();
    fireEvent.click(screen.getByRole("button", { name: "Codex" }));

    expect(useModelStore.getState().homeAcpSelection).toBeNull();
  });

  it("still activates the picked profile on the home page on cloud", () => {
    useActiveBackendMock.mockReturnValue({
      backend: { id: "cloud-1", kind: "cloud" },
      orgId: null,
    });
    renderSwitcher();
    fireEvent.click(screen.getByRole("button", { name: "Codex" }));

    expect(activateProfileMutate).toHaveBeenCalledWith("id-codex");
    expect(useModelStore.getState().homeAgentProfileId).toBeNull();
  });

  it("treats the launched profile as current inside a blank conversation", () => {
    // The active pointer is Codex, but this blank conversation was launched
    // from Default — re-selecting Default must be a no-op (no replacement
    // conversation, no activate).
    useAgentProfilesMock.mockReturnValue({
      data: { profiles: PROFILES, active_agent_profile_id: "id-codex" },
      isLoading: false,
    });
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-1",
        launched_agent_profile: {
          agent_profile_id: "id-default",
          revision: 2,
        },
      },
      isLoading: false,
    });

    renderSwitcher({ conversationId: "conv-1" });
    fireEvent.click(screen.getByRole("button", { name: "Default" }));

    expect(createConversationMutate).not.toHaveBeenCalled();
    expect(activateProfileMutate).not.toHaveBeenCalled();
  });

  it("starts a replacement conversation with the selected profile and workspace", async () => {
    const navigate = vi.fn();
    createConversationMutate.mockResolvedValue({ conversation_id: "conv-2" });
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-workspace",
        selected_repository: null,
        selected_workspace: "/workspace/alpha",
        launched_agent_profile: {
          agent_profile_id: "id-default",
          revision: 1,
        },
      },
      isLoading: false,
    });

    renderSwitcher({ conversationId: "conv-workspace", navigate });

    fireEvent.click(screen.getByRole("button", { name: "Codex" }));

    expect(createConversationMutate).toHaveBeenCalledWith({
      agentProfileId: "id-codex",
      entryPoint: "blank_conversation_profile_picker",
      workingDir: "/workspace/alpha",
      workspaceMode: "local_repo",
    });
    expect(activateProfileMutate).not.toHaveBeenCalled();

    // Navigation rides the mutateAsync promise (survives the menu unmounting).
    await waitFor(() =>
      expect(navigate).toHaveBeenCalledWith("/conversations/conv-2"),
    );
  });

  it("preserves repository and plugin context when changing a blank conversation profile", () => {
    setStoredConversationMetadata("conv-repo", {
      selected_repository: "OpenHands/agent-canvas",
      selected_branch: "feature",
      git_provider: "github",
      plugins: [
        {
          source: "github:OpenHands/extensions",
          ref: "v1",
          repo_path: "plugins/weather",
        },
      ],
    });
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-repo",
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "feature",
        git_provider: "github",
        launched_agent_profile: {
          agent_profile_id: "id-default",
          revision: 1,
        },
      },
      isLoading: false,
    });

    renderSwitcher({ conversationId: "conv-repo" });
    fireEvent.click(screen.getByRole("button", { name: "Codex" }));

    expect(createConversationMutate).toHaveBeenCalledWith(
      expect.objectContaining({
        agentProfileId: "id-codex",
        repository: {
          name: "OpenHands/agent-canvas",
          gitProvider: "github",
          branch: "feature",
        },
        plugins: [
          {
            source: "github:OpenHands/extensions",
            ref: "v1",
            repo_path: "plugins/weather",
          },
        ],
      }),
    );
  });
});

describe("a project's agent profiles in the picker", () => {
  const WITH_PROJECT_PROFILES = [
    ...PROFILES,
    {
      id: "id-coordinator",
      name: "project-coordinator",
      agent_kind: "openhands",
    },
    { id: "id-worker", name: "project-worker", agent_kind: "openhands" },
  ];

  beforeEach(() => {
    localStorage.clear();
    useAgentProfilesMock.mockReturnValue({
      data: {
        profiles: WITH_PROJECT_PROFILES,
        active_agent_profile_id: "id-default",
      },
      isLoading: false,
    });
    useActiveConversationMock.mockReturnValue({
      data: undefined,
      isLoading: false,
    });
  });

  afterEach(() => {
    projects.enabled = false;
  });

  it("are offered while Projects is off", () => {
    renderSwitcher();
    expect(
      screen.getByRole("button", { name: "project-coordinator" }),
    ).toBeInTheDocument();
  });

  it("are not offered for a normal conversation while Projects is on", () => {
    projects.enabled = true;
    renderSwitcher();
    expect(screen.getByRole("button", { name: "Codex" })).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "project-coordinator" }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: "project-worker" }),
    ).not.toBeInTheDocument();
  });

  it("still name the profile a project conversation runs", () => {
    projects.enabled = true;
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-coordinator",
        launched_agent_profile: {
          agent_profile_id: "id-coordinator",
          revision: 0,
        },
      },
      isLoading: false,
    });
    renderSwitcher({ conversationId: "conv-coordinator" });
    expect(screen.getByTestId("current-profile")).toHaveTextContent(
      "project-coordinator",
    );
  });
});
