import { fireEvent, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";

const useAgentProfilesMock = vi.fn();
const useAgentProfileAvailabilityMock = vi.fn();
const useActiveConversationMock = vi.fn();
const useChatInputLlmProfileStateMock = vi.fn();
const useChatInputModelStateMock = vi.fn();
const activateProfileMutate = vi.fn();

vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => useAgentProfilesMock(),
}));

vi.mock("#/hooks/use-agent-profile-availability", () => ({
  useAgentProfileAvailability: () => useAgentProfileAvailabilityMock(),
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => useActiveConversationMock(),
}));

vi.mock("#/hooks/query/use-active-acp-profile-detail", () => ({
  useActiveAcpProfileDetail: () => null,
}));

vi.mock("#/hooks/mutation/use-activate-agent-profile", () => ({
  useActivateAgentProfile: () => ({
    mutate: activateProfileMutate,
    isPending: false,
  }),
  ACTIVATE_AGENT_PROFILE_MUTATION_KEY: ["activate-agent-profile"],
}));

vi.mock("#/hooks/mutation/use-create-conversation", () => ({
  useCreateConversation: () => ({
    mutateAsync: vi.fn().mockResolvedValue({ conversation_id: "conv-new" }),
  }),
  CREATE_CONVERSATION_MUTATION_KEY: ["create-conversation"],
}));

vi.mock("#/hooks/use-chat-input-llm-profile-state", () => ({
  useChatInputLlmProfileState: () => useChatInputLlmProfileStateMock(),
}));

vi.mock("#/hooks/use-chat-input-model-state", () => ({
  useChatInputModelState: () => useChatInputModelStateMock(),
}));

vi.mock("#/hooks/use-model-catalog-warning", () => ({
  useModelCatalogWarning: () => () => false,
}));

vi.mock("#/hooks/query/use-free-models", () => ({
  useFreeModels: () => new Set<string>(),
}));

import { ChatInputAgentModelPicker } from "#/components/features/chat/components/chat-input-agent-model-picker";

const PROFILES = [
  { id: "id-default", name: "default", agent_kind: "openhands" as const },
  { id: "id-pr", name: "PR Reviewer", agent_kind: "openhands" as const },
  { id: "id-codex", name: "Codex", agent_kind: "acp" as const },
];

describe("ChatInputAgentModelPicker", () => {
  const selectLlmProfile = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
    useAgentProfileAvailabilityMock.mockReturnValue(true);
    useAgentProfilesMock.mockReturnValue({
      data: { profiles: PROFILES, active_agent_profile_id: "id-default" },
      isLoading: false,
    });
    useActiveConversationMock.mockReturnValue({
      data: undefined,
      isLoading: false,
    });
    useChatInputLlmProfileStateMock.mockReturnValue({
      profiles: [
        { name: "sonnet-5", model: "claude-sonnet-5" },
        { name: "opus-4.7", model: "claude-opus-4.7" },
      ],
      currentProfileName: "sonnet-5",
      currentProfileModel: "claude-sonnet-5",
      isLoading: false,
      isSwitching: false,
      canSwitchProfile: true,
      selectProfile: selectLlmProfile,
    });
    useChatInputModelStateMock.mockReturnValue({
      isAcpContext: false,
      displayModel: "claude-sonnet-5",
      currentModelId: "claude-sonnet-5",
      selectedModelId: "claude-sonnet-5",
      availableAcpModels: [],
      agentDefaultLabel: null,
      effortChoices: [],
      selectedEffort: null,
      agentDefaultEffortLabel: null,
      showAcpPicker: false,
      switchConversationId: null,
      destinationPath: "/settings/llm",
      destinationLabel: "LLM Settings",
    });
  });

  it("renders a combined pill with brand mark and opens a two-column popover pre-start", () => {
    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    const trigger = screen.getByTestId("chat-input-agent-model-picker");
    expect(trigger).toHaveTextContent("default");
    expect(trigger).toHaveTextContent("sonnet-5");
    expect(
      screen.getByTestId("agent-brand-icon-openhands"),
    ).toBeInTheDocument();

    fireEvent.click(trigger);

    expect(
      screen.getByTestId("agent-model-popover-profiles-column"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("agent-model-popover-models-column"),
    ).toBeInTheDocument();

    fireEvent.click(
      screen.getByTestId("chat-input-agent-profile-option-PR Reviewer"),
    );
    expect(activateProfileMutate).toHaveBeenCalledWith("id-pr");

    fireEvent.click(
      screen.getByTestId("chat-input-llm-profile-option-opus-4.7"),
    );
    expect(selectLlmProfile).toHaveBeenCalledWith("opus-4.7");
  });

  it("shows monogram fallback for custom profiles in the combined pill", () => {
    useAgentProfilesMock.mockReturnValue({
      data: { profiles: PROFILES, active_agent_profile_id: "id-pr" },
      isLoading: false,
    });

    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    expect(screen.getByTestId("agent-profile-monogram")).toHaveTextContent(
      "PR",
    );
  });

  it("locks agent profile switching in an active conversation while keeping LLM switching live", () => {
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-1",
        launched_agent_profile: { agent_profile_id: "id-default", revision: 1 },
      },
      isLoading: false,
    });

    renderWithProviders(
      <ChatInputAgentModelPicker hasStartedConversation />,
      {
        navigation: { conversationId: "conv-1" },
      },
    );

    expect(
      screen.getByTestId("chat-input-agent-locked-icon"),
    ).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));

    expect(screen.getByTestId("agent-profile-locked-badge")).toBeInTheDocument();
    expect(
      screen.getByTestId("chat-input-agent-profile-option-Codex"),
    ).toBeDisabled();

    fireEvent.click(
      screen.getByTestId("chat-input-llm-profile-option-opus-4.7"),
    );
    expect(selectLlmProfile).toHaveBeenCalledWith("opus-4.7");
  });

  it("falls back gracefully to a single-column model picker when agent profiles are unavailable", () => {
    useAgentProfileAvailabilityMock.mockReturnValue(false);

    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    const trigger = screen.getByTestId("chat-input-agent-model-picker");
    expect(trigger).toHaveTextContent("sonnet-5");
    fireEvent.click(trigger);

    expect(
      screen.queryByTestId("agent-model-popover-profiles-column"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("agent-model-popover-models-column"),
    ).toBeInTheDocument();
  });
});
