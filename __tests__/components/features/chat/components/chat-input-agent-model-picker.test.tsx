import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { useModelStore } from "#/stores/model-store";

const useAgentProfilesMock = vi.fn();
const useAgentProfileAvailabilityMock = vi.fn();
const useActiveConversationMock = vi.fn();
const useChatInputLlmProfileStateMock = vi.fn();
const useChatInputModelStateMock = vi.fn();
const activateProfileMutate = vi.fn();
const switchAcpEffortMutate = vi.fn();
const switchLlmProfileAndLogMock = vi.fn();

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

vi.mock("#/hooks/mutation/use-switch-acp-effort", () => ({
  useSwitchAcpEffort: () => ({
    mutate: switchAcpEffortMutate,
    isPending: false,
  }),
}));

vi.mock("#/hooks/mutation/use-switch-llm-profile-and-log", () => ({
  useSwitchLlmProfileAndLog: () => ({
    switchAndLog: switchLlmProfileAndLogMock,
    isPending: false,
  }),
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
    useModelStore.getState().clearAll();
    vi.spyOn(ProfilesService, "getProfile").mockResolvedValue({
      name: "sonnet-5",
      config: {
        model: "claude-sonnet-5",
        api_key: "encrypted-secret",
        reasoning_effort: "high",
      },
      api_key_set: true,
    });
    vi.spyOn(ProfilesService, "saveProfile").mockResolvedValue({
      name: "sonnet-5",
      message: "Profile saved",
    });
    vi.spyOn(
      AgentServerConversationService,
      "switchReasoningEffort",
    ).mockResolvedValue(undefined);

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

  it("defaults to Brand Mark + Model + Effort on the trigger pill and opens a two-column popover", async () => {
    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    const trigger = screen.getByTestId("chat-input-agent-model-picker");
    expect(trigger).not.toHaveTextContent("default");
    expect(trigger).toHaveTextContent("sonnet-5");
    expect(
      screen.getByTestId("agent-brand-icon-openhands"),
    ).toBeInTheDocument();
    expect(trigger).toHaveAttribute(
      "title",
      expect.stringContaining("default"),
    );

    await waitFor(() => {
      expect(screen.getByTestId("chat-input-effort-label")).toBeInTheDocument();
    });

    fireEvent.click(trigger);

    expect(
      screen.getByTestId("agent-model-popover-profiles-column"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("agent-model-popover-models-column"),
    ).toBeInTheDocument();
    for (const link of screen.getAllByRole("link")) {
      expect(link).toHaveAttribute("href", "/agents");
    }
    const effortFlyout = screen.getByTestId("chat-input-llm-effort-section");
    expect(
      screen.getByTestId("chat-input-agent-model-popover"),
    ).not.toContainElement(effortFlyout);
    expect(
      Array.from(effortFlyout.querySelectorAll("button")).map((button) =>
        button.getAttribute("data-testid"),
      ),
    ).toEqual([
      "chat-input-llm-effort-option-none",
      "chat-input-llm-effort-option-low",
      "chat-input-llm-effort-option-medium",
      "chat-input-llm-effort-option-high",
      "chat-input-llm-effort-option-xhigh",
    ]);
    expect(
      within(
        screen.getByTestId("chat-input-llm-profile-option-sonnet-5"),
      ).getByTestId("chat-input-effort-badge"),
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

  it("switches to a one-section-open stack when the composer is too narrow for side-by-side panels", () => {
    const originalWidth = window.innerWidth;
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: 480,
    });

    try {
      renderWithProviders(<ChatInputAgentModelPicker />, {
        navigation: { conversationId: null },
      });

      fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));

      expect(
        screen.getByTestId("chat-input-agent-model-popover"),
      ).toHaveAttribute("data-layout", "compact");
      expect(
        screen.getByTestId("agent-model-section-toggle-model"),
      ).toHaveAttribute("aria-expanded", "true");
      expect(
        screen.getByTestId("chat-input-llm-profile-option-opus-4.7"),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId("chat-input-llm-effort-section"),
      ).not.toBeInTheDocument();

      fireEvent.click(screen.getByTestId("agent-model-section-toggle-effort"));

      expect(
        screen.getByTestId("chat-input-llm-effort-option-low"),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId("chat-input-llm-profile-option-opus-4.7"),
      ).not.toBeInTheDocument();
      expect(
        screen.getByTestId("agent-model-section-toggle-model"),
      ).toHaveAttribute("aria-expanded", "false");
    } finally {
      Object.defineProperty(window, "innerWidth", {
        configurable: true,
        value: originalWidth,
      });
    }
  });

  it("renders the agent profile name on the pill when showAgentName is true", () => {
    renderWithProviders(<ChatInputAgentModelPicker showAgentName />, {
      navigation: { conversationId: null },
    });

    const trigger = screen.getByTestId("chat-input-agent-model-picker");
    expect(trigger).toHaveTextContent("default");
    expect(trigger).toHaveTextContent("sonnet-5");
  });

  it("shows monogram fallback for custom profiles in the Brand Mark pill", () => {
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

  it("stores a home reasoning effort change as a launch-only override without mutating the saved profile", async () => {
    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    await waitFor(() => {
      expect(screen.getByTestId("chat-input-effort-label")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));

    const highButton = screen.getByTestId("chat-input-llm-effort-option-high");
    expect(highButton).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByTestId("chat-input-llm-effort-option-medium"));

    expect(useModelStore.getState().homeReasoningSelection).toEqual({
      profileName: "sonnet-5",
      effort: "medium",
    });
    expect(
      screen.getByTestId("chat-input-llm-effort-option-medium"),
    ).toHaveAttribute("aria-pressed", "true");
    expect(ProfilesService.saveProfile).not.toHaveBeenCalled();

    // Picking the profile's saved effort again clears the launch override.
    fireEvent.click(screen.getByTestId("chat-input-llm-effort-option-high"));
    expect(useModelStore.getState().homeReasoningSelection).toBeNull();
  });

  it("uses server-reported native reasoning efforts in an active conversation and switches conversation-scoped", async () => {
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-1",
        agent_kind: "openhands",
        conversation_url: null,
        session_api_key: null,
        launched_agent_profile: { agent_profile_id: "id-default", revision: 1 },
        llm_current_effort: "high",
        llm_available_efforts: [
          { value: "none", label: "None" },
          { value: "low", label: "Low" },
          { value: "medium", label: "Medium" },
          { value: "high", label: "High" },
          { value: "xhigh", label: "Extra High" },
        ],
      },
      isLoading: false,
    });

    renderWithProviders(<ChatInputAgentModelPicker hasStartedConversation />, {
      navigation: { conversationId: "conv-1" },
    });

    expect(screen.getByTestId("chat-input-effort-label")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));

    const effortSection = screen.getByTestId("chat-input-llm-effort-section");
    expect(
      Array.from(effortSection.querySelectorAll("button")).map((button) =>
        button.getAttribute("data-testid"),
      ),
    ).toEqual([
      "chat-input-llm-effort-option-default",
      "chat-input-llm-effort-option-none",
      "chat-input-llm-effort-option-low",
      "chat-input-llm-effort-option-medium",
      "chat-input-llm-effort-option-high",
      "chat-input-llm-effort-option-xhigh",
    ]);
    expect(
      screen.getByTestId("chat-input-llm-effort-option-high"),
    ).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByTestId("chat-input-llm-effort-option-low"));

    await waitFor(() => {
      expect(
        AgentServerConversationService.switchReasoningEffort,
      ).toHaveBeenCalledWith("conv-1", "low", {
        conversationUrl: null,
        sessionApiKey: null,
      });
    });
    expect(ProfilesService.saveProfile).not.toHaveBeenCalled();

    // Selecting Agent default sends null to clear the conversation-scoped override.
    fireEvent.click(screen.getByTestId("chat-input-llm-effort-option-default"));
    await waitFor(() => {
      expect(
        AgentServerConversationService.switchReasoningEffort,
      ).toHaveBeenCalledWith("conv-1", null, {
        conversationUrl: null,
        sessionApiKey: null,
      });
    });
  });

  it("hides the native reasoning effort flyout in an active conversation when the model reports none", () => {
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-no-effort",
        agent_kind: "openhands",
        launched_agent_profile: { agent_profile_id: "id-default", revision: 1 },
        llm_current_effort: null,
        llm_available_efforts: [],
      },
      isLoading: false,
    });

    renderWithProviders(<ChatInputAgentModelPicker hasStartedConversation />, {
      navigation: { conversationId: "conv-no-effort" },
    });

    expect(
      screen.queryByTestId("chat-input-effort-label"),
    ).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));
    expect(
      screen.queryByTestId("chat-input-llm-effort-section"),
    ).not.toBeInTheDocument();
  });

  it("shows an inline search filter when 8 or more LLM profiles are configured", () => {
    const manyProfiles = Array.from({ length: 12 }, (_, idx) => ({
      name: `profile-${idx + 1}`,
      model: idx === 11 ? "openai/o3-mini" : `anthropic/claude-${idx + 1}`,
    }));
    useChatInputLlmProfileStateMock.mockReturnValue({
      profiles: manyProfiles,
      currentProfileName: "profile-1",
      currentProfileModel: "anthropic/claude-1",
      isLoading: false,
      isSwitching: false,
      canSwitchProfile: true,
      selectProfile: selectLlmProfile,
    });

    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));

    expect(screen.getByTestId("chat-input-model-count")).toHaveTextContent(
      "12",
    );
    const searchInput = screen.getByTestId("chat-input-llm-filter");
    fireEvent.change(searchInput, { target: { value: "o3-mini" } });

    expect(
      screen.getByTestId("chat-input-llm-profile-option-profile-12"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("chat-input-llm-profile-option-profile-1"),
    ).not.toBeInTheDocument();
  });

  it("lists the ACP agent default first in the reasoning effort flyout", () => {
    useChatInputModelStateMock.mockReturnValue({
      isAcpContext: true,
      displayModel: "Claude Opus 4.7 · High",
      currentModelId: "opus-4.7",
      selectedModelId: "opus-4.7",
      availableAcpModels: [
        { id: "opus-4.7", label: "Claude Opus 4.7" },
        { id: "sonnet-4.6", label: "Claude Sonnet 4.6" },
      ],
      agentDefaultLabel: null,
      effortChoices: [
        { value: "low", label: "Low" },
        { value: "medium", label: "Medium" },
        { value: "high", label: "High" },
        { value: "xhigh", label: "Xhigh" },
        { value: "max", label: "Max" },
        { value: "ultra", label: "Ultra" },
      ],
      selectedEffort: null,
      agentDefaultEffortLabel: "Agent default",
      showAcpPicker: true,
      switchConversationId: "conv-acp-1",
      destinationPath: "/settings/agents",
      destinationLabel: "Agent Settings",
    });

    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: "conv-acp-1" },
    });

    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));
    const effortSection = screen.getByTestId("chat-input-acp-effort-section");
    expect(effortSection).toBeInTheDocument();

    const defaultBtn = screen.getByTestId(
      "chat-input-acp-effort-option-agent-default",
    );
    expect(defaultBtn).toHaveTextContent("Agent default");
    expect(defaultBtn).toHaveAttribute("aria-pressed", "true");
    expect(
      Array.from(effortSection.querySelectorAll("button")).map((btn) =>
        btn.getAttribute("title"),
      ),
    ).toEqual([
      "Agent default",
      "Low",
      "Medium",
      "High",
      "Xhigh",
      "Max",
      "Ultra",
    ]);

    fireEvent.click(screen.getByTestId("chat-input-acp-effort-option-low"));
    expect(switchAcpEffortMutate).toHaveBeenCalledWith({
      conversationId: "conv-acp-1",
      effort: "low",
    });
  });

  it("promotes an explicit ACP default choice to the top of the effort flyout", () => {
    useChatInputModelStateMock.mockReturnValue({
      isAcpContext: true,
      displayModel: "Default (recommended) · Default",
      currentModelId: "default",
      selectedModelId: "default",
      availableAcpModels: [{ id: "default", label: "Default (recommended)" }],
      agentDefaultLabel: null,
      effortChoices: [
        { value: "default", label: "Default" },
        { value: "low", label: "Low" },
        { value: "medium", label: "Medium" },
        { value: "high", label: "High" },
      ],
      selectedEffort: "default",
      agentDefaultEffortLabel: null,
      showAcpPicker: true,
      switchConversationId: "conv-acp-2",
      destinationPath: "/settings/agents",
      destinationLabel: "Agent Settings",
    });

    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: "conv-acp-2" },
    });

    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));
    const defaultBtn = screen.getByTestId(
      "chat-input-acp-effort-option-default",
    );
    expect(defaultBtn).toHaveAttribute("aria-pressed", "true");
    expect(
      Array.from(
        screen
          .getByTestId("chat-input-acp-effort-section")
          .querySelectorAll("button"),
      ).map((btn) => btn.getAttribute("title")),
    ).toEqual(["Default", "Low", "Medium", "High"]);
  });

  it("locks agent profile switching in an active conversation while keeping LLM switching live", () => {
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-1",
        launched_agent_profile: { agent_profile_id: "id-default", revision: 1 },
      },
      isLoading: false,
    });

    renderWithProviders(<ChatInputAgentModelPicker hasStartedConversation />, {
      navigation: { conversationId: "conv-1" },
    });

    fireEvent.click(screen.getByTestId("chat-input-agent-model-picker"));

    expect(
      screen.getByTestId("agent-profile-locked-badge"),
    ).toBeInTheDocument();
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

  it("shows the active profile's provider source on the trigger pill", () => {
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
      profileSources: {
        "sonnet-5": {
          profileName: "sonnet-5",
          model: "claude-sonnet-5",
          kind: "hosted",
          provider: "anthropic",
          providerLabel: "Anthropic",
          connectionId: null,
          connectionName: null,
          connectionBroken: false,
          apiKeyMissing: false,
          showConnectionName: false,
          missing: false,
        },
      },
    });

    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    const trigger = screen.getByTestId("chat-input-agent-model-picker");
    expect(trigger).toHaveTextContent("sonnet-5");
    expect(
      screen.getByTestId("chat-input-llm-profile-source"),
    ).toHaveTextContent("Anthropic");
    expect(trigger).toHaveAttribute(
      "title",
      expect.stringContaining("Anthropic"),
    );
  });

  it("flags a missing active profile instead of hiding the LLM surface", () => {
    useChatInputLlmProfileStateMock.mockReturnValue({
      profiles: [],
      currentProfileName: "Deleted",
      currentProfileModel: "anthropic/claude-opus",
      isLoading: false,
      isSwitching: false,
      canSwitchProfile: true,
      selectProfile: selectLlmProfile,
      profileSources: {
        Deleted: {
          profileName: "Deleted",
          model: "anthropic/claude-opus",
          kind: "unknown",
          provider: null,
          providerLabel: null,
          connectionId: null,
          connectionName: null,
          connectionBroken: false,
          apiKeyMissing: false,
          showConnectionName: false,
          missing: true,
        },
      },
    });

    renderWithProviders(<ChatInputAgentModelPicker />, {
      navigation: { conversationId: null },
    });

    const trigger = screen.getByTestId("chat-input-agent-model-picker");
    expect(trigger).toHaveTextContent("Deleted");
    expect(
      screen.getByTestId("chat-input-llm-profile-missing-source"),
    ).toBeInTheDocument();

    fireEvent.click(trigger);

    expect(
      screen.getByTestId("chat-input-llm-profile-missing-current"),
    ).toHaveTextContent("Deleted");
    expect(
      screen.queryByTestId("chat-input-llm-profile-option-Deleted"),
    ).not.toBeInTheDocument();
  });
});
