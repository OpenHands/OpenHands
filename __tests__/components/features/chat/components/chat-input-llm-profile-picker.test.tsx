import { act, fireEvent, screen } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderWithProviders } from "test-utils";

const useChatInputLlmProfileStateMock = vi.fn();
const useChatInputProfileStateMock = vi.fn();
const useOptionalConversationIdMock = vi.fn();

vi.mock("#/hooks/use-chat-input-llm-profile-state", () => ({
  useChatInputLlmProfileState: () => useChatInputLlmProfileStateMock(),
}));
vi.mock("#/hooks/use-chat-input-profile-state", () => ({
  useChatInputProfileState: () => useChatInputProfileStateMock(),
}));
vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => useOptionalConversationIdMock(),
}));

import { useFreeModelsStore } from "#/stores/free-models-store";
import { ChatInputLlmProfilePicker } from "#/components/features/chat/components/chat-input-llm-profile-picker";

const PROFILES = [
  {
    name: "Fast",
    model: "openai/gpt-4o-mini",
    base_url: null,
    api_key_set: true,
  },
  {
    name: "Smart",
    model: "anthropic/claude-opus",
    base_url: null,
    api_key_set: true,
  },
];

const selectProfile = vi.fn();
const selectEffort = vi.fn();
const selectHomeReasoningEffort = vi.fn();
const selectAgentProfile = vi.fn();

function state(overrides = {}) {
  return {
    profiles: PROFILES,
    currentProfileName: "Fast",
    currentProfileModel: "openai/gpt-4o-mini",
    isLoading: false,
    isSwitching: false,
    canSwitchProfile: true,
    effortChoices: [],
    selectedEffort: null,
    profileDefaultEffortLabel: null,
    homeReasoningProfileName: null,
    selectProfile,
    selectEffort,
    selectHomeReasoningEffort,
    ...overrides,
  };
}

describe("ChatInputLlmProfilePicker", () => {
  beforeEach(() => {
    selectProfile.mockReset();
    selectEffort.mockReset();
    selectHomeReasoningEffort.mockReset();
    selectAgentProfile.mockReset();
    useChatInputLlmProfileStateMock.mockReset();
    useChatInputLlmProfileStateMock.mockReturnValue(state());
    useChatInputProfileStateMock.mockReset();
    useChatInputProfileStateMock.mockReturnValue({
      profiles: [
        { id: "agent-default", name: "default", agent_kind: "openhands" },
        { id: "agent-reviewer", name: "reviewer", agent_kind: "openhands" },
      ],
      currentProfileId: "agent-default",
      currentProfileName: "default",
      isInConversation: false,
      isLoading: false,
      isSwitching: false,
      isAvailable: true,
      selectProfile: selectAgentProfile,
    });
    useOptionalConversationIdMock.mockReset();
    useOptionalConversationIdMock.mockReturnValue({ conversationId: "c1" });
    useFreeModelsStore.setState({
      freeModels: new Set(),
      defaultModel: null,
      defaultModelReady: false,
    });
  });

  it("renders nothing while loading or when there are no profiles", () => {
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({ profiles: [], isLoading: false }),
    );

    const { container } = renderWithProviders(<ChatInputLlmProfilePicker />);
    expect(container).toBeEmptyDOMElement();
  });

  it("renders the add action when no profiles are routed yet", () => {
    const onAddProfileToConversation = vi.fn();
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({
        profiles: [],
        currentProfileName: null,
        currentProfileModel: null,
      }),
    );

    renderWithProviders(
      <ChatInputLlmProfilePicker
        onAddProfileToConversation={onAddProfileToConversation}
      />,
    );
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));
    fireEvent.click(
      screen.getByTestId("chat-input-add-llm-profile-to-conversation"),
    );

    expect(onAddProfileToConversation).toHaveBeenCalledTimes(1);
  });

  it("hides the settings link when conversation add flow is available", () => {
    const { container } = renderWithProviders(
      <ChatInputLlmProfilePicker onAddProfileToConversation={() => {}} />,
    );
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    expect(
      screen.getByTestId("chat-input-add-llm-profile-to-conversation"),
    ).toBeInTheDocument();
    expect(
      container.ownerDocument.querySelector('a[href="/settings/llm"]'),
    ).toBeNull();
  });

  it("labels the pill with the current profile name", () => {
    renderWithProviders(<ChatInputLlmProfilePicker />);
    expect(screen.getByTestId("chat-input-llm-profile")).toHaveTextContent(
      "Fast",
    );
  });

  it("fits the upward menu above its trigger and follows scrolling", () => {
    renderWithProviders(<ChatInputLlmProfilePicker />);
    const trigger = screen.getByTestId("chat-input-llm-profile");
    const rect = vi.spyOn(trigger, "getBoundingClientRect");
    rect.mockReturnValue({ top: 200 } as DOMRect);
    fireEvent.click(trigger);
    const menu = screen.getByTestId("chat-input-llm-profile-popover");
    expect(menu.style.getPropertyValue("--llm-profile-menu-max-height")).toBe(
      "184px",
    );

    rect.mockReturnValue({ top: 100 } as DOMRect);
    act(() => window.dispatchEvent(new Event("scroll")));
    expect(menu.style.getPropertyValue("--llm-profile-menu-max-height")).toBe(
      "84px",
    );
    rect.mockRestore();
  });

  it("live-switches to the picked profile", () => {
    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));
    fireEvent.click(screen.getByTestId("chat-input-llm-profile-option-Smart"));

    expect(selectProfile).toHaveBeenCalledWith("Smart");
  });

  it.each(["pill", "option"])(
    "closes on Escape with focus on the %s and returns focus to the pill",
    (focusTarget) => {
      renderWithProviders(<ChatInputLlmProfilePicker />);
      const pill = screen.getByTestId("chat-input-llm-profile");
      pill.focus();
      fireEvent.click(pill);
      const option = screen.getByTestId("chat-input-llm-profile-option-Smart");
      const focused = focusTarget === "option" ? option : pill;
      focused.focus();
      fireEvent.keyDown(focused, { key: "Escape" });

      expect(
        screen.queryByTestId("chat-input-llm-profile-popover"),
      ).not.toBeInTheDocument();
      expect(pill).toHaveAttribute("aria-expanded", "false");
      expect(pill).toHaveFocus();
      expect(selectProfile).not.toHaveBeenCalled();
    },
  );

  it("does not switch when the current profile is re-selected", () => {
    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));
    fireEvent.click(screen.getByTestId("chat-input-llm-profile-option-Fast"));

    expect(selectProfile).not.toHaveBeenCalled();
  });

  it("shows and switches native reasoning effort choices", () => {
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({
        effortChoices: [
          { value: "low", label: "Low" },
          { value: "high", label: "High" },
        ],
        selectedEffort: "high",
        profileDefaultEffortLabel: "Agent default: High",
      }),
    );

    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    expect(
      screen.getByTestId("chat-input-llm-effort-option-high"),
    ).toHaveAttribute("aria-pressed", "true");
    expect(
      screen.getByTestId("chat-input-llm-effort-option-profile-default"),
    ).toHaveTextContent("Agent default: High");

    fireEvent.click(screen.getByTestId("chat-input-llm-effort-option-low"));

    expect(selectEffort).toHaveBeenCalledWith("low");
  });

  it("names the current profile without selectable options when switching is unavailable", () => {
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({ canSwitchProfile: false }),
    );

    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    expect(
      screen.getByTestId("chat-input-llm-profile-current"),
    ).toHaveTextContent("Fast");
    expect(
      screen.queryByTestId("chat-input-llm-profile-option-Smart"),
    ).not.toBeInTheDocument();
  });

  it("labels a backend-flagged free OpenHands route in the profile menu", () => {
    useFreeModelsStore.getState().setFlags({
      freeModels: new Set(["openhands/deepseek-v4-flash"]),
      defaultModel: null,
    });
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({
        profiles: [
          {
            name: "Free",
            model: "openhands/deepseek-v4-flash",
            base_url: null,
            api_key_set: true,
          },
        ],
        currentProfileName: "Free",
        currentProfileModel: "openhands/deepseek-v4-flash",
      }),
    );

    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    expect(
      screen.getByText("OpenHands DeepSeek V4 Flash (free)"),
    ).toBeInTheDocument();
  });

  it("labels a backend-flagged free OpenHands route in the read-only profile menu", () => {
    useFreeModelsStore.getState().setFlags({
      freeModels: new Set(["openhands/deepseek-v4-flash"]),
      defaultModel: null,
    });
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({
        canSwitchProfile: false,
        currentProfileModel: "openhands/deepseek-v4-flash",
      }),
    );

    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    expect(
      screen.getByTestId("chat-input-llm-profile-current"),
    ).toHaveTextContent("OpenHands DeepSeek V4 Flash (free)");
  });

  it("calls the add-to-conversation action from the profile menu", () => {
    const onAddProfileToConversation = vi.fn();
    renderWithProviders(
      <ChatInputLlmProfilePicker
        onAddProfileToConversation={onAddProfileToConversation}
      />,
    );
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));
    fireEvent.click(
      screen.getByTestId("chat-input-add-llm-profile-to-conversation"),
    );

    expect(onAddProfileToConversation).toHaveBeenCalledTimes(1);
    expect(
      screen.queryByTestId("chat-input-llm-profile-popover"),
    ).not.toBeInTheDocument();
  });

  it("opens the home reasoning drawer on hover and stores a launch-only effort", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({
        effortChoices: [
          { value: "low", label: "Low" },
          { value: "high", label: "High" },
        ],
        selectedEffort: "high",
        homeReasoningProfileName: "Smart",
        currentProfileName: "Smart",
        currentProfileModel: "anthropic/claude-opus",
      }),
    );

    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));
    fireEvent.mouseEnter(
      screen.getByTestId("chat-input-llm-profile-option-Fast"),
    );

    expect(
      screen.getByTestId("chat-input-home-reasoning-drawer"),
    ).toHaveTextContent("Fast");

    fireEvent.click(
      screen.getByTestId("chat-input-home-reasoning-option-Fast-low"),
    );

    expect(selectHomeReasoningEffort).toHaveBeenCalledWith("Fast", "low");
    expect(selectProfile).not.toHaveBeenCalled();
  });

  it("links to the agent settings page", () => {
    const { container } = renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    const link = container.ownerDocument.querySelector('a[href="/agents"]');
    expect(link).not.toBeNull();
    expect(link).toHaveTextContent("DO_AGENTS$MANAGE");
  });

  it("shows agent and scoped LLM choices together on the home page", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });

    const { container } = renderWithProviders(<ChatInputLlmProfilePicker />);
    expect(screen.getByTestId("chat-input-llm-profile")).toHaveTextContent(
      "Fast",
    );
    expect(screen.getByTestId("chat-input-home-agent-icon")).toHaveTextContent(
      "D",
    );

    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    expect(
      screen.getByTestId("chat-input-home-agent-profile-option-default"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("chat-input-home-agent-profile-option-reviewer"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("chat-input-llm-profile-option-Fast"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("chat-input-llm-profile-option-Smart"),
    ).toBeInTheDocument();
    expect(
      container.ownerDocument.querySelectorAll('a[href="/agents"]'),
    ).toHaveLength(1);
    expect(
      container.ownerDocument.querySelector('a[href="/settings/llm"]'),
    ).toBeNull();
  });

  it("switches agent profiles from the home combined menu", () => {
    useOptionalConversationIdMock.mockReturnValue({ conversationId: null });

    renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));
    fireEvent.click(
      screen.getByTestId("chat-input-home-agent-profile-option-reviewer"),
    );

    expect(selectAgentProfile).toHaveBeenCalledWith(
      expect.objectContaining({ name: "reviewer" }),
    );
    expect(
      screen.queryByTestId("chat-input-llm-profile-popover"),
    ).not.toBeInTheDocument();
  });
});
