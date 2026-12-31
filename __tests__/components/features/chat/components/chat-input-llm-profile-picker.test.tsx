import { fireEvent, screen } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderWithProviders } from "test-utils";

const useChatInputLlmProfileStateMock = vi.fn();

vi.mock("#/hooks/use-chat-input-llm-profile-state", () => ({
  useChatInputLlmProfileState: () => useChatInputLlmProfileStateMock(),
}));
vi.mock("#/hooks/use-chat-input-profile-state", () => ({
  useChatInputProfileState: () => ({ isAvailable: true }),
}));

import { useFreeModelsStore } from "#/stores/free-models-store";
import { ChatInputLlmProfileMenuContent } from "#/components/features/chat/components/chat-input-llm-profile-picker";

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
const onClose = vi.fn();

function state(overrides = {}) {
  return {
    profiles: PROFILES,
    currentProfileName: "Fast",
    currentProfileModel: "openai/gpt-4o-mini",
    isLoading: false,
    isSwitching: false,
    canSwitchProfile: true,
    selectProfile,
    ...overrides,
  };
}

// The menu renders <li> children for the <ul> its callers provide.
const renderMenu = (onAddProfileToConversation?: () => void) =>
  renderWithProviders(
    <ul>
      <ChatInputLlmProfileMenuContent
        onClose={onClose}
        onAddProfileToConversation={onAddProfileToConversation}
      />
    </ul>,
  );

describe("ChatInputLlmProfileMenuContent", () => {
  beforeEach(() => {
    selectProfile.mockReset();
    onClose.mockReset();
    useChatInputLlmProfileStateMock.mockReset();
    useChatInputLlmProfileStateMock.mockReturnValue(state());
    useFreeModelsStore.setState({
      freeModels: new Set(),
      defaultModel: null,
      defaultModelReady: false,
    });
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

    renderMenu(onAddProfileToConversation);
    fireEvent.click(
      screen.getByTestId("chat-input-add-llm-profile-to-conversation"),
    );

    expect(onAddProfileToConversation).toHaveBeenCalledTimes(1);
  });

  it("hides the settings link when conversation add flow is available", () => {
    const { container } = renderMenu(() => {});

    expect(
      screen.getByTestId("chat-input-add-llm-profile-to-conversation"),
    ).toBeInTheDocument();
    expect(
      container.ownerDocument.querySelector('a[href="/settings/llm"]'),
    ).toBeNull();
  });

  it("live-switches to the picked profile", () => {
    renderMenu();
    fireEvent.click(screen.getByTestId("chat-input-llm-profile-option-Smart"));

    expect(selectProfile).toHaveBeenCalledWith("Smart");
    expect(onClose).toHaveBeenCalled();
  });

  it("does not switch when the current profile is re-selected", () => {
    renderMenu();
    fireEvent.click(screen.getByTestId("chat-input-llm-profile-option-Fast"));

    expect(selectProfile).not.toHaveBeenCalled();
  });

  it("names the current profile without selectable options when switching is unavailable", () => {
    useChatInputLlmProfileStateMock.mockReturnValue(
      state({ canSwitchProfile: false }),
    );

    renderMenu();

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

    renderMenu();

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

    renderMenu();

    expect(
      screen.getByTestId("chat-input-llm-profile-current"),
    ).toHaveTextContent("OpenHands DeepSeek V4 Flash (free)");
  });

  it("calls the add-to-conversation action from the profile menu", () => {
    const onAddProfileToConversation = vi.fn();
    renderMenu(onAddProfileToConversation);
    fireEvent.click(
      screen.getByTestId("chat-input-add-llm-profile-to-conversation"),
    );

    expect(onAddProfileToConversation).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalled();
  });

  it("links to the agent settings page", () => {
    const { container } = renderMenu();

    const link = container.ownerDocument.querySelector('a[href="/agents"]');
    expect(link).not.toBeNull();
    expect(link).toHaveTextContent("DO_AGENTS$MANAGE");
  });
});
