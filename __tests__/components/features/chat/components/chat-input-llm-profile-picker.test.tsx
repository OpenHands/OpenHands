import { act, fireEvent, screen } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderWithProviders } from "test-utils";

const useChatInputLlmProfileStateMock = vi.fn();

vi.mock("#/hooks/use-chat-input-llm-profile-state", () => ({
  useChatInputLlmProfileState: () => useChatInputLlmProfileStateMock(),
}));

import { useFreeModelsStore } from "#/stores/free-models-store";
import { ChatInputLlmProfilePicker } from "#/components/features/chat/components/chat-input-llm-profile-picker";
import { buildLlmProfileSources } from "#/utils/llm-profile-source";
import { I18nKey } from "#/i18n/declaration";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import type { ProviderConnection } from "#/api/provider-connections-service/provider-connections-service.api";

const PROFILES: ProfileInfo[] = [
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

interface StateOverrides {
  profiles?: ProfileInfo[];
  connections?: ProviderConnection[];
  missingProfile?: { name: string; model: string | null } | null;
  currentProfileName?: string | null;
  currentProfileModel?: string | null;
  isLoading?: boolean;
  isSwitching?: boolean;
  canSwitchProfile?: boolean;
  profileSources?: ReturnType<typeof buildLlmProfileSources>;
}

function state(overrides: StateOverrides = {}) {
  const profiles = overrides.profiles ?? PROFILES;
  return {
    profiles,
    currentProfileName: "Fast",
    currentProfileModel: "openai/gpt-4o-mini",
    isLoading: false,
    isSwitching: false,
    canSwitchProfile: true,
    // Build the source index the same way the real hook does, so the component
    // tests exercise the provider/connection identification end to end.
    profileSources: buildLlmProfileSources(
      profiles,
      overrides.connections ?? [],
      overrides.missingProfile ?? null,
    ),
    selectProfile,
    ...overrides,
  };
}

describe("ChatInputLlmProfilePicker", () => {
  beforeEach(() => {
    selectProfile.mockReset();
    useChatInputLlmProfileStateMock.mockReset();
    useChatInputLlmProfileStateMock.mockReturnValue(state());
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

  describe("provider sources", () => {
    const CONNECTIONS: ProviderConnection[] = [
      {
        id: "conn-work",
        display_name: "Work Anthropic",
        provider: "anthropic",
        base_url: null,
        api_key_set: true,
        created_at: 0,
        updated_at: 0,
      },
      {
        id: "conn-personal",
        display_name: "Personal Anthropic",
        provider: "anthropic",
        base_url: null,
        api_key_set: true,
        created_at: 0,
        updated_at: 0,
      },
      {
        id: "conn-home",
        display_name: "Home Ollama",
        provider: "custom",
        base_url: "http://localhost:11434/v1",
        api_key_set: true,
        created_at: 0,
        updated_at: 0,
      },
    ];

    const DUPLICATE_MODEL_PROFILES: ProfileInfo[] = [
      {
        name: "Claude Work",
        model: "anthropic/claude-opus",
        base_url: null,
        api_key_set: true,
        provider_connection_id: "conn-work",
      },
      {
        name: "Claude Personal",
        model: "anthropic/claude-opus",
        base_url: null,
        api_key_set: true,
        provider_connection_id: "conn-personal",
      },
      {
        name: "Local Llama",
        model: "openai/llama-3",
        base_url: null,
        api_key_set: true,
        provider_connection_id: "conn-home",
      },
    ];

    it("labels the provider of every listed choice and of the active pill", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: DUPLICATE_MODEL_PROFILES,
          connections: CONNECTIONS,
          currentProfileName: "Local Llama",
          currentProfileModel: "openai/llama-3",
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);

      expect(
        screen.getByTestId("chat-input-llm-profile-source"),
      ).toHaveTextContent(I18nKey.LLM$PROFILE_SOURCE_LOCAL);
      expect(
        screen.getByTestId("chat-input-llm-profile"),
      ).not.toHaveTextContent("OpenAI");

      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      // A hosted provider is named for a connection-linked model…
      expect(
        screen.getByTestId("llm-profile-source-Claude Work"),
      ).toHaveTextContent("Anthropic");
      // …while a self-hosted endpoint is a local source, not a hosted provider.
      expect(
        screen.getByTestId("llm-profile-source-Local Llama"),
      ).toHaveTextContent(I18nKey.LLM$PROFILE_SOURCE_LOCAL);
      expect(
        screen.getByTestId("llm-profile-source-Local Llama"),
      ).not.toHaveTextContent("OpenAI");
    });

    it("identifies a profile's own local base URL as a local source", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: [
            {
              name: "vLLM",
              model: "llama-3-70b",
              base_url: "http://10.0.0.4:8000/v1",
              api_key_set: true,
            },
          ],
          currentProfileName: "vLLM",
          currentProfileModel: "llama-3-70b",
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);
      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      expect(screen.getByTestId("llm-profile-source-vLLM")).toHaveTextContent(
        I18nKey.LLM$PROFILE_SOURCE_LOCAL,
      );
    });

    it("adds the connection name only when two listed profiles share a model", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: DUPLICATE_MODEL_PROFILES,
          connections: CONNECTIONS,
          currentProfileName: "Claude Work",
          currentProfileModel: "anthropic/claude-opus",
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);
      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      expect(
        screen.getByTestId("llm-profile-source-Claude Work"),
      ).toHaveTextContent("Anthropic · Work Anthropic");
      expect(
        screen.getByTestId("llm-profile-source-Claude Personal"),
      ).toHaveTextContent("Anthropic · Personal Anthropic");
      // Its model is unique, so no connection label is added.
      expect(
        screen.getByTestId("llm-profile-source-Local Llama"),
      ).toHaveTextContent(I18nKey.LLM$PROFILE_SOURCE_LOCAL);
      expect(
        screen.getByTestId("llm-profile-source-Local Llama"),
      ).not.toHaveTextContent("Home Ollama");
    });

    it("renders no connection labels when no two profiles share a model", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: [DUPLICATE_MODEL_PROFILES[0], DUPLICATE_MODEL_PROFILES[2]],
          connections: CONNECTIONS,
          currentProfileName: "Claude Work",
          currentProfileModel: "anthropic/claude-opus",
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);
      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      expect(
        screen.getByTestId("llm-profile-source-Claude Work"),
      ).toHaveTextContent("Anthropic");
      expect(
        screen.getByTestId("llm-profile-source-Claude Work"),
      ).not.toHaveTextContent("Work Anthropic");
    });

    it("names a still-running profile with a visible missing-source state", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: PROFILES,
          currentProfileName: "Deleted",
          currentProfileModel: "anthropic/claude-opus",
          missingProfile: { name: "Deleted", model: "anthropic/claude-opus" },
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);

      expect(screen.getByTestId("chat-input-llm-profile")).toHaveTextContent(
        "Deleted",
      );
      expect(
        screen.getByTestId("chat-input-llm-profile-missing-source"),
      ).toBeInTheDocument();

      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      // The menu names the profile the conversation still runs, with its model
      // and the missing-source state…
      expect(
        screen.getByTestId("chat-input-llm-profile-missing-current"),
      ).toHaveTextContent("Deleted");
      expect(
        screen.getByTestId("chat-input-llm-profile-missing-current"),
      ).toHaveTextContent(I18nKey.LLM$PROFILE_SOURCE_MISSING);
      // …while the listed profiles are untouched, and none claims to be current.
      expect(
        screen.queryByTestId("chat-input-llm-profile-option-Deleted"),
      ).not.toBeInTheDocument();
      expect(
        screen.getByTestId("chat-input-llm-profile-option-Fast"),
      ).toBeInTheDocument();
    });

    it("marks the missing source on a read-only surface", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          canSwitchProfile: false,
          currentProfileName: "Deleted",
          currentProfileModel: "anthropic/claude-opus",
          missingProfile: { name: "Deleted", model: "anthropic/claude-opus" },
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);
      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      expect(
        screen.getByTestId("chat-input-llm-profile-current"),
      ).toHaveTextContent("Deleted");
      expect(
        screen.getByTestId("chat-input-llm-profile-missing-source"),
      ).toBeInTheDocument();
      expect(
        screen.getByTestId("llm-profile-missing-source"),
      ).toBeInTheDocument();
    });

    it("shows the broken-connection and missing-key indicators", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: [
            {
              name: "Broken",
              model: "openai/gpt-4o",
              base_url: null,
              api_key_set: true,
              provider_connection_id: "conn-gone",
              provider_connection_broken: true,
            },
            {
              name: "No Key",
              model: "openai/gpt-5",
              base_url: null,
              api_key_set: false,
            },
          ],
          currentProfileName: "Broken",
          currentProfileModel: "openai/gpt-4o",
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);
      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      expect(
        screen.getByTestId("profile-broken-connection-badge"),
      ).toBeInTheDocument();
      expect(
        screen.getByTestId("llm-profile-missing-key-No Key"),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId("llm-profile-missing-key-Broken"),
      ).not.toBeInTheDocument();
    });

    it("never renders credential material", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: [
            {
              // A defensive fixture: the backend never sends a key, and if it
              // ever did the picker must not surface it.
              ...DUPLICATE_MODEL_PROFILES[0],
              api_key: "sk-live-secret-value",
            } as ProfileInfo,
            DUPLICATE_MODEL_PROFILES[2],
          ],
          connections: CONNECTIONS,
          currentProfileName: "Claude Work",
          currentProfileModel: "anthropic/claude-opus",
        }),
      );

      const { container } = renderWithProviders(<ChatInputLlmProfilePicker />);
      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

      expect(container.innerHTML).not.toContain("sk-live-secret-value");
      expect(container.innerHTML).not.toContain("api_key");
    });

    it("selects the exact listed profile and never a substitute", () => {
      useChatInputLlmProfileStateMock.mockReturnValue(
        state({
          profiles: DUPLICATE_MODEL_PROFILES,
          connections: CONNECTIONS,
          currentProfileName: "Claude Work",
          currentProfileModel: "anthropic/claude-opus",
        }),
      );

      renderWithProviders(<ChatInputLlmProfilePicker />);
      fireEvent.click(screen.getByTestId("chat-input-llm-profile"));
      fireEvent.click(
        screen.getByTestId("chat-input-llm-profile-option-Claude Personal"),
      );

      expect(selectProfile).toHaveBeenCalledTimes(1);
      expect(selectProfile).toHaveBeenCalledWith("Claude Personal");
    });
  });

  it("links to the LLM profiles settings page", () => {
    const { container } = renderWithProviders(<ChatInputLlmProfilePicker />);
    fireEvent.click(screen.getByTestId("chat-input-llm-profile"));

    expect(
      container.ownerDocument.querySelector('a[href="/settings/llm"]'),
    ).not.toBeNull();
  });
});
