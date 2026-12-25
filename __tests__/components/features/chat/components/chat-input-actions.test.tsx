import React from "react";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import type { CloudIntegrationsConfig } from "#/api/cloud/settings-service.api";
import { I18nKey } from "#/i18n/declaration";
import { useErrorMessageStore } from "#/stores/error-message-store";
import { resumeConversation } from "#/hooks/mutation/conversation-mutation-utils";

const useActiveConversationMock = vi.fn<
  () => {
    data:
      | {
          id?: string;
          conversation_id: string;
          agent_kind?: "openhands" | "acp";
          llm_model: string | null;
          conversation_url?: string | null;
          session_api_key?: string | null;
          sandbox_status?: string | null;
        }
      | undefined;
  }
>(() => ({ data: undefined }));

const useConversationConfigurationCapabilityMock = vi.fn(() => ({
  data: false,
}));
const useConversationLlmCapabilitiesMock = vi.fn(() => ({ canRoute: false }));
const useConversationMcpCapabilitiesMock = vi.fn(() => ({
  canInstall: false,
}));
vi.mock("#/hooks/query/use-conversation-configuration-capability", () => ({
  useConversationConfigurationCapability: () =>
    useConversationConfigurationCapabilityMock(),
  useConversationLlmCapabilities: () => useConversationLlmCapabilitiesMock(),
  useConversationMcpCapabilities: () => useConversationMcpCapabilitiesMock(),
}));

vi.mock("#/components/features/chat/conversation-configuration-modal", () => ({
  ConversationConfigurationModal: ({
    section,
    onClose,
  }: {
    section: string;
    onClose: () => void;
  }) => (
    <div data-testid="conversation-configuration-modal" data-section={section}>
      <button type="button" onClick={onClose}>
        close
      </button>
    </div>
  ),
}));

vi.mock("#/components/features/controls/agent-status", () => ({
  AgentStatus: ({
    compact,
    handleResumeAgent,
    handleRetryAgent,
  }: {
    compact?: boolean;
    handleResumeAgent: () => void;
    handleRetryAgent: () => void;
  }) => (
    <div data-testid="agent-status-stub" data-compact={String(!!compact)}>
      <button
        type="button"
        data-testid="agent-status-resume-stub"
        onClick={handleResumeAgent}
      />
      <button
        type="button"
        data-testid="agent-status-retry-stub"
        onClick={handleRetryAgent}
      />
    </div>
  ),
}));

vi.mock("#/components/features/chat/change-agent-button", () => ({
  ChangeAgentButton: () => <div data-testid="change-agent-button-stub" />,
}));

vi.mock(
  "#/components/features/chat/components/chat-input-agent-model-picker",
  () => ({
    ChatInputAgentModelPicker: ({
      hasStartedConversation,
      onAddProfileToConversation,
    }: {
      hasStartedConversation?: boolean;
      onAddProfileToConversation?: () => void;
    }) => (
      <div
        data-testid="agent-model-picker-stub"
        data-started={String(hasStartedConversation ?? "")}
      >
        {onAddProfileToConversation && (
          <button
            type="button"
            data-testid="llm-profile-add-stub"
            onClick={onAddProfileToConversation}
          >
            add
          </button>
        )}
      </div>
    ),
  }),
);

vi.mock(
  "#/components/features/chat/components/chat-input-llm-profile-picker",
  () => ({
    ChatInputLlmProfileMenuContent: () => (
      <div data-testid="llm-profile-menu-stub" />
    ),
  }),
);

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => useActiveConversationMock(),
}));

// Service-level mock (not the hook): drives the Switch-agent-profile gate,
// which reads the real useAgentProfiles query.
const listAgentProfilesMock = vi.fn();
vi.mock("#/api/agent-profiles-service/agent-profiles-service.api", () => ({
  default: {
    listProfiles: (...args: unknown[]) => listAgentProfilesMock(...args),
    getProfile: vi.fn(),
    saveProfile: vi.fn(),
    activateProfile: vi.fn(),
  },
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME: "default",
}));

// Service-level mock (not the hook): the instance config behind
// useCloudIntegrationsConfig, which tells a self-hosted instance that turned
// Agent Profiles off apart from OpenHands Cloud (OHE-3934).
const saasInstanceConfig: CloudIntegrationsConfig = {
  providersConfigured: [],
  isJiraEnabled: false,
  isJiraDcEnabled: false,
  isLinearEnabled: false,
  isSlackEnabled: false,
  deploymentMode: "cloud",
  isOrgMcpServersEnabled: false,
  isAgentProfilesEnabled: false,
  isServiceAccountsEnabled: false,
  isOauthV2LoginEnabled: false,
  isModelRouterEnabled: false,
  isFactoriesEnabled: false,
};
const fetchCloudIntegrationsConfigMock = vi.fn(async () => saasInstanceConfig);
vi.mock("#/api/cloud/settings-service.api", async () => ({
  ...(await vi.importActual<typeof import("#/api/cloud/settings-service.api")>(
    "#/api/cloud/settings-service.api",
  )),
  fetchCloudIntegrationsConfig: () => fetchCloudIntegrationsConfigMock(),
}));

vi.mock("#/hooks/mutation/conversation-mutation-utils", () => ({
  pauseConversation: vi.fn(),
  resumeConversation: vi.fn(),
  askAgent: vi.fn(),
  updateConversationExecutionStatusInCache: vi.fn(),
  invalidateConversationQueries: vi.fn(),
}));

// eslint-disable-next-line import/first
import { ChatInputActions } from "#/components/features/chat/components/chat-input-actions";

const cloudBackend: Backend = {
  id: "prod",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-token",
  kind: "cloud",
};

afterEach(() => {
  useErrorMessageStore.getState().removeErrorMessage();
  vi.mocked(resumeConversation).mockClear();
});

describe("ChatInputActions", () => {
  afterEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
    useActiveConversationMock.mockReset();
    useActiveConversationMock.mockReturnValue({ data: undefined });
    useConversationConfigurationCapabilityMock.mockReset();
    useConversationConfigurationCapabilityMock.mockReturnValue({ data: false });
    useConversationLlmCapabilitiesMock.mockReset();
    useConversationLlmCapabilitiesMock.mockReturnValue({ canRoute: false });
    useConversationMcpCapabilitiesMock.mockReset();
    useConversationMcpCapabilitiesMock.mockReturnValue({ canInstall: false });
  });

  it("renders the combined agent-model picker on the home page (local)", () => {
    useActiveConversationMock.mockReturnValue({ data: undefined });

    renderWithProviders(<ChatInputActions disabled={false} />, {
      navigation: { conversationId: null },
    });

    expect(screen.getByTestId("agent-model-picker-stub")).toBeInTheDocument();
  });

  it("renders the combined agent-model picker on the home page (cloud)", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    useActiveConversationMock.mockReturnValue({ data: undefined });

    renderWithProviders(<ChatInputActions disabled={false} />, {
      navigation: { conversationId: null },
    });

    expect(screen.getByTestId("agent-model-picker-stub")).toBeInTheDocument();
  });

  it("renders the combined agent-model picker inside a blank local OpenHands conversation", () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "test-conversation-id", llm_model: null },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation={false} />,
      {
        navigation: { conversationId: "test-conversation-id" },
      },
    );

    expect(screen.getByTestId("agent-model-picker-stub")).toHaveAttribute(
      "data-started",
      "false",
    );
  });

  it("renders the combined agent-model picker inside a started local OpenHands conversation", () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "test-conversation-id", llm_model: "gpt-4o" },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      {
        navigation: { conversationId: "test-conversation-id" },
      },
    );

    expect(screen.getByTestId("agent-model-picker-stub")).toHaveAttribute(
      "data-started",
      "true",
    );
  });

  it("renders the combined agent-model picker inside a local ACP conversation", () => {
    useActiveConversationMock.mockReturnValue({
      data: {
        conversation_id: "test-conversation-id",
        agent_kind: "acp",
        llm_model: "claude-sonnet-4-6",
      },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      {
        navigation: { conversationId: "test-conversation-id" },
      },
    );

    expect(screen.getByTestId("agent-model-picker-stub")).toBeInTheDocument();
  });

  it("renders the combined agent-model picker in a cloud ACP conversation and hides Change Agent", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    useActiveConversationMock.mockReturnValue({
      data: {
        conversation_id: "test-conversation-id",
        agent_kind: "acp",
        llm_model: "gpt-4o",
      },
    });

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} hasStartedConversation />
      </ActiveBackendProvider>,
    );

    expect(screen.getByTestId("agent-model-picker-stub")).toBeInTheDocument();
    expect(
      screen.queryByTestId("change-agent-button-stub"),
    ).not.toBeInTheDocument();
  });

  it("renders the combined agent-model picker inside a cloud OpenHands conversation", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "test-conversation-id", llm_model: "gpt-4o" },
    });

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} hasStartedConversation />
      </ActiveBackendProvider>,
    );

    expect(screen.getByTestId("agent-model-picker-stub")).toBeInTheDocument();
  });

  it("opens the conversation configuration modal from the LLM profile picker", async () => {
    useConversationConfigurationCapabilityMock.mockReturnValue({ data: true });
    useConversationLlmCapabilitiesMock.mockReturnValue({ canRoute: true });
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "test-conversation-id",
        conversation_id: "test-conversation-id",
        agent_kind: "openhands",
        llm_model: "gpt-4o",
        conversation_url: "https://runtime.example.com",
        session_api_key: "session-key",
        sandbox_status: "RUNNING",
      },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      { navigation: { conversationId: "test-conversation-id" } },
    );

    fireEvent.click(screen.getByTestId("llm-profile-add-stub"));

    expect(
      await screen.findByTestId("conversation-configuration-modal"),
    ).toHaveAttribute("data-section", "models");
  });

  it("gives the icon-only send button an accessible name", () => {
    renderWithProviders(<ChatInputActions disabled={false} />);

    expect(
      screen.getByRole("button", {
        name: I18nKey.CHAT_INTERFACE$TOOLTIP_SEND_MESSAGE,
      }),
    ).toHaveAttribute("data-testid", "submit-button");
  });

  it("hides the Change Agent button on a local backend", () => {
    renderWithProviders(<ChatInputActions disabled={false} />);

    expect(
      screen.queryByTestId("change-agent-button-stub"),
    ).not.toBeInTheDocument();
  });

  it("shows the Change Agent button on a cloud backend", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} />
      </ActiveBackendProvider>,
    );

    expect(screen.getByTestId("change-agent-button-stub")).toBeInTheDocument();
  });

  it("hides the Change Agent button on the home page on a cloud backend", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} />
      </ActiveBackendProvider>,
      { navigation: { conversationId: null } },
    );

    expect(
      screen.queryByTestId("change-agent-button-stub"),
    ).not.toBeInTheDocument();
  });
});

describe("ChatInputActions — More input actions overflow menu (#17925)", () => {
  // Agent Canvas hydrates on `document`, so the trigger's stopPropagation()
  // cannot keep a real click away from document-level listeners, and the
  // browser drains React's microtask flush between listeners: the outside-click
  // listener sees the opening click only after the menu has mounted. RTL roots
  // React below `document` and dispatches synchronously, so capture the
  // document click listeners and deliver the trigger click to them afterwards,
  // as they would see it mid-dispatch: with its target and its composedPath().
  let documentClickListeners: EventListener[] = [];

  beforeEach(() => {
    documentClickListeners = [];
    const addEventListener = document.addEventListener.bind(document);
    vi.spyOn(document, "addEventListener").mockImplementation(
      (type, listener, options) => {
        if (type === "click" && typeof listener === "function") {
          documentClickListeners.push(listener);
        }
        addEventListener(type, listener, options);
      },
    );
    // Every measured element is wider than the row leaves room for, so the
    // model pill collapses into the overflow menu as it does at 320 px.
    vi.stubGlobal(
      "ResizeObserver",
      class {
        observe() {}

        unobserve() {}

        disconnect() {}
      },
    );
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
      DOMRect.fromRect({ x: 0, y: 600, width: 100, height: 24 }),
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  const getTrigger = () =>
    screen.getByRole("button", { name: "CHAT_INTERFACE$MORE_INPUT_ACTIONS" });

  const clickTrigger = () => {
    const icon = getTrigger().querySelector("svg") ?? getTrigger();
    // An event has a path only while it is being dispatched, and a click that
    // is never dispatched has none, so record the path of the real click.
    let path: EventTarget[] = [];
    window.addEventListener(
      "click",
      (event) => {
        path = event.composedPath();
      },
      { capture: true, once: true },
    );
    fireEvent.click(icon);
    act(() => {
      const click = new MouseEvent("click", { bubbles: true });
      Object.defineProperty(click, "target", { value: icon });
      Object.defineProperty(click, "composedPath", { value: () => path });
      documentClickListeners.forEach((listener) => listener(click));
    });
  };

  it("stays open after the opening click reaches document listeners", () => {
    renderWithProviders(<ChatInputActions disabled={false} />);

    clickTrigger();

    expect(getTrigger()).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("chat-input-overflow-menu")).toBeInTheDocument();
    expect(screen.getByTestId("overflow-model-button")).toBeInTheDocument();
  });

  it("closes on a second trigger click and on a click outside", () => {
    renderWithProviders(<ChatInputActions disabled={false} />);

    clickTrigger();
    clickTrigger();

    expect(getTrigger()).toHaveAttribute("aria-expanded", "false");
    expect(
      screen.queryByTestId("chat-input-overflow-menu"),
    ).not.toBeInTheDocument();

    clickTrigger();
    fireEvent.click(document.body);

    expect(getTrigger()).toHaveAttribute("aria-expanded", "false");
    expect(
      screen.queryByTestId("chat-input-overflow-menu"),
    ).not.toBeInTheDocument();
  });

  it("closes on Escape and returns focus to the trigger", () => {
    renderWithProviders(<ChatInputActions disabled={false} />);

    clickTrigger();
    fireEvent.click(screen.getByTestId("overflow-model-button"));
    fireEvent.keyDown(document, { key: "Escape" });

    expect(getTrigger()).toHaveAttribute("aria-expanded", "false");
    expect(
      screen.queryByTestId("chat-input-overflow-menu"),
    ).not.toBeInTheDocument();
    expect(getTrigger()).toHaveFocus();

    clickTrigger();
    expect(
      screen.getByTestId("overflow-model-submenu").parentElement,
    ).not.toHaveClass("visible");
  });

  it("keeps the agent status control in a narrow conversation row", () => {
    renderWithProviders(<ChatInputActions disabled={false} />, {
      navigation: { conversationId: "test-conversation-id" },
    });

    expect(screen.getByTestId("agent-status-stub")).toHaveAttribute(
      "data-compact",
      "true",
    );
  });

  it("opens the Model submenu with the profile list", () => {
    renderWithProviders(<ChatInputActions disabled={false} />);

    clickTrigger();
    fireEvent.click(screen.getByTestId("overflow-model-button"));

    const submenu = screen.getByTestId("overflow-model-submenu");
    expect(submenu.parentElement).toHaveClass("visible");
    expect(
      within(submenu).getByTestId("llm-profile-menu-stub"),
    ).toBeInTheDocument();
  });

  it("clears a conversation error when the retry control resumes an errored turn", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "conv-1", llm_model: "gpt-4o" },
    });
    useErrorMessageStore.setState({
      errorMessage: "LLM hard timeout",
      errorType: "conversation",
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      { navigation: { conversationId: "conv-1" } },
    );

    fireEvent.click(screen.getByTestId("agent-status-retry-stub"));

    await waitFor(() => {
      expect(vi.mocked(resumeConversation)).toHaveBeenCalledWith("conv-1");
    });
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });

  it("keeps an existing banner when a paused conversation resumes", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "conv-1", llm_model: "gpt-4o" },
    });
    useErrorMessageStore.setState({
      errorMessage: "Existing banner",
      errorType: "conversation",
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      { navigation: { conversationId: "conv-1" } },
    );

    fireEvent.click(screen.getByTestId("agent-status-resume-stub"));

    await waitFor(() => {
      expect(vi.mocked(resumeConversation)).toHaveBeenCalledWith("conv-1");
    });
    expect(useErrorMessageStore.getState().errorMessage).toBe(
      "Existing banner",
    );
  });

  it("does not clear a connection error on retry", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "conv-1", llm_model: "gpt-4o" },
    });
    useErrorMessageStore.setState({
      errorMessage: "Connection lost",
      errorType: "connection",
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      { navigation: { conversationId: "conv-1" } },
    );

    fireEvent.click(screen.getByTestId("agent-status-retry-stub"));

    await waitFor(() => {
      expect(vi.mocked(resumeConversation)).toHaveBeenCalledWith("conv-1");
    });
    expect(useErrorMessageStore.getState().errorMessage).toBe(
      "Connection lost",
    );
  });
});
