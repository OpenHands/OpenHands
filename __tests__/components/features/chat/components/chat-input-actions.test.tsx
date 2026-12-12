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
  }: {
    compact?: boolean;
    handleResumeAgent: () => void;
  }) => (
    <div data-testid="agent-status-stub" data-compact={String(!!compact)}>
      <button
        type="button"
        data-testid="agent-status-resume-stub"
        onClick={handleResumeAgent}
      />
    </div>
  ),
}));

vi.mock("#/components/features/chat/change-agent-button", () => ({
  ChangeAgentButton: () => <div data-testid="change-agent-button-stub" />,
}));

vi.mock(
  "#/components/features/chat/components/chat-input-profile-picker",
  () => ({
    ChatInputProfileMenuContent: () => (
      <div data-testid="agent-profile-menu-stub" />
    ),
    ChatInputAgentProfilePicker: () => (
      <div data-testid="agent-profile-pill-stub" />
    ),
  }),
);

vi.mock(
  "#/components/features/chat/components/chat-input-llm-profile-picker",
  () => ({
    ChatInputLlmProfilePicker: ({
      onAddProfileToConversation,
    }: {
      onAddProfileToConversation?: () => void;
    }) => (
      <div data-testid="llm-profile-picker-stub">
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
  isUnifiedAgentProfilesEnabled: false,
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

  it.each(["local", "cloud"])(
    "shows only the agent profile selector on the %s home page",
    async (backend) => {
      listAgentProfilesMock.mockResolvedValue({
        profiles: [{ id: "p1", name: "default", agent_kind: "openhands" }],
        active_agent_profile_id: "p1",
      });
      if (backend === "cloud") {
        fetchCloudIntegrationsConfigMock.mockResolvedValue({
          ...saasInstanceConfig,
          isUnifiedAgentProfilesEnabled: true,
        });
        setRegisteredBackends([cloudBackend]);
        setActiveSelection({ backendId: cloudBackend.id });
      }
      renderWithProviders(
        <ActiveBackendProvider>
          <ChatInputActions disabled={false} showModelSelector={false} />
        </ActiveBackendProvider>,
        { navigation: { conversationId: null } },
      );

      expect(
        await screen.findByTestId("agent-profile-pill-stub"),
      ).toBeVisible();
      expect(screen.queryByTestId("llm-profile-picker-stub")).toBeNull();
      expect(screen.queryByTestId("chat-input-llm-model")).toBeNull();
    },
  );

  it("offers both selectors inside a blank local OpenHands conversation", async () => {
    listAgentProfilesMock.mockResolvedValue({
      profiles: [{ id: "p1", name: "default", agent_kind: "openhands" }],
      active_agent_profile_id: "p1",
    });
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "test-conversation-id", llm_model: null },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation={false} />,
      { navigation: { conversationId: "test-conversation-id" } },
    );

    expect(await screen.findByTestId("agent-profile-pill-stub")).toBeVisible();
    expect(screen.getByTestId("llm-profile-picker-stub")).toBeVisible();
    expect(screen.queryByTestId("chat-input-llm-model")).toBeNull();
  });

  it("renders the LLM-profile switcher inside a started local OpenHands conversation", () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "test-conversation-id", llm_model: "gpt-4o" },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      {
        navigation: { conversationId: "test-conversation-id" },
      },
    );

    // In a conversation the user live-switches the LLM profile.
    expect(screen.getByTestId("llm-profile-picker-stub")).toBeInTheDocument();
    expect(
      screen.queryByTestId("chat-input-llm-model"),
    ).not.toBeInTheDocument();
  });

  it("renders the model switcher inside a local ACP conversation", () => {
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

    // ACP in a conversation live-switches the running model via ChatInputModel.
    expect(screen.getByTestId("chat-input-llm-model")).toBeInTheDocument();
    expect(
      screen.queryByTestId("llm-profile-picker-stub"),
    ).not.toBeInTheDocument();
  });

  it("renders the active conversation model in a cloud ACP conversation", () => {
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

    expect(screen.getByTestId("chat-input-llm-model")).toHaveTextContent(
      "gpt-4o",
    );
  });

  it("omits the model label on cloud when the active ACP conversation has no llm_model", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    useActiveConversationMock.mockReturnValue({
      data: {
        conversation_id: "test-conversation-id",
        agent_kind: "acp",
        llm_model: null,
      },
    });

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} hasStartedConversation />
      </ActiveBackendProvider>,
    );

    expect(
      screen.queryByTestId("chat-input-llm-model"),
    ).not.toBeInTheDocument();
  });

  it("renders the LLM-profile switcher inside a cloud OpenHands conversation", () => {
    // Cloud proxies POST /api/v1/app-conversations/{id}/switch_profile, so
    // cloud OpenHands conversations get the same live-switch picker as local
    // (#1571 review).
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

    expect(screen.getByTestId("llm-profile-picker-stub")).toBeInTheDocument();
    expect(
      screen.queryByTestId("chat-input-llm-model"),
    ).not.toBeInTheDocument();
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

  it("shows the Change Agent button on the home page on a cloud backend", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} />
      </ActiveBackendProvider>,
      { navigation: { conversationId: null } },
    );

    expect(screen.getByTestId("change-agent-button-stub")).toBeInTheDocument();
  });
});

describe("ChatInputActions — Switch agent profile gate (OSS-5735)", () => {
  beforeEach(() => {
    useActiveConversationMock.mockReset();
    useActiveConversationMock.mockReturnValue({ data: undefined });
    listAgentProfilesMock.mockReset();
    listAgentProfilesMock.mockResolvedValue({
      profiles: [{ id: "p1", name: "default", agent_kind: "openhands" }],
      active_agent_profile_id: "p1",
    });
  });

  afterEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  const openPlusMenu = () => {
    fireEvent.click(screen.getByTestId("chat-plus-button"));
  };

  it("offers Switch agent profile in the + menu on the home page when profiles exist", async () => {
    renderWithProviders(<ChatInputActions disabled={false} />, {
      navigation: { conversationId: null },
    });

    openPlusMenu();

    expect(
      await screen.findByTestId("switch-agent-profile-button"),
    ).toBeInTheDocument();
  });

  it("names the agent profile on the home page", async () => {
    renderWithProviders(<ChatInputActions disabled={false} />, {
      navigation: { conversationId: null },
    });

    expect(
      await screen.findByTestId("agent-profile-pill-stub"),
    ).toBeInTheDocument();
  });

  it("still mounts the agent profile pill when no profile is active", async () => {
    listAgentProfilesMock.mockResolvedValue({
      profiles: [{ id: "p1", name: "default", agent_kind: "openhands" }],
      active_agent_profile_id: null,
    });

    renderWithProviders(<ChatInputActions disabled={false} />, {
      navigation: { conversationId: null },
    });

    expect(
      await screen.findByTestId("agent-profile-pill-stub"),
    ).toBeInTheDocument();
  });

  it("offers Switch agent profile in a blank (unstarted) conversation", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "conv-blank", llm_model: null },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation={false} />,
      { navigation: { conversationId: "conv-blank" } },
    );

    openPlusMenu();

    expect(
      await screen.findByTestId("switch-agent-profile-button"),
    ).toBeInTheDocument();
  });

  it("does not offer Switch agent profile once the conversation has started", async () => {
    useActiveConversationMock.mockReturnValue({
      data: { conversation_id: "conv-started", llm_model: "gpt-4o" },
    });

    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      { navigation: { conversationId: "conv-started" } },
    );

    openPlusMenu();

    expect(await screen.findByTestId("tools-context-menu")).toBeInTheDocument();
    expect(
      screen.queryByTestId("switch-agent-profile-button"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("agent-profile-pill-stub"),
    ).not.toBeInTheDocument();
  });

  it("does not offer Switch agent profile when the backend has no profiles", async () => {
    listAgentProfilesMock.mockResolvedValue({
      profiles: [],
      active_agent_profile_id: null,
    });

    renderWithProviders(<ChatInputActions disabled={false} />, {
      navigation: { conversationId: null },
    });

    openPlusMenu();

    await waitFor(() => expect(listAgentProfilesMock).toHaveBeenCalled());
    expect(
      screen.queryByTestId("switch-agent-profile-button"),
    ).not.toBeInTheDocument();
  });

  it("does not offer Switch agent profile while a cloud start task is provisioning", async () => {
    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation={false} />,
      { navigation: { conversationId: "task-start-1" } },
    );

    openPlusMenu();

    await waitFor(() => expect(listAgentProfilesMock).toHaveBeenCalled());
    expect(
      screen.queryByTestId("switch-agent-profile-button"),
    ).not.toBeInTheDocument();
  });
});

describe("ChatInputActions — Agent Profiles turned off on a self-hosted instance (OHE-3934)", () => {
  const instance = (overrides: Partial<CloudIntegrationsConfig>) => ({
    ...saasInstanceConfig,
    ...overrides,
  });

  beforeEach(() => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    useActiveConversationMock.mockReset();
    useActiveConversationMock.mockReturnValue({ data: undefined });
    listAgentProfilesMock.mockReset();
    listAgentProfilesMock.mockResolvedValue({
      profiles: [{ id: "p1", name: "default", agent_kind: "openhands" }],
      active_agent_profile_id: "p1",
    });
  });

  afterEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
    fetchCloudIntegrationsConfigMock.mockReset();
  });

  const openPlusMenu = () => {
    fireEvent.click(screen.getByTestId("chat-plus-button"));
  };

  it("hides the agent profile pill and the + menu item once the instance reports Agent Profiles off", async () => {
    let reportInstance!: (config: CloudIntegrationsConfig) => void;
    fetchCloudIntegrationsConfigMock.mockReturnValue(
      new Promise<CloudIntegrationsConfig>((resolve) => {
        reportInstance = resolve;
      }),
    );

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} />
      </ActiveBackendProvider>,
      { navigation: { conversationId: null } },
    );

    expect(screen.queryByTestId("agent-profile-pill-stub")).toBeNull();

    await act(async () => {
      reportInstance(
        instance({
          deploymentMode: "self_hosted",
          isAgentProfilesEnabled: false,
        }),
      );
    });

    await waitFor(() =>
      expect(
        screen.queryByTestId("agent-profile-pill-stub"),
      ).not.toBeInTheDocument(),
    );
    openPlusMenu();
    expect(await screen.findByTestId("tools-context-menu")).toBeInTheDocument();
    expect(
      screen.queryByTestId("switch-agent-profile-button"),
    ).not.toBeInTheDocument();
  });

  it("hides the agent profile switch on OpenHands Cloud when unified Agent Profiles are off", async () => {
    fetchCloudIntegrationsConfigMock.mockResolvedValue(
      instance({
        deploymentMode: "cloud",
        isAgentProfilesEnabled: false,
        isUnifiedAgentProfilesEnabled: false,
      }),
    );

    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} />
      </ActiveBackendProvider>,
      { navigation: { conversationId: null } },
    );

    await waitFor(() =>
      expect(fetchCloudIntegrationsConfigMock).toHaveBeenCalled(),
    );
    expect(screen.queryByTestId("agent-profile-pill-stub")).toBeNull();
    openPlusMenu();
    expect(await screen.findByTestId("tools-context-menu")).toBeInTheDocument();
    expect(screen.queryByTestId("switch-agent-profile-button")).toBeNull();
  });

  it.each([
    [
      "OpenHands Cloud with unified Agent Profiles on",
      {
        deploymentMode: "cloud",
        isAgentProfilesEnabled: false,
        isUnifiedAgentProfilesEnabled: true,
      },
    ],
    [
      "a self-hosted instance with Agent Profiles on",
      { deploymentMode: "self_hosted", isAgentProfilesEnabled: true },
    ],
  ])(
    "keeps offering the agent profile switch on %s",
    async (_name, overrides) => {
      fetchCloudIntegrationsConfigMock.mockResolvedValue(instance(overrides));

      renderWithProviders(
        <ActiveBackendProvider>
          <ChatInputActions disabled={false} />
        </ActiveBackendProvider>,
        { navigation: { conversationId: null } },
      );

      await waitFor(() =>
        expect(fetchCloudIntegrationsConfigMock).toHaveBeenCalled(),
      );
      expect(
        await screen.findByTestId("agent-profile-pill-stub"),
      ).toBeInTheDocument();
      openPlusMenu();
      expect(
        await screen.findByTestId("switch-agent-profile-button"),
      ).toBeInTheDocument();
    },
  );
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

  it("keeps the LLM profile available in a narrow unstarted conversation", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} hasStartedConversation={false} />
      </ActiveBackendProvider>,
      { navigation: { conversationId: "conv-blank" } },
    );

    clickTrigger();

    expect(getTrigger()).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByTestId("chat-input-overflow-menu")).toBeInTheDocument();
    expect(screen.getByTestId("overflow-agent-button")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("overflow-model-button"));
    expect(
      within(screen.getByTestId("overflow-model-submenu")).getByTestId(
        "llm-profile-menu-stub",
      ),
    ).toBeInTheDocument();
  });

  it("omits the LLM profile from the narrow home overflow menu", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    renderWithProviders(
      <ActiveBackendProvider>
        <ChatInputActions disabled={false} showModelSelector={false} />
      </ActiveBackendProvider>,
      { navigation: { conversationId: null } },
    );

    clickTrigger();

    expect(screen.getByTestId("overflow-agent-button")).toBeInTheDocument();
    expect(screen.queryByTestId("overflow-model-button")).toBeNull();
    expect(screen.queryByTestId("llm-profile-picker-stub")).toBeNull();
  });

  it("closes on a second trigger click and on a click outside", () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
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
    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      {
        navigation: { conversationId: "conv-started" },
      },
    );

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

  it("opens the Model submenu with the profile list once a conversation starts", () => {
    renderWithProviders(
      <ChatInputActions disabled={false} hasStartedConversation />,
      {
        navigation: { conversationId: "conv-started" },
      },
    );

    clickTrigger();
    fireEvent.click(screen.getByTestId("overflow-model-button"));

    const submenu = screen.getByTestId("overflow-model-submenu");
    expect(submenu.parentElement).toHaveClass("visible");
    expect(
      within(submenu).getByTestId("llm-profile-menu-stub"),
    ).toBeInTheDocument();
  });

  it("clears the conversation error banner when the status control resumes the run", async () => {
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

    fireEvent.click(screen.getByTestId("agent-status-resume-stub"));

    await waitFor(() => {
      expect(vi.mocked(resumeConversation)).toHaveBeenCalledWith("conv-1");
    });
    expect(useErrorMessageStore.getState().errorMessage).toBeNull();
  });
});
