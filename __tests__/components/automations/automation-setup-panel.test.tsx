import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { HttpError } from "@openhands/typescript-client";
import { AxiosError } from "axios";
import {
  NavigationProvider,
  type NavigationContextValue,
} from "#/context/navigation-context";
import {
  AGENT_FIELD_STREAM_CHARACTER_DELAY_MS,
  AGENT_FIELD_STREAM_SETTLE_DELAY_MS,
  AutomationSetupPanel,
} from "#/components/features/automations/setup/automation-setup-panel";
import { I18nKey } from "#/i18n/declaration";
import AutomationService from "#/api/automation-service/automation-service.api";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import { useEffect, useLayoutEffect, useState } from "react";
import {
  PENDING_AUTOMATION_SETUP_ID,
  clearAutomationFormSession,
  getAutomationFormSession,
  initializeAutomationFormSession,
  subscribeAutomationFormSession,
} from "#/api/automation-form-session";
import type { AutomationSetupDraft } from "#/api/automation-setup-types";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { packTarGzip } from "#/utils/tar-gzip";
import { handleAutomationFormUpdateAction } from "#/services/automation-form";
import { AUTOMATION_FORM_UPDATE_ACTION_KIND } from "#/constants/automation-form";
import { AUTOMATION_SETUP_SHOW_AGENT_EVENT } from "#/components/features/automations/setup/automation-setup-agent-request";
import { setupDraftFromAutomation } from "#/utils/automation-edit-draft";
import { useDeploymentCapabilities } from "#/hooks/query/use-manifest-capabilities";
import { AUTOMATION_DETAIL_QUERY_KEY } from "#/hooks/query/use-automation-detail";
import { AUTOMATIONS_QUERY_KEY } from "#/hooks/query/use-automations";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { server } from "#/mocks/node";
import { http, HttpResponse } from "msw";
import type { AutomationDraftApiResponse } from "#/manifests/types";
import {
  AutomationRunStatus,
  type Automation,
  type AutomationRun,
  type AutomationRunsResponse,
} from "#/types/automation";
import type { Provider } from "#/types/settings";

const mockInstanceConfig = vi.hoisted(() => vi.fn());
vi.mock("#/hooks/query/use-cloud-integrations-config", () => ({
  useCloudIntegrationsConfig: () => mockInstanceConfig(),
}));

const mockNavigate = vi.fn();
const mockToastSuccess = vi.fn();
const createGitRepositoriesQueryResult = () => ({
  data: {
    pages: [
      {
        items: [
          {
            id: "1",
            full_name: "OpenHands/OpenHands",
            git_provider: "github",
            is_public: true,
          },
          {
            id: "2",
            full_name: "OpenHands/software-agent-sdk",
            git_provider: "github",
            is_public: true,
          },
        ],
        missing_token: false,
        next_page_id: null,
      },
    ],
  },
  isError: false,
  isLoading: false,
  hasNextPage: false,
  isFetchingNextPage: false,
  fetchNextPage: vi.fn(),
  onLoadMore: vi.fn(),
});
/** One private repository listed by another provider than GitHub. */
const createProviderRepositoriesQueryResult = (
  provider: Provider,
  fullName: string,
) => ({
  ...createGitRepositoriesQueryResult(),
  data: {
    pages: [
      {
        items: [
          {
            id: `${provider}-1`,
            full_name: fullName,
            git_provider: provider,
            is_public: false,
          },
        ],
        missing_token: false,
        next_page_id: null,
      },
    ],
  },
});
const mockUseGitRepositories = vi.fn(
  (_options?: { provider?: Provider | null }) =>
    createGitRepositoriesQueryResult(),
);
const mockUseSearchRepositories = vi.fn((..._args: unknown[]) => ({
  data: undefined as { full_name: string }[] | undefined,
  isFetching: false,
}));
const mockUseSettings = vi.fn(() => ({
  data: { provider_tokens_set: {} as Record<string, string | null> },
}));

const { mockSendMessage } = vi.hoisted(() => ({
  mockSendMessage: vi.fn().mockResolvedValue({ queued: false }),
}));

vi.mock("react-hot-toast", () => ({
  default: { success: (...args: unknown[]) => mockToastSuccess(...args) },
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string) => key,
    i18n: { language: "en" },
  }),
}));

vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: vi.fn(),
}));

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      updateConversationTags: vi.fn(),
      replaceConversationTags: vi.fn(
        async (
          _conversationId: string,
          _currentTags: Record<string, string> | null | undefined,
          tags: Record<string, string>,
        ) => ({ tags }),
      ),
    },
  }),
);

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    validateDraft: vi.fn(),
    createAutomationDraft: vi.fn(),
    uploadAutomationTarball: vi.fn(),
    createServerDraft: vi.fn(),
    updateServerDraft: vi.fn(),
    getServerDraft: vi.fn(),
    deleteServerDraft: vi.fn(),
    listServerDrafts: vi.fn(),
    listAutomationRuns: vi.fn().mockResolvedValue({ runs: [], total: 0 }),
    dispatchServerDraft: vi.fn(),
    dispatchAutomation: vi.fn(),
    updateAutomation: vi.fn(),
    getAutomation: vi.fn(),
    createCustomWebhook: vi.fn(),
    supportsAutomationDrafts: vi.fn(),
    supportsFactories: vi.fn(),
    listFactories: vi.fn(),
  },
}));

vi.mock("#/hooks/use-send-message", () => ({
  useSendMessage: () => ({ send: mockSendMessage }),
}));

vi.mock("#/hooks/query/use-manifest-capabilities", () => ({
  useDeploymentCapabilities: vi.fn(() => ({ data: null, isLoading: false })),
}));

const permissionMocks = vi.hoisted(() => ({
  canManage: undefined as boolean | undefined,
}));
vi.mock("#/hooks/use-automation-permissions", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/hooks/use-automation-permissions")>();
  return {
    ...actual,
    useAutomationPermissions: () => {
      const permissions = actual.useAutomationPermissions();
      return permissionMocks.canManage === undefined
        ? permissions
        : { ...permissions, canManage: permissionMocks.canManage };
    },
  };
});

const serviceAccountMocks = vi.hoisted(() => ({ enabled: false }));
vi.mock("#/hooks/query/use-service-accounts", () => ({
  useServiceAccountRunAsEnabled: () => serviceAccountMocks.enabled,
  useServiceAccounts: () => ({
    data: [
      { id: "sa-1", org_id: "org-1", name: "ci-bot", is_disabled: false },
      { id: "sa-2", org_id: "org-1", name: "old-bot", is_disabled: true },
    ],
  }),
}));

vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => ({
    data: {
      profiles: [
        {
          id: "agent-default",
          name: "default",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: "claude-opus-4-5-20251101",
          mcp_server_refs: null,
        },
        {
          id: "agent-reviewer",
          name: "reviewer",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: "fast",
          mcp_server_refs: null,
        },
        {
          id: "agent-claude",
          name: "claude",
          agent_kind: "acp",
          revision: 1,
          llm_profile_ref: null,
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: "agent-default",
    },
    isLoading: false,
  }),
}));

const mockUseUserProviders = vi.fn(() => ({
  providers: ["github"],
  isLoadingSettings: false,
}));

vi.mock("#/hooks/use-user-providers", () => ({
  useUserProviders: () => mockUseUserProviders(),
}));

vi.mock("#/hooks/query/use-git-repositories", () => ({
  useGitRepositories: (options: { provider?: Provider | null }) =>
    mockUseGitRepositories(options),
}));

vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: () => mockUseSettings(),
}));

vi.mock("#/hooks/query/use-search-repositories", () => ({
  useSearchRepositories: (...args: unknown[]) =>
    mockUseSearchRepositories(...args),
}));

vi.mock("#/hooks/query/use-llm-profiles", () => ({
  useLlmProfiles: () => ({
    data: {
      profiles: [
        { name: "fast", model: "openai/gpt-4.1-mini" },
        {
          name: "claude-opus-4-5-20251101",
          model: "anthropic/claude-opus-4-5",
        },
      ],
      active_profile: "claude-opus-4-5-20251101",
    },
    isLoading: false,
  }),
}));

vi.mock("#/utils/tar-gzip", () => ({
  packTarGzip: vi.fn().mockResolvedValue(new Uint8Array([1, 2, 3])),
}));

vi.mock("#/manifests/automation-interface", () => ({
  hasAutomationInterface: () => true,
  automationListPath: () => "/automations",
  automationDetailPath: (id: string) => `/automations/${id}`,
  getAutomationEndpoint: (name: string) =>
    name === "createPlugin"
      ? "/v1/preset/plugin"
      : name === "createBundle"
        ? "/v1"
        : "/v1/preset/prompt",
}));

/** An axios error carrying a server response, as the Local transport throws. */
function axiosResponseError(status: number, data: unknown): AxiosError {
  const error = new AxiosError(`Request failed with status code ${status}`);
  error.response = { status, data } as AxiosError["response"];
  return error;
}

function renderPanel(
  draft: AutomationSetupDraft = {
    prompt: "Review every pull request",
    kind: "prompt",
  },
  conversationId = "conv-1",
  conversationTags: Record<string, string> | null | undefined = null,
  queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  }),
  onAskAgent?: (prompt: string) => void,
  currentSearch = "",
) {
  const value: NavigationContextValue = {
    currentPath: `/conversations/${conversationId}`,
    currentSearch,
    conversationId,
    isNavigating: false,
    navigate: mockNavigate,
  };

  return render(
    <QueryClientProvider client={queryClient}>
      <NavigationProvider value={value}>
        <AutomationSetupPanel
          draft={draft}
          conversationId={conversationId}
          conversationTags={conversationTags}
          onAskAgent={onAskAgent}
        />
      </NavigationProvider>
    </QueryClientProvider>,
  );
}

/** Feeds the panel from the form session on every change, as the setup route does. */
function SessionBoundPanel({ conversationId }: { conversationId: string }) {
  const [draft, setDraft] = useState(
    () => getAutomationFormSession(conversationId) as AutomationSetupDraft,
  );
  useEffect(
    () =>
      subscribeAutomationFormSession(conversationId, (next) => {
        if (next) setDraft(next);
      }),
    [conversationId],
  );
  return (
    <AutomationSetupPanel
      draft={draft}
      conversationId={conversationId}
      conversationTags={null}
    />
  );
}

function renderSessionBoundPanel(conversationId: string) {
  const value: NavigationContextValue = {
    currentPath: "/automations/setup",
    conversationId: null,
    isNavigating: false,
    navigate: mockNavigate,
  };
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <NavigationProvider value={value}>
        <SessionBoundPanel conversationId={conversationId} />
      </NavigationProvider>
    </QueryClientProvider>,
  );
}

describe("AutomationSetupPanel", () => {
  beforeEach(() => {
    mockInstanceConfig.mockReturnValue({ data: undefined });
    serviceAccountMocks.enabled = false;
    window.sessionStorage.clear();
    vi.clearAllMocks();
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockResolvedValue([]);
    // By default the deployment does not advertise server-backed drafts, so
    // the panel falls back to the preflight-only Test path the existing
    // assertions cover. BE-draft tests override this per-test.
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: null,
      isLoading: false,
    } as never);
    vi.mocked(AutomationService.supportsAutomationDrafts).mockReturnValue(
      false,
    );
    vi.mocked(
      AgentServerConversationService.replaceConversationTags,
    ).mockImplementation(
      async (_conversationId, _currentTags, tags) => ({ tags }) as never,
    );
    mockUseGitRepositories.mockReturnValue(createGitRepositoriesQueryResult());
    mockUseSearchRepositories.mockReturnValue({
      data: undefined,
      isFetching: false,
    });
    mockUseUserProviders.mockReturnValue({
      providers: ["github"],
      isLoadingSettings: false,
    });
    mockUseSettings.mockReturnValue({ data: { provider_tokens_set: {} } });
  });

  afterEach(() => {
    vi.useRealTimers();
    __resetActiveStoreForTests();
  });

  it("preserves fixed card edges and root-scaled schedule fields in compiled CSS", async () => {
    // Arrange: use the real stylesheet and classes emitted by the panel.
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const user = userEvent.setup();
    const { container } = renderPanel();
    const style = document.createElement("style");
    const originalRootFontSize = document.documentElement.style.fontSize;
    document.head.appendChild(style);
    const applyLayout = () => {
      const classes = new Set(
        [...container.querySelectorAll("[class]")].flatMap((element) => [
          ...element.classList,
        ]),
      );
      // jsdom does not apply cascade layers. Keep each matching compiled rule
      // in its original order, so shared form styles still participate.
      style.textContent = [
        ...compiler
          .build([...classes])
          .matchAll(/\.((?:\\.|[\w-])+)\s*\{([^{}]+)\}/g),
      ]
        .filter(([, selector]) => classes.has(selector.replace(/\\(.)/g, "$1")))
        .map(([rule]) => rule)
        .join("\n");
    };
    const assertJoinedCard = (card: HTMLElement, tray: HTMLElement) => {
      expect(getComputedStyle(card).borderRadius).toBe("15px");
      expect(getComputedStyle(card).marginBottom).toBe("-15px");
      const trayStyle = getComputedStyle(tray);
      expect(trayStyle.borderBottomLeftRadius).toBe("15px");
      expect(trayStyle.borderBottomRightRadius).toBe("15px");
      expect(trayStyle.paddingTop).toBe("23px");
    };
    const scheduleWidth = (element: HTMLElement) => {
      // jsdom 31 resolves var()-based widths to pixels instead of retaining
      // `var(...)`; convert back to the declared rem value via the root font
      // size so the assertion still checks the schedule row's variable owner.
      const rootFontSize = parseFloat(
        getComputedStyle(document.documentElement).fontSize,
      );
      const widthPx = parseFloat(getComputedStyle(element).width);
      return `${widthPx / rootFontSize}rem`;
    };

    try {
      // Act / Assert: the prompt and custom-code modes share the joined edge,
      // while their editing areas retain their distinct minimum heights.
      applyLayout();
      assertJoinedCard(
        screen.getByTestId("automation-setup-prompt-container"),
        screen.getByTestId("automation-setup-prompt-drawer"),
      );
      expect(
        getComputedStyle(screen.getByTestId("automation-setup-prompt"))
          .minHeight,
      ).toBe("120px");
      expect(scheduleWidth(screen.getByTestId("automation-setup-time"))).toBe(
        "9.5rem",
      );

      // Host font-size changes scale the rem-based fields, while the joined
      // card edge stays fixed and the tray keeps its mixed px/rem inset.
      document.documentElement.style.fontSize = "20px";
      expect(
        scheduleWidth(
          screen.getByTestId("automation-setup-timezone").parentElement!,
        ),
      ).toBe("12.5rem");
      expect(
        getComputedStyle(screen.getByTestId("automation-setup-prompt-drawer"))
          .paddingTop,
      ).toBe("25px");
      expect(
        getComputedStyle(
          screen.getByTestId("automation-setup-prompt-container"),
        ).borderRadius,
      ).toBe("15px");

      await user.click(screen.getByTestId("automation-setup-frequency-once"));
      applyLayout();
      expect(
        scheduleWidth(screen.getByTestId("automation-setup-datetime")),
      ).toBe("15rem");
      await user.click(screen.getByTestId("automation-setup-frequency-custom"));
      applyLayout();
      expect(
        scheduleWidth(screen.getByTestId("automation-setup-custom-schedule")),
      ).toBe("14rem");

      document.documentElement.style.fontSize = originalRootFontSize;
      await user.click(screen.getByTestId("automation-setup-kind-custom"));
      applyLayout();
      const codeScroll = screen.getByTestId(
        "automation-setup-custom-code-scroll",
      );
      assertJoinedCard(
        codeScroll.parentElement!,
        screen.getByTestId("automation-setup-custom-details-drawer"),
      );
      expect(getComputedStyle(codeScroll).minHeight).toBe("256px");
      const grip = screen.getByTestId("automation-setup-custom-code-grip");
      expect(getComputedStyle(grip.children[0]).zIndex).toBe("1");
      expect(getComputedStyle(grip.children[1]).zIndex).toBe("2");
    } finally {
      document.documentElement.style.fontSize = originalRootFontSize;
      style.remove();
    }
  });

  it("shows a one-time date when Once is selected and a time of day otherwise", async () => {
    const user = userEvent.setup();
    renderPanel();

    expect(
      screen.getByTestId("automation-setup-frequency-daily"),
    ).toHaveAttribute("aria-checked", "true");
    expect(screen.getByTestId("automation-setup-time")).toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-datetime"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-frequency-once"));

    expect(screen.getByTestId("automation-setup-datetime")).toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-time"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("automation-setup-timezone")).toHaveValue(
      "America/New_York",
    );
  });

  it("switches between prompt and custom, and reveals plugin fields on the prompt page", async () => {
    const user = userEvent.setup();
    renderPanel();

    expect(screen.getByTestId("automation-setup-prompt")).toHaveValue(
      "Review every pull request",
    );
    expect(
      screen.queryByTestId("automation-setup-kind-plugin"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-plugin-source"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-add-plugin"));
    expect(
      screen.getByTestId("automation-setup-plugin-source"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("automation-setup-prompt")).toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-kind-custom"));
    expect(
      screen.queryByTestId("automation-setup-plugin-source"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-add-plugin"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByText("AUTOMATION_SETUP$CUSTOM_PYTHON"),
    ).toBeInTheDocument();
    expect(
      screen.queryByText("AUTOMATION_SETUP$PYTHON_CODE"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-custom-code-grip"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-custom-code-scroll"),
    ).not.toHaveClass("p-4");
    expect(screen.getByTestId("automation-setup-custom-code")).toHaveClass(
      "p-0",
    );
    expect(
      screen.queryByTestId("automation-setup-entrypoint"),
    ).not.toBeInTheDocument();
    await user.click(
      screen.getByTestId("automation-setup-custom-details-toggle"),
    );
    expect(
      screen.getByTestId("automation-setup-custom-details-drawer"),
    ).toContainElement(screen.getByTestId("automation-setup-entrypoint"));
    expect(screen.getByTestId("automation-setup-entrypoint")).toHaveValue(
      "python3 main.py",
    );
    expect(
      screen
        .getByTestId("automation-setup-custom-code")
        .compareDocumentPosition(
          screen.getByTestId("automation-setup-entrypoint"),
        ) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      screen
        .getByTestId("automation-setup-entrypoint")
        .compareDocumentPosition(
          screen.getByTestId("automation-setup-setup-script"),
        ) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      screen.getByTestId("automation-setup-setup-script-path"),
    ).toHaveValue("setup.sh");
    expect(
      (
        screen.getByTestId(
          "automation-setup-custom-code",
        ) as HTMLTextAreaElement
      ).value,
    ).toContain("Review every pull request");
    expect(screen.queryByText("AUTOMATIONS$TIMEZONE")).not.toBeInTheDocument();
    expect(screen.getByLabelText("AUTOMATIONS$TIMEZONE")).toBe(
      screen.getByTestId("automation-setup-timezone"),
    );
    expect(
      screen.queryByTestId("automation-setup-rendered-code"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-prompt"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-repository"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-add-timeout"),
    ).toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-kind-prompt"));
    expect(screen.getByTestId("automation-setup-prompt")).toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-repository"),
    ).not.toHaveTextContent("COMMON$OPTIONAL");
    expect(screen.getByTestId("automation-setup-prompt-drawer")).toHaveClass(
      "border-x",
      "border-b",
    );
    expect(
      screen.queryByTestId("automation-setup-entrypoint"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-plugin-source"),
    ).toBeInTheDocument();
  });

  it("removes an opened timeout or plugin from additional options", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-add-timeout"));
    expect(screen.getByTestId("automation-setup-timeout")).toBeInTheDocument();
    await user.click(screen.getByTestId("automation-setup-timeout-remove"));
    expect(
      screen.queryByTestId("automation-setup-timeout"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-add-timeout"),
    ).toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-add-plugin"));
    expect(
      screen.getByTestId("automation-setup-plugin-source"),
    ).toBeInTheDocument();
    await user.click(screen.getByTestId("automation-setup-plugin-remove"));
    expect(
      screen.queryByTestId("automation-setup-plugin-source"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-add-plugin"),
    ).toBeInTheDocument();
  });

  it("runs preflight validation without draft requests when draft capabilities are unsupported", async () => {
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-test"));

    expect(AutomationService.createServerDraft).not.toHaveBeenCalled();
    expect(AutomationService.updateServerDraft).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith({
        endpoint: "/v1/preset/prompt",
        draft: expect.objectContaining({
          enabled: false,
          prompt: "Review every pull request",
          trigger: {
            type: "cron",
            schedule: "0 9 * * *",
            timezone: "America/New_York",
          },
        }),
      }),
    );
    expect(mockToastSuccess).toHaveBeenCalledWith(
      "AUTOMATION_SETUP$READY_TO_TEST",
    );
    expect(
      screen.queryByTestId("automation-setup-status"),
    ).not.toBeInTheDocument();
  });

  it("pins an automation model without changing the conversation profile", async () => {
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });

    const user = userEvent.setup();
    renderPanel();

    expect(screen.getByTestId("automation-setup-model")).toHaveAttribute(
      "aria-label",
      "claude-opus-4-5-20251101",
    );
    await user.click(screen.getByTestId("automation-setup-model"));
    await user.click(screen.getByTestId("automation-setup-model-option-fast"));
    expect(screen.getByTestId("automation-setup-model")).toHaveAttribute(
      "aria-label",
      "fast",
    );

    await user.click(screen.getByTestId("automation-setup-test"));

    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({ model: "fast" }),
        }),
      ),
    );
  });

  it("does not offer or send an agent profile for prompt automations", async () => {
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });

    const user = userEvent.setup();
    renderPanel({
      prompt: "Review every pull request",
      kind: "prompt",
      form: { kind: "prompt", agentProfileId: "agent-reviewer" },
    });

    expect(
      screen.queryByTestId("automation-setup-agent-profile"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("automation-setup-model")).toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-test"));

    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalled(),
    );
    expect(
      vi.mocked(AutomationService.validateDraft).mock.calls[0][0].draft,
    ).not.toHaveProperty("agent_profile_id");
  });

  it("leaves a prompt automation's stored agent profile alone on save", async () => {
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
      id: "auto-1",
    } as never);

    const user = userEvent.setup();
    renderPanel({
      prompt: "Review every pull request",
      kind: "prompt",
      editingAutomationId: "auto-1",
      form: {
        kind: "prompt",
        name: "Daily digest",
        prompt: "Review every pull request",
        agentProfileId: "agent-reviewer",
      },
    });

    await user.click(screen.getByTestId("automation-setup-save"));

    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1),
    );
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1],
    ).not.toHaveProperty("agent_profile_id");
  });

  it("closes the model menu on Escape and returns focus to its trigger", async () => {
    const user = userEvent.setup();
    renderPanel();

    const modelTrigger = screen.getByTestId("automation-setup-model");
    await user.click(modelTrigger);
    expect(
      screen.getByTestId("automation-setup-model-popover"),
    ).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(
      screen.queryByTestId("automation-setup-model-popover"),
    ).not.toBeInTheDocument();
    expect(modelTrigger).toHaveAttribute("aria-expanded", "false");
    expect(modelTrigger).toHaveFocus();
  });

  it("closes the repository menu on Escape, also from its search field", async () => {
    const user = userEvent.setup();
    renderPanel();

    const repositoryTrigger = screen.getByTestId(
      "automation-setup-repository-add",
    );
    await user.click(repositoryTrigger);
    expect(
      screen.getByTestId("automation-setup-repository-menu"),
    ).toBeInTheDocument();
    await user.keyboard("{Escape}");
    expect(
      screen.queryByTestId("automation-setup-repository-menu"),
    ).not.toBeInTheDocument();
    expect(repositoryTrigger).toHaveFocus();

    // Escape typed in the menu's search field closes the menu too, while
    // other keys stay in the field.
    await user.click(repositoryTrigger);
    const search = screen.getByTestId("automation-setup-repository-search");
    await user.type(search, "qa");
    expect(search).toHaveValue("qa");
    await user.keyboard("{Escape}");
    expect(
      screen.queryByTestId("automation-setup-repository-menu"),
    ).not.toBeInTheDocument();
    expect(repositoryTrigger).toHaveFocus();
  });

  it("requires an event selection to save a draft or create an event automation", async () => {
    const user = userEvent.setup();
    renderPanel();
    await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
    const save = screen.getByTestId("automation-setup-save-draft");
    const create = screen.getByTestId("automation-setup-create");
    const picker = screen.getByRole("combobox", {
      name: "AUTOMATION_SETUP$EVENT_KEY",
    });

    await user.click(
      screen.getByRole("button", { name: /REMOVE.*issue_comment.created/ }),
    );
    expect(save).toBeDisabled();
    expect(create).toBeDisabled();
    expect(picker).toBeInvalid();
    expect(picker).toHaveAccessibleDescription(
      "AUTOMATION_SETUP$MULTIPLE_EVENTS_HINT",
    );

    await user.type(picker, "custom.event");
    expect(save).toBeDisabled();
    await user.click(screen.getByRole("option", { name: /custom.event/ }));
    expect(save).toBeEnabled();
    expect(create).toBeEnabled();
  });

  it("lets users explicitly select a custom event without a reported catalog", async () => {
    const user = userEvent.setup();
    renderPanel();
    await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
    await user.type(
      screen.getByTestId("automation-setup-event-key"),
      "custom.*",
    );
    await user.click(screen.getByRole("option", { name: /custom\.\*/ }));

    expect(screen.getByTestId("automation-event-picker")).toHaveTextContent(
      "custom.*",
    );
  });

  it("closes the event source menu on Escape and returns focus to its toggle", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
    const sourceToggle = screen.getByTestId(
      "automation-setup-event-source-toggle",
    );
    await user.click(sourceToggle);
    expect(
      screen.getByTestId("automation-setup-event-source-menu"),
    ).toBeInTheDocument();
    expect(sourceToggle).toHaveAttribute("aria-expanded", "true");
    await user.keyboard("{Escape}");
    expect(
      screen.queryByTestId("automation-setup-event-source-menu"),
    ).not.toBeInTheDocument();
    expect(sourceToggle).toHaveAttribute("aria-expanded", "false");
    expect(sourceToggle).toHaveFocus();
  });

  it("sends each comma-separated repository to the automation service", async () => {
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(screen.getByTestId("automation-setup-repository-custom"));
    await user.type(
      screen.getByTestId("automation-setup-repository-address"),
      "OpenHands/OpenHands",
    );
    await user.click(screen.getByTestId("automation-setup-repository-submit"));

    const addButton = screen.getByTestId("automation-setup-repository-add");
    const pill = screen.getByTestId("automation-setup-repository-value");
    expect(
      screen.getByTestId("automation-setup-repository-values"),
    ).toHaveClass("flex-wrap");
    expect(screen.getByTestId("automation-setup-kind-custom")).toHaveClass(
      "bg-tertiary",
      "text-content",
    );
    expect(
      addButton.compareDocumentPosition(pill) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(screen.getByTestId("automation-setup-repository-custom"));
    await user.type(
      screen.getByTestId("automation-setup-repository-address"),
      "OpenHands/software-agent-sdk",
    );
    await user.click(screen.getByTestId("automation-setup-repository-submit"));
    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(screen.getByTestId("automation-setup-repository-custom"));
    await user.type(
      screen.getByTestId("automation-setup-repository-address"),
      "https://gitlab.com/acme/tools",
    );
    await user.click(screen.getByTestId("automation-setup-repository-submit"));
    await user.click(screen.getByTestId("automation-setup-test"));

    // A full URL names its own host, so it is cloned without a GitHub token.
    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            repos: [
              { url: "OpenHands/OpenHands", provider: "github" },
              { url: "OpenHands/software-agent-sdk", provider: "github" },
              { url: "https://gitlab.com/acme/tools" },
            ],
          }),
        }),
      ),
    );
  });

  it("adds a listed repository and keeps custom pinned to the address modal", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    const menu = screen.getByTestId("automation-setup-repository-menu");
    const custom = screen.getByTestId("automation-setup-repository-custom");
    expect(menu.lastElementChild).toContainElement(custom);
    expect(menu.className).toContain("top-full");
    expect(
      screen.queryByTestId("automation-setup-add-repository-modal"),
    ).not.toBeInTheDocument();

    const option = await screen.findByTestId(
      "automation-setup-repository-option-OpenHands/OpenHands",
    );
    // Long organization/project/repository names are truncated, so the full
    // name is available on hover.
    expect(within(option).getByTitle("OpenHands/OpenHands")).toBeVisible();
    await user.click(option);
    const pill = screen.getByTestId("automation-setup-repository-value");
    expect(pill).toHaveTextContent("OpenHands/OpenHands");
    expect(within(pill).getByTitle("OpenHands/OpenHands")).toBeVisible();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(screen.getByTestId("automation-setup-repository-custom"));
    expect(
      screen.getByTestId("automation-setup-add-repository-modal"),
    ).toBeInTheDocument();
  });

  it("shows a repository loading error in the repository picker", async () => {
    mockUseGitRepositories.mockReturnValue({
      data: { pages: [] },
      isError: true,
      isLoading: false,
      hasNextPage: false,
      isFetchingNextPage: false,
      fetchNextPage: vi.fn(),
      onLoadMore: vi.fn(),
    });

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));

    expect(
      screen.getByTestId("automation-setup-repository-error"),
    ).toHaveTextContent("HOME$FAILED_TO_LOAD_REPOSITORIES");
    expect(
      screen.queryByTestId("automation-setup-repository-loading"),
    ).not.toBeInTheDocument();
  });

  it("filters the repository menu from the search and keeps a divider above custom", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    expect(
      await screen.findByTestId(
        "automation-setup-repository-option-OpenHands/OpenHands",
      ),
    ).toBeInTheDocument();
    const custom = screen.getByTestId("automation-setup-repository-custom");
    const divider = screen.getByTestId(
      "automation-setup-repository-custom-divider",
    );
    expect(
      divider.compareDocumentPosition(custom) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();

    await user.type(
      screen.getByTestId("automation-setup-repository-search"),
      "sdk",
    );

    expect(
      screen.queryByTestId(
        "automation-setup-repository-option-OpenHands/OpenHands",
      ),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId(
        "automation-setup-repository-option-OpenHands/software-agent-sdk",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-repository-custom"),
    ).toBeInTheDocument();
  });

  it("searches the provider for repositories that are not loaded yet", async () => {
    mockUseSearchRepositories.mockImplementation((query) => ({
      data:
        query === "agent"
          ? [{ full_name: "OpenHands/agent-canvas-extras" }]
          : undefined,
      isFetching: false,
    }));

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.type(
      screen.getByTestId("automation-setup-repository-search"),
      "agent",
    );

    expect(
      await screen.findByTestId(
        "automation-setup-repository-option-OpenHands/agent-canvas-extras",
      ),
    ).toBeInTheDocument();
    // A loaded repository that matches stays listed.
    expect(
      screen.getByTestId(
        "automation-setup-repository-option-OpenHands/software-agent-sdk",
      ),
    ).toBeInTheDocument();
    expect(mockUseSearchRepositories).toHaveBeenLastCalledWith(
      "agent",
      "github",
      false,
    );
  });

  it("explains that automations cannot clone another provider's repositories", async () => {
    mockUseUserProviders.mockReturnValue({
      providers: ["azure_devops"],
      isLoadingSettings: false,
    });
    mockUseGitRepositories.mockReturnValue({
      ...createGitRepositoriesQueryResult(),
      data: {
        pages: [
          {
            items: [
              {
                id: "ado-1",
                full_name: "fabrikam/Fabrikam Fiber/fabrikam-web",
                git_provider: "azure_devops",
                is_public: false,
              },
            ],
            missing_token: false,
            next_page_id: null,
          },
        ],
      },
    });

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));

    expect(
      screen.getByTestId("automation-setup-repository-unsupported"),
    ).toHaveTextContent("AUTOMATION_SETUP$REPOSITORY_PROVIDER_UNSUPPORTED");
    const option = screen.getByTestId(
      "automation-setup-repository-option-fabrikam/Fabrikam Fiber/fabrikam-web",
    );
    expect(option).toBeDisabled();
    await user.click(option);
    expect(
      screen.queryByTestId("automation-setup-repository-value"),
    ).not.toBeInTheDocument();
  });

  it("adds a GitLab repository by its URL and sends it without a provider", async () => {
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });
    mockUseUserProviders.mockReturnValue({
      providers: ["gitlab"],
      isLoadingSettings: false,
    });
    // The server names the connection's host; gitlab.com is the hosted service.
    mockUseSettings.mockReturnValue({
      data: { provider_tokens_set: { gitlab: "gitlab.com" } },
    });
    mockUseGitRepositories.mockReturnValue(
      createProviderRepositoriesQueryResult("gitlab", "acme/tools"),
    );

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    // One cloneable provider needs no provider choice.
    expect(
      screen.queryByTestId("automation-setup-repository-provider"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-repository-unsupported"),
    ).not.toBeInTheDocument();
    await user.click(
      screen.getByTestId("automation-setup-repository-option-acme/tools"),
    );

    expect(
      screen.getByTestId("automation-setup-repository-value"),
    ).toHaveTextContent("https://gitlab.com/acme/tools");

    await user.click(screen.getByTestId("automation-setup-test"));

    // gitlab.com is a hosted service the run recognizes on its own.
    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            repos: [{ url: "https://gitlab.com/acme/tools" }],
          }),
        }),
      ),
    );
  });

  it("keeps GitLab repositories disabled when the server reports no host", async () => {
    // The same name covers gitlab.com and a self-managed instance, so without
    // the host the form cannot address the repository and must not guess.
    mockUseUserProviders.mockReturnValue({
      providers: ["gitlab"],
      isLoadingSettings: false,
    });
    mockUseSettings.mockReturnValue({
      data: { provider_tokens_set: { gitlab: null } },
    });
    mockUseGitRepositories.mockReturnValue(
      createProviderRepositoriesQueryResult("gitlab", "acme/tools"),
    );

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));

    expect(
      screen.queryByTestId("automation-setup-repository-provider"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-repository-unsupported"),
    ).toHaveTextContent("AUTOMATION_SETUP$REPOSITORY_PROVIDER_UNSUPPORTED");
    const option = screen.getByTestId(
      "automation-setup-repository-option-acme/tools",
    );
    expect(option).toBeDisabled();
    await user.click(option);
    expect(
      screen.queryByTestId("automation-setup-repository-value"),
    ).not.toBeInTheDocument();
  });

  it("names the provider of a repository on a connected self-hosted host", async () => {
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });
    mockUseUserProviders.mockReturnValue({
      providers: ["gitlab"],
      isLoadingSettings: false,
    });
    mockUseSettings.mockReturnValue({
      data: { provider_tokens_set: { gitlab: "https://gitlab.example.com" } },
    });
    mockUseGitRepositories.mockReturnValue(
      createProviderRepositoriesQueryResult("gitlab", "acme/tools"),
    );

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(
      screen.getByTestId("automation-setup-repository-option-acme/tools"),
    );

    expect(
      screen.getByTestId("automation-setup-repository-value"),
    ).toHaveTextContent("https://gitlab.example.com/acme/tools");

    await user.click(screen.getByTestId("automation-setup-test"));

    // The run cannot tell whose host this is, so the provider goes along.
    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            repos: [
              {
                url: "https://gitlab.example.com/acme/tools",
                provider: "gitlab",
              },
            ],
          }),
        }),
      ),
    );
  });

  it("sends no provider for a pasted URL on a host the run cannot clone from", async () => {
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });
    mockUseUserProviders.mockReturnValue({
      providers: ["github", "bitbucket_data_center"],
      isLoadingSettings: false,
    });
    mockUseSettings.mockReturnValue({
      data: {
        provider_tokens_set: {
          github: "",
          bitbucket_data_center: "https://bb.example.com",
        },
      },
    });

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    // Only GitHub is cloneable here, so there is no provider choice to make.
    expect(
      screen.queryByTestId("automation-setup-repository-provider"),
    ).not.toBeInTheDocument();
    await user.click(screen.getByTestId("automation-setup-repository-custom"));
    await user.type(
      screen.getByTestId("automation-setup-repository-address"),
      "https://bb.example.com/PROJ/repo",
    );
    await user.click(screen.getByTestId("automation-setup-repository-submit"));
    await user.click(screen.getByTestId("automation-setup-test"));

    // The service's schema does not know bitbucket_data_center, so the URL
    // goes alone rather than failing the whole request.
    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            repos: [{ url: "https://bb.example.com/PROJ/repo" }],
          }),
        }),
      ),
    );
  });

  it("lets a user with several providers choose whose repositories to list", async () => {
    mockUseUserProviders.mockReturnValue({
      providers: ["github", "gitlab"],
      isLoadingSettings: false,
    });
    mockUseSettings.mockReturnValue({
      data: { provider_tokens_set: { github: null, gitlab: "gitlab.com" } },
    });
    mockUseGitRepositories.mockImplementation((options) =>
      options?.provider === "gitlab"
        ? createProviderRepositoriesQueryResult("gitlab", "acme/tools")
        : createGitRepositoriesQueryResult(),
    );

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    const providerSelect = screen.getByTestId(
      "automation-setup-repository-provider",
    );
    expect(providerSelect).toHaveValue("github");
    expect(
      within(providerSelect)
        .getAllByRole("option")
        .map((option) => option.textContent),
    ).toEqual(["GitHub", "GitLab"]);
    expect(
      screen.getByTestId(
        "automation-setup-repository-option-OpenHands/OpenHands",
      ),
    ).toBeInTheDocument();

    await user.selectOptions(providerSelect, "gitlab");

    expect(
      await screen.findByTestId(
        "automation-setup-repository-option-acme/tools",
      ),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId(
        "automation-setup-repository-option-OpenHands/OpenHands",
      ),
    ).not.toBeInTheDocument();
    expect(mockUseSearchRepositories).toHaveBeenLastCalledWith(
      "",
      "gitlab",
      false,
    );

    await user.click(
      screen.getByTestId("automation-setup-repository-option-acme/tools"),
    );
    expect(
      screen.getByTestId("automation-setup-repository-value"),
    ).toHaveTextContent("https://gitlab.com/acme/tools");
  });

  it("offers Azure DevOps repositories when the service clones them", async () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: {
        ready: true,
        features: [],
        triggerKinds: ["cron"],
        eventSources: [],
        eventTypes: [],
        triggers: {},
        repoProviders: ["azure_devops", "github"],
      },
      isLoading: false,
    } as never);
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });
    mockUseUserProviders.mockReturnValue({
      providers: ["azure_devops"],
      isLoadingSettings: false,
    });
    mockUseGitRepositories.mockReturnValue(
      createProviderRepositoriesQueryResult(
        "azure_devops",
        "fabrikam/Fabrikam Fiber/fabrikam-web",
      ),
    );

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    expect(
      screen.queryByTestId("automation-setup-repository-unsupported"),
    ).not.toBeInTheDocument();
    const option = screen.getByTestId(
      "automation-setup-repository-option-fabrikam/Fabrikam Fiber/fabrikam-web",
    );
    expect(option).not.toBeDisabled();
    await user.click(option);

    expect(
      screen.getByTestId("automation-setup-repository-value"),
    ).toHaveTextContent(
      "https://dev.azure.com/fabrikam/Fabrikam%20Fiber/_git/fabrikam-web",
    );

    await user.click(screen.getByTestId("automation-setup-test"));

    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            repos: [
              {
                url: "https://dev.azure.com/fabrikam/Fabrikam%20Fiber/_git/fabrikam-web",
              },
            ],
          }),
        }),
      ),
    );
  });

  it("offers Bitbucket Data Center repositories when the service clones them", async () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: {
        ready: true,
        features: [],
        triggerKinds: ["cron"],
        eventSources: [],
        eventTypes: [],
        triggers: {},
        repoProviders: ["bitbucket_data_center", "github"],
      },
      isLoading: false,
    } as never);
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });
    mockUseUserProviders.mockReturnValue({
      providers: ["bitbucket_data_center"],
      isLoadingSettings: false,
    });
    mockUseSettings.mockReturnValue({
      data: {
        provider_tokens_set: {
          bitbucket_data_center: "bitbucket.example.com",
        },
      },
    });
    mockUseGitRepositories.mockReturnValue(
      createProviderRepositoriesQueryResult(
        "bitbucket_data_center",
        "DEM/demo-app",
      ),
    );

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    const option = screen.getByTestId(
      "automation-setup-repository-option-DEM/demo-app",
    );
    expect(option).not.toBeDisabled();
    await user.click(option);

    expect(
      screen.getByTestId("automation-setup-repository-value"),
    ).toHaveTextContent("https://bitbucket.example.com/scm/DEM/demo-app.git");

    await user.click(screen.getByTestId("automation-setup-test"));

    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            repos: [
              {
                url: "https://bitbucket.example.com/scm/DEM/demo-app.git",
                provider: "bitbucket_data_center",
              },
            ],
          }),
        }),
      ),
    );
  });

  it("shows all agent-filled event chips in one update", async () => {
    vi.useFakeTimers();
    const conversationId = "conv-agent-events";
    const draft: AutomationSetupDraft = {
      prompt: "Watch issues",
      kind: "prompt",
      form: { triggerKind: "event" },
    };
    initializeAutomationFormSession(conversationId, draft);
    renderPanel(draft, conversationId);

    await act(async () => {
      handleAutomationFormUpdateAction(
        {
          kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
          fields: { eventKey: "issues.opened, issues.closed" },
        },
        conversationId,
        "agent-event-1",
        "2026-01-01T00:00:00.000Z",
      );
    });

    const picker = within(screen.getByTestId("automation-event-picker"));
    expect(
      picker.getByRole("button", { name: /REMOVE.*issues.opened/ }),
    ).toBeVisible();
    expect(
      picker.getByRole("button", { name: /REMOVE.*issues.closed/ }),
    ).toBeVisible();
    expect(
      picker.queryByRole("button", { name: /REMOVE.*issue_comment.created/ }),
    ).not.toBeInTheDocument();
  });

  it("allows agent fill after an automatic event reset, but protects manual removal", async () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: { eventSources: ["github", "jira_dc"] },
      isLoading: false,
    } as never);
    const conversationId = "conv-event-source-change";
    initializeAutomationFormSession(conversationId, {
      prompt: "Watch issues",
      kind: "prompt",
      form: { triggerKind: "event" },
    });
    renderSessionBoundPanel(conversationId);
    const user = userEvent.setup();
    const picker = within(screen.getByTestId("automation-event-picker"));
    const fillEvent = (eventKey: string) => {
      act(() => {
        handleAutomationFormUpdateAction(
          { kind: AUTOMATION_FORM_UPDATE_ACTION_KIND, fields: { eventKey } },
          conversationId,
        );
      });
    };

    await user.click(
      screen.getByTestId("automation-setup-event-source-toggle"),
    );
    await user.click(
      screen.getByTestId("automation-setup-event-source-option-jira_dc"),
    );
    expect(
      picker.queryByRole("button", { name: /REMOVE.*issue_comment.created/ }),
    ).not.toBeInTheDocument();
    fillEvent("jira:issue_created");
    const chip = await picker.findByRole("button", {
      name: /REMOVE.*jira:issue_created/,
    });

    await user.click(chip);
    fillEvent("jira:issue_updated");
    expect(getAutomationFormSession(conversationId)?.form?.eventKey).toBe("");
  });

  it.each([
    {
      name: "clears the generated key when a saved cron automation",
      draft: {
        editingAutomationId: "auto-1",
        form: { triggerKind: "cron" as const },
      },
      remount: false,
      keepsKey: false,
    },
    {
      name: "clears the generated key when a handed-off form",
      draft: { form: { triggerKind: "event" as const } },
      remount: true,
      keepsKey: false,
    },
    {
      name: "keeps the saved key when a GitHub event automation",
      draft: {
        editingAutomationId: "auto-1",
        form: {
          triggerKind: "event" as const,
          eventSource: "github",
          eventKey: "issue_comment.created",
        },
      },
      remount: false,
      keepsKey: true,
    },
  ])("$name moves to Jira", async ({ draft, remount, keepsKey }) => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: { eventSources: ["github", "jira_dc"] },
      isLoading: false,
    } as never);
    const conversationId = "conv-event-source-switch";
    initializeAutomationFormSession(conversationId, {
      prompt: "Watch issues",
      kind: "prompt",
      ...draft,
    });
    const { unmount } = renderSessionBoundPanel(conversationId);
    if (remount) {
      unmount();
      renderSessionBoundPanel(conversationId);
    }
    const user = userEvent.setup();

    if (draft.form.triggerKind === "cron") {
      await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
    }
    await user.click(
      screen.getByTestId("automation-setup-event-source-toggle"),
    );
    await user.click(
      screen.getByTestId("automation-setup-event-source-option-jira_dc"),
    );

    expect(getAutomationFormSession(conversationId)?.form?.eventKey).toBe(
      keepsKey ? "issue_comment.created" : "",
    );
  });

  it("edits an automation whose custom source shares a name with an object property", () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: {
        eventSources: ["github"],
        eventTypesBySource: { github: ["issues.*"] },
        eventOptionsBySource: {
          github: [
            {
              key: "issues.opened",
              label: "Issue opened",
              group: "Issues",
              kind: "event",
            },
          ],
        },
      },
      isLoading: false,
    } as never);

    renderPanel({
      prompt: "Watch alerts",
      kind: "prompt",
      editingAutomationId: "auto-1",
      form: {
        triggerKind: "event",
        eventSource: "constructor",
        eventKey: "alert.fired",
      },
    });

    expect(
      within(screen.getByTestId("automation-event-picker")).getByRole(
        "button",
        { name: /REMOVE.*alert.fired/ },
      ),
    ).toBeVisible();
  });

  it("streams agent form updates field by field without overwriting user edits", async () => {
    vi.useFakeTimers();
    const conversationId = "conv-agent-updates";
    const draft: AutomationSetupDraft = {
      prompt: "Review every pull request",
      kind: "prompt",
    };
    initializeAutomationFormSession(conversationId, draft);
    renderPanel(draft, conversationId);

    await act(async () => {
      handleAutomationFormUpdateAction(
        {
          kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
          fields: {
            name: "PR Review Assistant",
            prompt: "Watch pull requests and draft review notes",
            frequency: "weekly",
            time: "10:30",
            timezone: "UTC",
          },
        },
        conversationId,
        "agent-event-1",
        "2026-01-01T00:00:00.000Z",
      );
    });

    const nameInput = screen.getByTestId("automation-setup-name");
    const promptInput = screen.getByTestId("automation-setup-prompt");
    expect(nameInput.closest("label")).toHaveAttribute(
      "data-streaming-active",
      "true",
    );
    expect(promptInput).toHaveValue("Review every pull request");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(AGENT_FIELD_STREAM_CHARACTER_DELAY_MS);
    });
    expect(nameInput).toHaveValue("P");
    expect(promptInput).toHaveValue("Review every pull request");

    await act(async () => {
      await vi.advanceTimersByTimeAsync(
        "PR Review Assistant".length * AGENT_FIELD_STREAM_CHARACTER_DELAY_MS +
          AGENT_FIELD_STREAM_SETTLE_DELAY_MS +
          AGENT_FIELD_STREAM_CHARACTER_DELAY_MS,
      );
    });
    expect(nameInput).toHaveValue("PR Review Assistant");
    expect(promptInput.closest("label")).toHaveAttribute(
      "data-streaming-active",
      "true",
    );
    expect((promptInput as HTMLTextAreaElement).value).toMatch(/^W/);
    expect((promptInput as HTMLTextAreaElement).value).not.toBe(
      "Watch pull requests and draft review notes",
    );

    await act(async () => {
      await vi.runAllTimersAsync();
    });
    expect(promptInput).toHaveValue(
      "Watch pull requests and draft review notes",
    );
    expect(
      screen.getByTestId("automation-setup-frequency-weekly"),
    ).toHaveAttribute("aria-checked", "true");
    expect(screen.getByTestId("automation-setup-time")).toHaveValue("10:30");
    expect(screen.getByTestId("automation-setup-timezone")).toHaveValue("UTC");
    // The note sits once in each filled section's title; the fields the
    // agent filled carry only the mark.
    expect(
      screen.getByTestId("automation-setup-trigger-group-agent-filled"),
    ).toHaveTextContent("AUTOMATION_SETUP$FILLED_BY_OPENHANDS");
    expect(
      screen.getByTestId("automation-setup-settings-group-agent-filled"),
    ).toBeInTheDocument();
    expect(
      within(nameInput.closest("label")!).getByTestId(
        "automation-setup-field-suffix",
      ),
    ).toBeInTheDocument();
  });

  it("holds Save draft and Create until an agent update has streamed into the form", async () => {
    // Arrange
    vi.useFakeTimers();
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });
    const conversationId = "conv-agent-update-save";
    const draft: AutomationSetupDraft = { prompt: "", kind: "prompt" };
    initializeAutomationFormSession(conversationId, draft);
    renderPanel(draft, conversationId);
    const save = screen.getByTestId("automation-setup-save-draft");
    const create = screen.getByTestId("automation-setup-create");
    expect(save).toBeEnabled();
    expect(create).toBeEnabled();

    // Act — the agent fills the form; its fields stream in one by one.
    await act(async () => {
      handleAutomationFormUpdateAction(
        {
          kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
          fields: {
            name: "QA Defect",
            prompt: "Reply pong. Do not run any tools.",
            frequency: "custom",
            customSchedule: "0 0 1 1 *",
            timezone: "UTC",
          },
        },
        conversationId,
        "agent-event-save",
        "2026-01-01T00:00:00.000Z",
      );
      await vi.advanceTimersByTimeAsync(
        AGENT_FIELD_STREAM_CHARACTER_DELAY_MS * 3,
      );
    });

    // Assert — the form still trails the agent, so neither can persist it.
    expect(screen.getByTestId("automation-setup-prompt")).not.toHaveValue(
      "Reply pong. Do not run any tools.",
    );
    expect(save).toBeDisabled();
    expect(create).toBeDisabled();

    // Act — the last field lands; then create.
    await act(async () => {
      await vi.runAllTimersAsync();
    });
    expect(save).toBeEnabled();
    expect(create).toBeEnabled();
    vi.useRealTimers();
    fireEvent.click(create);

    // Assert — the request carries everything the agent filled.
    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          name: "QA Defect",
          prompt: "Reply pong. Do not run any tools.",
          trigger: expect.objectContaining({
            schedule: "0 0 1 1 *",
            timezone: "UTC",
          }),
        }),
        expect.anything(),
      ),
    );
  });

  it("keeps agent-filled fields after leaving the conversation and returning", async () => {
    const conversationId = "conv-return-after-agent-fill";
    const draft: AutomationSetupDraft = { prompt: "", kind: "prompt" };
    initializeAutomationFormSession(conversationId, draft);
    const first = renderPanel(draft, conversationId);

    await act(async () => {
      handleAutomationFormUpdateAction(
        {
          kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
          fields: {
            name: "Nightly Triage",
            prompt: "Triage new issues every night",
            frequency: "weekly",
          },
        },
        conversationId,
        "agent-event-return-1",
        "2026-01-01T00:00:00.000Z",
      );
    });
    await waitFor(
      () =>
        expect(
          screen.getByTestId("automation-setup-frequency-weekly"),
        ).toHaveAttribute("aria-checked", "true"),
      { timeout: 3000 },
    );
    await userEvent
      .setup()
      .type(screen.getByTestId("automation-setup-name"), " v2");

    // Opening another conversation unmounts the panel; returning builds it
    // from the conversation's form session, as ConversationMain does.
    first.unmount();
    renderPanel(
      getAutomationFormSession(conversationId) ?? draft,
      conversationId,
    );

    expect(screen.getByTestId("automation-setup-prompt")).toHaveValue(
      "Triage new issues every night",
    );
    expect(screen.getByTestId("automation-setup-name")).toHaveValue(
      "Nightly Triage v2",
    );
    expect(
      screen.getByTestId("automation-setup-frequency-weekly"),
    ).toHaveAttribute("aria-checked", "true");
    clearAutomationFormSession(conversationId);
  });

  it("shows the connections of the template a setup conversation started from", async () => {
    // Arrange — the template page started this conversation.
    const conversationId = "conv-from-template";
    initializeAutomationFormSession(conversationId, {
      prompt: "",
      kind: "prompt",
      templateId: "linear-issue-to-github-pr",
    });

    // Act
    renderPanel(getAutomationFormSession(conversationId)!, conversationId);

    // Assert — the same integrations the template page listed.
    const connections = await screen.findByTestId("setup-prerequisites");
    expect(
      within(connections).getByTestId("setup-prerequisite-linear"),
    ).toBeInTheDocument();
    expect(
      within(connections).getByTestId("setup-prerequisite-github"),
    ).toBeInTheDocument();
    clearAutomationFormSession(conversationId);
  });

  it("keeps an agent update that lands while a returning panel mounts", () => {
    const conversationId = "conv-update-during-mount";
    initializeAutomationFormSession(conversationId, {
      prompt: "Old prompt",
      kind: "prompt",
    });
    const draft = getAutomationFormSession(conversationId)!;
    // Layout effects run before the panel's own effects, as a socket message
    // handled during the same commit would.
    function AgentUpdateDuringMount() {
      useLayoutEffect(() => {
        handleAutomationFormUpdateAction(
          {
            kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
            fields: { name: "Added while mounting" },
          },
          conversationId,
          "agent-event-during-mount",
          new Date().toISOString(),
        );
      }, []);
      return null;
    }
    const queryClient = new QueryClient();
    render(
      <QueryClientProvider client={queryClient}>
        <NavigationProvider
          value={{
            currentPath: `/conversations/${conversationId}`,
            conversationId,
            isNavigating: false,
            navigate: mockNavigate,
          }}
        >
          <AutomationSetupPanel
            draft={draft}
            conversationId={conversationId}
            conversationTags={null}
          />
          <AgentUpdateDuringMount />
        </NavigationProvider>
      </QueryClientProvider>,
    );

    expect(getAutomationFormSession(conversationId)?.form?.name).toBe(
      "Added while mounting",
    );
    expect(screen.getByTestId("automation-setup-name")).toHaveValue(
      "Added while mounting",
    );
  });

  it("starts a new automation clean after leaving its setup page", () => {
    initializeAutomationFormSession(PENDING_AUTOMATION_SETUP_ID, {
      prompt: "Unsent idea",
      kind: "prompt",
    });
    const first = renderPanel(
      { prompt: "Unsent idea", kind: "prompt" },
      PENDING_AUTOMATION_SETUP_ID,
    );

    first.unmount();

    expect(getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID)).toBeNull();
  });

  it("shows a weekday dropdown for a weekly schedule", async () => {
    vi.mocked(AutomationService.createServerDraft).mockRejectedValue({
      response: { status: 404 },
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: true,
      errors: [],
    });

    const user = userEvent.setup();
    renderPanel();

    expect(
      screen.queryByTestId("automation-setup-weekday"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-frequency-weekly"));
    const weekday = screen.getByTestId("automation-setup-weekday");
    expect(weekday).toHaveValue("1");
    await user.selectOptions(weekday, "3");

    await user.click(screen.getByTestId("automation-setup-test"));

    await waitFor(() =>
      expect(AutomationService.validateDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            trigger: expect.objectContaining({ schedule: "0 9 * * 3" }),
          }),
        }),
      ),
    );
  });

  it("starts a Custom schedule from the preset it replaces", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-frequency-weekly"));
    await user.selectOptions(
      screen.getByTestId("automation-setup-weekday"),
      "3",
    );
    fireEvent.change(screen.getByTestId("automation-setup-time"), {
      target: { value: "10:30" },
    });
    await user.click(screen.getByTestId("automation-setup-frequency-custom"));

    const custom = screen.getByTestId("automation-setup-custom-schedule");
    expect(custom).toHaveValue("30 10 * * 3");

    // Re-selecting Custom keeps what the user typed.
    fireEvent.change(custom, { target: { value: "15 8 * * 1-5" } });
    await user.click(screen.getByTestId("automation-setup-frequency-custom"));
    expect(screen.getByTestId("automation-setup-custom-schedule")).toHaveValue(
      "15 8 * * 1-5",
    );

    // Leaving for a preset and coming back starts from that preset again.
    await user.click(screen.getByTestId("automation-setup-frequency-daily"));
    await user.click(screen.getByTestId("automation-setup-frequency-custom"));
    expect(screen.getByTestId("automation-setup-custom-schedule")).toHaveValue(
      "30 10 * * *",
    );
  });

  it("requires an executable prompt before creating from bundle help", async () => {
    const user = userEvent.setup();
    renderPanel({ kind: "prompt", prompt: "", templateId: "news-digest" });
    const create = screen.getByTestId("automation-setup-create");
    expect(create).toBeDisabled();

    await user.type(
      screen.getByTestId("automation-setup-prompt"),
      "Summarize the RSS feed",
    );

    expect(create).toBeEnabled();
  });

  it("creates a template preset with the selected checkout ref", async () => {
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });
    const user = userEvent.setup();
    const repo = {
      url: "acme/app",
      provider: "github" as const,
      ref: "release",
    };
    renderPanel({
      kind: "prompt",
      prompt: "Run QA",
      form: { repository: repo.url },
      existingRepositories: [repo],
    });

    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
        expect.objectContaining({ repos: [repo] }),
        expect.anything(),
      ),
    );
  });

  it("creates plugin drafts with the selected plugin source", async () => {
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });

    const user = userEvent.setup();
    renderPanel({
      prompt: "Summarize Slack blockers",
      kind: "plugin",
      plugins: ["github:org/blockers-plugin"],
    });

    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          // A completed setup creates the automation enabled (#19718); the
          // user should not need a second manual step to start it.
          enabled: true,
          prompt: "Summarize Slack blockers",
          plugins: [{ source: "github:org/blockers-plugin" }],
        }),
        "plugin",
      ),
    );
    expect(mockNavigate).toHaveBeenCalledWith("/automations/automation-1");
  });

  it("creates the automation as the chosen service account", async () => {
    serviceAccountMocks.enabled = true;
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });

    const user = userEvent.setup();
    renderPanel({ prompt: "Review every pull request", kind: "prompt" });
    const picker = screen.getByTestId("automation-setup-run-as");
    // Disabled accounts are not offered.
    expect(
      within(picker).queryByRole("option", { name: "old-bot" }),
    ).not.toBeInTheDocument();
    await user.selectOptions(picker, "sa-1");
    expect(getAutomationFormSession("conv-1")?.form?.runAsUserId).toBe("sa-1");
    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
        expect.objectContaining({ run_as_user_id: "sa-1" }),
        expect.anything(),
      ),
    );
  });

  it("restores the selected service account after the setup handoff", () => {
    serviceAccountMocks.enabled = true;

    renderPanel({
      prompt: "Review every pull request",
      kind: "prompt",
      form: { runAsUserId: "sa-1" },
    });

    expect(screen.getByTestId("automation-setup-run-as")).toHaveValue("sa-1");
  });

  it("creates as the caller by default and without the picker when service account run-as is off", async () => {
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });

    const user = userEvent.setup();
    renderPanel({ prompt: "Review every pull request", kind: "prompt" });
    expect(
      screen.queryByTestId("automation-setup-run-as"),
    ).not.toBeInTheDocument();
    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
    );
    expect(
      vi.mocked(AutomationService.createAutomationDraft).mock.calls[0][0],
    ).not.toHaveProperty("run_as_user_id");
    expect(
      vi.mocked(AutomationService.createAutomationDraft).mock.calls[0][0],
    ).not.toHaveProperty("factory_id");
  });

  const enableFactories = async () => {
    vi.mocked(AutomationService.supportsFactories).mockReturnValue(true);
    vi.spyOn(
      experimentalFeaturesService,
      "listExperimentalFeatures",
    ).mockResolvedValue([
      {
        key: "factories",
        label: "Factories",
        description: "Shows Factories in the sidebar.",
        enabled: true,
      },
    ]);
    vi.mocked(AutomationService.listFactories).mockResolvedValue({
      factories: [
        {
          id: "f-1",
          name: "Core SDLC",
          automation_count: 0,
          created_at: "2026-01-01T00:00:00Z",
          updated_at: "2026-01-01T00:00:00Z",
        },
      ],
      total: 1,
    });
  };

  it("creates the automation in the factory the form was opened from, and refreshes the lists and factory counts", async () => {
    await enableFactories();
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: false } },
    });
    const invalidate = vi.spyOn(queryClient, "invalidateQueries");

    const user = userEvent.setup();
    renderPanel(
      { prompt: "Review every pull request", kind: "prompt", factoryId: "f-1" },
      "conv-1",
      null,
      queryClient,
    );
    await screen.findByTestId("automation-setup-factory");
    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
        expect.objectContaining({ factory_id: "f-1" }),
        expect.anything(),
      ),
    );
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ["automations"] });
    expect(invalidate).toHaveBeenCalledWith({ queryKey: ["factories"] });
  });

  it("opens the new automation with the factory context, so the sidebar stays on Factories", async () => {
    await enableFactories();
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });

    const user = userEvent.setup();
    renderPanel(
      { prompt: "Review every pull request", kind: "prompt", factoryId: "f-1" },
      "conv-1",
      null,
      undefined,
      undefined,
      "?factory=f-1",
    );
    await screen.findByTestId("automation-setup-factory");
    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/automation-1?factory=f-1",
      ),
    );
  });

  it("opens the new automation without a factory context when created from Automate", async () => {
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });

    const user = userEvent.setup();
    renderPanel({ prompt: "Review every pull request", kind: "prompt" });
    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith("/automations/automation-1"),
    );
  });

  it("creates in a factory through the plugin endpoint too", async () => {
    await enableFactories();
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-1",
    });

    const user = userEvent.setup();
    renderPanel({
      prompt: "Summarize Slack blockers",
      kind: "plugin",
      plugins: ["github:org/blockers-plugin"],
      factoryId: "f-1",
    });
    await screen.findByTestId("automation-setup-factory");
    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
        expect.objectContaining({ factory_id: "f-1" }),
        "plugin",
      ),
    );
  });

  describe("factory", () => {
    const factory = (id: string, name: string) => ({
      id,
      name,
      automation_count: 0,
      created_at: "2026-01-01T00:00:00Z",
      updated_at: "2026-01-01T00:00:00Z",
    });

    beforeEach(() => {
      vi.mocked(AutomationService.supportsFactories).mockReturnValue(true);
      vi.spyOn(
        experimentalFeaturesService,
        "listExperimentalFeatures",
      ).mockResolvedValue([
        {
          key: "factories",
          label: "Factories",
          description: "Shows Factories in the sidebar.",
          enabled: true,
        },
      ]);
      vi.mocked(AutomationService.listFactories).mockResolvedValue({
        factories: [factory("f-1", "Core SDLC"), factory("f-2", "Docs")],
        total: 2,
      });
      vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
        id: "automation-1",
      });
    });

    it("creates a new automation in the factory the user picks", async () => {
      // Arrange
      const user = userEvent.setup();
      renderPanel({ prompt: "Review every pull request", kind: "prompt" });
      const picker = await screen.findByTestId("automation-setup-factory");
      await screen.findByRole("option", { name: "Docs" });

      // Act
      await user.selectOptions(picker, "Docs");
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
          expect.objectContaining({ factory_id: "f-2" }),
          expect.anything(),
        ),
      );
    });

    it("starts on the factory the form was opened from, and can drop it", async () => {
      // Arrange
      const user = userEvent.setup();
      renderPanel({
        prompt: "Review every pull request",
        kind: "prompt",
        factoryId: "f-1",
      });
      const picker = await screen.findByTestId("automation-setup-factory");
      await screen.findByRole("option", { name: "Core SDLC" });
      expect(picker).toHaveValue("f-1");

      // Act
      await user.selectOptions(picker, I18nKey.AUTOMATIONS$CHANGE_FACTORY_NONE);
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
      );
      expect(
        vi.mocked(AutomationService.createAutomationDraft).mock.calls[0][0],
      ).not.toHaveProperty("factory_id");
    });

    it("opens the new automation under the factory the user picked, not the one the form was opened from", async () => {
      // Arrange
      const user = userEvent.setup();
      renderPanel(
        {
          prompt: "Review every pull request",
          kind: "prompt",
          factoryId: "f-1",
        },
        "conv-1",
        null,
        undefined,
        undefined,
        "?factory=f-1",
      );
      const picker = await screen.findByTestId("automation-setup-factory");
      await screen.findByRole("option", { name: "Docs" });

      // Act
      await user.selectOptions(picker, "Docs");
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(mockNavigate).toHaveBeenCalledWith(
          "/automations/automation-1?factory=f-2",
        ),
      );
      expect(mockToastSuccess).toHaveBeenCalledWith(
        I18nKey.AUTOMATION_SETUP$CREATED_IN_FACTORY,
      );
    });

    it("opens the new automation without a factory context when the user drops the factory", async () => {
      // Arrange
      const user = userEvent.setup();
      renderPanel(
        {
          prompt: "Review every pull request",
          kind: "prompt",
          factoryId: "f-1",
        },
        "conv-1",
        null,
        undefined,
        undefined,
        "?factory=f-1",
      );
      const picker = await screen.findByTestId("automation-setup-factory");
      await screen.findByRole("option", { name: "Core SDLC" });

      // Act
      await user.selectOptions(picker, I18nKey.AUTOMATIONS$CHANGE_FACTORY_NONE);
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(mockNavigate).toHaveBeenCalledWith("/automations/automation-1"),
      );
      expect(mockToastSuccess).toHaveBeenCalledWith(
        I18nKey.AUTOMATION_SETUP$CREATED,
      );
    });

    afterEach(() => {
      permissionMocks.canManage = undefined;
    });

    const settled = (queryClient: QueryClient) =>
      waitFor(() => expect(queryClient.isFetching()).toBe(0));

    it("does not offer the picker when editing an existing automation", async () => {
      // Arrange
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });

      // Act
      renderPanel(
        setupDraftFromAutomation(savedReviewer()),
        "conv-1",
        null,
        queryClient,
      );
      await settled(queryClient);

      // Assert
      expect(
        screen.queryByTestId("automation-setup-factory"),
      ).not.toBeInTheDocument();
    });

    it("does not offer the picker without manage_automations", async () => {
      // Arrange
      permissionMocks.canManage = false;
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });

      // Act
      renderPanel(undefined, "conv-1", null, queryClient);
      await settled(queryClient);

      // Assert
      expect(
        screen.queryByTestId("automation-setup-factory"),
      ).not.toBeInTheDocument();
    });

    it("does not offer the picker while Factories is off", async () => {
      // Arrange
      vi.spyOn(
        experimentalFeaturesService,
        "listExperimentalFeatures",
      ).mockResolvedValue([]);

      // Act
      renderPanel();
      await screen.findByTestId("automation-setup-create");

      // Assert
      expect(
        screen.queryByTestId("automation-setup-factory"),
      ).not.toBeInTheDocument();
    });

    it("sends no factory when the picker is hidden, even for a draft saved in one", async () => {
      // Arrange
      const user = userEvent.setup();
      vi.spyOn(
        experimentalFeaturesService,
        "listExperimentalFeatures",
      ).mockResolvedValue([]);
      const queryClient = new QueryClient({
        defaultOptions: { queries: { retry: false } },
      });
      renderPanel(
        {
          prompt: "Review every pull request",
          kind: "prompt",
          factoryId: "f-1",
        },
        "conv-1",
        null,
        queryClient,
      );
      await settled(queryClient);

      // Act
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
      );
      expect(
        vi.mocked(AutomationService.createAutomationDraft).mock.calls[0][0],
      ).not.toHaveProperty("factory_id");
      await waitFor(() =>
        expect(mockNavigate).toHaveBeenCalledWith("/automations/automation-1"),
      );
    });

    it("shows the service's factory error next to the picker", async () => {
      // Arrange
      const user = userEvent.setup();
      vi.mocked(AutomationService.supportsAutomationDrafts).mockReturnValue(
        true,
      );
      const rejected: AutomationDraftApiResponse = {
        id: "draft-1",
        endpoint: "/v1/preset/prompt",
        name: "Review Every Pull Request",
        draft: {} as never,
        validationErrors: [
          {
            field: "factory_id",
            code: "factory_not_found",
            message: "That factory no longer exists.",
          },
        ],
        dispatchable: false,
        sourceAutomationId: null,
        materializedAutomationId: null,
        lastTestRunId: null,
        createdAt: "2026-01-01T00:00:00.000Z",
        updatedAt: "2026-01-01T00:00:00.000Z",
      };
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue(
        rejected,
      );
      vi.mocked(AutomationService.updateServerDraft).mockResolvedValue(
        rejected,
      );
      renderPanel({
        prompt: "Review every pull request",
        kind: "prompt",
        factoryId: "f-1",
      });
      const picker = await screen.findByTestId("automation-setup-factory");

      // Act
      await user.click(screen.getByTestId("automation-setup-save-draft"));

      // Assert
      await waitFor(() =>
        expect(picker.closest("label")).toHaveTextContent(
          "That factory no longer exists.",
        ),
      );
    });

    it("disables the picker and shows Loading until the factory list arrives", async () => {
      // Arrange
      let resolveFactories: (value: {
        factories: ReturnType<typeof factory>[];
        total: number;
      }) => void = () => {};
      vi.mocked(AutomationService.listFactories).mockReturnValue(
        new Promise((resolve) => {
          resolveFactories = resolve;
        }),
      );
      renderPanel({
        prompt: "Review every pull request",
        kind: "prompt",
        factoryId: "f-1",
      });
      const picker = await screen.findByTestId("automation-setup-factory");

      // Assert
      expect(picker).toBeDisabled();
      expect(
        within(picker).getByRole("option", { name: I18nKey.HOME$LOADING }),
      ).toBeInTheDocument();

      // Act
      resolveFactories({
        factories: [factory("f-1", "Core SDLC")],
        total: 1,
      });

      // Assert
      await waitFor(() => expect(picker).toBeEnabled());
      expect(
        within(picker).getByRole("option", { name: "Core SDLC" }),
      ).toBeInTheDocument();
    });

    it("labels a factory that no longer exists instead of showing its id", async () => {
      // Arrange
      renderPanel({
        prompt: "Review every pull request",
        kind: "prompt",
        factoryId: "f-gone",
      });
      const picker = await screen.findByTestId("automation-setup-factory");

      // Assert
      await waitFor(() => expect(picker).toBeEnabled());
      expect(
        within(picker).getByRole("option", {
          name: I18nKey.AUTOMATION_SETUP$FACTORY_UNKNOWN,
        }),
      ).toBeInTheDocument();
      expect(
        within(picker).queryByRole("option", { name: "f-gone" }),
      ).not.toBeInTheDocument();
    });
  });

  it("does not offer the run-as picker when editing an existing automation", () => {
    serviceAccountMocks.enabled = true;
    renderPanel(setupDraftFromAutomation(savedReviewer()));

    expect(
      screen.queryByTestId("automation-setup-run-as"),
    ).not.toBeInTheDocument();
  });

  describe("visibility", () => {
    const teamBackend: Backend = {
      id: "cloud-1",
      name: "Enterprise",
      host: "https://app.example.test",
      apiKey: "bearer-token",
      kind: "cloud",
    };

    /**
     * Renders the panel for member `user-1` of the team org `org-1`, on an
     * automation service that stores a visibility.
     */
    function renderInTeamWorkspace(
      draft: AutomationSetupDraft = {
        prompt: "Review every pull request",
        kind: "prompt",
      },
    ) {
      setRegisteredBackends([teamBackend]);
      setActiveSelection({ backendId: teamBackend.id, orgId: "org-1" });
      server.use(
        http.get(`${teamBackend.host}/api/organizations/org-1/me`, () =>
          HttpResponse.json({
            org_id: "org-1",
            user_id: "user-1",
            role: "member",
            permissions: ["view_automations"],
          }),
        ),
      );
      vi.mocked(useDeploymentCapabilities).mockReturnValue({
        data: { features: ["automationVisibility"] },
        isLoading: false,
      } as never);
      const navigation: NavigationContextValue = {
        currentPath: "/conversations/conv-1",
        conversationId: "conv-1",
        isNavigating: false,
        navigate: mockNavigate,
      };

      return render(
        <QueryClientProvider
          client={
            new QueryClient({ defaultOptions: { queries: { retry: false } } })
          }
        >
          <ActiveBackendProvider>
            <NavigationProvider value={navigation}>
              <AutomationSetupPanel
                draft={draft}
                conversationId="conv-1"
                conversationTags={null}
              />
            </NavigationProvider>
          </ActiveBackendProvider>
        </QueryClientProvider>,
      );
    }

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("creates a private automation when Private is chosen", async () => {
      // Arrange
      vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
        id: "automation-1",
      });
      const user = userEvent.setup();
      renderInTeamWorkspace();

      // Act
      await user.selectOptions(
        await screen.findByTestId("automation-setup-visibility"),
        "private",
      );
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
          expect.objectContaining({ visibility: "private" }),
          expect.anything(),
        ),
      );
    });

    it("offers no visibility for an automation that runs as a service account", async () => {
      // Arrange
      serviceAccountMocks.enabled = true;
      const user = userEvent.setup();
      renderInTeamWorkspace();
      await screen.findByTestId("automation-setup-visibility");

      // Act
      await user.selectOptions(
        screen.getByTestId("automation-setup-run-as"),
        "sa-1",
      );

      // Assert
      expect(
        screen.queryByTestId("automation-setup-visibility"),
      ).not.toBeInTheDocument();
    });

    it("keeps a private automation private when it is saved", async () => {
      // Arrange
      const privateReviewer = savedReviewer({
        user_id: "user-1",
        run_as_kind: "user",
        visibility: "private",
      });
      vi.mocked(AutomationService.updateAutomation).mockResolvedValue(
        privateReviewer,
      );
      const user = userEvent.setup();
      renderInTeamWorkspace(setupDraftFromAutomation(privateReviewer));
      await screen.findByTestId("automation-setup-visibility");

      // Act
      await user.click(screen.getByTestId("automation-setup-save"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
          "auto-1",
          expect.objectContaining({ visibility: "private" }),
        ),
      );
    });
  });

  describe("All Hands Mode", () => {
    const teamBackend: Backend = {
      id: "cloud-1",
      name: "Enterprise",
      host: "https://app.example.test",
      apiKey: "bearer-token",
      kind: "cloud",
    };

    // Counts the reads of the org list, which holds the org's setting.
    const organizationsRead = vi.fn();

    /**
     * Renders the panel for an admin of the team org `org-1`, on an automation
     * service that stores All Hands Mode and can run as a service account.
     * `allHands` is what the Super Admin turned on for the instance and the
     * Org Admin for the org: both on unless a test says otherwise.
     */
    function renderForAdmin(
      draft: AutomationSetupDraft = {
        prompt: "Triage new issues",
        kind: "prompt",
      },
      allHands: { instance?: boolean; organization?: boolean } = {},
    ) {
      serviceAccountMocks.enabled = true;
      mockInstanceConfig.mockReturnValue({
        data: { isAllHandsModeEnabled: allHands.instance ?? true },
      });
      setRegisteredBackends([teamBackend]);
      setActiveSelection({ backendId: teamBackend.id, orgId: "org-1" });
      server.use(
        http.get(`${teamBackend.host}/api/organizations/org-1/me`, () =>
          HttpResponse.json({
            org_id: "org-1",
            user_id: "user-1",
            role: "admin",
            permissions: ["view_automations", "manage_automations"],
          }),
        ),
        http.get(`${teamBackend.host}/api/organizations`, () => {
          organizationsRead();
          return HttpResponse.json({
            items: [
              {
                id: "org-1",
                name: "Acme",
                enable_all_hands_mode: allHands.organization ?? true,
              },
            ],
            current_org_id: "org-1",
          });
        }),
      );
      vi.mocked(useDeploymentCapabilities).mockReturnValue({
        data: { features: ["allHandsMode"] },
        isLoading: false,
      } as never);
      const navigation: NavigationContextValue = {
        currentPath: "/conversations/conv-1",
        conversationId: "conv-1",
        isNavigating: false,
        navigate: mockNavigate,
      };

      return render(
        <QueryClientProvider
          client={
            new QueryClient({ defaultOptions: { queries: { retry: false } } })
          }
        >
          <ActiveBackendProvider>
            <NavigationProvider value={navigation}>
              <AutomationSetupPanel
                draft={draft}
                conversationId="conv-1"
                conversationTags={null}
              />
            </NavigationProvider>
          </ActiveBackendProvider>
        </QueryClientProvider>,
      );
    }

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("creates a service account automation with All Hands Mode on", async () => {
      // Arrange
      vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
        id: "automation-1",
      });
      const user = userEvent.setup();
      renderForAdmin();
      await user.selectOptions(
        await screen.findByTestId("automation-setup-run-as"),
        "sa-1",
      );

      // Act
      await user.click(
        await screen.findByTestId("automation-setup-all-hands-mode"),
      );
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
          expect.objectContaining({
            run_as_user_id: "sa-1",
            all_hands_mode: true,
          }),
          expect.anything(),
        ),
      );
    });

    it("offers no All Hands Mode for an automation that runs as the caller", async () => {
      // Arrange
      renderForAdmin();

      // Act
      const runAs = await screen.findByTestId("automation-setup-run-as");

      // Assert
      expect(runAs).toHaveValue("");
      expect(
        screen.queryByTestId("automation-setup-all-hands-mode"),
      ).not.toBeInTheDocument();
    });

    it("offers no All Hands Mode while the organization has it off", async () => {
      // Arrange
      const user = userEvent.setup();
      renderForAdmin(undefined, { organization: false });

      // Act
      await user.selectOptions(
        await screen.findByTestId("automation-setup-run-as"),
        "sa-1",
      );
      await waitFor(() => expect(organizationsRead).toHaveBeenCalled());

      // Assert
      expect(
        screen.queryByTestId("automation-setup-all-hands-mode"),
      ).not.toBeInTheDocument();
    });

    it("offers no All Hands Mode while the Super Admin has it off for the instance", async () => {
      // Arrange
      const user = userEvent.setup();
      renderForAdmin(undefined, { instance: false });

      // Act
      await user.selectOptions(
        await screen.findByTestId("automation-setup-run-as"),
        "sa-1",
      );

      // Assert
      expect(
        screen.queryByTestId("automation-setup-all-hands-mode"),
      ).not.toBeInTheDocument();
    });

    it("saves All Hands Mode turned on for an existing service account automation", async () => {
      // Arrange
      const serviceRun = savedReviewer({
        user_id: "sa-1",
        run_as_kind: "service",
        all_hands_mode: false,
      });
      vi.mocked(AutomationService.updateAutomation).mockResolvedValue(
        serviceRun,
      );
      const user = userEvent.setup();
      renderForAdmin(setupDraftFromAutomation(serviceRun));

      // Act
      await user.click(
        await screen.findByTestId("automation-setup-all-hands-mode"),
      );
      await user.click(screen.getByTestId("automation-setup-save"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
          "auto-1",
          expect.objectContaining({ all_hands_mode: true }),
        ),
      );
    });
  });

  it("hides the event filter until Add Event Filter is clicked", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
    expect(
      screen.queryByTestId("automation-setup-event-filter"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-add-event-filter"),
    ).toHaveTextContent("AUTOMATION_SETUP$ADD_FILTER");

    await user.click(screen.getByTestId("automation-setup-add-event-filter"));
    expect(
      screen.getByTestId("automation-setup-event-filter"),
    ).toBeInTheDocument();

    await user.click(
      screen.getByTestId("automation-setup-event-filter-remove"),
    );
    expect(
      screen.queryByTestId("automation-setup-event-filter"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-add-event-filter"),
    ).toBeInTheDocument();
  });

  it("asks the agent to fill the event trigger", async () => {
    const user = userEvent.setup();
    const showAgent = vi.fn();
    window.addEventListener(AUTOMATION_SETUP_SHOW_AGENT_EVENT, showAgent);
    renderPanel();

    await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
    await user.click(screen.getByTestId("automation-setup-ask-agent"));

    expect(mockSendMessage).toHaveBeenCalledWith({
      action: "message",
      args: { content: "AUTOMATION_SETUP$ASK_AGENT_EVENT_PROMPT" },
    });
    expect(showAgent).toHaveBeenCalled();
    window.removeEventListener(AUTOMATION_SETUP_SHOW_AGENT_EVENT, showAgent);
  });

  it("starts the setup conversation from Ask Agent when the panel has none", async () => {
    const user = userEvent.setup();
    const onAskAgent = vi.fn();
    const showAgent = vi.fn();
    window.addEventListener(AUTOMATION_SETUP_SHOW_AGENT_EVENT, showAgent);

    renderPanel(
      { prompt: "Review every pull request", kind: "prompt" },
      PENDING_AUTOMATION_SETUP_ID,
      null,
      undefined,
      onAskAgent,
    );

    await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
    await user.click(screen.getByTestId("automation-setup-ask-agent"));

    expect(onAskAgent).toHaveBeenCalledWith(
      "AUTOMATION_SETUP$ASK_AGENT_EVENT_PROMPT",
    );
    // There is no conversation to send into yet.
    expect(mockSendMessage).not.toHaveBeenCalled();
    expect(showAgent).not.toHaveBeenCalled();
    window.removeEventListener(AUTOMATION_SETUP_SHOW_AGENT_EVENT, showAgent);
  });

  it("shows a spinner in the repository menu while the list loads", async () => {
    mockUseGitRepositories.mockReturnValue({
      data: { pages: [] },
      isError: false,
      isLoading: true,
      hasNextPage: false,
      isFetchingNextPage: false,
      fetchNextPage: vi.fn(),
      onLoadMore: vi.fn(),
    });
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));

    expect(
      screen.getByTestId("automation-setup-repository-loading"),
    ).toBeInTheDocument();
  });

  it("shows a settings secret tooltip when local repository token is missing", async () => {
    mockUseGitRepositories.mockReturnValue({
      data: {
        pages: [
          {
            items: [],
            missing_token: true,
            next_page_id: null,
          },
        ],
      },
      isError: false,
      isLoading: false,
      hasNextPage: false,
      isFetchingNextPage: false,
      fetchNextPage: vi.fn(),
      onLoadMore: vi.fn(),
    });
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-repository-add"));

    expect(
      await screen.findByTestId("automation-setup-repository-token-tooltip"),
    ).toHaveAccessibleName("AUTOMATION_SETUP$GITHUB_TOKEN_REQUIRED_TOOLTIP");
    expect(
      screen.getByTestId("automation-setup-repository-custom"),
    ).toBeInTheDocument();
  });

  it("removes one plugin row from the module", async () => {
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-add-plugin"));
    await user.click(screen.getByTestId("automation-setup-add-plugin"));
    expect(
      screen.getByTestId("automation-setup-plugin-source-1"),
    ).toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-plugin-remove-1"));

    expect(
      screen.queryByTestId("automation-setup-plugin-source-1"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-plugin-source"),
    ).toBeInTheDocument();
  });

  it("creates a draft with every plugin that has a source", async () => {
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-plugins",
    });

    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-add-plugin"));
    expect(screen.getByTestId("automation-setup-plugin-ref")).toHaveValue(
      "main",
    );
    expect(screen.getByTestId("automation-setup-plugin-remove")).toHaveClass(
      "size-6",
    );
    await user.type(
      screen.getByTestId("automation-setup-plugin-source"),
      "github:org/blockers-plugin",
    );
    await user.click(screen.getByTestId("automation-setup-add-plugin"));
    const pluginModule = screen.getByTestId("automation-setup-plugin-module");
    expect(pluginModule).toContainElement(
      screen.getByTestId("automation-setup-add-plugin"),
    );
    expect(pluginModule).toContainElement(
      screen.getByTestId("automation-setup-plugin-source-1"),
    );
    expect(
      within(pluginModule).getAllByText("AUTOMATION_SETUP$PLUGIN_SOURCE"),
    ).toHaveLength(1);
    expect(
      within(pluginModule).getAllByText("AUTOMATION_SETUP$PLUGIN_REF"),
    ).toHaveLength(1);
    expect(
      screen
        .getByTestId("automation-setup-plugin-ref")
        .compareDocumentPosition(
          screen.getByTestId("automation-setup-plugin-remove"),
        ) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(screen.getByTestId("automation-setup-plugin-ref-1")).toHaveValue(
      "main",
    );
    await user.type(
      screen.getByTestId("automation-setup-plugin-source-1"),
      "github:org/review-plugin",
    );

    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          plugins: [
            { source: "github:org/blockers-plugin", ref: "main" },
            { source: "github:org/review-plugin", ref: "main" },
          ],
        }),
        "plugin",
      ),
    );
  });

  it("creates custom bundle drafts with entrypoint, setup script path and model", async () => {
    vi.mocked(AutomationService.uploadAutomationTarball).mockResolvedValue(
      "oh-internal://uploads/custom-archive",
    );
    vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
      id: "automation-custom",
    });

    const user = userEvent.setup();
    renderPanel({
      prompt: "Run a custom security check",
      kind: "custom",
    });

    await user.click(
      screen.getByTestId("automation-setup-custom-details-toggle"),
    );
    await user.clear(screen.getByTestId("automation-setup-entrypoint"));
    await user.type(
      screen.getByTestId("automation-setup-entrypoint"),
      "python3 main.py --once",
    );
    await user.click(screen.getByTestId("automation-setup-model"));
    await user.click(screen.getByTestId("automation-setup-model-option-fast"));
    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(AutomationService.uploadAutomationTarball).toHaveBeenCalledWith(
        "Run A Custom Security",
        new Uint8Array([1, 2, 3]),
      ),
    );
    expect(packTarGzip).toHaveBeenCalledWith([
      expect.objectContaining({ name: "main.py", mode: 0o644 }),
      expect.objectContaining({ name: "setup.sh", mode: 0o755 }),
    ]);
    expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
      expect.objectContaining({
        tarball_path: "oh-internal://uploads/custom-archive",
        entrypoint: "python3 main.py --once",
        setup_script_path: "setup.sh",
        model: "fast",
      }),
      "custom",
    );
    expect(mockNavigate).toHaveBeenCalledWith("/automations/automation-custom");
  });

  describe("agent profile or LLM profile", () => {
    const withCapabilities = (features: string[]) =>
      vi.mocked(useDeploymentCapabilities).mockReturnValue({
        data: {
          ready: true,
          features,
          triggerKinds: ["cron"],
          eventSources: [],
          eventTypes: [],
          triggers: {},
        },
        isLoading: false,
      } as never);

    beforeEach(() => {
      vi.mocked(AutomationService.uploadAutomationTarball).mockResolvedValue(
        "oh-internal://uploads/custom-archive",
      );
      vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
        id: "automation-custom",
      });
    });

    it("hides profile selection when the backend disables it despite automation support", () => {
      const cloudBackend: Backend = {
        id: "cloud-1",
        name: "Enterprise",
        host: "https://app.example.test",
        apiKey: "bearer-token",
        kind: "cloud",
      };
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      withCapabilities(["agentProfiles", "presetAgentProfiles"]);
      mockInstanceConfig.mockReturnValue({
        data: {
          deploymentMode: "self_hosted",
          isAgentProfilesEnabled: false,
        },
      });

      const navigation: NavigationContextValue = {
        currentPath: "/conversations/conv-1",
        conversationId: "conv-1",
        isNavigating: false,
        navigate: mockNavigate,
      };
      render(
        <QueryClientProvider
          client={
            new QueryClient({ defaultOptions: { queries: { retry: false } } })
          }
        >
          <ActiveBackendProvider>
            <NavigationProvider value={navigation}>
              <AutomationSetupPanel
                draft={{
                  prompt: "Run a custom security check",
                  kind: "custom",
                }}
                conversationId="conv-1"
                conversationTags={null}
              />
            </NavigationProvider>
          </ActiveBackendProvider>
        </QueryClientProvider>,
      );

      expect(
        screen.queryByTestId("automation-setup-agent-profile"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("automation-setup-model")).toBeInTheDocument();
    });

    it("locks the LLM profile to the agent profile's and sends only the agent profile", async () => {
      withCapabilities(["agentProfiles"]);
      const user = userEvent.setup();
      renderPanel({ prompt: "Run a custom security check", kind: "custom" });

      await user.click(screen.getByTestId("automation-setup-agent-profile"));
      await user.click(
        screen.getByTestId(
          "automation-setup-agent-profile-option-agent-reviewer",
        ),
      );

      const modelPill = screen.getByTestId("automation-setup-model");
      expect(modelPill).toHaveTextContent("fast");
      expect(modelPill).toHaveAttribute("aria-disabled", "true");
      await user.click(modelPill);
      expect(
        screen.queryByTestId("automation-setup-model-popover"),
      ).not.toBeInTheDocument();
      expect(
        screen.getByTestId("automation-setup-model-lock"),
      ).toHaveAccessibleName("AUTOMATION_SETUP$LLM_PROFILE_SET_BY_AGENT");

      await user.click(screen.getByTestId("automation-setup-create"));
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
      );
      const [body] = vi.mocked(AutomationService.createAutomationDraft).mock
        .calls[0];
      expect(body).toMatchObject({ agent_profile_id: "agent-reviewer" });
      expect(body).not.toHaveProperty("model");
    });

    it("hands the LLM profile back when the agent profile is set to None", async () => {
      withCapabilities(["agentProfiles"]);
      const user = userEvent.setup();
      renderPanel({ prompt: "Run a custom security check", kind: "custom" });

      await user.click(screen.getByTestId("automation-setup-agent-profile"));
      await user.click(
        screen.getByTestId(
          "automation-setup-agent-profile-option-agent-reviewer",
        ),
      );
      await user.click(screen.getByTestId("automation-setup-agent-profile"));
      await user.click(
        screen.getByTestId("automation-setup-agent-profile-option-none"),
      );
      await user.click(screen.getByTestId("automation-setup-model"));
      await user.click(
        screen.getByTestId("automation-setup-model-option-fast"),
      );
      await user.click(screen.getByTestId("automation-setup-create"));

      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
      );
      const [body] = vi.mocked(AutomationService.createAutomationDraft).mock
        .calls[0];
      expect(body).toMatchObject({ model: "fast" });
      expect(body).not.toHaveProperty("agent_profile_id");
    });

    it("clears a saved model when an edit moves the automation onto an agent profile", async () => {
      withCapabilities(["agentProfiles"]);
      vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
        id: "auto-1",
      } as never);
      const user = userEvent.setup();
      renderPanel({
        prompt: "",
        kind: "custom",
        editingAutomationId: "auto-1",
        form: { kind: "custom", name: "Nightly check", model: "fast" },
      });

      await user.click(screen.getByTestId("automation-setup-agent-profile"));
      await user.click(
        screen.getByTestId(
          "automation-setup-agent-profile-option-agent-reviewer",
        ),
      );
      await user.click(screen.getByTestId("automation-setup-save"));

      await waitFor(() =>
        expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
          "auto-1",
          expect.objectContaining({
            model: null,
            agent_profile_id: "agent-reviewer",
          }),
        ),
      );
    });

    it("runs a prompt preset from the chosen agent profile", async () => {
      withCapabilities(["agentProfiles", "presetAgentProfiles"]);
      const user = userEvent.setup();
      renderPanel({ prompt: "Review every pull request", kind: "prompt" });

      await user.click(screen.getByTestId("automation-setup-agent-profile"));
      await user.click(
        screen.getByTestId(
          "automation-setup-agent-profile-option-agent-reviewer",
        ),
      );
      const modelPill = screen.getByTestId("automation-setup-model");
      expect(modelPill).toHaveTextContent("fast");
      expect(modelPill).toHaveAttribute("aria-disabled", "true");

      await user.click(screen.getByTestId("automation-setup-create"));
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
      );
      const [body] = vi.mocked(AutomationService.createAutomationDraft).mock
        .calls[0];
      expect(body).toMatchObject({
        prompt: "Review every pull request",
        agent_profile_id: "agent-reviewer",
      });
      expect(body).not.toHaveProperty("model");
    });

    it("shows that an ACP agent profile runs its own model, not an LLM profile", async () => {
      withCapabilities(["presetAgentProfiles"]);
      const user = userEvent.setup();
      renderPanel({ prompt: "Review every pull request", kind: "prompt" });

      await user.click(screen.getByTestId("automation-setup-agent-profile"));
      const option = screen.getByTestId(
        "automation-setup-agent-profile-option-agent-claude",
      );
      expect(option).toHaveTextContent("CONVERSATION$ACP_AGENT_GENERIC");
      await user.click(option);

      const modelPill = screen.getByTestId("automation-setup-model");
      expect(modelPill).toHaveAccessibleName("CONVERSATION$ACP_AGENT_GENERIC");
      expect(modelPill).toHaveAttribute("aria-disabled", "true");
    });

    it("moves an edited preset onto an agent profile", async () => {
      withCapabilities(["presetAgentProfiles"]);
      vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
        id: "auto-1",
      } as never);
      const user = userEvent.setup();
      renderPanel({
        prompt: "Review every pull request",
        kind: "prompt",
        editingAutomationId: "auto-1",
        form: {
          kind: "prompt",
          name: "Daily digest",
          prompt: "Review every pull request",
          model: "fast",
        },
      });

      await user.click(screen.getByTestId("automation-setup-agent-profile"));
      await user.click(
        screen.getByTestId(
          "automation-setup-agent-profile-option-agent-reviewer",
        ),
      );
      await user.click(screen.getByTestId("automation-setup-save"));

      await waitFor(() =>
        expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
          "auto-1",
          expect.objectContaining({
            prompt: "Review every pull request",
            model: null,
            agent_profile_id: "agent-reviewer",
          }),
        ),
      );
    });

    it("offers a preset only the LLM profile when the service runs only scripts from an agent profile", () => {
      withCapabilities(["agentProfiles"]);

      renderPanel({ prompt: "Review every pull request", kind: "prompt" });

      expect(
        screen.queryByTestId("automation-setup-agent-profile"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("automation-setup-model")).toBeInTheDocument();
    });

    it("offers only the LLM profile when the service cannot run scripts from an agent profile", () => {
      withCapabilities([]);

      renderPanel({ prompt: "Run a custom security check", kind: "custom" });

      expect(
        screen.queryByTestId("automation-setup-agent-profile"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("automation-setup-model")).toBeInTheDocument();
    });
  });

  describe("server-backed drafts (PR OpenHands/automation#417)", () => {
    const dispatchableDraft: AutomationDraftApiResponse = {
      id: "draft-1",
      endpoint: "/v1/preset/prompt",
      name: "Review Every Pull Request",
      draft: {} as never,
      validationErrors: null,
      dispatchable: true,
      sourceAutomationId: null,
      materializedAutomationId: null,
      lastTestRunId: null,
      createdAt: "2026-01-01T00:00:00.000Z",
      updatedAt: "2026-01-01T00:00:00.000Z",
    };

    const echoSavedDraft = (
      request: {
        endpoint?: AutomationDraftApiResponse["endpoint"];
        name?: string | null;
        draft?: AutomationDraftApiResponse["draft"];
      },
      overrides: Partial<AutomationDraftApiResponse> = {},
    ): AutomationDraftApiResponse => ({
      ...dispatchableDraft,
      endpoint: request.endpoint ?? dispatchableDraft.endpoint,
      name: request.name ?? null,
      draft: request.draft ?? dispatchableDraft.draft,
      ...overrides,
    });

    const mockSavedDraftEcho = (
      overrides: Partial<AutomationDraftApiResponse> = {},
    ) => {
      vi.mocked(AutomationService.createServerDraft).mockImplementation(
        async (request) => echoSavedDraft(request, overrides),
      );
      vi.mocked(AutomationService.updateServerDraft).mockImplementation(
        async (_id, request) => echoSavedDraft(request, overrides),
      );
    };

    const saveDraftAndWaitForTest = async (
      user: ReturnType<typeof userEvent.setup>,
    ) => {
      await user.click(screen.getByTestId("automation-setup-save-draft"));
      await waitFor(() =>
        expect(screen.getByTestId("automation-setup-test")).toBeEnabled(),
      );
    };

    beforeEach(() => {
      vi.mocked(AutomationService.supportsAutomationDrafts).mockReturnValue(
        true,
      );
      vi.mocked(useDeploymentCapabilities).mockReturnValue({
        data: {
          ready: true,
          features: ["automationDrafts"],
          triggerKinds: ["cron", "event"],
          eventSources: [],
          eventTypes: [],
          triggers: {},
        },
        isLoading: false,
      } as never);
    });

    it("tags the conversation as automation setup mode when opened", async () => {
      renderPanel();

      await waitFor(() =>
        expect(
          AgentServerConversationService.replaceConversationTags,
        ).toHaveBeenCalledWith(
          "conv-1",
          null,
          expect.objectContaining({ automationsetup: "draft" }),
        ),
      );
    });

    it("does not overwrite tags before conversation tags have loaded", async () => {
      const value: NavigationContextValue = {
        currentPath: "/conversations/conv-1",
        conversationId: "conv-1",
        isNavigating: false,
        navigate: mockNavigate,
      };
      const queryClient = new QueryClient({
        defaultOptions: {
          queries: { retry: false },
          mutations: { retry: false },
        },
      });

      render(
        <QueryClientProvider client={queryClient}>
          <NavigationProvider value={value}>
            <AutomationSetupPanel
              draft={{ prompt: "Edit automation", kind: "prompt" }}
              conversationId="conv-1"
            />
          </NavigationProvider>
        </QueryClientProvider>,
      );

      await act(async () => {
        await Promise.resolve();
      });

      expect(
        AgentServerConversationService.replaceConversationTags,
      ).not.toHaveBeenCalled();
    });

    it("omits an empty prompt when saving a partial prompt draft", async () => {
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue({
        ...dispatchableDraft,
        draft: { name: "New Automation" } as never,
        validationErrors: null,
      });

      const user = userEvent.setup();

      renderPanel({ prompt: "", kind: "prompt" });

      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(AutomationService.createServerDraft).toHaveBeenCalledWith(
          expect.objectContaining({
            endpoint: "/v1/preset/prompt",
            draft: expect.not.objectContaining({ prompt: expect.any(String) }),
          }),
        ),
      );
    });

    it("creates a server draft on Save draft and updates it on the next save", async () => {
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue({
        ...dispatchableDraft,
        validationErrors: null,
      });
      vi.mocked(AutomationService.updateServerDraft).mockResolvedValue({
        ...dispatchableDraft,
        updatedAt: "2026-01-01T00:00:01.000Z",
      });

      const user = userEvent.setup();
      renderPanel();

      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(AutomationService.createServerDraft).toHaveBeenCalledWith(
          expect.objectContaining({
            endpoint: "/v1/preset/prompt",
            draft: expect.objectContaining({
              prompt: "Review every pull request",
            }),
          }),
        ),
      );
      expect(mockToastSuccess).toHaveBeenCalledWith(
        "AUTOMATION_SETUP$DRAFT_SAVED",
      );
      expect(
        screen.queryByTestId("automation-setup-status"),
      ).not.toBeInTheDocument();
      expect(
        screen.getByTestId("automation-setup-draft-details"),
      ).toBeInTheDocument();
      expect(
        screen.getByTestId("automation-setup-draft-validity"),
      ).toHaveTextContent("AUTOMATION_SETUP$READY_TO_TEST");

      // Second save reuses the persisted id rather than creating again.
      await user.click(screen.getByTestId("automation-setup-save-draft"));
      await waitFor(() =>
        expect(AutomationService.updateServerDraft).toHaveBeenCalledWith(
          "draft-1",
          expect.objectContaining({ endpoint: "/v1/preset/prompt" }),
        ),
      );
      expect(AutomationService.createServerDraft).toHaveBeenCalledTimes(1);
    });

    it("uploads fresh custom bundles and keeps the saved draft clean", async () => {
      vi.mocked(AutomationService.uploadAutomationTarball)
        .mockResolvedValueOnce("oh-internal://uploads/custom-draft-1")
        .mockResolvedValueOnce("oh-internal://uploads/custom-draft-2");
      mockSavedDraftEcho({ validationErrors: null });

      const user = userEvent.setup();
      renderPanel({
        prompt: "Run generated Python",
        kind: "custom",
      });

      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(AutomationService.createServerDraft).toHaveBeenCalledWith(
          expect.objectContaining({
            endpoint: "/v1",
            draft: expect.objectContaining({
              tarball_path: "oh-internal://uploads/custom-draft-1",
              entrypoint: "python3 main.py",
              setup_script_path: "setup.sh",
            }),
          }),
        ),
      );
      await waitFor(() =>
        expect(
          screen.getByTestId("automation-setup-save-state"),
        ).toHaveTextContent("AUTOMATION_SETUP$SAVED_JUST_NOW"),
      );
      expect(
        screen.getByTestId("automation-setup-save-state"),
      ).not.toHaveTextContent("AUTOMATION_SETUP$UNSAVED_CHANGES");
      expect(AutomationService.uploadAutomationTarball).toHaveBeenCalledTimes(
        1,
      );
      expect(packTarGzip).toHaveBeenCalledWith([
        expect.objectContaining({ name: "main.py", mode: 0o644 }),
        expect.objectContaining({ name: "setup.sh", mode: 0o755 }),
      ]);

      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(AutomationService.updateServerDraft).toHaveBeenCalledWith(
          "draft-1",
          expect.objectContaining({
            draft: expect.objectContaining({
              tarball_path: "oh-internal://uploads/custom-draft-2",
            }),
          }),
        ),
      );
      expect(AutomationService.uploadAutomationTarball).toHaveBeenCalledTimes(
        2,
      );
    });

    it("opens test runs from the draft status and returns to the form", async () => {
      mockSavedDraftEcho({ validationErrors: null });
      vi.mocked(AutomationService.getServerDraft).mockResolvedValue(
        dispatchableDraft,
      );

      const user = userEvent.setup();
      renderPanel();

      expect(screen.getByTestId("automation-setup-test")).toBeDisabled();

      await saveDraftAndWaitForTest(user);
      expect(
        screen.getByTestId("automation-setup-draft-details"),
      ).toBeInTheDocument();
      expect(screen.getByTestId("automation-setup-draft-test")).toBeEnabled();

      await user.click(screen.getByTestId("automation-setup-view-test-runs"));

      expect(
        screen.getByTestId("automation-setup-draft-runs-page"),
      ).toBeInTheDocument();
      expect(
        screen.getByTestId("automation-setup-draft-runs-empty"),
      ).toHaveTextContent("AUTOMATIONS$DETAIL$NO_RUNS");
      expect(screen.getByTestId("automation-setup-form")).toHaveClass("hidden");

      await user.click(screen.getByTestId("automation-setup-draft-runs-back"));

      expect(screen.getByTestId("automation-setup-form")).not.toHaveClass(
        "hidden",
      );
      expect(
        screen.queryByTestId("automation-setup-draft-runs-page"),
      ).not.toBeInTheDocument();
    });

    const pending: AutomationRun = {
      id: "new-run",
      status: AutomationRunStatus.PENDING,
      conversation_id: null,
      bash_command_id: null,
      error_detail: null,
      started_at: "2026-01-01T00:00:00.000Z",
      completed_at: null,
    };

    it("loads terminal history once without a new dispatch", async () => {
      mockSavedDraftEcho({ materializedAutomationId: "automation-1" });
      const list = vi
        .mocked(AutomationService.listAutomationRuns)
        .mockResolvedValueOnce({
          runs: [
            {
              ...pending,
              id: "cancelled",
              status: AutomationRunStatus.CANCELLED,
            },
            { ...pending, id: "skipped", status: AutomationRunStatus.SKIPPED },
          ],
          total: 2,
        });
      renderPanel();
      vi.useFakeTimers();
      await act(async () => {
        fireEvent.click(screen.getByTestId("automation-setup-save-draft"));
      });
      fireEvent.click(screen.getByTestId("automation-setup-view-test-runs"));

      const rows = screen.getAllByTestId("automation-setup-draft-run");
      expect(rows[0]).toHaveTextContent("AUTOMATIONS$DETAIL$CANCELLED");
      expect(rows[1]).toHaveTextContent("AUTOMATIONS$DETAIL$SKIPPED");
      await act(() => vi.advanceTimersByTimeAsync(6000));
      expect(list).toHaveBeenCalledTimes(1);
      expect(AutomationService.dispatchServerDraft).not.toHaveBeenCalled();
    });

    it("refreshes the dispatched run despite delayed history and stops at completion", async () => {
      mockSavedDraftEcho({ materializedAutomationId: "automation-1" });
      const finished = { ...pending, status: AutomationRunStatus.COMPLETED };
      vi.mocked(AutomationService.dispatchServerDraft).mockResolvedValueOnce(
        pending,
      );
      let resolveHistory!: (response: AutomationRunsResponse) => void;
      const history = new Promise<AutomationRunsResponse>((resolve) => {
        resolveHistory = resolve;
      });
      const list = vi
        .mocked(AutomationService.listAutomationRuns)
        .mockReturnValueOnce(history)
        .mockResolvedValueOnce({
          runs: [{ ...pending, status: AutomationRunStatus.RUNNING }],
          total: 1,
        })
        .mockResolvedValueOnce({ runs: [finished], total: 1 });
      const user = userEvent.setup();
      renderPanel();
      await saveDraftAndWaitForTest(user);
      expect(list).toHaveBeenCalledTimes(1);

      vi.useFakeTimers();
      await act(async () => {
        fireEvent.click(screen.getByTestId("automation-setup-test"));
      });
      await act(async () => {
        resolveHistory({ runs: [{ ...finished, id: "older-run" }], total: 1 });
      });
      const row = () => screen.getByTestId("automation-setup-draft-run");
      expect(row()).toHaveTextContent("AUTOMATIONS$DETAIL$PENDING");
      await act(() => vi.advanceTimersByTimeAsync(3000));
      expect(row()).toHaveTextContent("AUTOMATIONS$DETAIL$RUNNING");
      await act(() => vi.advanceTimersByTimeAsync(3000));
      expect(row()).toHaveTextContent("AUTOMATIONS$DETAIL$SUCCESSFUL");
      await act(() => vi.advanceTimersByTimeAsync(9000));
      expect(list).toHaveBeenCalledTimes(3);
      expect(AutomationService.dispatchServerDraft).toHaveBeenCalledTimes(1);
    });

    it("retries a transient history error and shows the draft run failure", async () => {
      const running = { ...pending, status: AutomationRunStatus.RUNNING };
      mockSavedDraftEcho({ materializedAutomationId: "automation-1" });
      const list = vi
        .mocked(AutomationService.listAutomationRuns)
        .mockResolvedValueOnce({ runs: [running], total: 1 })
        .mockRejectedValueOnce(new Error("temporary outage"))
        .mockResolvedValueOnce({
          runs: [
            {
              ...running,
              status: AutomationRunStatus.FAILED,
              error_detail: "Script failed",
            },
          ],
          total: 1,
        });
      renderPanel();
      vi.useFakeTimers();
      await act(async () => {
        fireEvent.click(screen.getByTestId("automation-setup-save-draft"));
      });
      fireEvent.click(screen.getByTestId("automation-setup-view-test-runs"));
      const row = () => screen.getByTestId("automation-setup-draft-run");
      expect(row()).toHaveTextContent("AUTOMATIONS$DETAIL$RUNNING");

      await act(() => vi.advanceTimersByTimeAsync(3000));
      expect(row()).toHaveTextContent("AUTOMATIONS$DETAIL$RUNNING");
      await act(() => vi.advanceTimersByTimeAsync(3000));
      expect(row()).toHaveTextContent("AUTOMATIONS$DETAIL$FAILED");
      await act(() => vi.advanceTimersByTimeAsync(6000));
      expect(list).toHaveBeenCalledTimes(3);
      expect(AutomationService.dispatchServerDraft).not.toHaveBeenCalled();
    });

    it("loads the new automation's history after a save replaces the old one", async () => {
      mockSavedDraftEcho({ materializedAutomationId: "automation-1" });
      vi.mocked(AutomationService.listAutomationRuns)
        .mockResolvedValueOnce({
          runs: [{ ...pending, status: AutomationRunStatus.COMPLETED }],
          total: 1,
        })
        .mockResolvedValueOnce({ runs: [], total: 0 });
      const user = userEvent.setup();
      renderPanel();
      await saveDraftAndWaitForTest(user);
      await user.click(screen.getByTestId("automation-setup-view-test-runs"));
      expect(
        screen.getByTestId("automation-setup-draft-run"),
      ).toHaveTextContent("AUTOMATIONS$DETAIL$SUCCESSFUL");

      await user.click(screen.getByTestId("automation-setup-draft-runs-back"));
      mockSavedDraftEcho({ materializedAutomationId: "automation-2" });
      await saveDraftAndWaitForTest(user);
      await user.click(screen.getByTestId("automation-setup-view-test-runs"));
      expect(AutomationService.listAutomationRuns).toHaveBeenLastCalledWith(
        "automation-2",
        { limit: 10, offset: 0 },
      );
      expect(
        screen.getByTestId("automation-setup-draft-runs-empty"),
      ).toBeInTheDocument();
    });

    it("shows draft and test errors on the test runs page", async () => {
      const blockedDraft = {
        ...dispatchableDraft,
        dispatchable: false,
        validationErrors: [
          {
            field: null,
            code: "webhook",
            message: "No webhook is configured",
          },
        ],
      };
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue(
        blockedDraft,
      );
      vi.mocked(AutomationService.updateServerDraft).mockResolvedValue(
        blockedDraft,
      );

      const user = userEvent.setup();
      renderPanel();
      await user.click(screen.getByTestId("automation-setup-save-draft"));
      await screen.findByTestId("automation-setup-draft-details");
      await user.click(screen.getByTestId("automation-setup-view-test-runs"));

      expect(
        screen.getByTestId("automation-setup-draft-runs-error"),
      ).toHaveTextContent("No webhook is configured");

      const pageTest = screen
        .getAllByTestId("automation-setup-test")
        .find((button) =>
          screen
            .getByTestId("automation-setup-draft-runs-empty")
            .contains(button),
        );
      await user.click(pageTest!);

      await waitFor(() =>
        expect(
          screen.getAllByTestId("automation-setup-draft-runs-error"),
        ).toHaveLength(1),
      );
      expect(AutomationService.dispatchServerDraft).not.toHaveBeenCalled();
    });

    it("tags the conversation with the server draft id after saving", async () => {
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue(
        dispatchableDraft,
      );

      const user = userEvent.setup();
      renderPanel(undefined, "conv-1", { existing: "tag" });

      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(
          AgentServerConversationService.replaceConversationTags,
        ).toHaveBeenCalledWith(
          "conv-1",
          { existing: "tag", automationsetup: "draft" },
          expect.objectContaining({
            existing: "tag",
            automationsetup: "draft",
            automationdraftid: "draft-1",
          }),
        ),
      );
    });

    describe("on a Cloud backend", () => {
      const cloudBackend: Backend = {
        id: "cloud-1",
        name: "Enterprise",
        host: "https://app.example.test",
        apiKey: "bearer-token",
        kind: "cloud",
      };

      afterEach(() => {
        window.localStorage.clear();
        __resetActiveStoreForTests();
      });

      // OpenHands Enterprise and SaaS keep the tags on the app server, where the
      // local agent-server client threw "No backend is configured." after the
      // draft was saved.
      it("saves a draft and tags the conversation through the app server", async () => {
        // Arrange: the real conversation service, with the old and the new tag
        // method, so the panel cannot fall back to the local-only one.
        const { default: service } = await vi.importActual<{
          default: typeof AgentServerConversationService;
        }>("#/api/conversation-service/agent-server-conversation-service.api");
        vi.mocked(
          AgentServerConversationService.updateConversationTags,
        ).mockImplementation((...args) =>
          service.updateConversationTags(...args),
        );
        vi.mocked(
          AgentServerConversationService.replaceConversationTags,
        ).mockImplementation((...args) =>
          service.replaceConversationTags(...args),
        );
        setRegisteredBackends([cloudBackend]);
        setActiveSelection({ backendId: cloudBackend.id });
        const patches: unknown[] = [];
        server.use(
          http.patch(
            `${cloudBackend.host}/api/v1/app-conversations/conv-1`,
            async ({ request }) => {
              patches.push(await request.json());
              return HttpResponse.json({
                id: "conv-1",
                tags: {
                  agentprofileid: "profile-1",
                  automationsetup: "draft",
                  automationdraftid: "draft-1",
                },
              });
            },
          ),
        );
        vi.mocked(AutomationService.createServerDraft).mockResolvedValue(
          dispatchableDraft,
        );
        const user = userEvent.setup();
        renderPanel(undefined, "conv-1", {
          agentprofileid: "profile-1",
          automationsetup: "draft",
        });

        // Act
        await user.click(screen.getByTestId("automation-setup-save-draft"));

        // Assert: success, and only the changed key is patched (the app
        // server rejects its own keys such as agentprofileid).
        await waitFor(() =>
          expect(mockToastSuccess).toHaveBeenCalledWith(
            "AUTOMATION_SETUP$DRAFT_SAVED",
          ),
        );
        expect(displayErrorToast).not.toHaveBeenCalled();
        expect(patches).toEqual([{ tags: { automationdraftid: "draft-1" } }]);
      });
    });

    it("stores the server draft id in the pending setup session after saving", async () => {
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue(
        dispatchableDraft,
      );

      const user = userEvent.setup();
      renderPanel(undefined, PENDING_AUTOMATION_SETUP_ID, null);

      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID)).toEqual(
          expect.objectContaining({
            serverDraftId: "draft-1",
            form: expect.objectContaining({
              prompt: "Review every pull request",
            }),
          }),
        ),
      );
      expect(
        AgentServerConversationService.replaceConversationTags,
      ).not.toHaveBeenCalled();
    });

    it("shows a saved draft as saved after returning to the conversation", async () => {
      // The service may normalize the saved body, so the panel must not
      // compare the returned form with the server's copy.
      vi.mocked(AutomationService.createServerDraft).mockImplementation(
        async (request) =>
          echoSavedDraft(request, {
            validationErrors: null,
            draft: { ...request.draft, normalized: true } as never,
          }),
      );
      const conversationId = "conv-saved-draft-clean-return";
      const user = userEvent.setup();
      const first = renderPanel(undefined, conversationId, null);
      await saveDraftAndWaitForTest(user);
      const savedRequest = vi.mocked(AutomationService.createServerDraft).mock
        .calls[0][0];

      first.unmount();
      vi.mocked(AutomationService.getServerDraft).mockResolvedValue(
        echoSavedDraft(savedRequest, {
          validationErrors: null,
          draft: { ...savedRequest.draft, normalized: true } as never,
        }),
      );
      renderPanel(
        getAutomationFormSession(conversationId) ?? undefined,
        conversationId,
        { automationdraftid: "draft-1" },
      );

      await waitFor(() =>
        expect(AutomationService.getServerDraft).toHaveBeenCalledWith(
          "draft-1",
        ),
      );
      await waitFor(() =>
        expect(screen.getByTestId("automation-setup-test")).toBeEnabled(),
      );
      expect(
        screen.getByTestId("automation-setup-save-state"),
      ).not.toHaveTextContent("AUTOMATION_SETUP$UNSAVED_CHANGES");
      clearAutomationFormSession(conversationId);
    });

    it("keeps unsaved agent edits over the saved draft after returning to the conversation", async () => {
      mockSavedDraftEcho({ validationErrors: null });
      const conversationId = "conv-saved-draft-return";
      const user = userEvent.setup();
      const first = renderPanel(undefined, conversationId, null);
      await user.click(screen.getByTestId("automation-setup-save-draft"));
      await waitFor(() =>
        expect(
          screen.getByTestId("automation-setup-save-state"),
        ).toHaveTextContent("AUTOMATION_SETUP$SAVED_JUST_NOW"),
      );
      const savedRequest = vi.mocked(AutomationService.createServerDraft).mock
        .calls[0][0];

      await act(async () => {
        handleAutomationFormUpdateAction(
          {
            kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
            fields: { prompt: "Review and label every pull request" },
          },
          conversationId,
          "agent-event-saved-return",
          new Date().toISOString(),
        );
      });
      await waitFor(
        () =>
          expect(screen.getByTestId("automation-setup-prompt")).toHaveValue(
            "Review and label every pull request",
          ),
        { timeout: 3000 },
      );

      first.unmount();
      vi.mocked(AutomationService.getServerDraft).mockResolvedValue(
        echoSavedDraft(savedRequest),
      );
      renderPanel(
        getAutomationFormSession(conversationId) ?? undefined,
        conversationId,
        { automationdraftid: "draft-1" },
      );

      await waitFor(() =>
        expect(
          screen.getByTestId("automation-setup-save-state"),
        ).toHaveTextContent("AUTOMATION_SETUP$UNSAVED_CHANGES"),
      );
      expect(AutomationService.getServerDraft).toHaveBeenCalledWith("draft-1");
      expect(screen.getByTestId("automation-setup-prompt")).toHaveValue(
        "Review and label every pull request",
      );
      clearAutomationFormSession(conversationId);
    });

    describe("service account run-as", () => {
      beforeEach(() => {
        serviceAccountMocks.enabled = true;
        mockSavedDraftEcho({ validationErrors: null });
      });

      const runAsOf = (call: unknown[] | undefined) =>
        (call?.[0] as { draft: { run_as_user_id?: string } }).draft
          .run_as_user_id;

      it("keeps the run-as identity through save draft, reopen, save and create", async () => {
        const user = userEvent.setup();
        const first = renderPanel();
        await user.selectOptions(
          screen.getByTestId("automation-setup-run-as"),
          "sa-1",
        );
        await user.click(screen.getByTestId("automation-setup-save-draft"));
        await waitFor(() =>
          expect(AutomationService.createServerDraft).toHaveBeenCalled(),
        );
        const savedBody = vi.mocked(AutomationService.createServerDraft).mock
          .calls[0][0];
        expect(runAsOf([savedBody])).toBe("sa-1");
        first.unmount();

        // Reopen: the server returns the saved draft.
        vi.mocked(AutomationService.getServerDraft).mockResolvedValue(
          echoSavedDraft(savedBody),
        );
        renderPanel({ prompt: "", kind: "prompt" }, "conv-1", {
          automationdraftid: "draft-1",
        });

        await waitFor(() =>
          expect(screen.getByTestId("automation-setup-run-as")).toHaveValue(
            "sa-1",
          ),
        );
        await user.type(screen.getByTestId("automation-setup-name"), " v2");
        await user.click(screen.getByTestId("automation-setup-save-draft"));
        await waitFor(() =>
          expect(AutomationService.updateServerDraft).toHaveBeenCalled(),
        );
        expect(
          runAsOf(
            vi
              .mocked(AutomationService.updateServerDraft)
              .mock.calls[0].slice(1),
          ),
        ).toBe("sa-1");

        vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
          id: "automation-1",
        });
        await user.click(screen.getByTestId("automation-setup-create"));
        await waitFor(() =>
          expect(AutomationService.createAutomationDraft).toHaveBeenCalledWith(
            expect.objectContaining({ run_as_user_id: "sa-1" }),
            expect.anything(),
          ),
        );
      });

      it("marks the draft unsaved after a run-as-only change", async () => {
        const user = userEvent.setup();
        renderPanel();
        await user.click(screen.getByTestId("automation-setup-save-draft"));
        await waitFor(() =>
          expect(
            screen.getByTestId("automation-setup-save-state"),
          ).toHaveTextContent("AUTOMATION_SETUP$SAVED_JUST_NOW"),
        );

        await user.selectOptions(
          screen.getByTestId("automation-setup-run-as"),
          "sa-1",
        );

        expect(
          screen.getByTestId("automation-setup-save-state"),
        ).toHaveTextContent("AUTOMATION_SETUP$UNSAVED_CHANGES");
      });

      it("shows a resumed draft that runs as a service account as saved", async () => {
        vi.mocked(AutomationService.getServerDraft).mockResolvedValue({
          ...dispatchableDraft,
          name: "Saved Tagged Draft",
          draft: {
            prompt: "Use the persisted draft body",
            run_as_user_id: "sa-1",
          } as never,
        });

        renderPanel({ prompt: "", kind: "prompt" }, "conv-1", {
          automationdraftid: "draft-1",
        });

        await waitFor(() =>
          expect(screen.getByTestId("automation-setup-run-as")).toHaveValue(
            "sa-1",
          ),
        );
        await waitFor(() =>
          expect(
            screen.getByTestId("automation-setup-save-state"),
          ).toHaveTextContent("AUTOMATION_SETUP$SAVED_JUST_NOW"),
        );
      });

      it("keeps a resumed run-as identity that is no longer listed, shown by its id", async () => {
        vi.mocked(AutomationService.getServerDraft).mockResolvedValue({
          ...dispatchableDraft,
          name: "Saved Tagged Draft",
          draft: {
            prompt: "Use the persisted draft body",
            run_as_user_id: "sa-gone",
          } as never,
        });

        renderPanel({ prompt: "", kind: "prompt" }, "conv-1", {
          automationdraftid: "draft-1",
        });

        await waitFor(() =>
          expect(screen.getByTestId("automation-setup-run-as")).toHaveValue(
            "sa-gone",
          ),
        );
        expect(
          within(screen.getByTestId("automation-setup-run-as")).getByRole(
            "option",
            { name: "sa-gone" },
          ),
        ).toBeInTheDocument();
      });
    });

    it("hydrates a tagged server draft when the panel opens", async () => {
      vi.mocked(AutomationService.getServerDraft).mockResolvedValue({
        ...dispatchableDraft,
        name: "Saved Tagged Draft",
        draft: {
          prompt: "Use the persisted draft body",
          trigger: {
            type: "cron",
            schedule: "0 12 * * *",
            timezone: "UTC",
          },
        },
      });

      renderPanel({ prompt: "", kind: "prompt" }, "conv-1", {
        automationdraftid: "draft-1",
      });

      await waitFor(() =>
        expect(AutomationService.getServerDraft).toHaveBeenCalledWith(
          "draft-1",
        ),
      );
      expect(screen.getByTestId("automation-setup-name")).toHaveValue(
        "Saved Tagged Draft",
      );
      expect(screen.getByTestId("automation-setup-prompt")).toHaveValue(
        "Use the persisted draft body",
      );
      expect(
        screen.getByTestId("automation-setup-draft-details"),
      ).toBeInTheDocument();
      expect(getAutomationFormSession("conv-1")).toEqual(
        expect.objectContaining({
          serverDraftId: "draft-1",
          form: expect.objectContaining({
            prompt: "Use the persisted draft body",
          }),
        }),
      );
    });

    it("does not let the setup-mode tag write clobber a saved draft id", async () => {
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue(
        dispatchableDraft,
      );
      let resolveSetupTagWrite: (value: {
        tags: Record<string, string>;
      }) => void;
      const setupTagWrite = new Promise<{ tags: Record<string, string> }>(
        (resolve) => {
          resolveSetupTagWrite = resolve;
        },
      );
      vi.mocked(AgentServerConversationService.replaceConversationTags)
        .mockImplementationOnce(() => setupTagWrite as never)
        .mockImplementationOnce(
          async (_conversationId, _currentTags, tags) => ({ tags }) as never,
        );

      const user = userEvent.setup();
      renderPanel(undefined, "conv-1", { existing: "tag" });

      await waitFor(() =>
        expect(
          AgentServerConversationService.replaceConversationTags,
        ).toHaveBeenCalledTimes(1),
      );

      await user.click(screen.getByTestId("automation-setup-save-draft"));
      await waitFor(() =>
        expect(AutomationService.createServerDraft).toHaveBeenCalled(),
      );
      expect(
        AgentServerConversationService.replaceConversationTags,
      ).toHaveBeenCalledTimes(1);

      resolveSetupTagWrite!({
        tags: { existing: "tag", automationsetup: "draft" },
      });

      await waitFor(() =>
        expect(
          AgentServerConversationService.replaceConversationTags,
        ).toHaveBeenCalledTimes(2),
      );
      // The draft write starts from the tags the setup-mode write saved.
      expect(
        vi
          .mocked(AgentServerConversationService.replaceConversationTags)
          .mock.calls[1].slice(1),
      ).toEqual([
        { existing: "tag", automationsetup: "draft" },
        expect.objectContaining({
          existing: "tag",
          automationsetup: "draft",
          automationdraftid: "draft-1",
        }),
      ]);
    });

    it("shows a missing-draft message and creates a fresh draft after a tagged draft was deleted", async () => {
      vi.mocked(AutomationService.getServerDraft).mockRejectedValue({
        response: { status: 404 },
      });
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue({
        ...dispatchableDraft,
        id: "draft-2",
      });

      const user = userEvent.setup();
      renderPanel(
        { prompt: "Recreate the automation", kind: "prompt" },
        "conv-1",
        { automationdraftid: "draft-missing" },
      );

      await screen.findByTestId("automation-setup-draft-missing");
      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(AutomationService.createServerDraft).toHaveBeenCalled(),
      );
      expect(AutomationService.updateServerDraft).not.toHaveBeenCalledWith(
        "draft-missing",
        expect.anything(),
      );
      expect(
        AgentServerConversationService.replaceConversationTags,
      ).toHaveBeenCalledWith(
        "conv-1",
        expect.anything(),
        expect.objectContaining({ automationdraftid: "draft-2" }),
      );
    });

    it("persists then dispatches the draft on Test", async () => {
      mockSavedDraftEcho();
      vi.mocked(AutomationService.dispatchServerDraft).mockResolvedValue({
        id: "run-1",
        status: "PENDING" as never,
        conversation_id: "conv-run-1",
        bash_command_id: null,
        error_detail: null,
        started_at: "2026-01-01T00:00:00.000Z",
        completed_at: null,
      });

      const user = userEvent.setup();
      renderPanel();

      await saveDraftAndWaitForTest(user);
      await user.click(screen.getByTestId("automation-setup-test"));

      await waitFor(() =>
        expect(AutomationService.dispatchServerDraft).toHaveBeenCalledWith(
          "draft-1",
        ),
      );
      expect(AutomationService.validateDraft).not.toHaveBeenCalled();
      expect(mockToastSuccess).toHaveBeenCalledWith(
        "AUTOMATION_SETUP$TEST_DISPATCHED",
      );
      expect(
        screen.queryByTestId("automation-setup-status"),
      ).not.toBeInTheDocument();
      expect(mockNavigate).not.toHaveBeenCalledWith(
        "/conversations/conv-run-1",
      );
    });

    it("surfaces validation errors when the draft is not dispatchable", async () => {
      const blocked = (
        request: Parameters<typeof echoSavedDraft>[0],
      ): AutomationDraftApiResponse =>
        echoSavedDraft(request, {
          dispatchable: false,
          validationErrors: [
            {
              field: "trigger.schedule",
              code: "interval_too_short",
              message: "Minimum interval is 5 minutes.",
            },
          ],
        });
      vi.mocked(AutomationService.createServerDraft).mockImplementation(
        async (request) => blocked(request),
      );
      vi.mocked(AutomationService.updateServerDraft).mockImplementation(
        async (_id, request) => blocked(request),
      );

      const user = userEvent.setup();
      renderPanel();

      await saveDraftAndWaitForTest(user);
      const validity = screen.getByTestId("automation-setup-draft-validity");
      expect(validity.parentElement).toBe(
        screen.getByTestId("automation-setup-draft-details"),
      );
      expect(validity.previousElementSibling).toContainElement(
        screen.getByTestId("automation-setup-draft-test"),
      );
      await user.click(screen.getByTestId("automation-setup-test"));

      await waitFor(() =>
        expect(
          screen.getByTestId("automation-setup-draft-runs-error"),
        ).toHaveTextContent("Minimum interval is 5 minutes."),
      );
      expect(
        screen.queryByTestId("automation-setup-status"),
      ).not.toBeInTheDocument();
      expect(AutomationService.dispatchServerDraft).not.toHaveBeenCalled();
    });

    it("shows a public URL notice and collapses the test payload for event triggers", async () => {
      const user = userEvent.setup();
      renderPanel();

      expect(
        screen.queryByTestId("automation-setup-event-public-url-notice"),
      ).not.toBeInTheDocument();

      await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));

      expect(
        screen.getByTestId("automation-setup-event-public-url-notice"),
      ).toHaveTextContent("AUTOMATION_SETUP$EVENT_PUBLIC_URL_NOTICE");
      expect(
        screen.getByTestId("automation-setup-event-public-url-notice"),
      ).not.toHaveClass("bg-tertiary");
      expect(
        screen
          .getByTestId("automation-setup-event-source")
          .compareDocumentPosition(
            screen.getByTestId("automation-setup-event-public-url-notice"),
          ) & Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      expect(
        screen.queryByTestId("automation-setup-event-test-payload"),
      ).not.toBeInTheDocument();

      await user.click(
        screen.getByTestId("automation-setup-event-test-payload-toggle"),
      );
      expect(
        screen.getByTestId("automation-setup-event-test-payload"),
      ).toBeInTheDocument();

      await user.click(
        screen.getByTestId("automation-setup-event-test-payload-toggle"),
      );
      expect(
        screen.queryByTestId("automation-setup-event-test-payload"),
      ).not.toBeInTheDocument();
    });

    it("sends synthetic JSON payload when testing an event draft", async () => {
      mockSavedDraftEcho();
      vi.mocked(AutomationService.dispatchServerDraft).mockResolvedValue({
        id: "run-1",
        status: "PENDING" as never,
        conversation_id: "conv-run-1",
        bash_command_id: null,
        error_detail: null,
        started_at: "2026-01-01T00:00:00.000Z",
        completed_at: null,
        automation_id: "auto-draft-1",
      } as never);

      const user = userEvent.setup();
      renderPanel();

      await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
      await user.click(
        screen.getByTestId("automation-setup-event-test-payload-toggle"),
      );
      const payloadInput = await screen.findByTestId(
        "automation-setup-event-test-payload",
      );
      fireEvent.change(payloadInput, {
        target: {
          value: JSON.stringify({ type: "issue.created", action: "opened" }),
        },
      });
      await saveDraftAndWaitForTest(user);
      await user.click(screen.getByTestId("automation-setup-test"));

      await waitFor(() =>
        expect(AutomationService.dispatchServerDraft).toHaveBeenCalledWith(
          "draft-1",
          { eventPayload: { type: "issue.created", action: "opened" } },
        ),
      );
    });

    it("treats the service's built-in sources as known before capabilities answer", async () => {
      // The default capabilities mock returns no data, so the panel is on its
      // fallback source list.
      const user = userEvent.setup();
      renderPanel();

      await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
      await user.click(
        screen.getByTestId("automation-setup-event-source-toggle"),
      );
      await user.click(
        screen.getByTestId("automation-setup-event-source-custom"),
      );
      const sourceInput = screen.getByTestId("automation-setup-event-source");

      for (const builtin of [
        "jira_dc",
        "bitbucket_data_center",
        "azure_devops",
      ]) {
        fireEvent.change(sourceInput, { target: { value: builtin } });
        expect(
          screen.queryByTestId("automation-setup-custom-webhook-enabled"),
        ).not.toBeInTheDocument();
      }

      for (const external of ["linear", "slack"]) {
        fireEvent.change(sourceInput, { target: { value: external } });
        expect(
          screen.getByTestId("automation-setup-custom-webhook-enabled"),
        ).toBeChecked();
      }
    });

    it("registers a custom webhook source before testing an event draft", async () => {
      vi.mocked(useDeploymentCapabilities).mockReturnValue({
        data: {
          ready: true,
          features: ["automationDrafts", "webhookDelivery"],
          triggerKinds: ["cron", "event"],
          eventSources: ["github", "linear"],
          eventTypes: ["issues.*", "issue_comment.created"],
          triggers: {},
        },
        isLoading: false,
      } as never);
      vi.mocked(AutomationService.createCustomWebhook).mockResolvedValue({
        id: "webhook-1",
        org_id: "org-1",
        name: "Incident webhook",
        source: "incident-alerts",
        webhook_url:
          "https://app.all-hands.dev/v1/events/org-1/incident-alerts",
        event_key_expr: "event.type",
        signature_header: "X-Incident-Signature",
        signature_scheme: "hmac_sha256_hex",
        enabled: true,
        created_at: "2026-01-01T00:00:00.000Z",
        updated_at: "2026-01-01T00:00:00.000Z",
        webhook_secret: "generated-secret",
      });
      mockSavedDraftEcho();
      vi.mocked(AutomationService.dispatchServerDraft).mockResolvedValue({
        id: "run-1",
        status: "PENDING" as never,
        conversation_id: "conv-run-1",
        bash_command_id: null,
        error_detail: null,
        started_at: "2026-01-01T00:00:00.000Z",
        completed_at: null,
        automation_id: "auto-draft-1",
      } as never);

      const user = userEvent.setup();
      renderPanel();

      await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
      expect(
        screen.queryByTestId("automation-setup-custom-webhook-enabled"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("automation-setup-event-source")).toHaveValue(
        "GitHub",
      );
      await user.click(screen.getByTestId("automation-setup-event-source"));
      expect(
        screen.queryByTestId("automation-setup-event-source-menu"),
      ).not.toBeInTheDocument();
      await user.click(
        screen.getByTestId("automation-setup-event-source-toggle"),
      );
      expect(
        screen.getByTestId("automation-setup-event-source-option-linear"),
      ).toBeInTheDocument();
      const custom = screen.getByTestId("automation-setup-event-source-custom");
      expect(
        screen
          .getByTestId("automation-setup-event-source-option-github")
          .compareDocumentPosition(custom) & Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
      await user.click(custom);
      const sourceInput = screen.getByTestId("automation-setup-event-source");
      expect(sourceInput).toHaveValue("");
      expect(sourceInput).toHaveAttribute(
        "placeholder",
        "AUTOMATION_SETUP$EVENT_SOURCE_CUSTOM_PLACEHOLDER",
      );
      expect(sourceInput).toHaveFocus();
      fireEvent.change(sourceInput, {
        target: { value: "incident-alerts" },
      });
      expect(
        screen.getByTestId("automation-setup-custom-webhook-enabled"),
      ).toBeChecked();
      await user.click(
        screen.getByTestId("automation-setup-event-source-toggle"),
      );
      expect(
        screen.getByTestId("automation-setup-event-source-option-github"),
      ).toBeInTheDocument();
      await user.click(
        screen.getByTestId("automation-setup-event-source-toggle"),
      );
      await user.type(
        screen.getByTestId("automation-setup-custom-webhook-name"),
        "Incident webhook",
      );
      fireEvent.change(
        screen.getByTestId("automation-setup-custom-webhook-event-key-expr"),
        { target: { value: "event.type" } },
      );
      fireEvent.change(
        screen.getByTestId("automation-setup-custom-webhook-signature-header"),
        { target: { value: "X-Incident-Signature" } },
      );
      await user.type(
        screen.getByTestId("automation-setup-event-key"),
        "incident.created",
      );
      await user.click(
        screen.getByRole("option", { name: /incident.created/ }),
      );
      await saveDraftAndWaitForTest(user);
      await user.click(screen.getByTestId("automation-setup-test"));

      await waitFor(() =>
        expect(AutomationService.createCustomWebhook).toHaveBeenCalledWith({
          name: "Incident webhook",
          source: "incident-alerts",
          event_key_expr: "event.type",
          signature_header: "X-Incident-Signature",
          signature_scheme: "hmac_sha256_hex",
        }),
      );
      expect(AutomationService.createServerDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            trigger: expect.objectContaining({
              type: "event",
              source: "incident-alerts",
            }),
          }),
        }),
      );
    });

    it("offers each Data Center source's own event types and saves the picked one", async () => {
      vi.mocked(useDeploymentCapabilities).mockReturnValue({
        data: {
          ready: true,
          features: ["automationDrafts", "webhookDelivery"],
          triggerKinds: ["cron", "event"],
          eventSources: ["github", "jira_dc", "bitbucket_data_center"],
          eventTypes: ["issues.*", "issue_comment.*"],
          eventTypesBySource: {
            github: ["issues.*", "issue_comment.*"],
            jira_dc: ["comment_created", "jira:issue_created"],
            bitbucket_data_center: ["pr:comment:added", "pr:opened"],
          },
          triggers: {},
        },
        isLoading: false,
      } as never);
      mockSavedDraftEcho();
      const selectKey = async (
        user: ReturnType<typeof userEvent.setup>,
        key: string,
      ) => {
        const input = screen.getByTestId("automation-setup-event-key");
        await user.type(input, key);
        await user.click(
          screen.getByRole("option", {
            name: `${key}${key}`,
          }),
        );
        await user.keyboard("{Escape}");
      };
      const pickSource = async (
        user: ReturnType<typeof userEvent.setup>,
        source: string,
      ) => {
        await user.click(
          screen.getByTestId("automation-setup-event-source-toggle"),
        );
        await user.click(
          screen.getByTestId(`automation-setup-event-source-option-${source}`),
        );
      };

      const user = userEvent.setup();
      renderPanel();
      await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
      expect(screen.getByTestId("automation-event-picker")).toHaveTextContent(
        "issue_comment.created",
      );
      await pickSource(user, "jira_dc");
      expect(
        screen.queryByRole("button", { name: /REMOVE.*issue_comment.created/ }),
      ).not.toBeInTheDocument();
      await user.click(
        screen.getByTestId("automation-setup-event-test-payload-toggle"),
      );
      const sample = screen.getByTestId(
        "automation-setup-event-test-payload",
      ) as HTMLTextAreaElement;
      expect(JSON.parse(sample.value)).not.toHaveProperty("webhookEvent");
      await selectKey(user, "comment_created");
      expect(
        JSON.parse(
          (
            screen.getByTestId(
              "automation-setup-event-test-payload",
            ) as HTMLTextAreaElement
          ).value,
        ),
      ).toMatchObject({ webhookEvent: "comment_created" });

      await pickSource(user, "bitbucket_data_center");
      await user.click(
        screen.getByRole("button", { name: /REMOVE.*comment_created/ }),
      );
      await selectKey(user, "pr:opened");
      expect(
        JSON.parse(
          (
            screen.getByTestId(
              "automation-setup-event-test-payload",
            ) as HTMLTextAreaElement
          ).value,
        ),
      ).toMatchObject({ eventKey: "pr:opened" });
      await saveDraftAndWaitForTest(user);

      expect(AutomationService.createServerDraft).toHaveBeenCalledWith(
        expect.objectContaining({
          draft: expect.objectContaining({
            trigger: expect.objectContaining({
              type: "event",
              source: "bitbucket_data_center",
              on: "pr:opened",
            }),
          }),
        }),
      );
    });

    it("shows the API's reason and drops Ready to test when a draft save is refused", async () => {
      const user = userEvent.setup();
      renderPanel();
      mockSavedDraftEcho();
      await saveDraftAndWaitForTest(user);
      expect(
        screen.getByTestId("automation-setup-draft-validity"),
      ).toHaveTextContent("AUTOMATION_SETUP$READY_TO_TEST");

      vi.mocked(AutomationService.updateServerDraft).mockRejectedValue(
        new HttpError(422, "Unprocessable Entity", {
          detail: {
            message: "Draft body does not match endpoint schema",
            errors: [
              {
                field: "timeout",
                code: "value_error",
                message:
                  "Value error, timeout must not exceed 1800 seconds (30 minutes)",
              },
            ],
          },
        }),
      );
      await user.click(screen.getByTestId("automation-setup-save-draft"));

      await waitFor(() =>
        expect(displayErrorToast).toHaveBeenCalledWith(
          "Value error, timeout must not exceed 1800 seconds (30 minutes)",
        ),
      );
      expect(
        screen.queryByTestId("automation-setup-draft-validity"),
      ).not.toBeInTheDocument();
    });

    it("requires valid JSON before testing an event draft", async () => {
      const user = userEvent.setup();
      renderPanel();

      await user.click(screen.getByText("AUTOMATIONS$DETAIL$TRIGGER_EVENT"));
      await user.click(
        screen.getByTestId("automation-setup-event-test-payload-toggle"),
      );
      const payloadInput = await screen.findByTestId(
        "automation-setup-event-test-payload",
      );
      fireEvent.change(payloadInput, { target: { value: "not json" } });
      mockSavedDraftEcho();
      await saveDraftAndWaitForTest(user);
      await user.click(screen.getByTestId("automation-setup-test"));

      expect(displayErrorToast).toHaveBeenCalledWith(
        "AUTOMATION_SETUP$TEST_EVENT_PAYLOAD_INVALID",
      );
      expect(
        screen.queryByTestId("automation-setup-status"),
      ).not.toBeInTheDocument();
      expect(AutomationService.dispatchServerDraft).not.toHaveBeenCalled();
    });

    it("deletes the persisted draft after a successful create", async () => {
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue(
        dispatchableDraft,
      );
      vi.mocked(AutomationService.deleteServerDraft).mockResolvedValue();
      vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
        id: "automation-final",
      });

      const user = userEvent.setup();
      renderPanel();

      // Save first so a draft id exists, then finalize.
      await user.click(screen.getByTestId("automation-setup-save-draft"));
      await waitFor(() =>
        expect(AutomationService.createServerDraft).toHaveBeenCalled(),
      );

      await user.click(screen.getByTestId("automation-setup-create"));

      await waitFor(() =>
        expect(AutomationService.deleteServerDraft).toHaveBeenCalledWith(
          "draft-1",
        ),
      );
      expect(
        AgentServerConversationService.replaceConversationTags,
      ).toHaveBeenCalledWith(
        "conv-1",
        expect.objectContaining({ automationdraftid: "draft-1" }),
        expect.not.objectContaining({ automationdraftid: expect.any(String) }),
      );
      expect(mockNavigate).toHaveBeenCalledWith(
        "/automations/automation-final",
      );
    });
  });

  it("saves and tests an existing automation instead of drafting or creating one", async () => {
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
      id: "auto-1",
    } as never);
    vi.mocked(AutomationService.dispatchAutomation).mockResolvedValue({
      id: "run-9",
    } as never);

    const user = userEvent.setup();
    renderPanel({
      prompt: "Review every pull request",
      kind: "prompt",
      editingAutomationId: "auto-1",
      form: {
        kind: "prompt",
        name: "Daily digest",
        prompt: "Review every pull request",
      },
    });

    expect(
      screen.queryByTestId("automation-setup-save-draft"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-create"),
    ).not.toBeInTheDocument();
    expect(
      [
        ...(screen
          .getByTestId("automation-setup-test")
          .parentElement?.querySelectorAll("button") ?? []),
      ].map((button) => button.getAttribute("data-testid")),
    ).toEqual([
      "automation-setup-test",
      "automation-setup-save",
      "automation-setup-close",
    ]);
    expect(screen.getByTestId("automation-setup-save")).toHaveTextContent(
      "BUTTON$SAVE",
    );
    expect(screen.getByTestId("automation-setup-close")).toHaveTextContent(
      "BUTTON$CLOSE",
    );
    expect(screen.getByTestId("automation-setup-name")).toHaveValue(
      "Daily digest",
    );

    await user.click(screen.getByTestId("automation-setup-save"));
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
        "auto-1",
        expect.objectContaining({
          name: "Daily digest",
          prompt: "Review every pull request",
        }),
      ),
    );
    expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1);
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1],
    ).not.toEqual(
      expect.objectContaining({
        repository: expect.anything(),
        repos: expect.anything(),
        plugins: expect.anything(),
      }),
    );
    expect(AutomationService.createServerDraft).not.toHaveBeenCalled();
    expect(AutomationService.createAutomationDraft).not.toHaveBeenCalled();

    await user.click(screen.getByTestId("automation-setup-test"));
    await waitFor(() =>
      expect(AutomationService.dispatchAutomation).toHaveBeenCalledWith(
        "auto-1",
      ),
    );
    expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1);

    await user.click(screen.getByTestId("automation-setup-close"));
    expect(mockNavigate).toHaveBeenCalledWith("/automations/auto-1");
  });

  describe("existing automation request failures", () => {
    const editDraft: AutomationSetupDraft = {
      prompt: "Review every pull request",
      kind: "prompt",
      editingAutomationId: "auto-1",
      form: {
        kind: "prompt",
        name: "Daily digest",
        prompt: "Review every pull request",
      },
    };

    it.each([
      {
        action: "Save",
        button: "automation-setup-save",
        service: "updateAutomation",
        error: axiosResponseError(422, {
          detail: [
            {
              loc: ["body", "trigger", "schedule"],
              msg: "Value error, Invalid cron expression: not a cron",
              type: "value_error",
            },
          ],
        }),
        expected: "Value error, Invalid cron expression: not a cron",
      },
      {
        action: "Test",
        button: "automation-setup-test",
        service: "dispatchAutomation",
        error: axiosResponseError(404, { detail: "Automation not found" }),
        expected: "Automation not found",
      },
      {
        action: "Save (Cloud)",
        button: "automation-setup-save",
        service: "updateAutomation",
        error: new HttpError(
          404,
          "Not Found",
          { detail: "Automation not found" },
          `HTTP request failed (404 Not Found): {"detail":"Automation not found"}`,
        ),
        expected: "Automation not found",
      },
    ] as const)(
      "toasts the API's message when $action fails",
      async ({ button, service, error, expected }) => {
        vi.mocked(AutomationService[service]).mockRejectedValue(error);
        const user = userEvent.setup();
        renderPanel(editDraft);

        await user.click(screen.getByTestId(button));

        await waitFor(() =>
          expect(displayErrorToast).toHaveBeenCalledWith(expected),
        );
        expect(displayErrorToast).toHaveBeenCalledTimes(1);
      },
    );
  });

  it("toasts the API's message when creating an automation fails", async () => {
    vi.mocked(AutomationService.createAutomationDraft).mockRejectedValue(
      axiosResponseError(422, {
        detail: [
          {
            loc: ["body", "timeout"],
            msg: "Input should be less than or equal to 1800",
            type: "less_than_equal",
          },
        ],
      }),
    );
    const user = userEvent.setup();
    renderPanel();

    await user.click(screen.getByTestId("automation-setup-create"));

    await waitFor(() =>
      expect(displayErrorToast).toHaveBeenCalledWith(
        "Input should be less than or equal to 1800",
      ),
    );
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("lets the agent propose plugin config, validates JSON, and saves the same automation", async () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: { ready: true, features: ["pluginConfigUpdate"] },
      isLoading: false,
    } as never);
    const saved: Automation = {
      id: "plugin-reviewer",
      name: "Reviewer",
      enabled: false,
      prompt: null,
      created_at: "2026-01-01",
      updated_at: "2026-01-01",
      trigger: { type: "cron", schedule: "0 * * * *" },
      entrypoint: "python3 worker.py",
      tarball_path: "plugin-spec://runtime",
      plugin_spec: {
        plugin: { source: "github:acme/reviewer", ref: "pinned" },
        config: { repos: ["acme/app"], reviewer: "bot" },
      },
    };
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue(saved);
    initializeAutomationFormSession(
      "plugin-edit",
      setupDraftFromAutomation(saved),
    );
    const rendered = renderSessionBoundPanel("plugin-edit");
    const config = screen.getByTestId("automation-setup-plugin-config");
    expect(config).toHaveValue(
      JSON.stringify(saved.plugin_spec!.config, null, 2),
    );
    expect(
      screen.queryByTestId("automation-setup-kind-prompt"),
    ).not.toBeInTheDocument();
    const nextConfig = { repos: ["acme/app", "acme/docs"], reviewer: "bot" };
    act(() => {
      handleAutomationFormUpdateAction(
        {
          kind: AUTOMATION_FORM_UPDATE_ACTION_KIND,
          fields: { pluginConfig: JSON.stringify(nextConfig), kind: "prompt" },
        },
        "plugin-edit",
        "proposal",
      );
    });
    await waitFor(() => expect(config).toHaveValue(JSON.stringify(nextConfig)));
    expect(AutomationService.updateAutomation).not.toHaveBeenCalled();
    fireEvent.change(config, { target: { value: "[]" } });
    expect(screen.getByTestId("automation-setup-save")).toBeDisabled();
    fireEvent.change(config, { target: { value: JSON.stringify(nextConfig) } });
    await userEvent.click(screen.getByTestId("automation-setup-save"));
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
        "plugin-reviewer",
        {
          name: "Reviewer",
          trigger: expect.objectContaining({
            type: "cron",
            schedule: "0 * * * *",
          }),
          timeout: null,
          config: nextConfig,
        },
      ),
    );
    expect(getAutomationFormSession("plugin-edit")?.form?.pluginConfig).toBe(
      JSON.stringify(nextConfig),
    );
    rendered.unmount();
    clearAutomationFormSession("plugin-edit");
  });

  it("keeps plugin config read-only when the backend does not support updates", () => {
    renderPanel(
      setupDraftFromAutomation({
        id: "old-backend",
        name: "Reviewer",
        enabled: false,
        prompt: null,
        created_at: "2026-01-01",
        updated_at: "2026-01-01",
        trigger: { type: "cron", schedule: "0 * * * *" },
        entrypoint: "python3 worker.py",
        tarball_path: "plugin-spec://runtime",
        plugin_spec: { plugin: { source: "github:acme/reviewer" }, config: {} },
      }),
    );
    expect(
      screen.getByTestId("automation-setup-plugin-config"),
    ).toHaveAttribute("readonly");
    expect(screen.getByTestId("automation-setup-save")).toBeDisabled();
  });

  it("preserves multi-event trigger keys when saving an existing automation", async () => {
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
      id: "auto-1",
    } as never);

    const user = userEvent.setup();
    renderPanel(
      setupDraftFromAutomation({
        id: "auto-1",
        name: "Triage",
        prompt: "Triage it",
        enabled: true,
        created_at: "2026-01-01T00:00:00.000Z",
        updated_at: "2026-01-01T00:00:00.000Z",
        trigger: {
          type: "event",
          source: "github",
          on: ["pull_request", "issues"],
        },
      }),
    );

    await user.click(screen.getByTestId("automation-setup-save"));

    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
        "auto-1",
        expect.objectContaining({
          trigger: expect.objectContaining({
            on: ["pull_request", "issues"],
          }),
        }),
      ),
    );
  });

  it("removes a cleared event filter while preserving the existing destination", async () => {
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
      id: "auto-1",
    } as never);

    const user = userEvent.setup();
    renderPanel(
      setupDraftFromAutomation({
        id: "auto-1",
        name: "Follow-ups",
        prompt: "Continue the thread",
        enabled: false,
        created_at: "2026-01-01T00:00:00.000Z",
        updated_at: "2026-01-01T00:00:00.000Z",
        trigger: {
          type: "event",
          source: "github",
          on: "issues.opened",
          filter: "repository.full_name == 'acme/app'",
          destination: "continue_conversation",
        },
      }),
    );

    await user.click(
      screen.getByTestId("automation-setup-event-filter-remove"),
    );
    await user.click(screen.getByTestId("automation-setup-save"));

    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
        "auto-1",
        expect.objectContaining({
          trigger: {
            type: "event",
            source: "github",
            on: "issues.opened",
            destination: "continue_conversation",
          },
        }),
      ),
    );
  });

  it("explains existing event automation tests use the backend payload", async () => {
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
      id: "auto-1",
    } as never);
    vi.mocked(AutomationService.dispatchAutomation).mockResolvedValue({
      id: "run-1",
    } as never);

    const user = userEvent.setup();
    renderPanel(
      setupDraftFromAutomation({
        id: "auto-1",
        name: "Triage",
        prompt: "Triage it",
        enabled: true,
        created_at: "2026-01-01T00:00:00.000Z",
        updated_at: "2026-01-01T00:00:00.000Z",
        trigger: {
          type: "event",
          source: "github",
          on: "issues",
        },
      }),
    );

    expect(
      screen.getByTestId("automation-setup-existing-test-payload-note"),
    ).toHaveTextContent("AUTOMATION_SETUP$EXISTING_TEST_PAYLOAD_NOTICE");
    expect(
      screen.queryByTestId("automation-setup-event-test-payload-toggle"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-event-test-payload"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-test"));

    await waitFor(() =>
      expect(AutomationService.dispatchAutomation).toHaveBeenCalledWith(
        "auto-1",
      ),
    );
    expect(AutomationService.dispatchServerDraft).not.toHaveBeenCalled();
  });

  const savedReviewer = (overrides: Partial<Automation> = {}): Automation => ({
    id: "auto-1",
    name: "Reviewer",
    prompt: "Review PRs",
    enabled: true,
    created_at: "2026-01-01T00:00:00.000Z",
    updated_at: "2026-01-01T00:00:00.000Z",
    // The service keeps repositories in preset metadata; the client reads
    // them as `repositories`.
    repositories: [
      { url: "OpenHands/OpenHands", ref: "main", provider: "github" },
    ],
    preset_metadata: {
      preset_type: "prompt",
      repos: [{ url: "OpenHands/OpenHands", ref: "main", provider: "github" }],
    },
    trigger: {
      type: "cron",
      schedule: "0 9 * * *",
      timezone: "UTC",
    },
    ...overrides,
  });

  it("shows saved repositories read-only when the service cannot change them", async () => {
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue(
      savedReviewer(),
    );

    const user = userEvent.setup();
    renderPanel(
      setupDraftFromAutomation(
        savedReviewer({
          plugins: ["github:OpenHands/extensions/plugins/pr-review"],
        }),
      ),
    );

    expect(
      screen.getByTestId("automation-setup-repository-value"),
    ).toHaveTextContent("OpenHands/OpenHands");
    expect(
      screen.getByTestId("automation-setup-repository-read-only"),
    ).toHaveTextContent("AUTOMATION_SETUP$REPOSITORIES_READ_ONLY");
    expect(
      screen.queryByTestId("automation-setup-repository-add"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("automation-setup-repository-remove"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("automation-setup-plugin-remove"));
    await user.click(screen.getByTestId("automation-setup-save"));

    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
        "auto-1",
        expect.objectContaining({
          name: "Reviewer",
          prompt: "Review PRs",
        }),
      ),
    );
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1],
    ).not.toEqual(
      expect.objectContaining({
        repository: expect.anything(),
        repos: expect.anything(),
        plugins: expect.anything(),
      }),
    );
  });

  it("saves changed repositories when the service can change them", async () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: {
        ready: true,
        features: ["repoUpdate"],
        triggerKinds: ["cron"],
        eventSources: [],
        eventTypes: [],
        triggers: {},
      },
      isLoading: false,
    } as never);
    vi.mocked(AutomationService.updateAutomation).mockImplementation(
      async (_id, body) =>
        savedReviewer({
          preset_metadata: {
            preset_type: "prompt",
            ...((body as { repos?: unknown }).repos
              ? { repos: (body as { repos: unknown }).repos }
              : {}),
          },
        }),
    );

    const user = userEvent.setup();
    renderPanel(setupDraftFromAutomation(savedReviewer()));

    // An unchanged list is not sent.
    await user.click(screen.getByTestId("automation-setup-save"));
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1),
    );
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1],
    ).not.toHaveProperty("repos");

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(
      await screen.findByTestId(
        "automation-setup-repository-option-OpenHands/software-agent-sdk",
      ),
    );
    await user.click(screen.getByTestId("automation-setup-save"));

    // The saved repository keeps its branch and provider.
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(2),
    );
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[1][1],
    ).toMatchObject({
      repos: [
        { url: "OpenHands/OpenHands", ref: "main", provider: "github" },
        { url: "OpenHands/software-agent-sdk", provider: "github" },
      ],
    });
  });

  it("saves a repository removal made after an earlier save", async () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: {
        ready: true,
        features: ["repoUpdate"],
        triggerKinds: ["cron"],
        eventSources: [],
        eventTypes: [],
        triggers: {},
      },
      isLoading: false,
    } as never);
    vi.mocked(AutomationService.updateAutomation).mockImplementation(
      async (_id, body) =>
        savedReviewer({
          preset_metadata: {
            preset_type: "prompt",
            repos: (body as { repos: unknown }).repos,
          },
        }),
    );
    initializeAutomationFormSession(
      PENDING_AUTOMATION_SETUP_ID,
      setupDraftFromAutomation(savedReviewer()),
    );

    const user = userEvent.setup();
    renderSessionBoundPanel(PENDING_AUTOMATION_SETUP_ID);

    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(
      await screen.findByTestId(
        "automation-setup-repository-option-OpenHands/software-agent-sdk",
      ),
    );
    await user.click(screen.getByTestId("automation-setup-save"));
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1),
    );

    await user.click(
      screen.getByRole("button", {
        name: "COMMON$REMOVE OpenHands/software-agent-sdk",
      }),
    );
    await user.click(screen.getByTestId("automation-setup-save"));

    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(2),
    );
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[1][1],
    ).toMatchObject({
      repos: [{ url: "OpenHands/OpenHands", ref: "main", provider: "github" }],
    });
    clearAutomationFormSession(PENDING_AUTOMATION_SETUP_ID);
  });

  it("refreshes the cached automation after a save, so Edit from its page starts from the saved repositories", async () => {
    vi.mocked(useDeploymentCapabilities).mockReturnValue({
      data: {
        ready: true,
        features: ["repoUpdate"],
        triggerKinds: ["cron"],
        eventSources: [],
        eventTypes: [],
        triggers: {},
      },
      isLoading: false,
    } as never);
    vi.mocked(AutomationService.updateAutomation).mockImplementation(
      async (_id, body) =>
        savedReviewer({
          preset_metadata: {
            preset_type: "prompt",
            repos: (body as { repos: unknown }).repos,
          },
        }),
    );
    const queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });
    // The automation's page keeps its copy for five minutes and opens Edit from it.
    const detailKey = [
      ...AUTOMATION_DETAIL_QUERY_KEY,
      "auto-1",
      "cloud",
      "org-1",
    ];
    const listKey = [...AUTOMATIONS_QUERY_KEY, "cloud", "org-1"];
    queryClient.setQueryData(detailKey, savedReviewer());
    queryClient.setQueryData(listKey, { automations: [savedReviewer()] });

    const user = userEvent.setup();
    renderPanel(
      setupDraftFromAutomation(savedReviewer()),
      "conv-1",
      null,
      queryClient,
    );
    await user.click(screen.getByTestId("automation-setup-repository-add"));
    await user.click(
      await screen.findByTestId(
        "automation-setup-repository-option-OpenHands/software-agent-sdk",
      ),
    );
    await user.click(screen.getByTestId("automation-setup-save"));
    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1),
    );

    await waitFor(() =>
      expect(
        setupDraftFromAutomation(
          queryClient.getQueryData<Automation>(detailKey)!,
        ).form?.repository,
      ).toBe("OpenHands/OpenHands, OpenHands/software-agent-sdk"),
    );
    expect(queryClient.getQueryState(detailKey)?.isInvalidated).toBe(true);
    expect(queryClient.getQueryState(listKey)?.isInvalidated).toBe(true);
  });

  it("shows existing custom bundle metadata and saves a model change without replacing the bundle", async () => {
    vi.mocked(AutomationService.updateAutomation).mockResolvedValue({
      id: "auto-1",
    } as never);

    const user = userEvent.setup();
    renderPanel(
      setupDraftFromAutomation({
        id: "auto-1",
        name: "Nightly scan",
        prompt: null,
        enabled: true,
        created_at: "2026-01-01T00:00:00.000Z",
        updated_at: "2026-01-01T00:00:00.000Z",
        entrypoint: "python3 scan.py",
        setup_script_path: "install.sh",
        tarball_path: "oh-internal://uploads/REAL-user-code.tar.gz",
        model: "fast",
        trigger: {
          type: "cron",
          schedule: "0 9 * * *",
          timezone: "UTC",
        },
      }),
    );

    expect(
      screen.getByTestId("automation-setup-existing-bundle"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("automation-setup-existing-bundle-name"),
    ).toHaveTextContent("REAL-user-code.tar.gz");
    expect(
      screen.getByTestId("automation-setup-existing-bundle-info"),
    ).toHaveAccessibleName("AUTOMATION_SETUP$EXISTING_BUNDLE_HELP");
    expect(
      screen.queryByTestId("automation-setup-custom-code"),
    ).not.toBeInTheDocument();

    expect(screen.getByTestId("automation-setup-model")).toHaveAttribute(
      "aria-label",
      "fast",
    );
    await user.click(screen.getByTestId("automation-setup-model"));
    await user.click(
      screen.getByTestId(
        "automation-setup-model-option-claude-opus-4-5-20251101",
      ),
    );
    await user.click(screen.getByTestId("automation-setup-save"));

    await waitFor(() =>
      expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
        "auto-1",
        expect.objectContaining({
          name: "Nightly scan",
          model: "claude-opus-4-5-20251101",
        }),
      ),
    );
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1],
    ).not.toEqual(expect.objectContaining({ entrypoint: expect.anything() }));
    expect(AutomationService.uploadAutomationTarball).not.toHaveBeenCalled();
    expect(packTarGzip).not.toHaveBeenCalled();
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1],
    ).not.toEqual(expect.objectContaining({ tarball_path: expect.anything() }));
    expect(
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1],
    ).not.toEqual(
      expect.objectContaining({ setup_script_path: expect.anything() }),
    );
  });

  describe("run budget", () => {
    const enterpriseBackend: Backend = {
      id: "cloud-1",
      name: "Enterprise",
      host: "https://app.example.test",
      apiKey: "bearer-token",
      kind: "cloud",
    };
    const resumingTrigger = {
      type: "event",
      source: "github",
      on: "issue_comment.created",
      destination: "continue_conversation",
    };

    /** Renders the panel on a cloud deployment that may enforce budgets. */
    function renderOnCloud(
      draft: AutomationSetupDraft = {
        prompt: "Review every pull request",
        kind: "prompt",
      },
      features: string[] = ["maxBudgetPerRun"],
    ) {
      setRegisteredBackends([enterpriseBackend]);
      setActiveSelection({ backendId: enterpriseBackend.id, orgId: "org-1" });
      server.use(
        http.get(`${enterpriseBackend.host}/api/organizations/org-1/me`, () =>
          HttpResponse.json({
            org_id: "org-1",
            user_id: "user-1",
            role: "member",
            permissions: ["view_automations"],
          }),
        ),
      );
      vi.mocked(useDeploymentCapabilities).mockReturnValue({
        data: { features },
        isLoading: false,
      } as never);
      initializeAutomationFormSession("conv-1", draft);
      const navigation: NavigationContextValue = {
        currentPath: "/conversations/conv-1",
        conversationId: "conv-1",
        isNavigating: false,
        navigate: mockNavigate,
      };

      return render(
        <QueryClientProvider
          client={
            new QueryClient({ defaultOptions: { queries: { retry: false } } })
          }
        >
          <ActiveBackendProvider>
            <NavigationProvider value={navigation}>
              <AutomationSetupPanel
                draft={draft}
                conversationId="conv-1"
                conversationTags={null}
              />
            </NavigationProvider>
          </ActiveBackendProvider>
        </QueryClientProvider>,
      );
    }

    const createBody = () =>
      vi.mocked(AutomationService.createAutomationDraft).mock.calls[0][0];
    const patchBody = () =>
      vi.mocked(AutomationService.updateAutomation).mock.calls[0][1];

    afterEach(() => {
      clearAutomationFormSession("conv-1");
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it.each([
      { typed: "2.50", body: { max_budget_per_run: 2.5 } },
      { typed: "", body: {} },
    ])(
      "creates a prompt automation with budget $typed",
      async ({ typed, body }) => {
        // Arrange
        vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
          id: "automation-1",
        });
        const user = userEvent.setup();
        renderOnCloud();
        const input = await screen.findByTestId("automation-setup-run-budget");

        // Act
        if (typed) await user.type(input, typed);
        await user.click(screen.getByTestId("automation-setup-create"));

        // Assert
        await waitFor(() =>
          expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
        );
        expect(createBody()).toMatchObject(body);
        if (!typed) {
          expect(createBody()).not.toHaveProperty("max_budget_per_run");
        }
      },
    );

    it("names the budget input by its label and describes it by its help", async () => {
      // Arrange
      renderOnCloud();

      // Act
      const input = await screen.findByRole("textbox", {
        name: I18nKey.AUTOMATION_SETUP$RUN_BUDGET_USD,
      });

      // Assert
      expect(input).toHaveAttribute(
        "data-testid",
        "automation-setup-run-budget",
      );
      expect(input).toHaveAccessibleDescription(
        I18nKey.AUTOMATION_SETUP$RUN_BUDGET_HELP,
      );
    });

    it("saves a server draft with the typed budget", async () => {
      // Arrange
      vi.mocked(AutomationService.supportsAutomationDrafts).mockReturnValue(
        true,
      );
      vi.mocked(AutomationService.createServerDraft).mockResolvedValue({
        id: "draft-1",
        endpoint: "/v1/preset/prompt",
        name: "Review every pull request",
        draft: { prompt: "Review every pull request", max_budget_per_run: 3 },
        validationErrors: null,
        dispatchable: true,
        sourceAutomationId: null,
        materializedAutomationId: null,
        lastTestRunId: null,
        createdAt: "2026-01-01T00:00:00.000Z",
        updatedAt: "2026-01-01T00:00:00.000Z",
      });
      const user = userEvent.setup();
      renderOnCloud();

      // Act
      await user.type(
        await screen.findByTestId("automation-setup-run-budget"),
        "3",
      );
      await user.click(screen.getByTestId("automation-setup-save-draft"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.createServerDraft).toHaveBeenCalledWith(
          expect.objectContaining({
            draft: expect.objectContaining({ max_budget_per_run: 3 }),
          }),
        ),
      );
    });

    it("refuses an invalid budget before anything is sent", async () => {
      // Arrange
      vi.mocked(AutomationService.supportsAutomationDrafts).mockReturnValue(
        true,
      );
      const user = userEvent.setup();
      renderOnCloud();

      // Act
      await user.type(
        await screen.findByTestId("automation-setup-run-budget"),
        "0",
      );
      await user.click(screen.getByTestId("automation-setup-save-draft"));
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      expect(
        screen.getAllByText(I18nKey.AUTOMATION_SETUP$RUN_BUDGET_INVALID),
      ).not.toHaveLength(0);
      expect(AutomationService.createServerDraft).not.toHaveBeenCalled();
      expect(AutomationService.createAutomationDraft).not.toHaveBeenCalled();
    });

    it("offers and sends no budget on a deployment without the feature", async () => {
      // Arrange
      vi.mocked(AutomationService.createAutomationDraft).mockResolvedValue({
        id: "automation-1",
      });
      const user = userEvent.setup();
      renderOnCloud(undefined, []);

      // Act
      await user.click(screen.getByTestId("automation-setup-create"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.createAutomationDraft).toHaveBeenCalled(),
      );
      expect(
        screen.queryByTestId("automation-setup-run-budget"),
      ).not.toBeInTheDocument();
      expect(createBody()).not.toHaveProperty("max_budget_per_run");
    });

    it.each([
      { typed: "7.5", sent: 7.5 },
      { typed: "", sent: null },
    ])(
      "saves an edited budget of $typed as $sent",
      async ({ typed, sent }) => {
        // Arrange
        vi.mocked(AutomationService.updateAutomation).mockResolvedValue(
          savedReviewer({ max_budget_per_run: sent }),
        );
        const user = userEvent.setup();
        renderOnCloud(
          setupDraftFromAutomation(savedReviewer({ max_budget_per_run: 5 })),
        );
        const input = await screen.findByTestId("automation-setup-run-budget");
        expect(input).toHaveValue("5");

        // Act
        await user.clear(input);
        if (typed) await user.type(input, typed);
        await user.click(screen.getByTestId("automation-setup-save"));

        // Assert
        await waitFor(() =>
          expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
            "auto-1",
            expect.objectContaining({ max_budget_per_run: sent }),
          ),
        );
        expect(
          getAutomationFormSession("conv-1")?.existingMaxBudgetPerRun,
        ).toBe(sent);
      },
    );

    // An unrelated edit leaves the budget out, so it keeps whatever the
    // service holds now, even a cap someone else set since the editor opened.
    it.each([null, 1e-7, 1e21])(
      "leaves an unchanged budget of %s out of a rename",
      async (stored) => {
        // Arrange
        vi.mocked(AutomationService.updateAutomation).mockResolvedValue(
          savedReviewer({ max_budget_per_run: 1 }),
        );
        const user = userEvent.setup();
        renderOnCloud(
          setupDraftFromAutomation(
            savedReviewer({ max_budget_per_run: stored }),
          ),
        );

        // Act
        await user.type(
          await screen.findByTestId("automation-setup-name"),
          " v2",
        );
        await user.click(screen.getByTestId("automation-setup-save"));

        // Assert
        await waitFor(() =>
          expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
            "auto-1",
            expect.objectContaining({ name: "Reviewer v2" }),
          ),
        );
        expect(patchBody()).not.toHaveProperty("max_budget_per_run");
        expect(
          screen.queryByText(I18nKey.AUTOMATION_SETUP$RUN_BUDGET_INVALID),
        ).not.toBeInTheDocument();
        // The editor now shows the budget the service holds.
        await waitFor(() =>
          expect(
            screen.getByTestId("automation-setup-run-budget"),
          ).toHaveValue("1"),
        );
        expect(getAutomationFormSession("conv-1")?.form?.runBudgetUsd).toBe(
          "1",
        );
      },
    );

    it.each([
      { change: "a new budget", typed: "2.5", sent: 2.5 },
      { change: "a cleared budget", typed: "", sent: null },
    ])(
      "keeps $change typed while a rename is saving",
      async ({ typed, sent }) => {
        // Arrange
        let finishRename: (saved: Automation) => void = () => {};
        vi.mocked(AutomationService.updateAutomation)
          .mockImplementationOnce(
            () =>
              new Promise<Automation>((resolve) => {
                finishRename = resolve;
              }),
          )
          .mockResolvedValueOnce(savedReviewer({ max_budget_per_run: sent }));
        const user = userEvent.setup();
        renderOnCloud(
          setupDraftFromAutomation(savedReviewer({ max_budget_per_run: 5 })),
        );
        await user.type(
          await screen.findByTestId("automation-setup-name"),
          " v2",
        );
        await user.click(screen.getByTestId("automation-setup-save"));
        await waitFor(() =>
          expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(1),
        );
        const input = screen.getByTestId("automation-setup-run-budget");

        // Act
        await user.clear(input);
        if (typed) await user.type(input, typed);
        await act(async () => {
          finishRename(
            savedReviewer({ name: "Reviewer v2", max_budget_per_run: 5 }),
          );
        });
        await waitFor(() =>
          expect(screen.getByTestId("automation-setup-save")).toBeEnabled(),
        );
        expect(input).toHaveValue(typed);
        expect(getAutomationFormSession("conv-1")?.form?.runBudgetUsd).toBe(
          typed,
        );
        await user.click(screen.getByTestId("automation-setup-save"));

        // Assert
        expect(patchBody()).not.toHaveProperty("max_budget_per_run");
        await waitFor(() =>
          expect(AutomationService.updateAutomation).toHaveBeenCalledTimes(2),
        );
        expect(
          vi.mocked(AutomationService.updateAutomation).mock.calls[1][1],
        ).toMatchObject({ max_budget_per_run: sent });
      },
    );

    it.each([
      {
        name: "the service did not report a budget",
        automation: () => savedReviewer(),
      },
      {
        name: "it runs plugins",
        automation: () =>
          savedReviewer({
            plugins: ["github:OpenHands/extensions/plugins/pr-review"],
            max_budget_per_run: null,
          }),
      },
      {
        name: "it resumes a conversation without a saved budget",
        automation: () =>
          savedReviewer({ trigger: resumingTrigger, max_budget_per_run: null }),
      },
    ])(
      "leaves the budget out of an edit when $name",
      async ({ automation }) => {
        // Arrange
        vi.mocked(AutomationService.updateAutomation).mockResolvedValue(
          automation(),
        );
        const user = userEvent.setup();
        renderOnCloud(setupDraftFromAutomation(automation()));

        // Act
        await user.click(await screen.findByTestId("automation-setup-save"));

        // Assert
        await waitFor(() =>
          expect(AutomationService.updateAutomation).toHaveBeenCalled(),
        );
        expect(
          screen.queryByTestId("automation-setup-run-budget"),
        ).not.toBeInTheDocument();
        expect(patchBody()).not.toHaveProperty("max_budget_per_run");
      },
    );

    it("keeps a saved budget on a resuming trigger until it is cleared", async () => {
      // Arrange
      vi.mocked(AutomationService.updateAutomation).mockResolvedValue(
        savedReviewer({ trigger: resumingTrigger, max_budget_per_run: null }),
      );
      const user = userEvent.setup();
      renderOnCloud(
        setupDraftFromAutomation(
          savedReviewer({ trigger: resumingTrigger, max_budget_per_run: 5 }),
        ),
      );
      const input = await screen.findByTestId("automation-setup-run-budget");

      // Act: a save is refused while the budget stays.
      await user.click(screen.getByTestId("automation-setup-save"));

      // Assert
      expect(input).toHaveValue("5");
      expect(
        screen.getAllByText(I18nKey.AUTOMATION_SETUP$RUN_BUDGET_CONFLICT),
      ).not.toHaveLength(0);
      expect(AutomationService.updateAutomation).not.toHaveBeenCalled();

      // Act: clearing it lets the same save keep the trigger.
      await user.click(screen.getByTestId("automation-setup-run-budget-clear"));
      await user.click(screen.getByTestId("automation-setup-save"));

      // Assert
      await waitFor(() =>
        expect(AutomationService.updateAutomation).toHaveBeenCalledWith(
          "auto-1",
          expect.objectContaining({
            max_budget_per_run: null,
            trigger: expect.objectContaining({
              destination: "continue_conversation",
            }),
          }),
        ),
      );
      await waitFor(() =>
        expect(
          screen.queryByTestId("automation-setup-run-budget"),
        ).not.toBeInTheDocument(),
      );
    });

    describe("restored server draft", () => {
      const restoredDraft = (
        draft: Record<string, unknown>,
      ): AutomationDraftApiResponse => ({
        id: "draft-1",
        endpoint: "/v1/preset/prompt",
        name: "Budget Reviewer",
        draft: draft as never,
        validationErrors: null,
        dispatchable: true,
        sourceAutomationId: null,
        materializedAutomationId: null,
        lastTestRunId: null,
        createdAt: "2026-01-01T00:00:00.000Z",
        updatedAt: "2026-01-01T00:00:00.000Z",
      });
      const savedDraftBody = () =>
        vi.mocked(AutomationService.updateServerDraft).mock.calls[0][1].draft;

      /** Reopens draft-1 on the default Local backend. */
      function renderRestoredDraft(
        capabilities: Record<string, unknown>,
        draft: Record<string, unknown> = {
          prompt: "Review every pull request",
          max_budget_per_run: 0.025,
        },
      ) {
        vi.mocked(AutomationService.supportsAutomationDrafts).mockReturnValue(
          true,
        );
        vi.mocked(AutomationService.getServerDraft).mockResolvedValue(
          restoredDraft(draft),
        );
        vi.mocked(AutomationService.updateServerDraft).mockImplementation(
          async (_id, request) =>
            restoredDraft(request.draft as Record<string, unknown>),
        );
        vi.mocked(useDeploymentCapabilities).mockReturnValue(
          capabilities as never,
        );
        return renderPanel({ prompt: "", kind: "prompt" }, "conv-1", {
          automationdraftid: "draft-1",
        });
      }

      afterEach(() => {
        clearAutomationFormSession("conv-1");
      });

      it("keeps a Local draft's budget through a rename and drops it once cleared", async () => {
        // Arrange
        const user = userEvent.setup();
        renderRestoredDraft({
          data: { features: ["maxBudgetPerRun"] },
          isLoading: false,
        });
        const input = await screen.findByTestId("automation-setup-run-budget");
        await waitFor(() => expect(input).toHaveValue("0.025"));

        // Act
        await user.type(screen.getByTestId("automation-setup-name"), " v2");
        await user.click(screen.getByTestId("automation-setup-save-draft"));

        // Assert
        await waitFor(() =>
          expect(AutomationService.updateServerDraft).toHaveBeenCalledTimes(1),
        );
        expect(savedDraftBody()).toMatchObject({ max_budget_per_run: 0.025 });

        // Act: an explicit clear saves a draft without one.
        await user.clear(input);
        await user.click(screen.getByTestId("automation-setup-save-draft"));

        // Assert
        await waitFor(() =>
          expect(AutomationService.updateServerDraft).toHaveBeenCalledTimes(2),
        );
        expect(
          vi.mocked(AutomationService.updateServerDraft).mock.calls[1][1].draft,
        ).not.toHaveProperty("max_budget_per_run");
      });

      it.each([
        {
          state: "pending",
          capabilities: { data: undefined, isLoading: true },
          notice: I18nKey.AUTOMATION_SETUP$RUN_BUDGET_PENDING,
        },
        {
          state: "failed",
          capabilities: { data: undefined, isLoading: false, isError: true },
          notice: I18nKey.AUTOMATION_SETUP$RUN_BUDGET_CHECK_FAILED,
        },
        {
          state: "unsupported",
          capabilities: { data: { features: [] }, isLoading: false },
          notice: I18nKey.AUTOMATION_SETUP$RUN_BUDGET_UNSUPPORTED,
        },
      ])(
        "holds a capped draft while support is $state until it is cleared",
        async ({ capabilities, notice }) => {
          // Arrange
          const refetch = vi.fn();
          const user = userEvent.setup();
          renderRestoredDraft({ ...capabilities, refetch });

          // Assert: nothing can write the draft without its cap.
          expect(
            await screen.findByTestId("automation-setup-run-budget-notice"),
          ).toHaveTextContent(notice);
          for (const action of ["save-draft", "test", "create"]) {
            expect(
              screen.getByTestId(`automation-setup-${action}`),
            ).toBeDisabled();
          }
          if (notice === I18nKey.AUTOMATION_SETUP$RUN_BUDGET_CHECK_FAILED) {
            await user.click(
              screen.getByTestId("automation-setup-run-budget-retry"),
            );
            expect(refetch).toHaveBeenCalledTimes(1);
          }

          // Act
          await user.click(
            screen.getByTestId("automation-setup-run-budget-clear"),
          );
          await user.click(screen.getByTestId("automation-setup-save-draft"));

          // Assert: the same draft is saved without a cap, not replaced.
          await waitFor(() =>
            expect(AutomationService.updateServerDraft).toHaveBeenCalledWith(
              "draft-1",
              expect.anything(),
            ),
          );
          expect(savedDraftBody()).not.toHaveProperty("max_budget_per_run");
          expect(
            AutomationService.createAutomationDraft,
          ).not.toHaveBeenCalled();
          expect(AutomationService.deleteServerDraft).not.toHaveBeenCalled();
        },
      );

      it("leaves an uncapped draft alone while support is unknown", async () => {
        // Arrange
        const user = userEvent.setup();
        renderRestoredDraft(
          { data: undefined, isLoading: true },
          { prompt: "Review every pull request" },
        );
        await waitFor(() =>
          expect(AutomationService.getServerDraft).toHaveBeenCalled(),
        );

        // Act
        await user.click(screen.getByTestId("automation-setup-save-draft"));

        // Assert
        await waitFor(() =>
          expect(AutomationService.updateServerDraft).toHaveBeenCalled(),
        );
        expect(
          screen.queryByTestId("automation-setup-run-budget-notice"),
        ).not.toBeInTheDocument();
      });
    });
  });
});
