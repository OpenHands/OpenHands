import { useConversationLaunchStore } from "#/stores/conversation-launch-store";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { readFileSync } from "node:fs";
import { resolve as resolvePath } from "node:path";
import { compile } from "@tailwindcss/node";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  notifyManager,
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query";
import toast from "react-hot-toast";
import {
  confirmCyberAuthorization,
  listCyberDomains,
  type CyberDomain,
} from "#/api/cloud/cyber-service.api";

import { HomeChatLauncher } from "#/components/features/home/home-chat-launcher";
import { ConversationLaunchView } from "#/components/features/chat/conversation-launch-view";
import { useGitLabRelayHandoffStore } from "#/stores/gitlab-relay-handoff-store";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import AutomationService from "#/api/automation-service/automation-service.api";
import * as CloudGitProvidersService from "#/api/cloud/git-providers-service.api";
import * as CloudSettingsService from "#/api/cloud/settings-service.api";
import WorkspacesService from "#/api/workspaces-service/workspaces-service.api";
import SettingsService from "#/api/settings-service/settings-service.api";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import GitService from "#/api/git-service/git-service.api";
import { useHomeStore } from "#/stores/home-store";
import { useModelStore } from "#/stores/model-store";
import { HOME_PROMPT_DRAFT_KEY } from "#/hooks/chat/use-draft-persistence";
import { LLM_PROFILES_QUERY_KEYS } from "#/hooks/query/query-keys";
import {
  clearPendingHomeModelPick,
  hasPendingHomeModelPick,
  markHomeModelPick,
} from "#/hooks/use-chat-input-llm-profile-state";
import { AGENT_SERVER_UI_DEFAULT_CSS_VARIABLES } from "#/styles/agent-server-ui-style-scope";
import { COLOR_THEMES } from "#/themes/color-themes";
import {
  LAST_LOCAL_WORKSPACE_MODE_STORAGE_KEY,
  writeStoredLocalWorkspaceMode,
} from "#/utils/workspace-mode";
import { HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_STORAGE_KEY } from "#/components/features/home/home-recommended-automations.constants";

const mockNavigate = vi.fn();
const mockUseActiveBackend = vi.fn();
const sendMessageWithAttachments = vi.fn();
const mockClearAllFiles = vi.fn();
const mockRestoreMessageToInputIfEmpty = vi.fn();
const mockSetMessageToSend = vi.fn();
const enqueueHomeTaskPendingMessage = vi.fn();
const mockDisplayErrorToast = vi.fn();
const mockUseLlmConfigured = vi.fn();
const mockUseConversationWorkspace = vi.fn();
const mockMarkAutomationSetupHandoff = vi.fn();

const mockGetGitLabRelayAvailability = vi.fn();

let mockImages: File[] = [];
let mockFiles: File[] = [];
let mockIsolated = false;

type StubRepoSelection = {
  repository: {
    id: string;
    full_name: string;
    git_provider: "github" | "gitlab";
    is_public: boolean;
    git_provider_id?: number | null;
  };
  branch: { name: string };
  provider: "github" | "gitlab" | null;
};

const githubRepoSelection: StubRepoSelection = {
  repository: {
    id: "1",
    full_name: "org/repo",
    git_provider: "github",
    is_public: true,
  },
  branch: { name: "main" },
  provider: "github",
};

const privateGitLabRepoSelection: StubRepoSelection = {
  repository: {
    id: "42",
    full_name: "group/private",
    git_provider: "gitlab",
    is_public: false,
  },
  branch: { name: "main" },
  provider: "gitlab",
};

let mockRepoSelection: StubRepoSelection = githubRepoSelection;

vi.mock("#/api/cloud/gitlab-relay-service.api", () => ({
  getCloudGitLabRelayAvailability: (...args: unknown[]) =>
    mockGetGitLabRelayAvailability(...args),
}));

vi.mock("#/api/cloud/cyber-service.api", () => ({
  listCyberDomains: vi.fn(),
  confirmCyberAuthorization: vi.fn(),
  addCyberDomain: vi.fn(),
  checkCyberDomain: vi.fn(),
  removeCyberDomain: vi.fn(),
}));

vi.mock("#/utils/send-message-with-attachments", () => ({
  sendMessageWithAttachments: (...args: unknown[]) =>
    sendMessageWithAttachments(...args),
}));

vi.mock("#/utils/enqueue-home-task-pending-message", () => ({
  enqueueHomeTaskPendingMessage: (...args: unknown[]) =>
    enqueueHomeTaskPendingMessage(...args),
}));

vi.mock("#/api/automation-setup-handoff-store", () => ({
  markAutomationSetupHandoff: (...args: unknown[]) =>
    mockMarkAutomationSetupHandoff(...args),
}));

vi.mock("#/stores/conversation-store", () => ({
  useConversationStore: Object.assign(
    () => ({
      images: mockImages,
      files: mockFiles,
      imagesMarkedUploadAsFile: [],
      clearAllFiles: mockClearAllFiles,
      restoreMessageToInputIfEmpty: mockRestoreMessageToInputIfEmpty,
    }),
    {
      getState: () => ({
        imagesMarkedUploadAsFile: [] as string[],
        images: [] as File[],
        files: [] as File[],
        setMessageToSend: mockSetMessageToSend,
        addImages: vi.fn(),
        addFiles: vi.fn(),
        toggleImageUploadAsFile: vi.fn(),
      }),
    },
  ),
}));

// Only the failed-launch route view (rendered by the GitLab relay Edit
// handoff tests) uses these; the launcher itself does not.
vi.mock("#/components/features/chat/interactive-chat-box", () => ({
  InteractiveChatBox: () => <textarea disabled aria-label="Message" />,
}));

vi.mock(
  "#/components/features/conversation/conversation-main/conversation-main",
  () => ({
    ConversationMain: ({ children }: import("react").PropsWithChildren) => (
      <>{children}</>
    ),
  }),
);

vi.mock("#/utils/custom-toast-handlers", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/utils/custom-toast-handlers")>();
  return {
    ...actual,
    displayErrorToast: (...args: unknown[]) => mockDisplayErrorToast(...args),
  };
});

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

vi.mock("#/context/navigation-context", () => ({
  useNavigation: () => ({
    currentPath: "/",
    conversationId: null,
    isNavigating: false,
    navigate: mockNavigate,
  }),
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => mockUseActiveBackend(),
}));

vi.mock("#/hooks/use-llm-configured", () => ({
  useLlmConfigured: () => mockUseLlmConfigured(),
}));

vi.mock("#/hooks/query/use-conversation-workspace", () => ({
  useConversationWorkspace: () => mockUseConversationWorkspace(),
}));

vi.mock("#/hooks/use-is-creating-conversation", () => ({
  useIsCreatingConversation: () => false,
}));

vi.mock("#/hooks/use-tracking", () => ({
  useTracking: () => ({
    trackConversationCreated: vi.fn(),
  }),
}));

// Stub CustomChatInput as a simple button so the test can submit without
// exercising the rich contenteditable / draft-persistence stack — those are
// covered by their own unit tests. Pressing the stub button is the same
// signal: "user submitted `hello world`".
vi.mock("#/components/features/chat/custom-chat-input", () => ({
  CustomChatInput: ({
    onSubmit,
    disabled,
    placeholder,
    plusMenuActions = [],
    showModelSelector,
    actions,
  }: {
    onSubmit: (msg: string) => void;
    disabled?: boolean;
    placeholder?: string;
    showModelSelector?: boolean;
    actions?: React.ReactNode;
    plusMenuActions?: {
      testId: string;
      label: string;
      onClick: () => void;
    }[];
  }) => (
    <>
      <button
        type="button"
        data-testid="stub-chat-submit"
        data-placeholder={placeholder}
        disabled={disabled}
        data-show-model-selector={showModelSelector}
        onClick={() => onSubmit(mockStubSubmitMessage)}
      >
        stub submit
      </button>
      {actions}
      {/* The real + menu is covered by chat-add-file-button.test.tsx. */}
      {plusMenuActions.map((action) => (
        <button
          key={action.testId}
          type="button"
          data-testid={action.testId}
          onClick={action.onClick}
        >
          {action.label}
        </button>
      ))}
    </>
  ),
}));

const mockSwitchAndLog = vi.fn();
let mockStubSubmitMessage = "hello world";
vi.mock("#/hooks/mutation/use-switch-llm-profile-and-log", () => ({
  useSwitchLlmProfileAndLog: () => ({ switchAndLog: mockSwitchAndLog }),
}));

// Stub the selection dialogs. We mirror the real component's contract:
// `onConfirm(selection)` is followed by `onClose()` so the parent's pending
// state is set and the dialog disappears.
vi.mock("#/components/features/home/open-workspace-dialog", () => ({
  OpenWorkspaceDialog: ({
    isOpen,
    onClose,
    onConfirm,
  }: {
    isOpen: boolean;
    onClose: () => void;
    onConfirm: (w: { id: string; name: string; path: string }) => void;
  }) =>
    isOpen ? (
      <button
        type="button"
        data-testid="stub-workspace-dialog-confirm"
        onClick={() => {
          onConfirm({ id: "/p/app", name: "app", path: "/p/app" });
          onClose();
        }}
      >
        confirm
      </button>
    ) : null,
}));

vi.mock(
  "#/components/features/home/workspace-dropdown/folder-browser-modal",
  () => ({
    FolderBrowserModal: ({
      isOpen,
      onClose,
      onAdd,
    }: {
      isOpen: boolean;
      onClose: () => void;
      onAdd: (items: { id: string; name: string; path: string }[]) => void;
    }) =>
      isOpen ? (
        <div role="dialog" aria-label="HOME$ADD_WORKSPACES_TITLE">
          <button
            type="button"
            data-testid="stub-folder-browser-add"
            onClick={() => {
              onAdd([
                { id: "/p/new-dir", name: "new-dir", path: "/p/new-dir" },
              ]);
              onClose();
            }}
          >
            add
          </button>
        </div>
      ) : null,
  }),
);

vi.mock("#/components/features/home/open-repository-dialog", () => ({
  OpenRepositoryDialog: ({
    isOpen,
    onClose,
    onConfirm,
  }: {
    isOpen: boolean;
    onClose: () => void;
    onConfirm: (s: StubRepoSelection) => void;
  }) =>
    isOpen ? (
      <button
        type="button"
        data-testid="stub-repo-dialog-confirm"
        onClick={() => {
          onConfirm(mockRepoSelection);
          onClose();
        }}
      >
        confirm
      </button>
    ) : null,
}));

// Stub the picker modal: pressing it selects one plugin then closes, mirroring
// the real modal's `onChange` + `onClose` contract. The picker catalog itself
// is covered by plugin-picker.test.tsx.
vi.mock(
  "#/components/features/automations/recommended-automations-launcher",
  () => ({
    RecommendedAutomationsLauncher: ({
      variant,
      className,
      dismissible,
      onDismiss,
    }: {
      variant?: string;
      className?: string;
      dismissible?: boolean;
      onDismiss?: () => void;
    }) =>
      variant === "rail" ? (
        <div data-testid="recommended-automations-rail" className={className}>
          {dismissible && onDismiss && (
            <button
              type="button"
              data-testid="recommended-automations-rail-dismiss"
              onClick={onDismiss}
            >
              Hide
            </button>
          )}
        </div>
      ) : null,
  }),
);

vi.mock("#/components/features/plugins/plugin-picker-modal", () => ({
  PluginPickerModal: ({
    onChange,
    onClose,
  }: {
    onChange: (next: { source: string; ref: null; repo_path: null }[]) => void;
    onClose: () => void;
  }) => (
    <button
      type="button"
      data-testid="stub-plugin-pick"
      onClick={() => {
        onChange([{ source: "github:o/a", ref: null, repo_path: null }]);
        onClose();
      }}
    >
      pick
    </button>
  ),
}));

let lastQueryClient: QueryClient;

const renderLauncher = (
  queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  }),
) => {
  lastQueryClient = queryClient;
  return render(<HomeChatLauncher />, {
    wrapper: ({ children }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    ),
  });
};

function makeBranch(name: string) {
  return { name, commit_sha: "abc", protected: false };
}

function mockConnectedGitHub() {
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
    ...MOCK_DEFAULT_USER_SETTINGS,
    provider_tokens_set: { github: null },
  });
  vi.spyOn(GitService, "searchRepositoryBranches").mockResolvedValue({
    items: [makeBranch("main")],
    next_page_id: null,
  });
}

function makeConversationResponse(
  overrides: Record<string, unknown> = {},
): never {
  return {
    id: "conv-abc",
    created_by_user_id: null,
    status: "READY",
    detail: null,
    app_conversation_id: "conv-abc",
    agent_server_url: "http://agent-server.local",
    request: { initial_message: undefined, plugins: null },
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
    ...overrides,
  } as never;
}

const localBackend = {
  backend: {
    id: "local-id",
    name: "Local",
    host: "http://localhost",
    apiKey: "test",
    kind: "local" as const,
  },
  orgId: null,
};

const cloudBackend = {
  backend: {
    id: "cloud-id",
    name: "Cloud",
    host: "https://cloud",
    apiKey: "test",
    kind: "cloud" as const,
  },
  orgId: null,
};

describe("HomeChatLauncher", () => {
  beforeEach(() => {
    useConversationLaunchStore.setState({ launches: {} });
    useGitLabRelayHandoffStore.setState({ intent: null });
    vi.restoreAllMocks();
    vi.clearAllMocks();
    mockImages = [];
    mockFiles = [];
    mockRepoSelection = githubRepoSelection;
    mockGetGitLabRelayAvailability.mockRejectedValue(
      Object.assign(new Error("Not Found"), { name: "HttpError", status: 404 }),
    );
    mockIsolated = false;
    mockUseActiveBackend.mockReturnValue(localBackend);
    mockUseLlmConfigured.mockReturnValue({
      isConfigured: true,
      isLoading: false,
    });
    mockUseConversationWorkspace.mockImplementation(() => ({
      isolated: mockIsolated,
      unsupportedMessage: mockIsolated ? "isolated-unsupported" : null,
    }));
    enqueueHomeTaskPendingMessage.mockResolvedValue(undefined);
    sendMessageWithAttachments.mockResolvedValue({
      text: "hello world",
      content: "hello world",
      imageUrls: ["data:image/png;base64,abc"],
      fileUrls: [],
      timestamp: "2020-01-01T00:00:00.000Z",
    });
    window.localStorage.removeItem(LAST_LOCAL_WORKSPACE_MODE_STORAGE_KEY);
    vi.spyOn(WorkspacesService, "listWorkspaces").mockResolvedValue({
      workspaces: [],
      workspaceParents: [],
    });
    // The launcher mounts the pinned/running automation dashboards, whose
    // queries would otherwise fire real axios XHRs into MSW. If such a
    // request is still in flight when the file's jsdom environment is torn
    // down, MSW's XHR interceptor throws `ReferenceError:
    // XMLHttpRequestUpload is not defined` as an unhandled rejection.
    // Mocking the underlying service keeps all automation traffic in-process.
    vi.spyOn(AutomationService, "checkHealth").mockResolvedValue({
      status: "ok",
    });
    vi.spyOn(AutomationService, "getAutomations").mockResolvedValue({
      automations: [],
      total: 0,
    });
  });

  afterEach(() => {
    toast.remove();
    window.localStorage.removeItem(LAST_LOCAL_WORKSPACE_MODE_STORAGE_KEY);
    useModelStore.setState({
      homeLlmProfile: null,
      homeReasoningSelection: null,
    });
    clearPendingHomeModelPick("local-id", null);
    clearPendingHomeModelPick("cloud-id", null);
    clearPendingHomeModelPick("cloud-id", "org-a");
    clearPendingHomeModelPick("cloud-id", "org-b");
  });

  it("compiles the rendered launcher colors for every theme, including the mocked isolated-workspace notice", async () => {
    // Reuse the isolated-backend fixture; this is a consumer/compiler contract,
    // not evidence of a running isolated runtime. Test mode uses the static pill.
    mockIsolated = true;
    const { container } = renderLauncher();
    const activeOption = screen.getByRole("radio", { checked: true });
    const roles = [
      [screen.getByRole("heading", { level: 1 }), "color", "--oh-contrast"],
      [
        screen.getByTestId("home-header-subtitle"),
        "color",
        "--oh-text-tertiary",
      ],
      [activeOption, "color", "--oh-contrast"],
      [screen.getByRole("radio", { checked: false }), "color", "--oh-muted"],
      [
        screen.getByRole("radiogroup"),
        "background-color",
        "--oh-surface-raised",
      ],
      [activeOption, "background-color", "--oh-interactive-hover"],
      [screen.getByRole("status"), "color", "--oh-text-secondary"],
    ] as const;
    expect(screen.getByRole("status")).toHaveTextContent(
      "HOME$ISOLATED_WORKSPACE_NEW",
    );

    const compiler = await compile(
      readFileSync(resolvePath("src/tailwind.css"), "utf8"),
      { base: resolvePath("src"), onDependency: () => {} },
    );
    const css = compiler.build(
      [...container.querySelectorAll("[class]")].flatMap((element) => [
        ...element.classList,
      ]),
    );
    const declaration = (element: Element, property: string) => {
      for (const candidate of element.classList) {
        const selector = `.${candidate.replace(/[^\w-]/g, "\\$&")} {`;
        const start = css.indexOf(selector);
        if (start < 0) continue;
        const rule = css.slice(
          start + selector.length,
          css.indexOf("}", start),
        );
        const value = rule.match(
          new RegExp(`(?:^|[;{])\\s*${property}:\\s*([^;]+);`),
        )?.[1];
        if (value) return value;
      }
      return undefined;
    };
    const colors = roles.map(([element, property, token]) => ({
      value: declaration(element, property),
      token,
      property,
    }));

    for (const [key, theme] of Object.entries(COLOR_THEMES)) {
      const variables: Record<string, string> = {
        ...AGENT_SERVER_UI_DEFAULT_CSS_VARIABLES,
        ...theme.scale,
        ...theme.tokens,
      };
      const resolveColor = (value: string): string => {
        const reference = /^var\((--[\w-]+)\)$/.exec(value);
        if (!reference) return value;
        const resolved = variables[reference[1]];
        expect(resolved, `${key} ${reference[1]}`).toBeDefined();
        return resolveColor(resolved);
      };
      for (const { value, token, property } of colors) {
        expect(resolveColor(value ?? ""), `${key} ${token} ${property}`).toBe(
          resolveColor(`var(${token})`),
        );
      }
    }
  });

  it("shows the model selector in the homepage composer", () => {
    renderLauncher();

    expect(screen.getByTestId("stub-chat-submit")).toHaveAttribute(
      "data-show-model-selector",
      "true",
    );
  });

  it("defaults to Code mode and switches to Automate mode", async () => {
    renderLauncher();
    const user = userEvent.setup();

    expect(screen.getByTestId("home-launcher-mode-code")).toHaveAttribute(
      "aria-checked",
      "true",
    );
    expect(screen.getByTestId("home-composer-actions")).toHaveAttribute(
      "aria-disabled",
      "false",
    );
    expect(screen.getByTestId("open-workspace-button")).toBeEnabled();
    expect(
      screen.getByTestId("open-plugin-picker-menu-item"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("stub-chat-submit")).toHaveAttribute(
      "data-placeholder",
      "SUGGESTIONS$WHAT_TO_BUILD",
    );
    await user.click(screen.getByTestId("home-launcher-mode-automate"));

    expect(screen.getByTestId("home-launcher-mode-automate")).toHaveAttribute(
      "aria-checked",
      "true",
    );
    expect(screen.getByTestId("home-composer-actions")).toHaveAttribute(
      "aria-disabled",
      "true",
    );
    expect(screen.getByTestId("open-workspace-button")).toBeDisabled();
    expect(
      screen.queryByTestId("open-plugin-picker-menu-item"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("stub-chat-submit")).toHaveAttribute(
      "data-placeholder",
      "HOME$AUTOMATE_PROMPT_PLACEHOLDER",
    );
    expect(
      screen.getByTestId("recommended-automations-rail"),
    ).toBeInTheDocument();
  });

  describe("under a flavor's mount", () => {
    const setMount = (mount?: string) => {
      const globals = window as unknown as Record<string, unknown>;
      if (mount) globals.__AGENT_CANVAS_MOUNT__ = mount;
      else delete globals.__AGENT_CANVAS_MOUNT__;
    };

    afterEach(() => setMount());

    it("offers the flavor's own home, without the Code or Automate choice and automation suggestions", () => {
      setMount("/finance");

      renderLauncher();

      expect(
        screen.queryByTestId("home-launcher-mode-code"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("recommended-automations-rail"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("stub-chat-submit")).toBeEnabled();
      expect(screen.getByTestId("stub-chat-submit")).toHaveAttribute(
        "data-placeholder",
        "FLAVOR$FINANCE_HOME_PLACEHOLDER",
      );
    });

    it("shows the flavor's own controls around the message box, not the general ones", () => {
      setMount("/finance");

      renderLauncher();

      expect(screen.getByTestId("flavor-home-add-file")).toHaveTextContent(
        "FLAVOR$FINANCE_ADD_SPREADSHEET",
      );
      expect(screen.getByTestId("home-composer-actions")).toHaveClass("hidden");
    });

    it("puts a starter task in the message box", async () => {
      setMount("/finance");
      renderLauncher();

      await userEvent.click(screen.getByTestId("flavor-starter-mistakes"));

      expect(mockSetMessageToSend).toHaveBeenCalledWith(
        "FLAVOR$FINANCE_STARTER_MISTAKES_PROMPT",
        "home",
      );
    });

    it("recommends the flavor's connectors under the starter tasks", () => {
      setMount("/finance");

      renderLauncher();

      expect(
        screen.getByTestId("flavor-recommended-connectors"),
      ).toBeInTheDocument();
    });

    it("turns away a file that is not the kind the flavor's home asks for", () => {
      setMount("/finance");
      renderLauncher();
      const notes = new File(["hello"], "notes.txt", { type: "text/plain" });

      fireEvent.drop(screen.getByTestId("home-chat-launcher"), {
        dataTransfer: { files: [notes], types: ["Files"] },
      });

      expect(screen.getByRole("alert")).toHaveTextContent(
        "FLAVOR$FINANCE_FILE_REJECTED_TITLE",
      );
    });

    it("does not accept a message in Cyber until a domain is verified", () => {
      setMount("/cyber");

      renderLauncher();

      expect(screen.getByTestId("stub-chat-submit")).toBeDisabled();
      expect(screen.getByTestId("stub-chat-submit")).toHaveAttribute(
        "data-placeholder",
        "FLAVOR$CYBER_HOME_LOCKED",
      );
      expect(
        screen.getByText("FLAVOR$CYBER_NO_VERIFIED_DOMAIN"),
      ).toBeInTheDocument();
      expect(screen.getByTestId("cyber-home-steps")).toBeInTheDocument();
    });

    describe("in Cyber, with a verified domain", () => {
      const cyberDomain = (
        overrides: Partial<CyberDomain> = {},
      ): CyberDomain => ({
        id: "domain-1",
        hostname: "app.example.com",
        status: "verified",
        record_name: "_openhands-challenge.app.example.com",
        record_value: "openhands-verify=7f3c9a21d84e4b0fa6c2e95d1b7730aa",
        added_by_you: true,
        created_at: "2027-01-02T09:38:00Z",
        last_checked_at: "2027-01-02T09:41:00Z",
        last_check_result: "found",
        expires_at: "2027-04-02T09:41:00Z",
        authorized: true,
        ...overrides,
      });

      const haveDomains = (...items: CyberDomain[]) => {
        setMount("/cyber");
        mockUseActiveBackend.mockReturnValue(cloudBackend);
        vi.mocked(listCyberDomains).mockResolvedValue({
          items,
          authorization_text_version: "wording-1",
        });
        return vi
          .spyOn(AgentServerConversationService, "createConversation")
          .mockResolvedValue(
            makeConversationResponse({ app_conversation_id: "conv-cyber" }),
          );
      };

      it("starts a security test for the chosen domain", async () => {
        const createSpy = haveDomains(
          cyberDomain(),
          cyberDomain({
            id: "domain-2",
            hostname: "shop.example.com",
            status: "pending",
          }),
        );
        renderLauncher();

        const picker = await screen.findByTestId("cyber-home-domain");
        await userEvent.click(screen.getByTestId("stub-chat-submit"));

        expect(picker).toHaveValue("domain-1");
        expect(picker).not.toHaveTextContent("shop.example.com");
        expect(
          screen.queryByTestId("cyber-home-steps"),
        ).not.toBeInTheDocument();
        await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
        expect(createSpy).toHaveBeenCalledWith(
          expect.objectContaining({ cyberDomainId: "domain-1" }),
        );
      });

      it("asks the user to confirm they may test a domain before its first test", async () => {
        const createSpy = haveDomains(cyberDomain({ authorized: false }));
        vi.mocked(confirmCyberAuthorization).mockResolvedValue(cyberDomain());
        renderLauncher();
        await screen.findByTestId("cyber-home-domain");

        await userEvent.click(screen.getByTestId("stub-chat-submit"));
        const confirm = await screen.findByTestId("cyber-authorize-confirm");

        expect(confirm).toBeDisabled();
        expect(createSpy).not.toHaveBeenCalled();

        await userEvent.click(screen.getByTestId("cyber-authorize-own"));
        await userEvent.click(screen.getByTestId("cyber-authorize-recorded"));
        await userEvent.click(confirm);

        await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
        expect(confirmCyberAuthorization).toHaveBeenCalledWith(
          "domain-1",
          "wording-1",
        );
      });
    });
  });

  it("clears the stored Home draft when a /model command is handled", async () => {
    const createSpy = vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    );
    sessionStorage.setItem(HOME_PROMPT_DRAFT_KEY, "/model deepseek-pro");
    mockStubSubmitMessage = "/model deepseek-pro";
    try {
      renderLauncher();
      const user = userEvent.setup();

      await user.click(screen.getByTestId("stub-chat-submit"));

      expect(mockSwitchAndLog).toHaveBeenCalledWith(null, "deepseek-pro");
      expect(createSpy).not.toHaveBeenCalled();
      expect(sessionStorage.getItem(HOME_PROMPT_DRAFT_KEY)).toBeNull();
    } finally {
      mockStubSubmitMessage = "hello world";
      sessionStorage.removeItem(HOME_PROMPT_DRAFT_KEY);
    }
  });

  it("creates a conversation with just the typed query and navigates when no workspace is selected", async () => {
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(mockMarkAutomationSetupHandoff).not.toHaveBeenCalled();

    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        initialUserMsg: "hello world",
        metadata: null,
      }),
    );
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith("/conversations/conv-abc"),
    );
  });

  it("disables the chat input and won't create a conversation when no LLM is configured", async () => {
    mockUseLlmConfigured.mockReturnValue({
      isConfigured: false,
      isLoading: false,
    });
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());

    renderLauncher();

    // The send is disabled, so the agent can't be handed a request it can't run.
    expect(screen.getByTestId("stub-chat-submit")).toBeDisabled();
    expect(createSpy).not.toHaveBeenCalled();
    // Plugins can still be picked from the + menu, as with the former chip.
    expect(
      screen.getByTestId("open-plugin-picker-menu-item"),
    ).toBeInTheDocument();
  });

  it("passes the picked workspace path as working_dir on a local backend", async () => {
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({ app_conversation_id: "conv-ws" }),
      );

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        initialUserMsg: "hello world",
        metadata: null,
        workingDirOverride: "/p/app",
        workspaceMode: "local_repo",
      }),
    );
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith("/conversations/conv-ws"),
    );
  });

  it("omits a stale host workspace override on an isolated backend", async () => {
    mockUseConversationWorkspace.mockImplementation(() => ({
      isolated: mockIsolated,
      unsupportedMessage: mockIsolated ? "isolated-unsupported" : null,
    }));
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({ app_conversation_id: "conv-iso" }),
      );

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );

    mockIsolated = true;
    await user.click(screen.getByTestId("workspace-mode-selector"));
    await user.click(
      screen.getByTestId("workspace-mode-selector-option-new_worktree"),
    );
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy.mock.calls[0]?.[0]).toMatchObject({
      initialUserMsg: "hello world",
      metadata: null,
      workingDirOverride: undefined,
      workspaceMode: undefined,
    });
  });

  it("passes the picked workspace path with new-worktree mode when selected", async () => {
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({ app_conversation_id: "conv-wt" }),
      );

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );
    expect(screen.getByTestId("workspace-mode-selector")).toHaveTextContent(
      "COMMON$WORKSPACE_MODE_LOCAL_REPO",
    );

    await user.click(screen.getByTestId("workspace-mode-selector"));
    await user.click(
      screen.getByTestId("workspace-mode-selector-option-new_worktree"),
    );
    expect(screen.getByTestId("workspace-mode-selector")).toHaveTextContent(
      "COMMON$WORKSPACE_MODE_NEW_WORKTREE",
    );
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        initialUserMsg: "hello world",
        metadata: null,
        workingDirOverride: "/p/app",
        workspaceMode: "new_worktree",
      }),
    );
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith("/conversations/conv-wt"),
    );
  });

  it("starts a Docker conversation when the server offers Docker", async () => {
    mockUseConversationWorkspace.mockReturnValue({
      isolated: false,
      dockerSelectable: true,
      unsupportedMessage: null,
    });
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({ app_conversation_id: "conv-docker" }),
      );
    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );
    await user.click(screen.getByTestId("workspace-mode-selector"));
    await user.click(
      screen.getByTestId("workspace-mode-selector-option-docker_container"),
    );
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() =>
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({ workspaceMode: "docker_container" }),
      ),
    );
  });

  it("falls back from a remembered Docker mode the server does not offer", async () => {
    writeStoredLocalWorkspaceMode("docker_container");
    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );

    expect(screen.getByTestId("workspace-mode-selector")).toHaveTextContent(
      "COMMON$WORKSPACE_MODE_LOCAL_REPO",
    );
    await user.click(screen.getByTestId("workspace-mode-selector"));
    expect(
      screen.getByTestId("workspace-mode-selector-option-docker_container"),
    ).toBeDisabled();
  });

  it("starts on the Settings → Runtime default", async () => {
    writeStoredLocalWorkspaceMode("new_worktree");
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
      ...MOCK_DEFAULT_USER_SETTINGS,
      conversation_settings: { default_runtime: "docker" },
    });
    mockUseConversationWorkspace.mockReturnValue({
      isolated: false,
      dockerSelectable: true,
      unsupportedMessage: null,
    });
    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );

    await waitFor(() =>
      expect(screen.getByTestId("workspace-mode-selector")).toHaveTextContent(
        "COMMON$WORKSPACE_MODE_DOCKER_CONTAINER",
      ),
    );
  });

  it("shows all environment options before a workspace is opened with Worktree disabled", async () => {
    mockUseConversationWorkspace.mockReturnValue({
      isolated: false,
      dockerSelectable: true,
      unsupportedMessage: null,
    });
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({ app_conversation_id: "conv-no-ws" }),
      );
    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("workspace-mode-selector"));
    expect(
      screen
        .getAllByRole("menuitemradio")
        .map((option) => option.getAttribute("data-testid")),
    ).toEqual([
      "workspace-mode-selector-option-local_repo",
      "workspace-mode-selector-option-new_worktree",
      "workspace-mode-selector-option-docker_container",
    ]);
    expect(
      screen.getByTestId("workspace-mode-selector-option-new_worktree"),
    ).toBeDisabled();
    await user.click(
      screen.getByTestId("workspace-mode-selector-option-docker_container"),
    );
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() =>
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({ workspaceMode: "docker_container" }),
      ),
    );
    expect(createSpy.mock.calls[0][0]).not.toHaveProperty("workingDir");
  });

  it("keeps a remembered Docker mode while server_info is still loading", async () => {
    writeStoredLocalWorkspaceMode("docker_container");
    mockUseConversationWorkspace.mockReturnValue({
      isolated: false,
      dockerSelectable: false,
      serverInfoLoading: true,
      unsupportedMessage: null,
    });
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({ app_conversation_id: "conv-pending" }),
      );
    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() =>
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({ workspaceMode: "docker_container" }),
      ),
    );
  });

  it("restores and updates the last selected local workspace mode", async () => {
    writeStoredLocalWorkspaceMode("new_worktree");
    const { unmount } = renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );

    expect(screen.getByTestId("workspace-mode-selector")).toHaveTextContent(
      "COMMON$WORKSPACE_MODE_NEW_WORKTREE",
    );

    await user.click(screen.getByTestId("workspace-mode-selector"));
    await user.click(
      screen.getByTestId("workspace-mode-selector-option-local_repo"),
    );
    expect(screen.getByTestId("workspace-mode-selector")).toHaveTextContent(
      "COMMON$WORKSPACE_MODE_LOCAL_REPO",
    );

    unmount();
    renderLauncher();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(await screen.findByTestId("workspace-option-browse"));
    await user.click(
      await screen.findByTestId("stub-workspace-dialog-confirm"),
    );

    expect(screen.getByTestId("workspace-mode-selector")).toHaveTextContent(
      "COMMON$WORKSPACE_MODE_LOCAL_REPO",
    );
  });

  it("disables the local workspace launcher when the agent server is too old", async () => {
    vi.spyOn(WorkspacesService, "listWorkspaces").mockRejectedValue({
      code: "AGENT_SERVER_VERSION_TOO_OLD",
      feature: "workspaces",
      requiredVersion: "1.23.0",
      actualVersion: "1.22.1",
    });

    renderLauncher();
    const user = userEvent.setup();
    await waitFor(() =>
      expect(screen.getByTestId("open-workspace-button")).toBeDisabled(),
    );
    const button = screen.getByTestId("open-workspace-button");
    await user.hover(button.parentElement ?? button);

    expect(
      await screen.findByText("HOME$WORKSPACES_UNSUPPORTED_AGENT_SERVER"),
    ).toBeInTheDocument();
  });

  it("allows Automate mode on cloud backends", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());

    renderLauncher();
    const user = userEvent.setup();

    expect(
      screen.queryByText("HOME$AUTOMATE_LOCAL_BACKEND_ONLY"),
    ).not.toBeInTheDocument();
    await user.click(screen.getByTestId("home-launcher-mode-automate"));

    expect(screen.getByTestId("home-launcher-mode-automate")).toHaveAttribute(
      "aria-checked",
      "true",
    );
    expect(screen.getByTestId("stub-chat-submit")).toHaveAttribute(
      "data-placeholder",
      "HOME$AUTOMATE_PROMPT_PLACEHOLDER",
    );

    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({ automationSetup: true }),
    );
  });

  it("passes the picked repository + branch payload on a cloud backend", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    mockConnectedGitHub();
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({ app_conversation_id: "conv-repo" }),
      );

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-repository-button"));
    await user.click(await screen.findByTestId("repository-option-search"));
    await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        initialUserMsg: "hello world",
        metadata: {
          selected_repository: "org/repo",
          selected_branch: "main",
          git_provider: "github",
        },
      }),
    );
    await waitFor(() =>
      expect(
        Object.values(useConversationLaunchStore.getState().launches),
      ).toEqual([expect.objectContaining({ targetId: "conv-repo" })]),
    );
  });

  it("remembers the picked repository when the home page is revisited", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    mockConnectedGitHub();
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());
    const user = userEvent.setup();
    const firstVisit = renderLauncher();
    await user.click(screen.getByTestId("open-repository-button"));
    await user.click(await screen.findByTestId("repository-option-search"));
    await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));
    firstVisit.unmount();

    renderLauncher();

    await waitFor(() =>
      expect(screen.getByTestId("open-repository-button")).toHaveTextContent(
        "org/repo",
      ),
    );
    expect(GitService.searchRepositoryBranches).toHaveBeenCalledWith(
      "org/repo",
      "github",
      "main",
      undefined,
      100,
      null,
    );
    await user.click(screen.getByTestId("stub-chat-submit"));
    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy.mock.lastCall?.[0]?.metadata).toEqual({
      selected_repository: "org/repo",
      selected_branch: "main",
      git_provider: "github",
    });
  });

  it.each([
    {
      description: "the repository can no longer be reached",
      arrange: () => {
        mockConnectedGitHub();
        vi.mocked(GitService.searchRepositoryBranches).mockRejectedValue(
          new Error("Not Found"),
        );
      },
    },
    {
      description: "the branch no longer exists",
      arrange: () => {
        mockConnectedGitHub();
        vi.mocked(GitService.searchRepositoryBranches).mockResolvedValue({
          items: [makeBranch("main-old")],
          next_page_id: null,
        });
      },
    },
    {
      description: "the provider is no longer connected",
      arrange: () => {
        vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
          MOCK_DEFAULT_USER_SETTINGS,
        );
      },
    },
  ])(
    "forgets a remembered repository when $description",
    async ({ arrange }) => {
      mockUseActiveBackend.mockReturnValue(cloudBackend);
      arrange();
      useHomeStore.getState().setRepositorySelection("cloud-id", {
        repository: {
          id: "1",
          full_name: "org/gone",
          git_provider: "github",
          is_public: false,
        },
        branch: makeBranch("main"),
        provider: "github",
      });
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockResolvedValue(makeConversationResponse());

      renderLauncher();

      await waitFor(() =>
        expect(screen.getByTestId("open-repository-button")).toHaveTextContent(
          "COMMON$NO_REPOSITORY",
        ),
      );
      expect(useHomeStore.getState().repositorySelections).toEqual({});
      await userEvent.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
      expect(
        createSpy.mock.lastCall?.[0]?.metadata?.selected_repository,
      ).toBeUndefined();
    },
  );

  it("clears the repository selection so later visits start without one", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    mockConnectedGitHub();
    const user = userEvent.setup();
    const firstVisit = renderLauncher();
    await user.click(screen.getByTestId("open-repository-button"));
    await user.click(await screen.findByTestId("repository-option-search"));
    await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));

    await user.click(screen.getByTestId("open-repository-button"));
    await user.click(await screen.findByTestId("repository-option-none"));

    expect(screen.getByTestId("open-repository-button")).toHaveTextContent(
      "COMMON$NO_REPOSITORY",
    );
    firstVisit.unmount();
    renderLauncher();
    expect(screen.getByTestId("open-repository-button")).toHaveTextContent(
      "COMMON$NO_REPOSITORY",
    );
  });

  it("keeps remembered repositories separate per cloud backend", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    mockConnectedGitHub();
    const user = userEvent.setup();
    const firstVisit = renderLauncher();
    await user.click(screen.getByTestId("open-repository-button"));
    await user.click(await screen.findByTestId("repository-option-search"));
    await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));
    firstVisit.unmount();

    mockUseActiveBackend.mockReturnValue({
      ...cloudBackend,
      backend: { ...cloudBackend.backend, id: "other-cloud-id" },
    });
    renderLauncher();

    expect(screen.getByTestId("open-repository-button")).toHaveTextContent(
      "COMMON$NO_REPOSITORY",
    );
  });

  it.each([
    { pick: "ops55", expected: "ops55" },
    { pick: "Deleted", expected: undefined },
  ])(
    "forwards only a valid home LLM choice ($pick) alongside the selected agent",
    async ({ pick, expected }) => {
      mockUseActiveBackend.mockReturnValue(cloudBackend);
      useModelStore.setState({ homeLlmProfile: pick });
      const queryClient = new QueryClient();
      queryClient.setQueryData(
        [...LLM_PROFILES_QUERY_KEYS.all, cloudBackend.backend.id, null],
        {
          profiles: [{ name: "ops55", model: "anthropic/claude-opus-5-5" }],
          active_profile: null,
        },
      );
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockResolvedValue(makeConversationResponse());
      renderLauncher(queryClient);
      await userEvent.click(screen.getByTestId("stub-chat-submit"));

      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
      expect(createSpy.mock.lastCall?.[0]?.llmProfile).toBe(expected);
      // Submission precedes plugin bookkeeping and the launch's global cleanup.
      // Finish that work before the next test seeds a new home selection.
      await waitFor(() =>
        expect(
          Object.values(useConversationLaunchStore.getState().launches),
        ).toEqual([expect.objectContaining({ targetId: "conv-abc" })]),
      );
    },
  );

  it("forwards a home reasoning effort override and clears it after launch", async () => {
    useModelStore.setState({
      homeReasoningSelection: { profileName: "default-llm", effort: "medium" },
    });
    const queryClient = new QueryClient();
    queryClient.setQueryData(
      [...LLM_PROFILES_QUERY_KEYS.all, localBackend.backend.id, null],
      {
        profiles: [{ name: "default-llm", model: "openai/o3" }],
        active_profile: "default-llm",
      },
    );
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());

    renderLauncher(queryClient);
    await userEvent.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy.mock.lastCall?.[0]?.selectedReasoningEffort).toBe(
      "medium",
    );
    await waitFor(() =>
      expect(useModelStore.getState().homeReasoningSelection).toBeNull(),
    );
  });

  it("does not pass query to createConversation when attachments are present", async () => {
    mockImages = [new File(["x"], "shot.png", { type: "image/png" })];
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());

    renderLauncher();
    const user = userEvent.setup();
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        metadata: null,
      }),
    );
    await waitFor(() =>
      expect(sendMessageWithAttachments).toHaveBeenCalledTimes(1),
    );
    expect(mockClearAllFiles).toHaveBeenCalled();
    await waitFor(() =>
      expect(mockNavigate).toHaveBeenCalledWith("/conversations/conv-abc"),
    );
  });

  it("surfaces a toast and skips navigation when conversation creation fails", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockRejectedValue(new Error("Network down"));

    renderLauncher();
    const user = userEvent.setup();
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(mockDisplayErrorToast).toHaveBeenCalled());
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("enqueues an optimistic pending message when cloud returns a start task", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({
          id: "start-task-1",
          app_conversation_id: null,
        }),
      );

    renderLauncher();
    const user = userEvent.setup();
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    await waitFor(() =>
      expect(enqueueHomeTaskPendingMessage).toHaveBeenCalledWith({
        conversationId: "task-start-task-1",
        text: "hello world",
        images: [],
        imagesMarkedUploadAsFile: [],
      }),
    );
    await waitFor(() =>
      expect(
        Object.values(useConversationLaunchStore.getState().launches),
      ).toEqual([expect.objectContaining({ targetId: "task-start-task-1" })]),
    );
  });

  it("does not hand the prompt back to a composer when a step after a successful create fails", async () => {
    // Arrange — the conversation exists; only the follow-up enqueue fails.
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    vi.spyOn(
      AgentServerConversationService,
      "createConversation",
    ).mockResolvedValue(
      makeConversationResponse({
        id: "start-task-1",
        app_conversation_id: null,
      }),
    );
    enqueueHomeTaskPendingMessage.mockRejectedValue(new Error("Queue down"));

    // Act
    renderLauncher();
    await userEvent.setup().click(screen.getByTestId("stub-chat-submit"));

    // Assert — the prompt already belongs to the new conversation, so
    // restoring it would replay it into that conversation's composer.
    await waitFor(() =>
      expect(mockDisplayErrorToast).toHaveBeenCalledWith("Queue down"),
    );
    expect(mockRestoreMessageToInputIfEmpty).not.toHaveBeenCalled();
  });

  it("defers attachments and enqueues an optimistic pending message for cloud start tasks", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    mockImages = [new File(["x"], "shot.png", { type: "image/png" })];
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(
        makeConversationResponse({
          id: "start-task-2",
          app_conversation_id: null,
        }),
      );

    renderLauncher();
    const user = userEvent.setup();
    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        metadata: null,
      }),
    );
    expect(sendMessageWithAttachments).not.toHaveBeenCalled();
    await waitFor(() =>
      expect(enqueueHomeTaskPendingMessage).toHaveBeenCalledWith({
        conversationId: "task-start-task-2",
        text: "hello world",
        images: mockImages,
        imagesMarkedUploadAsFile: [],
      }),
    );
    await waitFor(() =>
      expect(
        Object.values(useConversationLaunchStore.getState().launches),
      ).toEqual([expect.objectContaining({ targetId: "task-start-task-2" })]),
    );
  });

  it.each([
    {
      name: "code mode with plugins picked from the + menu",
      prepare: async () => {
        expect(
          screen.queryByTestId("open-plugin-picker"),
        ).not.toBeInTheDocument();
        await userEvent.click(
          screen.getByTestId("open-plugin-picker-menu-item"),
        );
        await userEvent.click(await screen.findByTestId("stub-plugin-pick"));
        expect(screen.getByTestId("plugin-picker-count")).toHaveTextContent(
          "1",
        );
      },
      expectedPlugins: [{ source: "github:o/a", ref: null, repo_path: null }],
      expectedAutomationSetup: false,
      marksAutomationSetup: false,
    },
    {
      name: "automate mode",
      prepare: async () => {
        await userEvent.click(
          screen.getByTestId("home-launcher-mode-automate"),
        );
      },
      expectedPlugins: undefined,
      expectedAutomationSetup: true,
      marksAutomationSetup: true,
    },
  ])(
    "creates a conversation in $name",
    async ({
      prepare,
      expectedPlugins,
      expectedAutomationSetup,
      marksAutomationSetup,
    }) => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockResolvedValue(makeConversationResponse());

      renderLauncher();

      await prepare();
      await userEvent.click(screen.getByTestId("stub-chat-submit"));

      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
      expect(createSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          initialUserMsg: "hello world",
          plugins: expectedPlugins,
          automationSetup: expectedAutomationSetup,
          metadata: null,
        }),
      );
      if (marksAutomationSetup) {
        // Marked once the create mutation settles, after the call above.
        await waitFor(() =>
          expect(mockMarkAutomationSetupHandoff).toHaveBeenCalledWith(
            "conv-abc",
          ),
        );
      } else {
        expect(mockMarkAutomationSetupHandoff).not.toHaveBeenCalled();
      }
    },
  );

  it("renders the recommended automations rail above pinned activity in Automate mode", async () => {
    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("home-launcher-mode-automate"));

    expect(
      screen.getByTestId("recommended-automations-rail"),
    ).toBeInTheDocument();
  });

  // @spec HL-002 — Dismissing Home's rail removes it and persists the choice.
  it("renders recommended automations rail by default and hides it when dismissed", async () => {
    const user = userEvent.setup();
    renderLauncher();

    expect(
      screen.getByTestId("recommended-automations-rail"),
    ).toBeInTheDocument();

    const dismissBtn = screen.getByTestId(
      "recommended-automations-rail-dismiss",
    );
    await user.click(dismissBtn);

    expect(
      screen.queryByTestId("recommended-automations-rail"),
    ).not.toBeInTheDocument();
    expect(
      window.localStorage.getItem(
        HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_STORAGE_KEY,
      ),
    ).toBe("true");
  });

  // @spec HL-002 — A stored dismissal keeps the rail off Home.
  it("does not render recommended automations rail when previously dismissed", () => {
    window.localStorage.setItem(
      HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_STORAGE_KEY,
      "true",
    );

    renderLauncher();

    expect(
      screen.queryByTestId("recommended-automations-rail"),
    ).not.toBeInTheDocument();
  });

  it("suppresses route-at-start on a home send after a home model pick, and clears the pending pick (#19138)", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
      ...MOCK_DEFAULT_USER_SETTINGS,
      run_router_at_conversation_start: true,
    });
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());

    markHomeModelPick(cloudBackend.backend.id, cloudBackend.orgId);

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy.mock.lastCall?.[0]).toMatchObject({
      initialUserMsg: "hello world",
      suppressRouterAtStart: true,
    });
    // The pick is cleared once the create resolves, after the spy records
    // the call, so wait for it rather than reading it on the same tick.
    await waitFor(() =>
      expect(
        hasPendingHomeModelPick(cloudBackend.backend.id, cloudBackend.orgId),
      ).toBe(false),
    );
  });

  it("preserves the pending home model pick when the home launch fails so a retry still suppresses (#19138)", async () => {
    mockUseActiveBackend.mockReturnValue(cloudBackend);
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockRejectedValueOnce(new Error("agent-server 500"))
      .mockResolvedValueOnce(makeConversationResponse());

    markHomeModelPick(cloudBackend.backend.id, cloudBackend.orgId);

    renderLauncher();
    const user = userEvent.setup();

    // First home send rejects — pending pick must remain set for the retry.
    await user.click(screen.getByTestId("stub-chat-submit"));
    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(
      hasPendingHomeModelPick(cloudBackend.backend.id, cloudBackend.orgId),
    ).toBe(true);

    // Return to the composer from the failed-launch view and retry.
    await user.click(
      await screen.findByRole("button", { name: "BUTTON$EDIT" }),
    );
    await user.click(screen.getByTestId("stub-chat-submit"));
    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(2));
    expect(createSpy.mock.lastCall?.[0]).toMatchObject({
      initialUserMsg: "hello world",
      suppressRouterAtStart: true,
    });
    // The pick is cleared once the create resolves, after the spy records
    // the call, so wait for it rather than reading it on the same tick.
    await waitFor(() =>
      expect(
        hasPendingHomeModelPick(cloudBackend.backend.id, cloudBackend.orgId),
      ).toBe(false),
    );
  });

  it("does not carry a home model pick across a backend or org switch (#19138)", async () => {
    // Pick was made under (local-id, null), then user switches to (cloud-id, org-a).
    markHomeModelPick(localBackend.backend.id, localBackend.orgId);
    mockUseActiveBackend.mockReturnValue({
      ...cloudBackend,
      orgId: "org-a",
    });
    const createSpy = vi
      .spyOn(AgentServerConversationService, "createConversation")
      .mockResolvedValue(makeConversationResponse());

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("stub-chat-submit"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy.mock.lastCall?.[0]).not.toHaveProperty(
      "suppressRouterAtStart",
    );
  });

  it("opens the Add workspaces modal from New folder and selects the added workspace", async () => {
    const addWorkspacesSpy = vi
      .spyOn(WorkspacesService, "addWorkspaces")
      .mockResolvedValue({
        workspaces: [{ id: "/p/new-dir", name: "new-dir", path: "/p/new-dir" }],
        workspaceParents: [],
      });

    renderLauncher();
    const user = userEvent.setup();

    await user.click(screen.getByTestId("open-workspace-button"));
    await user.click(screen.getByTestId("workspace-option-new-folder"));

    expect(
      screen.getByRole("dialog", { name: "HOME$ADD_WORKSPACES_TITLE" }),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("stub-workspace-dialog-confirm"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("stub-folder-browser-add"));

    await waitFor(() =>
      expect(addWorkspacesSpy).toHaveBeenCalledWith([
        { id: "/p/new-dir", name: "new-dir", path: "/p/new-dir" },
      ]),
    );
    await waitFor(() =>
      expect(screen.getByTestId("open-workspace-button")).toHaveTextContent(
        "new-dir",
      ),
    );
  });

  describe("GitLab relay opt-in", () => {
    const selectPrivateGitLabRepo = async (
      user: ReturnType<typeof userEvent.setup>,
    ) => {
      await user.click(screen.getByTestId("open-repository-button"));
      await user.click(await screen.findByTestId("repository-option-search"));
      await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));
    };

    beforeEach(() => {
      mockUseActiveBackend.mockReturnValue(cloudBackend);
      vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
        ...MOCK_DEFAULT_USER_SETTINGS,
        provider_tokens_set: { github: null, gitlab: null },
      });
      vi.spyOn(GitService, "searchRepositoryBranches").mockResolvedValue({
        items: [makeBranch("main")],
        next_page_id: null,
      });
      useHomeStore.getState().clearRepositorySelection("cloud-id");
      mockRepoSelection = privateGitLabRepoSelection;
      mockGetGitLabRelayAvailability.mockResolvedValue({
        available: true,
        git_provider_id: 7,
      });
    });

    it("renders an unchecked opt-in and keeps the default payload when left unchecked", async () => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockResolvedValue(makeConversationResponse());
      renderLauncher();
      const user = userEvent.setup();

      await selectPrivateGitLabRepo(user);
      const relay = await screen.findByTestId("gitlab-relay-use-checkbox");
      expect(relay).not.toBeChecked();
      expect(
        screen.queryByTestId("gitlab-relay-allow-push-checkbox"),
      ).not.toBeInTheDocument();
      await user.click(screen.getByTestId("stub-chat-submit"));

      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
      const options = createSpy.mock.lastCall?.[0];
      expect(options).toMatchObject({
        initialUserMsg: "hello world",
        metadata: {
          selected_repository: "group/private",
          selected_branch: "main",
          git_provider: "gitlab",
        },
      });
      expect(options).not.toHaveProperty("gitlabBroker");
    });

    it("offers the relay only for the matching GitLab connection", async () => {
      const configSpy = vi
        .spyOn(CloudSettingsService, "fetchCloudIntegrationsConfig")
        .mockResolvedValue({
          providersConfigured: ["gitlab"],
          isJiraEnabled: false,
          isJiraDcEnabled: false,
          isLinearEnabled: false,
          isSlackEnabled: false,
          deploymentMode: null,
          isOrgMcpServersEnabled: false,
          isAgentProfilesEnabled: false,
          isServiceAccountsEnabled: false,
          isOauthV2LoginEnabled: true,
          isModelRouterEnabled: false,
          isFactoriesEnabled: false,
        });
      const providersSpy = vi
        .spyOn(CloudGitProvidersService, "listCloudGitProviders")
        .mockResolvedValue([
          {
            id: 7,
            title: "GitLab (relay)",
            providerType: "gitlab",
            connected: true,
            needsReconnect: false,
          },
          {
            id: 9,
            title: "GitLab (other)",
            providerType: "gitlab",
            connected: true,
            needsReconnect: false,
          },
        ]);
      const withConnection = (gitProviderId: number): StubRepoSelection => ({
        ...privateGitLabRepoSelection,
        repository: {
          ...privateGitLabRepoSelection.repository,
          git_provider_id: gitProviderId,
        },
      });

      try {
        const createSpy = vi
          .spyOn(AgentServerConversationService, "createConversation")
          .mockResolvedValue(makeConversationResponse());
        mockRepoSelection = withConnection(7);
        renderLauncher();
        const user = userEvent.setup();

        await selectPrivateGitLabRepo(user);
        expect(
          await screen.findByTestId("gitlab-relay-use-checkbox"),
        ).toBeInTheDocument();
        expect(mockGetGitLabRelayAvailability).toHaveBeenCalledTimes(1);

        mockRepoSelection = withConnection(9);
        await user.click(screen.getByTestId("open-repository-button"));
        await user.click(await screen.findByTestId("repository-option-search"));
        await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));

        expect(
          screen.queryByTestId("gitlab-relay-opt-in"),
        ).not.toBeInTheDocument();
        expect(mockGetGitLabRelayAvailability).toHaveBeenCalledTimes(1);

        await user.click(screen.getByTestId("stub-chat-submit"));

        await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
        const options = createSpy.mock.lastCall?.[0];
        expect(options).toMatchObject({
          initialUserMsg: "hello world",
          metadata: {
            selected_repository: "group/private",
            selected_branch: "main",
            git_provider: "gitlab",
            git_provider_id: 9,
          },
        });
        expect(options).not.toHaveProperty("gitlabBroker");
      } finally {
        configSpy.mockRestore();
        providersSpy.mockRestore();
      }
    });

    it.each([
      { allowPush: false, access: "read" },
      { allowPush: true, access: "read_write" },
    ])(
      "sends a $access relay selection when opted in (allow push: $allowPush)",
      async ({ allowPush, access }) => {
        const createSpy = vi
          .spyOn(AgentServerConversationService, "createConversation")
          .mockResolvedValue(makeConversationResponse());
        renderLauncher();
        const user = userEvent.setup();

        await selectPrivateGitLabRepo(user);
        await user.click(
          await screen.findByTestId("gitlab-relay-use-checkbox"),
        );
        if (allowPush) {
          await user.click(
            screen.getByTestId("gitlab-relay-allow-push-checkbox"),
          );
        }
        await user.click(screen.getByTestId("stub-chat-submit"));

        await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
        expect(createSpy.mock.lastCall?.[0]).toMatchObject({
          initialUserMsg: "hello world",
          metadata: {
            selected_repository: "group/private",
            selected_branch: "main",
            git_provider: "gitlab",
          },
          gitlabBroker: {
            project: "group/private",
            access,
            gitProviderId: 7,
          },
        });
      },
    );

    it.each([
      {
        name: "the repository is public",
        selection: {
          ...privateGitLabRepoSelection,
          repository: {
            ...privateGitLabRepoSelection.repository,
            is_public: true,
          },
        },
      },
      {
        name: "the repository is not on GitLab",
        selection: githubRepoSelection,
      },
    ])(
      "does not probe or render the opt-in when $name",
      async ({ selection }) => {
        mockRepoSelection = selection;
        renderLauncher();
        const user = userEvent.setup();

        await selectPrivateGitLabRepo(user);

        expect(screen.getByTestId("open-repository-button")).toHaveTextContent(
          selection.repository.full_name,
        );
        expect(mockGetGitLabRelayAvailability).not.toHaveBeenCalled();
        expect(
          screen.queryByTestId("gitlab-relay-opt-in"),
        ).not.toBeInTheDocument();
      },
    );

    it.each([
      {
        name: "the route is missing (older deployment)",
        arrange: () =>
          mockGetGitLabRelayAvailability.mockRejectedValue(
            Object.assign(new Error("Not Found"), {
              name: "HttpError",
              status: 404,
            }),
          ),
      },
      {
        name: "the org is not eligible",
        arrange: () =>
          mockGetGitLabRelayAvailability.mockResolvedValue({
            available: false,
          }),
      },
    ])("hides the opt-in when $name", async ({ arrange }) => {
      arrange();
      renderLauncher();
      const user = userEvent.setup();

      await selectPrivateGitLabRepo(user);

      await waitFor(() =>
        expect(mockGetGitLabRelayAvailability).toHaveBeenCalledTimes(1),
      );
      expect(
        screen.queryByTestId("gitlab-relay-opt-in"),
      ).not.toBeInTheDocument();
    });

    it("resets the opt-in when the repository is re-selected", async () => {
      renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));
      expect(screen.getByTestId("gitlab-relay-use-checkbox")).toBeChecked();

      await user.click(screen.getByTestId("open-repository-button"));
      await user.click(await screen.findByTestId("repository-option-search"));
      await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));

      expect(
        await screen.findByTestId("gitlab-relay-use-checkbox"),
      ).not.toBeChecked();
    });

    it("resets the opt-in and re-probes when the active org changes", async () => {
      const { rerender } = renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));
      expect(screen.getByTestId("gitlab-relay-use-checkbox")).toBeChecked();

      mockUseActiveBackend.mockReturnValue({ ...cloudBackend, orgId: "org-b" });
      rerender(<HomeChatLauncher />);

      await waitFor(() =>
        expect(mockGetGitLabRelayAvailability).toHaveBeenCalledTimes(2),
      );
      expect(
        await screen.findByTestId("gitlab-relay-use-checkbox"),
      ).not.toBeChecked();
    });

    const httpError = (status: number, response: unknown) =>
      Object.assign(new Error(`HTTP request failed (${status})`), {
        name: "HttpError",
        status,
        response,
      });
    const relayRefusal = (status = 403) =>
      httpError(status, {
        detail: {
          code: "gitlab_relay_route_unavailable",
          message: "The GitLab relay is not available for this repository.",
        },
      });

    const launchIdFromNavigation = () => {
      const target = mockNavigate.mock.calls
        .map(([path]) => String(path))
        .reverse()
        .find((path) => path.startsWith("/conversations/launch-"));
      if (!target) throw new Error("no client launch navigation");
      return target.slice("/conversations/".length);
    };

    // The real route: a cloud launch navigates to /conversations/<launch-id>,
    // which unmounts the home launcher and mounts ConversationLaunchView; its
    // Edit navigates back home, remounting a fresh launcher.
    const editThroughLaunchRoute = async (
      user: ReturnType<typeof userEvent.setup>,
      launcher: ReturnType<typeof renderLauncher>,
    ) => {
      const launchId = launchIdFromNavigation();
      await waitFor(() =>
        expect(
          useConversationLaunchStore.getState().launches[launchId]?.error,
        ).toBeTruthy(),
      );
      launcher.unmount();
      const launchView = render(<ConversationLaunchView launchId={launchId} />);
      await user.click(
        await screen.findByRole("button", { name: "BUTTON$EDIT" }),
      );
      expect(mockNavigate).toHaveBeenCalledWith("/conversations");
      launchView.unmount();
      return renderLauncher();
    };

    // Deliver probe results synchronously so the tests can wait on query state.
    beforeEach(() => {
      notifyManager.setScheduler((callback) => callback());
    });
    afterEach(() => {
      notifyManager.setScheduler((callback) => setTimeout(callback, 0));
    });

    const settleProbe = () =>
      waitFor(() => {
        const probes = lastQueryClient
          .getQueryCache()
          .findAll({ queryKey: ["gitlab-relay", "availability"] });
        expect(probes.length).toBeGreaterThan(0);
        for (const probe of probes) {
          expect(probe.state.fetchStatus).toBe("idle");
          expect(probe.state.status).not.toBe("pending");
        }
      });

    it("keeps the relay choice and the server's message on a coded relay refusal, and stops the next send", async () => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockRejectedValueOnce(relayRefusal(403))
        .mockResolvedValue(makeConversationResponse());
      renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));

      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));

      const launchId = launchIdFromNavigation();
      // The failed-launch view owns the error, worded by the server, once.
      await waitFor(() =>
        expect(
          useConversationLaunchStore.getState().launches[launchId]?.error,
        ).toBe("The GitLab relay is not available for this repository."),
      );
      expect(mockDisplayErrorToast).not.toHaveBeenCalled();

      await user.click(
        await screen.findByRole("button", { name: "BUTTON$EDIT" }),
      );
      expect(
        await screen.findByTestId("gitlab-relay-use-checkbox"),
      ).toBeChecked();
      expect(screen.getByTestId("gitlab-relay-invalid")).toBeInTheDocument();

      // Clicking Send again cannot silently go direct.
      mockRestoreMessageToInputIfEmpty.mockClear();
      await user.click(screen.getByTestId("stub-chat-submit"));
      expect(createSpy).toHaveBeenCalledTimes(1);
      expect(mockDisplayErrorToast).toHaveBeenCalledWith(
        "HOME$GITLAB_RELAY_SELECTION_INVALID",
      );
      expect(mockRestoreMessageToInputIfEmpty).toHaveBeenCalledWith(
        "hello world",
      );

      // Unchecking is the explicit choice to launch direct.
      await user.click(screen.getByTestId("gitlab-relay-use-checkbox"));
      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(2));
      expect(createSpy.mock.lastCall?.[0]).not.toHaveProperty("gitlabBroker");
    });

    it.each([
      {
        name: "401",
        error: () => httpError(401, { detail: "Session expired" }),
        message: "Session expired",
      },
      {
        name: "422",
        error: () =>
          httpError(422, {
            detail: [{ loc: ["body", "title"], msg: "Title too long" }],
          }),
        message: "Title too long",
      },
      {
        name: "uncoded 503",
        error: () => httpError(503, { detail: "Service Unavailable" }),
        message: "Service Unavailable",
      },
    ])(
      "treats an ordinary $name as a launch failure, keeping the relay for the retry",
      async ({ error, message }) => {
        const createSpy = vi
          .spyOn(AgentServerConversationService, "createConversation")
          .mockRejectedValueOnce(error())
          .mockResolvedValue(makeConversationResponse());
        renderLauncher();
        const user = userEvent.setup();
        await selectPrivateGitLabRepo(user);
        await user.click(
          await screen.findByTestId("gitlab-relay-use-checkbox"),
        );
        await user.click(
          screen.getByTestId("gitlab-relay-allow-push-checkbox"),
        );

        await user.click(screen.getByTestId("stub-chat-submit"));
        await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
        const launchId = launchIdFromNavigation();
        await waitFor(() =>
          expect(
            useConversationLaunchStore.getState().launches[launchId]?.error,
          ).toBe(message),
        );
        expect(
          useConversationLaunchStore.getState().launches[launchId]?.gitlabRelay
            ?.rejected,
        ).toBeFalsy();
        expect(mockDisplayErrorToast).not.toHaveBeenCalled();

        await user.click(
          await screen.findByRole("button", { name: "BUTTON$EDIT" }),
        );
        expect(
          await screen.findByTestId("gitlab-relay-use-checkbox"),
        ).toBeChecked();
        expect(
          screen.queryByTestId("gitlab-relay-invalid"),
        ).not.toBeInTheDocument();

        await user.click(screen.getByTestId("stub-chat-submit"));
        await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(2));
        expect(createSpy.mock.lastCall?.[0]).toMatchObject({
          gitlabBroker: {
            project: "group/private",
            access: "read_write",
            gitProviderId: 7,
          },
        });
      },
    );

    it("classifies a coded relay 503 as a refusal", async () => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockRejectedValueOnce(relayRefusal(503));
      renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));

      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
      const launchId = launchIdFromNavigation();
      await waitFor(() =>
        expect(
          useConversationLaunchStore.getState().launches[launchId]?.gitlabRelay,
        ).toMatchObject({ access: "read", gitProviderId: 7, rejected: true }),
      );
      expect(mockDisplayErrorToast).not.toHaveBeenCalled();
    });

    it("retries a failed cloud launch through the same relay after Edit across unmount/remount", async () => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockRejectedValueOnce(httpError(500, { detail: "Sandbox capacity" }))
        .mockResolvedValue(makeConversationResponse());
      const launcher = renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));
      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));

      await editThroughLaunchRoute(user, launcher);

      expect(
        await screen.findByTestId("gitlab-relay-use-checkbox"),
      ).toBeChecked();
      await settleProbe();
      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(2));
      expect(createSpy.mock.lastCall?.[0]).toMatchObject({
        metadata: { selected_repository: "group/private" },
        gitlabBroker: {
          project: "group/private",
          access: "read",
          gitProviderId: 7,
        },
      });
    });

    it("stops pending an explicit choice after a relay refusal, across unmount/remount", async () => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockRejectedValueOnce(relayRefusal(503))
        .mockResolvedValue(makeConversationResponse());
      const launcher = renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));
      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));

      // Relay no longer offered at all: the flagged choice still renders so
      // unchecking stays the explicit way to go direct.
      mockGetGitLabRelayAvailability.mockResolvedValue({ available: false });
      await editThroughLaunchRoute(user, launcher);
      expect(mockDisplayErrorToast).not.toHaveBeenCalled();
      expect(
        await screen.findByTestId("gitlab-relay-use-checkbox"),
      ).toBeChecked();
      expect(screen.getByTestId("gitlab-relay-invalid")).toBeInTheDocument();
      await settleProbe();

      mockRestoreMessageToInputIfEmpty.mockClear();
      await user.click(screen.getByTestId("stub-chat-submit"));
      await user.click(screen.getByTestId("stub-chat-submit"));
      expect(createSpy).toHaveBeenCalledTimes(1);
      expect(mockRestoreMessageToInputIfEmpty).toHaveBeenCalledWith(
        "hello world",
      );

      await user.click(screen.getByTestId("gitlab-relay-use-checkbox"));
      expect(
        screen.queryByTestId("gitlab-relay-opt-in"),
      ).not.toBeInTheDocument();
      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(2));
      expect(createSpy.mock.lastCall?.[0]).not.toHaveProperty("gitlabBroker");
    });

    it("hands a stale relay choice back without launching, keeping the draft and attachments", async () => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockRejectedValueOnce(httpError(500, { detail: "Sandbox capacity" }))
        .mockResolvedValue(makeConversationResponse());
      const launcher = renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));
      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));

      // The org's relay route changed while the launch failed.
      mockGetGitLabRelayAvailability.mockResolvedValue({
        available: true,
        git_provider_id: 9,
      });
      await editThroughLaunchRoute(user, launcher);
      await waitFor(() =>
        expect(mockGetGitLabRelayAvailability).toHaveBeenCalledTimes(2),
      );
      await settleProbe();

      mockImages = [new File(["img"], "shot.png", { type: "image/png" })];
      mockClearAllFiles.mockClear();
      mockRestoreMessageToInputIfEmpty.mockClear();
      await user.click(screen.getByTestId("stub-chat-submit"));

      expect(createSpy).toHaveBeenCalledTimes(1);
      expect(mockDisplayErrorToast).toHaveBeenCalledWith(
        "HOME$GITLAB_RELAY_SELECTION_INVALID",
      );
      expect(mockRestoreMessageToInputIfEmpty).toHaveBeenCalledWith(
        "hello world",
      );
      expect(mockClearAllFiles).not.toHaveBeenCalled();
      expect(
        await screen.findByTestId("gitlab-relay-invalid"),
      ).toBeInTheDocument();
    });

    it("does not apply a handed-off relay choice to another repository", async () => {
      const createSpy = vi
        .spyOn(AgentServerConversationService, "createConversation")
        .mockRejectedValueOnce(relayRefusal(403))
        .mockResolvedValue(makeConversationResponse());
      const launcher = renderLauncher();
      const user = userEvent.setup();
      await selectPrivateGitLabRepo(user);
      await user.click(await screen.findByTestId("gitlab-relay-use-checkbox"));
      await user.click(screen.getByTestId("stub-chat-submit"));
      await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));

      await editThroughLaunchRoute(user, launcher);
      mockRepoSelection = {
        ...privateGitLabRepoSelection,
        repository: {
          ...privateGitLabRepoSelection.repository,
          id: "43",
          full_name: "group/other",
        },
      };
      await user.click(screen.getByTestId("open-repository-button"));
      await user.click(await screen.findByTestId("repository-option-search"));
      await user.click(await screen.findByTestId("stub-repo-dialog-confirm"));

      expect(
        await screen.findByTestId("gitlab-relay-use-checkbox"),
      ).not.toBeChecked();
      expect(useGitLabRelayHandoffStore.getState().intent).toBeNull();
    });
  });
});
