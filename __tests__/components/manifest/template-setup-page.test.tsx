import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { AUTOMATION_CATALOG } from "@openhands/extensions/automations";
import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import AutomationService from "#/api/automation-service/automation-service.api";
import { MemoryRouter } from "react-router";
import { TemplateSetupPage } from "#/components/features/manifest/template-setup-page";
import {
  PENDING_AUTOMATION_SETUP_ID,
  clearAutomationFormSession,
  getAutomationFormSession,
} from "#/api/automation-form-session";
import type { useNativeGitIntegrations } from "#/hooks/query/use-native-git-integrations";
import { SUPER_ADMIN_SETUP_STEP_EVENT } from "#/components/features/setup-guide/super-admin-setup-step-event";
import { I18nKey } from "#/i18n/declaration";
import type {
  SetupIntegrationStatus,
  SetupPrerequisitesResult,
} from "#/hooks/query/use-manifest-prerequisites";
import { INTEGRATION_CATALOG } from "@openhands/extensions/integrations";
import { getMarketplaceEntryById } from "#/utils/mcp-marketplace-utils";
import { SETUP_REGISTRY } from "#/manifests/manifest-sources";
import { findAutomationCommand } from "#/utils/automation-catalog";
import type { DeploymentCapabilities, SetupEntry } from "#/manifests/types";
import {
  createSetup,
  createSetupEntry,
} from "../../manifests/manifest-test-data";

/**
 * The template setup page is the part of setup that is not pure: it owns the
 * local check that has to pass before the service is asked anything, what the
 * action is handed, and where a finished setup lands. Each stage it drives has
 * its own test, so those are stubbed here and only the wiring is exercised.
 */
const mocks = vi.hoisted(() => ({
  navigate: vi.fn(),
  runAction: vi.fn(),
  startConversation: vi.fn(),
  prerequisites: vi.fn(),
  capabilities: vi.fn(),
  llmProfiles: vi.fn(),
  nativeIntegrations: vi.fn(),
  instanceConfig: vi.fn(),
  backendKind: "local",
  missingCreateEndpoints: vi.fn<
    (entry: SetupEntry, action?: string | null) => string[]
  >(() => []),
  tracking: {
    trackAutomationSetupOpened: vi.fn(),
    trackAutomationSetupBlocked: vi.fn(),
    trackAutomationSetupValidated: vi.fn(),
    trackAutomationSetupCreated: vi.fn(),
    trackAutomationSetupFailed: vi.fn(),
  },
}));

vi.mock("react-router", async (importOriginal) => ({
  ...(await importOriginal<typeof import("react-router")>()),
  useNavigate: () => mocks.navigate,
}));

// A local backend, where the repository field is a plain input rather than the
// picker only a cloud backend can populate.
vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: { id: "local-1", kind: mocks.backendKind },
    orgId: null,
  }),
}));

// External deployment configuration is controlled; the availability hook runs for real.
vi.mock("#/hooks/query/use-cloud-integrations-config", () => ({
  useCloudIntegrationsConfig: () => mocks.instanceConfig(),
}));

vi.mock("#/hooks/query/use-manifest-capabilities", () => ({
  useSetupCapabilities: () => mocks.capabilities(),
}));

vi.mock("#/hooks/query/use-manifest-prerequisites", () => ({
  useSetupPrerequisites: () => mocks.prerequisites(),
}));

vi.mock("#/hooks/query/use-agent-profiles", () => ({
  useAgentProfiles: () => ({
    data: { profiles: [{ id: "review-profile", name: "Reviewer" }] },
    isLoading: false,
  }),
}));

vi.mock("#/hooks/query/use-llm-profiles", () => ({
  useLlmProfiles: (options: { enabled?: boolean } = {}) =>
    mocks.llmProfiles(options),
}));

vi.mock("#/hooks/query/use-native-git-integrations", () => ({
  useNativeGitIntegrations: () => mocks.nativeIntegrations(),
}));

// Which endpoints an entry cannot be created without is read off the published
// interface manifest, so a real one that declares them leaves the refusal path
// unreachable. Stubbed so the case states the manifest it is about, rather than
// depending on the packaged manifest continuing not to publish them.
vi.mock("#/manifests/automation-setup", async (importOriginal) => ({
  ...(await importOriginal<typeof import("#/manifests/automation-setup")>()),
  missingCreateEndpoints: mocks.missingCreateEndpoints,
}));

vi.mock("#/hooks/mutation/use-create-conversation", () => ({
  useCreateConversation: () => ({ mutateAsync: mocks.startConversation }),
}));

vi.mock("#/manifests/manifest-actions", async (importOriginal) => ({
  ...(await importOriginal<typeof import("#/manifests/manifest-actions")>()),
  useSetupAction: () => mocks.runAction,
}));

// The install modal has its own tests; here it only has to report which
// integration it was opened for and close when the install finishes.
vi.mock("#/components/features/mcp-page/install-server-modal", () => ({
  InstallServerModal: ({
    entry,
    onSuccess,
  }: {
    entry: { id: string };
    onSuccess: () => void;
  }) => (
    <div data-testid="mcp-install-modal" data-marketplace-id={entry.id}>
      <button
        type="button"
        data-testid="mcp-install-submit"
        onClick={onSuccess}
      />
    </div>
  ),
}));

vi.mock("#/hooks/use-tracking", () => ({
  useTracking: () => mocks.tracking,
}));

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    validateDraft: vi.fn(),
    listCustomWebhooks: vi.fn(),
    createCustomWebhook: vi.fn(),
  },
}));

function customWebhook(
  source: string,
  eventKeyExpr: string,
  signatureScheme: string,
) {
  return {
    id: source,
    org_id: "org-1",
    name: source,
    source,
    webhook_url: `https://example.test/hooks/${source}`,
    event_key_expr: eventKeyExpr,
    signature_header: "webhook-signature",
    signature_scheme: signatureScheme,
    enabled: true,
    created_at: "2026-12-01T00:00:00Z",
    updated_at: "2026-12-01T00:00:00Z",
  };
}

const NOTHING_TO_CONNECT: SetupPrerequisitesResult = {
  integrations: [],
  installedServers: [],
  blockingIntegrations: [],
  warningIntegrations: [],
  isBlocked: false,
  isLoading: false,
};

/** What the prerequisites hook reports for these manifest integrations. */
function prerequisitesFor(
  integrations: SetupIntegrationStatus[],
): SetupPrerequisitesResult {
  const missing = integrations.filter(({ isConnected }) => !isConnected);
  const blockingIntegrations = missing.filter(
    ({ requirement }) => requirement.required !== false,
  );
  return {
    ...NOTHING_TO_CONNECT,
    integrations,
    blockingIntegrations,
    warningIntegrations: missing.filter(
      ({ requirement }) => requirement.required === false,
    ),
    isBlocked: blockingIntegrations.length > 0,
  };
}

const GITHUB_CATALOG_ENTRY = getMarketplaceEntryById(
  "github",
  INTEGRATION_CATALOG,
)!;

/**
 * GitHub as the prerequisites hook reports it for an entry whose
 * `githubTokenSecret` field defaults to the secret GitHub saves its token as.
 */
const GITHUB_TOKEN_SECRET_ROW: SetupIntegrationStatus = {
  id: "github",
  requirement: { message: "Reads pull requests." },
  entry: null,
  isConnected: true,
  hasNativeOption: true,
  tokenSecretField: "githubTokenSecret",
  tokenSecret: "GITHUB_PERSONAL_ACCESS_TOKEN",
};

type NativeGitIntegrations = ReturnType<typeof useNativeGitIntegrations>;

/** A backend with no native git integration to use: local, or cloud with none. */
const NO_NATIVE_INTEGRATIONS: NativeGitIntegrations = {
  getNativeIntegration: () => null,
  builtInIntegrations: null,
  isJiraEnabled: false,
  isLinearEnabled: false,
  isSlackEnabled: false,
  deploymentMode: null,
  isLoading: false,
};

/** An Enterprise instance offering GitHub natively, connected when `connected`. */
function selfHostedGithub(connected: boolean): NativeGitIntegrations {
  return {
    ...NO_NATIVE_INTEGRATIONS,
    deploymentMode: "self_hosted",
    getNativeIntegration: (entryId) =>
      entryId === "github"
        ? { provider: "github", isConnected: connected }
        : null,
  };
}

vi.mock("mermaid", () => ({
  default: {
    initialize: vi.fn(),
    parse: vi.fn().mockResolvedValue({ diagramType: "flowchart" }),
    render: vi.fn().mockResolvedValue({
      svg: '<svg data-testid="entry-diagram-svg"></svg>',
    }),
  },
}));

const ENTRY: SetupEntry = createSetupEntry();
const ENTRY_DIAGRAM = "flowchart TD\n  A --> B";
const CUSTOM_AUTOMATION_ENTRY = AUTOMATION_CATALOG.find(
  (entry) => entry.id === "custom-automation",
) as SetupEntry;

function renderPage(entry: SetupEntry = ENTRY) {
  const user = userEvent.setup();
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const page = () => (
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <TemplateSetupPage
          entry={entry}
          backTo="/automations/templates"
          onDone={vi.fn()}
        />
      </MemoryRouter>
    </QueryClientProvider>
  );
  const view = render(page());
  return { user, rerender: () => view.rerender(page()) };
}

/** Create, with no separate review step in between. */
async function create(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByTestId("setup-create-button"));
}

/** Answer the two required fields the entry ships without a default. */
async function fillForm(user: ReturnType<typeof userEvent.setup>) {
  await user.type(
    screen.getByTestId("setup-field-repository"),
    "OpenHands/agent-server-gui",
  );
  await user.type(screen.getByTestId("setup-field-widgetName"), "Widgets");
}

beforeEach(() => {
  mocks.backendKind = "local";
  vi.clearAllMocks();
  clearAutomationFormSession(PENDING_AUTOMATION_SETUP_ID);
  // clearAllMocks resets calls, not implementations, so the one case that
  // stubs a manifest without the bundle endpoints would leak into the rest.
  mocks.missingCreateEndpoints.mockReturnValue([]);
  mocks.instanceConfig.mockReturnValue({ data: undefined });
  mocks.prerequisites.mockReturnValue(NOTHING_TO_CONNECT);
  mocks.nativeIntegrations.mockReturnValue(NO_NATIVE_INTEGRATIONS);
  mocks.capabilities.mockReturnValue({
    capabilities: null,
    supported: "unknown",
    unmet: [],
    isLoading: false,
  });
  mocks.llmProfiles.mockReturnValue({
    data: { profiles: [] },
    isLoading: false,
  });
  vi.mocked(AutomationService.validateDraft).mockResolvedValue({
    valid: true,
    errors: [],
  });
});

/** The same entry once it asks for several repositories. */
const MULTI_REPO_ENTRY: SetupEntry = (() => {
  const { form } = createSetup();
  return createSetupEntry({
    setup: createSetup({
      form: {
        ...form,
        args: {
          ...form.args,
          repository: { ...form.args.repository, multiple: true },
        },
      },
    }),
  });
})();

/** An entry that ships a script bundle rather than a prompt. */
const BUNDLE_ENTRY: SetupEntry = createSetupEntry({
  setup: createSetup({
    prompt: undefined,
    bundle: {
      version: "1.0.0",
      entrypoint: "python3 main.py",
      files: { "main.py": "skills/widget-monitor/scripts/main.py" },
      config: { repos: ["{{form.repository}}"] },
    },
  }),
});

/** A bundle naming the secret that holds its GitHub token, as the GitHub entries do. */
const SECRET_NAME_BUNDLE_ENTRY: SetupEntry = (() => {
  const { form } = createSetup();
  return createSetupEntry({
    setup: createSetup({
      prompt: undefined,
      form: {
        ...form,
        args: {
          ...form.args,
          githubTokenSecret: {
            type: "text",
            label: "GitHub token secret",
            help: "Name of the secret holding the GitHub token.",
            default: "GITHUB_PERSONAL_ACCESS_TOKEN",
            required: true,
          },
        },
      },
      bundle: {
        version: "1.0.0",
        entrypoint: "python3 main.py",
        files: { "main.py": "skills/widget-monitor/scripts/main.py" },
        config: {
          repos: ["{{form.repository}}"],
          github_token_secret: "{{form.githubTokenSecret}}",
        },
      },
    }),
  });
})();

/** A deployment that answered discovery and came up short. */
const UNSUPPORTED = {
  capabilities: null,
  supported: false as const,
  unmet: ["webhookDelivery"],
  isLoading: false,
};

const CRON_ONLY_CAPABILITIES: DeploymentCapabilities = {
  ready: true,
  maxAutomationTimeoutSeconds: 900,
  triggerKinds: ["cron"],
  eventSources: ["github"],
  eventTypes: ["issue_comment.created"],
  triggers: {
    cron: { minIntervalSeconds: 60, timezones: ["UTC"] },
    event: { filterLanguage: "jmespath", filterFunctions: ["icontains"] },
  },
  features: [],
};

const ACTION_CAPABILITIES: DeploymentCapabilities = {
  ...CRON_ONLY_CAPABILITIES,
  triggerKinds: ["cron", "event"],
  features: ["agentProfiles", "presetPrompt", "presetPlugin", "customTarball"],
};

const EVENT_FIRST_MIXED_TRIGGER_ENTRY: SetupEntry = (() => {
  const { form } = createSetup();
  return createSetupEntry({
    setup: createSetup({
      form: {
        ...form,
        triggers: {
          event: {
            source: {
              type: "event-source",
              label: "Event source",
              help: "Where events come from.",
              default: "github",
              required: true,
            },
            on: {
              type: "event-type",
              label: "Event type",
              help: "Which event to watch.",
              default: "issue_comment.created",
              required: true,
            },
            mention: {
              type: "text",
              label: "Mention",
              help: "Text that must appear in the comment.",
              default: "@openhands",
              required: true,
            },
          },
          cron: form.triggers!.cron,
        },
      },
      filter: "icontains(comment.body, '{{form.mention}}')",
    }),
  });
})();

const LLM_PROFILE_ENTRY: SetupEntry = (() => {
  const { form } = createSetup();
  return createSetupEntry({
    setup: createSetup({
      form: {
        ...form,
        args: {
          ...form.args,
          model: {
            type: "llm-profile",
            label: "LLM profile",
            help: "Which saved profile should run this automation.",
            required: false,
          },
        },
      },
    }),
  });
})();

const PROMPT_PAYLOAD = {
  name: "Widget monitor - OpenHands/agent-server-gui",
  prompt: "Report on Widgets in OpenHands/agent-server-gui.",
  repos: [{ url: "OpenHands/agent-server-gui", provider: "github" }],
  trigger: { type: "cron", schedule: "*/15 * * * *" },
};

const ACTION_DISCOVERED = {
  capabilities: ACTION_CAPABILITIES,
  supported: true as const,
  unmet: [],
  isLoading: false,
};

describe("TemplateSetupPage", () => {
  it("lets a GitLab template use any source and confirms one registered for its events", async () => {
    mocks.capabilities.mockReturnValue({
      ...ACTION_DISCOVERED,
      capabilities: {
        ...ACTION_CAPABILITIES,
        eventSources: ["github", "gitlab-signed", "legacy-hmac"],
      },
    });
    vi.mocked(AutomationService.listCustomWebhooks).mockResolvedValue({
      webhooks: [
        customWebhook("gitlab-signed", "object_kind", "standard_webhooks"),
        customWebhook("legacy-hmac", "type", "hmac_sha256_hex"),
      ],
      total: 2,
    });
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(SETUP_REGISTRY.findById("gitlab-mr-reviewer")!);
    await user.click(screen.getByRole("radio", { name: /TRIGGER_EVENT/ }));

    const event = screen.getByTestId("setup-field-on");
    expect(event).toHaveTextContent("Merge request opened or updated");
    expect(within(event).queryByRole("button")).not.toBeInTheDocument();
    await user.click(
      screen.getByTestId("automation-setup-event-source-toggle"),
    );
    const menu = screen.getByTestId("automation-setup-event-source-menu");
    expect(within(menu).getAllByRole("button")).toHaveLength(4);
    await user.click(
      screen.getByTestId("automation-setup-event-source-option-gitlab-signed"),
    );
    expect(
      await screen.findByTestId("template-event-source-guidance"),
    ).toHaveAttribute("data-status", "ready");
    await user.type(
      screen.getByTestId("setup-field-projects"),
      "acme/app{Enter}",
    );
    await create(user);

    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][2].trigger).toEqual({
      type: "event",
      source: "gitlab-signed",
      on: "merge_request",
      filter:
        "object_kind == 'merge_request' && (object_attributes.action == 'open' || object_attributes.action == 'update' || object_attributes.action == 'reopen')",
    });
  });

  it("explains when the default GitLab source is registered but disabled", async () => {
    mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
    vi.mocked(AutomationService.listCustomWebhooks).mockResolvedValue({
      webhooks: [
        {
          ...customWebhook("gitlab", "object_kind", "standard_webhooks"),
          enabled: false,
        },
      ],
      total: 1,
    });
    const { user } = renderPage(SETUP_REGISTRY.findById("gitlab-mr-reviewer")!);
    await user.click(screen.getByRole("radio", { name: /TRIGGER_EVENT/ }));

    expect(
      await screen.findByText(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_DISABLED),
    ).toBeVisible();
  });

  it("creates a GitLab automation with its default source before that source is registered", async () => {
    mocks.capabilities.mockReturnValue({
      ...ACTION_DISCOVERED,
      capabilities: { ...ACTION_CAPABILITIES, eventSources: ["legacy-hmac"] },
    });
    vi.mocked(AutomationService.listCustomWebhooks).mockResolvedValue({
      webhooks: [customWebhook("legacy-hmac", "type", "hmac_sha256_hex")],
      total: 1,
    });
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: false,
      errors: [
        {
          field: "trigger.source",
          code: "event_source_not_configured",
          message: "No event delivery is configured for 'gitlab' events.",
        },
      ],
    });
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(SETUP_REGISTRY.findById("gitlab-issue-to-mr")!);
    await user.click(screen.getByRole("radio", { name: /TRIGGER_EVENT/ }));

    const guidance = await screen.findByTestId(
      "template-event-source-guidance",
    );
    expect(guidance).toHaveAttribute("data-status", "unregistered");
    expect(guidance).toHaveTextContent(
      "TEMPLATE_SETUP$EVENT_NO_COMPATIBLE_SOURCE",
    );
    await user.type(
      screen.getByTestId("setup-field-projects"),
      "acme/app{Enter}",
    );
    await create(user);

    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][2].trigger).toMatchObject({
      source: "gitlab",
      on: "issue",
    });
  });

  it("registers the GitLab source inline with the settings its runner needs", async () => {
    mocks.capabilities.mockReturnValue({
      ...ACTION_DISCOVERED,
      capabilities: { ...ACTION_CAPABILITIES, eventSources: [] },
    });
    vi.mocked(AutomationService.listCustomWebhooks).mockResolvedValue({
      webhooks: [],
      total: 0,
    });
    vi.mocked(AutomationService.createCustomWebhook).mockResolvedValue({
      ...customWebhook("gitlab", "object_kind", "standard_webhooks"),
      webhook_url: "https://hooks.example.test/gitlab",
    });
    const { user } = renderPage(SETUP_REGISTRY.findById("gitlab-prd-refiner")!);
    await user.click(screen.getByRole("radio", { name: /TRIGGER_EVENT/ }));

    const register = await screen.findByTestId(
      "template-event-register-source",
    );
    expect(register).toBeDisabled();
    await user.type(
      screen.getByTestId("automation-setup-custom-webhook-secret"),
      "gitlab-signing-token",
    );
    await user.click(register);

    expect(AutomationService.createCustomWebhook).toHaveBeenCalledWith(
      expect.objectContaining({
        source: "gitlab",
        event_key_expr: "object_kind",
        signature_header: "webhook-signature",
        signature_scheme: "standard_webhooks",
        webhook_secret: "gitlab-signing-token",
      }),
    );
    expect(
      await screen.findByTestId("template-webhook-next-step"),
    ).toBeInTheDocument();
  });

  it("lets QA changes select several of its declared events", async () => {
    mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(SETUP_REGISTRY.findById("qa-changes")!);

    expect(screen.getByTestId("setup-field-source")).toHaveTextContent(
      "GitHub",
    );
    const picker = screen.getByTestId("automation-event-picker");
    expect(within(picker).getByText("Pull request opened")).toBeInTheDocument();
    const search = within(picker).getByRole("combobox");
    await user.type(search, "issues.opened");
    expect(screen.queryByRole("option")).not.toBeInTheDocument();
    await user.clear(search);
    await user.click(
      screen.getByRole("option", { name: /Pull request ready for review/ }),
    );
    await user.type(screen.getByTestId("setup-field-repository"), "acme/app");
    await create(user);

    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][2].trigger).toEqual({
      type: "event",
      source: "github",
      on: ["pull_request.opened", "pull_request.ready_for_review"],
      filter:
        "!pull_request.draft && !icontains(pull_request.body, 'QA Agent') && glob(repository.full_name, 'acme/app')",
    });
  });

  it("shows GitHub code review's fixed events and that GitHub is not received", async () => {
    mocks.capabilities.mockReturnValue({
      ...ACTION_DISCOVERED,
      capabilities: { ...ACTION_CAPABILITIES, eventSources: ["legacy-hmac"] },
    });
    const { user } = renderPage(SETUP_REGISTRY.findById("github-pr-reviewer")!);
    await user.click(screen.getByRole("radio", { name: /TRIGGER_EVENT/ }));

    expect(screen.getByTestId("setup-field-on")).toHaveTextContent(
      "Reviewer request and completion",
    );
    expect(
      screen.queryByTestId("automation-event-picker"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByTestId("template-event-source-notice"),
    ).toHaveTextContent("TEMPLATE_SETUP$EVENT_SOURCE_NOT_RECEIVED");
    await user.click(screen.getByTestId("template-event-use-schedule"));

    expect(
      screen.getByRole("radio", { name: /AUTOMATION_SETUP\$SCHEDULE/ }),
    ).toHaveAttribute("aria-checked", "true");
  });

  it("does not count unresolved prerequisites as a blocked setup", () => {
    const blocked = {
      ...NOTHING_TO_CONNECT,
      blockingIntegrations: [
        {
          id: "github",
          requirement: { message: "Connect GitHub" },
          entry: null,
        },
      ],
      isBlocked: true,
    };
    mocks.prerequisites.mockReturnValue({ ...blocked, isLoading: true });
    const { rerender } = renderPage();
    expect(mocks.tracking.trackAutomationSetupBlocked).not.toHaveBeenCalled();

    mocks.prerequisites.mockReturnValue(NOTHING_TO_CONNECT);
    rerender();
    expect(mocks.tracking.trackAutomationSetupBlocked).not.toHaveBeenCalled();

    mocks.prerequisites.mockReturnValue(blocked);
    rerender();
    rerender();
    expect(
      mocks.tracking.trackAutomationSetupBlocked,
    ).toHaveBeenCalledExactlyOnceWith({
      automationId: ENTRY.id,
      stage: "prerequisites",
      reason: "github",
      errorCode: "prerequisites_blocked",
    });
  });

  it("lists the manifest's integrations under Connections and holds Create back until a required one connects", () => {
    // Arrange — GitHub is required and missing; Slack is already connected.
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([
        {
          id: "github",
          requirement: { message: "Used to read widgets." },
          entry: GITHUB_CATALOG_ENTRY,
          isConnected: false,
          hasNativeOption: false,
        },
        {
          id: "slack",
          requirement: { message: "Posts the summary." },
          entry: null,
          isConnected: true,
          hasNativeOption: false,
        },
      ]),
    );

    // Act
    renderPage();

    // Assert — the form is still there to read, but nothing can be created.
    expect(screen.getByTestId("setup-prerequisites")).toHaveTextContent(
      "TEMPLATE_SETUP$CONNECTIONS",
    );
    expect(screen.getByTestId("setup-prerequisite-github")).toHaveTextContent(
      "Used to read widgets.",
    );
    expect(screen.getByTestId("setup-prerequisite-slack")).toHaveAttribute(
      "data-connected",
      "true",
    );
    expect(
      screen.queryByTestId("setup-prerequisite-connect-slack"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("setup-field-widgetName")).toBeInTheDocument();
    expect(screen.getByTestId("setup-create-button")).toBeDisabled();
  });

  it("connects a missing MCP integration from the page", async () => {
    // Arrange
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([
        {
          id: "github",
          requirement: { message: "Used to read widgets." },
          entry: GITHUB_CATALOG_ENTRY,
          isConnected: false,
          hasNativeOption: false,
        },
      ]),
    );
    const { user } = renderPage();

    // Act
    await user.click(screen.getByTestId("setup-prerequisite-connect-github"));

    // Assert — the install opens in place, without leaving setup.
    expect(screen.getByTestId("mcp-install-modal")).toHaveAttribute(
      "data-marketplace-id",
      "github",
    );
    expect(screen.getByTestId("template-setup-page")).toBeInTheDocument();

    await user.click(screen.getByTestId("mcp-install-submit"));
    expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
  });

  it("offers a native-only integration through the install modal and links anything else to the MCP page", () => {
    // Arrange — Jira has no MCP option this host installs; the cloud instance
    // offers it natively for one row and not for the other.
    const jira = getMarketplaceEntryById("jira", INTEGRATION_CATALOG)!;
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([
        {
          id: "jira",
          requirement: { message: "Reads issues." },
          entry: jira,
          isConnected: false,
          hasNativeOption: true,
        },
        {
          id: "jira-elsewhere",
          requirement: { message: "Reads issues elsewhere." },
          entry: jira,
          isConnected: false,
          hasNativeOption: false,
        },
      ]),
    );

    // Act
    renderPage();

    // Assert
    expect(
      screen.getByTestId("setup-prerequisite-connect-jira"),
    ).toBeInTheDocument();
    expect(
      within(screen.getByTestId("setup-prerequisite-jira-elsewhere")).getByRole(
        "link",
      ),
    ).toHaveAttribute("href", "/agents");
  });

  it("explains a connection the manifest does not name", () => {
    // Arrange — listed because a repository field picks from GitHub.
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([
        {
          id: "github",
          requirement: { message: "" },
          entry: GITHUB_CATALOG_ENTRY,
          isConnected: false,
          hasNativeOption: false,
          derivedFromField: "Repositories",
          tokenSecret: "GITHUB_TOKEN_REVIEW",
        },
      ]),
    );

    // Act
    renderPage();

    // Assert
    expect(
      screen.getByTestId("setup-prerequisite-reason-github"),
    ).toHaveTextContent("TEMPLATE_SETUP$DERIVED_CONNECTION");
    expect(screen.getByTestId("setup-prerequisite-github")).toHaveTextContent(
      "TEMPLATE_SETUP$TOKEN_SECRET",
    );
  });

  it.each([
    [
      "documented default",
      "Use GITHUB_PERSONAL_ACCESS_TOKEN by default.",
      undefined,
      false,
    ],
    [
      "custom secret",
      "Use GITHUB_PERSONAL_ACCESS_TOKEN by default.",
      "REVIEW_TOKEN",
      true,
    ],
    ["undocumented default", "Use a saved GitHub token.", undefined, true],
    [
      "different secret in the manifest",
      "Use GITHUB_PERSONAL_ACCESS_TOKEN_BACKUP.",
      undefined,
      true,
    ],
  ])(
    "shows extra GitHub token guidance only when needed: %s",
    (_case, message, customSecret, showHint) => {
      const tokenSecretDefault = "GITHUB_PERSONAL_ACCESS_TOKEN";
      mocks.prerequisites.mockReturnValue(
        prerequisitesFor([
          {
            ...GITHUB_TOKEN_SECRET_ROW,
            requirement: { message },
            tokenSecretDefault,
            tokenSecret: customSecret ?? tokenSecretDefault,
          },
        ]),
      );

      renderPage(SECRET_NAME_BUNDLE_ENTRY);

      const row = within(screen.getByTestId("setup-prerequisite-github"));
      expect(row.getByText(message)).toBeInTheDocument();
      expect(!!row.queryByText(I18nKey.TEMPLATE_SETUP$TOKEN_SECRET)).toBe(
        showHint,
      );
    },
  );

  it("lists an optional integration without blocking setup", () => {
    // Arrange — an advisory integration, which is shown but does not block.
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([
        {
          id: "github",
          requirement: { message: "Used to read widgets.", required: false },
          entry: null,
          isConnected: false,
          hasNativeOption: false,
        },
      ]),
    );

    // Act
    renderPage();

    // Assert
    expect(screen.getByTestId("setup-prerequisite-github")).toHaveTextContent(
      "COMMON$OPTIONAL",
    );
    expect(screen.queryByTestId("template-setup-blocked-hint")).toBeNull();
    expect(screen.getByTestId("setup-create-button")).toBeEnabled();
  });

  it("does not count an initial action that discovery replaces as unsupported", () => {
    const entry = createSetupEntry({
      setup: createSetup({
        actions: {
          upload: {
            label: "Upload",
            help: "Upload a bundle",
            features: [],
            args: {},
            tarballPath: "bundle.tar.gz",
            entrypoint: "python main.py",
          },
          prompt: {
            label: "Prompt",
            help: "Run a prompt",
            features: [],
            args: {},
            prompt: "Watch widgets",
          },
        },
      }),
    });
    mocks.missingCreateEndpoints.mockImplementation((_entry, action) =>
      action === "upload" ? ["uploads"] : [],
    );
    mocks.capabilities.mockReturnValue({
      ...UNSUPPORTED,
      supported: "unknown",
      isLoading: true,
    });
    const { rerender } = renderPage(entry);
    expect(mocks.tracking.trackAutomationSetupBlocked).not.toHaveBeenCalled();

    mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
    rerender();
    expect(screen.getByTestId("setup-field-widgetName")).toBeInTheDocument();
    expect(mocks.tracking.trackAutomationSetupBlocked).not.toHaveBeenCalled();
  });

  it("waits for capability discovery before counting an unsupported setup", () => {
    mocks.capabilities.mockReturnValue({ ...UNSUPPORTED, isLoading: true });
    const { rerender } = renderPage();
    expect(mocks.tracking.trackAutomationSetupBlocked).not.toHaveBeenCalled();

    mocks.capabilities.mockReturnValue(UNSUPPORTED);
    rerender();
    rerender();
    expect(
      mocks.tracking.trackAutomationSetupBlocked,
    ).toHaveBeenCalledExactlyOnceWith({
      automationId: ENTRY.id,
      stage: "prerequisites",
      reason: "webhookDelivery",
      errorCode: "unsupported",
    });
  });

  it("offers agent profiles only for actions that accept them", async () => {
    mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
    const { user } = renderPage(CUSTOM_AUTOMATION_ENTRY);

    await waitFor(() =>
      expect(screen.getByTestId("setup-action-kind")).toBeInTheDocument(),
    );
    expect(
      screen.queryByTestId("automation-agent-profile"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("setup-action-kind"));
    await user.click(await screen.findByText("Upload tarball"));
    await waitFor(() =>
      expect(
        screen.getByTestId("automation-agent-profile"),
      ).toBeInTheDocument(),
    );

    await user.click(screen.getByTestId("automation-agent-profile"));
    await user.click(await screen.findByText("Reviewer"));
    await user.click(screen.getByTestId("setup-action-kind"));
    await user.click(await screen.findByText("Prompt"));

    await waitFor(() => {
      expect(
        screen.queryByTestId("automation-agent-profile"),
      ).not.toBeInTheDocument();
      expect(screen.getByTestId("setup-field-model")).toBeInTheDocument();
    });
  });

  it("shows Default after a pass through Prompt and back to Upload tarball", async () => {
    mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
    const { user } = renderPage(CUSTOM_AUTOMATION_ENTRY);

    await waitFor(() =>
      expect(screen.getByTestId("setup-action-kind")).toBeInTheDocument(),
    );
    await user.click(screen.getByTestId("setup-action-kind"));
    await user.click(await screen.findByText("Upload tarball"));
    await screen.findByTestId("automation-agent-profile");

    // The pass through Prompt clears the profile; back on Upload tarball the
    // field must read Default rather than blank.
    await user.click(screen.getByTestId("setup-action-kind"));
    await user.click(await screen.findByText("Prompt"));
    await waitFor(() =>
      expect(
        screen.queryByTestId("automation-agent-profile"),
      ).not.toBeInTheDocument(),
    );
    await user.click(screen.getByTestId("setup-action-kind"));
    await user.click(await screen.findByText("Upload tarball"));

    const selector = await screen.findByTestId("automation-agent-profile");
    await waitFor(() =>
      expect(selector).toHaveValue(I18nKey.SETTINGS$PROFILE_DEFAULT),
    );
  });

  it("hides trigger variants unsupported by the deployment", async () => {
    mocks.capabilities.mockReturnValue({
      capabilities: CRON_ONLY_CAPABILITIES,
      supported: true,
      unmet: [],
      isLoading: false,
    });
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(EVENT_FIRST_MIXED_TRIGGER_ENTRY);

    await waitFor(() =>
      expect(screen.getByTestId("setup-field-schedule")).toBeInTheDocument(),
    );
    expect(screen.queryByTestId("setup-trigger-kind")).toBeNull();
    expect(screen.queryByTestId("setup-field-source")).toBeNull();
    await fillForm(user);

    await create(user);

    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][2]).toEqual(PROMPT_PAYLOAD);
    expect(mocks.runAction.mock.calls[0][3]).toBe("cron");
  });

  it("offers each supported trigger variant as a card and sends the chosen one", async () => {
    // Arrange
    mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(EVENT_FIRST_MIXED_TRIGGER_ENTRY);
    await screen.findByTestId("setup-field-source");

    // Act
    await user.click(
      screen.getByRole("radio", { name: /AUTOMATION_SETUP\$SCHEDULE/ }),
    );
    await fillForm(user);
    await create(user);

    // Assert
    expect(screen.queryByTestId("setup-field-source")).toBeNull();
    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][3]).toBe("cron");
  });

  it.each(["source", "on"])(
    "focuses the event %s when service validation rejects it",
    async (field) => {
      mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
      const { user } = renderPage(EVENT_FIRST_MIXED_TRIGGER_ENTRY);
      await screen.findByTestId("setup-field-source");
      await fillForm(user);
      vi.mocked(AutomationService.validateDraft).mockResolvedValue({
        valid: false,
        errors: [
          {
            field: `trigger.${field}`,
            code: "invalid",
            message: "Invalid event setting",
          },
        ],
      });

      await create(user);

      expect(
        await screen.findByTestId(`setup-field-${field}-error`),
      ).toHaveTextContent("Invalid event setting");
      const control = screen.getByTestId(`setup-field-${field}`);
      expect(control).toHaveFocus();
      expect(control).toHaveAttribute("aria-invalid", "true");
      expect(control).toHaveAccessibleDescription("Invalid event setting");
    },
  );

  it("focuses the timezone rather than the schedule when only timezone is rejected", async () => {
    const { form } = createSetup();
    const entry = createSetupEntry({
      setup: createSetup({
        form: {
          ...form,
          triggers: {
            cron: {
              ...form.triggers!.cron,
              timezone: {
                type: "timezone",
                label: "Timezone",
                help: "Choose timezone",
                default: "UTC",
                required: true,
              },
            },
          },
        },
      }),
    });
    const { user } = renderPage(entry);
    await fillForm(user);
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: false,
      errors: [
        {
          field: "trigger.timezone",
          code: "invalid",
          message: "Invalid timezone",
        },
      ],
    });

    await create(user);

    expect(
      await screen.findByTestId("setup-field-timezone-error"),
    ).toHaveTextContent("Invalid timezone");
    const timezone = screen.getByTestId("automation-setup-timezone");
    expect(timezone).toHaveFocus();
    expect(timezone).toHaveAttribute("aria-invalid", "true");
    expect(timezone).toHaveAccessibleDescription("Invalid timezone");
  });

  it("edits a cron field with the editor's frequency tabs", async () => {
    // Arrange
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage();
    // A cron the tabs cannot name opens on Custom, showing the expression.
    expect(
      screen.getByTestId("automation-setup-frequency-custom"),
    ).toBeChecked();
    expect(screen.getByTestId("automation-setup-custom-schedule")).toHaveValue(
      "*/15 * * * *",
    );
    // An entry without a timezone field has no timezone to pick.
    expect(screen.queryByTestId("automation-setup-timezone")).toBeNull();
    // A template polls repeatedly, so a one-off run is not offered.
    expect(screen.queryByTestId("automation-setup-frequency-once")).toBeNull();

    // Act
    await user.click(screen.getByTestId("automation-setup-frequency-weekdays"));
    await fillForm(user);
    await create(user);

    // Assert
    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][2]).toMatchObject({
      trigger: { type: "cron", schedule: "0 9 * * 1-5" },
    });
  });

  it.each(["daily", "weekdays", "weekly"])(
    "requires a time for a %s schedule",
    async (frequency) => {
      const { user } = renderPage();
      await user.click(
        screen.getByTestId(`automation-setup-frequency-${frequency}`),
      );
      await fillForm(user);

      fireEvent.change(screen.getByTestId("automation-setup-time"), {
        target: { value: "" },
      });
      await create(user);

      expect(
        screen.getByTestId("setup-field-schedule-error"),
      ).toHaveTextContent("SETUP$VALIDATION_REQUIRED");
      expect(screen.getByTestId("automation-setup-time")).toHaveFocus();
      expect(screen.getByTestId("automation-setup-time")).toHaveAttribute(
        "aria-invalid",
        "true",
      );
      expect(
        screen.getByTestId("automation-setup-time"),
      ).toHaveAccessibleDescription("SETUP$VALIDATION_REQUIRED");
      expect(mocks.runAction).not.toHaveBeenCalled();
    },
  );

  it("draws the entry's diagram when asked how it works", async () => {
    // Arrange
    const { user } = renderPage({ ...ENTRY, diagram: ENTRY_DIAGRAM });
    expect(screen.queryByTestId("mermaid-diagram")).toBeNull();

    // Act
    await user.click(screen.getByTestId("template-setup-diagram-toggle"));

    // Assert
    expect(await screen.findByTestId("mermaid-diagram")).toContainElement(
      screen.getByTestId("entry-diagram-svg"),
    );
  });

  it("offers no diagram for an entry without one", () => {
    // Act
    renderPage();

    // Assert
    expect(screen.getByTestId("setup-create-button")).toBeInTheDocument();
    expect(screen.queryByTestId("template-setup-diagram-toggle")).toBeNull();
  });

  it("holds an unanswered required field back from the service", async () => {
    // Arrange — nothing typed, so two required fields are still empty.
    const { user } = renderPage();

    // Act
    await create(user);

    // Assert — the local check reports the field's own code rather than
    // collapsing every failure into one message, and nothing was sent.
    expect(
      screen.getByTestId("setup-field-widgetName-error"),
    ).toHaveTextContent("SETUP$VALIDATION_REQUIRED");
    expect(AutomationService.validateDraft).not.toHaveBeenCalled();
    expect(mocks.runAction).not.toHaveBeenCalled();
    expect(mocks.tracking.trackAutomationSetupBlocked).toHaveBeenCalledWith({
      automationId: ENTRY.id,
      stage: "form",
      reason: "local_validation",
      field: "widgetName",
      errorCode: "required",
    });
  });

  it("focuses the missing required field when Create is blocked", async () => {
    const { user } = renderPage();
    const repository = screen.getByTestId("setup-field-repository");
    await user.type(repository, "OpenHands/agent-server-gui");

    await create(user);

    expect(
      screen.getByTestId("setup-field-widgetName-error"),
    ).toHaveTextContent("SETUP$VALIDATION_REQUIRED");
    expect(screen.getByTestId("setup-field-widgetName")).toHaveFocus();
    expect(repository).toHaveValue("OpenHands/agent-server-gui");
    expect(mocks.runAction).not.toHaveBeenCalled();
  });

  it("focuses the first field in form order after preflight rejects Create", async () => {
    const { user } = renderPage();
    await fillForm(user);
    vi.mocked(AutomationService.validateDraft).mockResolvedValue({
      valid: false,
      errors: [{ field: "prompt", code: "invalid", message: "Invalid prompt" }],
    });

    await create(user);

    expect(
      await screen.findByTestId("setup-field-repository-error"),
    ).toHaveTextContent("Invalid prompt");
    expect(
      screen.getByTestId("setup-field-widgetName-error"),
    ).toHaveTextContent("Invalid prompt");
    expect(screen.getByTestId("setup-field-repository")).toHaveFocus();
    expect(mocks.runAction).not.toHaveBeenCalled();
  });

  it("creates from the derived payload and opens what was created", async () => {
    // Arrange
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage();
    await fillForm(user);
    expect(
      within(screen.getByTestId("setup-review")).getByTestId(
        "setup-field-widgetName",
      ),
    ).toHaveValue("Widgets");

    // Act
    await create(user);

    // Assert — the action is handed the derived request body, not the raw
    // answers, and the new automation is where setup lands.
    await waitFor(() =>
      expect(mocks.navigate).toHaveBeenCalledWith("/automations/automation-1", {
        replace: true,
      }),
    );
    expect(mocks.runAction.mock.calls[0][2]).toEqual(PROMPT_PAYLOAD);
    expect(
      mocks.tracking.trackAutomationSetupValidated,
    ).toHaveBeenCalledExactlyOnceWith({ automationId: ENTRY.id });
  });

  it("leaves a repository the deployment's runs cannot clone out of repos", async () => {
    // Arrange — the entry picks a GitHub repository and this service's runs
    // clone GitLab ones only, so the repository reaches the prompt alone.
    mocks.capabilities.mockReturnValue({
      capabilities: { ...CRON_ONLY_CAPABILITIES, repoProviders: ["gitlab"] },
      supported: true,
      unmet: [],
      isLoading: false,
    });
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage();
    await fillForm(user);

    // Act
    await create(user);

    // Assert — neither preflight nor creation is sent the repository.
    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(
      vi.mocked(AutomationService.validateDraft).mock.calls[0][0].draft,
    ).not.toHaveProperty("repos");
    const { repos: _repos, ...withoutRepos } = PROMPT_PAYLOAD;
    expect(mocks.runAction.mock.calls[0][2]).toEqual(withoutRepos);
  });

  it.each([
    ["github-issue-to-pr", "pullRequestMode"],
    ["custom-automation", "model"],
  ])(
    "keeps the %s option %s compact without sizing the entire card",
    (id, name) => {
      renderPage(SETUP_REGISTRY.findById(id)!);

      const options = screen.getByTestId("template-setup-options");
      const input = within(options).getByTestId(`setup-field-${name}`);
      expect(input.closest("label")).toHaveClass("w-fit", "max-w-full");
      expect(input).toHaveClass("min-w-0");
    },
  );

  it("waits for LLM profiles before creating", () => {
    // Arrange — profile names come from the backend, not the manifest, so the
    // form should not validate while that closed set is still unknown.
    mocks.llmProfiles.mockReturnValue({ data: undefined, isLoading: true });

    // Act
    renderPage(LLM_PROFILE_ENTRY);

    // Assert
    expect(mocks.llmProfiles).toHaveBeenCalledWith({ enabled: true });
    expect(screen.getByTestId("setup-create-button")).toBeDisabled();
    expect(screen.getByTestId("setup-field-model")).toBeDisabled();
  });

  it("submits a backend LLM profile picked under Template Options", async () => {
    // Arrange
    mocks.llmProfiles.mockReturnValue({
      data: { profiles: [{ name: "Fast" }, { name: "Smart" }] },
      isLoading: false,
    });
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(LLM_PROFILE_ENTRY);

    // Act — an optional field sits in the Template Options card, which
    // starts open.
    expect(screen.getByTestId("template-setup-options-toggle")).toHaveAttribute(
      "aria-expanded",
      "true",
    );
    await user.click(screen.getByTestId("setup-field-model"));
    await user.click(await screen.findByText("Smart"));
    await fillForm(user);
    await create(user);

    // Assert
    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][2]).toEqual({
      ...PROMPT_PAYLOAD,
      model: "Smart",
    });
  });

  it("tells the Super Admin setup guide when it creates an automation", async () => {
    // Arrange
    const onSetupStep = vi.fn();
    window.addEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage();
    await fillForm(user);

    // Act
    await create(user);

    // Assert
    await waitFor(() => expect(onSetupStep).toHaveBeenCalledTimes(1));
    expect((onSetupStep.mock.calls[0][0] as CustomEvent).detail).toEqual({
      id: "first-automation",
    });
    window.removeEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
  });

  it("offers the conversation fallback when the deployment cannot run a direct entry", async () => {
    // Arrange — capabilities answered and came up short, and the entry ships
    // a fallback-conversation seed.
    const onSetupStep = vi.fn();
    window.addEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
    mocks.capabilities.mockReturnValue(UNSUPPORTED);
    mocks.runAction.mockResolvedValue({
      response: { conversation_id: "conv-1" },
    });
    const entry = createSetupEntry({
      setup: createSetup({
        message: "Set this up in a conversation instead.",
      }),
    });
    const { user } = renderPage(entry);
    expect(screen.queryByTestId("setup-create-button")).toBeNull();

    // Act
    await user.click(screen.getByTestId("setup-fallback-conversation"));

    // Assert — the action runs with no payload, the assisted outcome, and
    // setup lands in the conversation that will finish it, which is not yet
    // an automation for the setup guide to count.
    await waitFor(() =>
      expect(mocks.navigate).toHaveBeenCalledWith("/conversations/conv-1", {
        replace: true,
      }),
    );
    expect(mocks.runAction).toHaveBeenCalledWith(
      entry,
      expect.anything(),
      null,
      "cron",
      null,
    );
    expect(onSetupStep).not.toHaveBeenCalled();
    window.removeEventListener(SUPER_ADMIN_SETUP_STEP_EVENT, onSetupStep);
  });

  it.each(["template-setup-complete-with-agent", "agent-call-to-action-start"])(
    "builds an assisted template from %s",
    async (buttonId) => {
      // Arrange — the catalog publishes no setup form for this template, so its
      // page hands the skill's command to an agent.
      mocks.runAction.mockResolvedValue({
        response: { conversation_id: "conv-1" },
      });
      const entry = SETUP_REGISTRY.findById("linear-issue-to-github-pr")!;
      renderPage(entry);

      expect(
        screen.queryByTestId("setup-create-button"),
      ).not.toBeInTheDocument();
      const actions = screen.getAllByRole("button", {
        name: I18nKey.TEMPLATE_SETUP$AGENT_CTA_BUTTON,
      });
      expect(actions).toHaveLength(2);
      actions.forEach((action) => expect(action).toBeEnabled());
      expect(screen.getByTestId("agent-call-to-action")).toHaveAttribute(
        "data-state",
        "build",
      );
      expect(
        screen.getByTestId("template-setup-agent-command"),
      ).toHaveTextContent(findAutomationCommand(entry)!);
      expect(
        screen.getByTestId("template-setup-agent-skill"),
      ).toHaveTextContent("ticket-to-code-change");

      // Act
      const primary = screen.getByTestId(buttonId);
      const secondary = actions.find((action) => action !== primary)!;
      act(() => {
        primary.click();
        secondary.click();
      });

      // Assert — the conversation starts with no payload and setup lands there.
      await waitFor(() =>
        expect(mocks.navigate).toHaveBeenCalledWith("/conversations/conv-1", {
          replace: true,
        }),
      );
      expect(mocks.runAction).toHaveBeenCalledExactlyOnceWith(
        entry,
        expect.anything(),
        null,
        null,
        null,
      );
    },
  );

  it("holds the agent back until a required integration connects", () => {
    // Arrange
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([
        {
          id: "github",
          requirement: { message: "Opens the pull request." },
          entry: GITHUB_CATALOG_ENTRY,
          isConnected: false,
          hasNativeOption: false,
        },
      ]),
    );

    // Act
    renderPage(SETUP_REGISTRY.findById("linear-issue-to-github-pr")!);

    // Assert — the call to action says the connection comes first.
    expect(screen.getByTestId("agent-call-to-action")).toHaveAttribute(
      "data-state",
      "build-needs-connections",
    );
    expect(screen.getByTestId("agent-call-to-action-start")).toBeDisabled();
    expect(
      screen.getByTestId("template-setup-complete-with-agent"),
    ).toBeDisabled();
  });

  it("offers nothing to do on an unsupported deployment without a fallback", () => {
    // Arrange — no skill command resolves for this entry and it declares no
    // fallback message, so a conversation would open empty-handed.
    mocks.capabilities.mockReturnValue(UNSUPPORTED);
    renderPage();

    // Assert
    expect(
      screen.getByTestId("template-setup-unsupported"),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("setup-fallback-conversation")).toBeNull();
    expect(mocks.tracking.trackAutomationSetupBlocked).toHaveBeenCalledWith({
      automationId: ENTRY.id,
      stage: "prerequisites",
      reason: "webhookDelivery",
      errorCode: "unsupported",
    });
  });

  it("creates with a repository typed but not added", async () => {
    // Arrange — the list is built by adding entries, and the input still shows
    // what was typed when the user reaches for Create.
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(MULTI_REPO_ENTRY);
    await user.type(screen.getByTestId("setup-field-widgetName"), "Widgets");
    await user.type(
      screen.getByTestId("setup-field-repository"),
      "OpenHands/automation",
    );

    // Act — Create, without pressing Add or Enter first.
    await create(user);

    // Assert — the answer the user could still see is the one created.
    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][1]).toMatchObject({
      repository: ["OpenHands/automation"],
    });
  });

  it("refuses an entry the published interface declares no way to create", () => {
    // Arrange — a bundle entry against an interface manifest published before
    // bundles: neither endpoint it needs exists, and no answer supplies them.
    mocks.missingCreateEndpoints.mockReturnValue(["createBundle", "uploads"]);
    renderPage(BUNDLE_ENTRY);

    // Assert — said before the form, rather than as a Create button that
    // silently does nothing once the form is filled in.
    expect(screen.getByTestId("setup-unmet-requirements")).toHaveTextContent(
      "createBundle, uploads",
    );
    expect(screen.queryByTestId("setup-field-widgetName")).toBeNull();
    expect(mocks.tracking.trackAutomationSetupBlocked).toHaveBeenCalledWith({
      automationId: BUNDLE_ENTRY.id,
      stage: "prerequisites",
      reason: "createBundle,uploads",
      errorCode: "unsupported",
    });
  });

  it("returns a rejected create to the field the service blamed", async () => {
    // Arrange — a validation failure addressed by payload path, which only the
    // derived error map can turn back into a field.
    mocks.runAction.mockRejectedValue(
      Object.assign(new Error("Unprocessable Entity"), {
        name: "HttpError",
        status: 422,
        response: {
          detail: [
            {
              loc: ["body", "trigger", "cron", "schedule"],
              msg: "Interval is too short",
            },
          ],
        },
      }),
    );
    const { user } = renderPage();
    await fillForm(user);

    // Act
    await create(user);

    // Assert — the message sits against `schedule` rather than against the
    // form as a whole, and setup stays on the page.
    await waitFor(() =>
      expect(
        screen.getByTestId("setup-field-schedule-error"),
      ).toHaveTextContent("Interval is too short"),
    );
    expect(mocks.navigate).not.toHaveBeenCalled();
    expect(screen.getByTestId("setup-create-button")).toBeEnabled();
    expect(mocks.tracking.trackAutomationSetupBlocked).toHaveBeenCalledWith({
      automationId: ENTRY.id,
      stage: "submit",
      reason: "service_validation",
      field: "schedule",
      errorCode: "service_error",
    });
  });

  it("reopens a collapsed Template Options card when a defaulted field is rejected", async () => {
    // Arrange — the defaulted secret name is the field the service blames.
    mocks.runAction.mockRejectedValue(
      Object.assign(new Error("Unprocessable Entity"), {
        name: "HttpError",
        status: 422,
        response: {
          detail: [
            {
              loc: ["body", "template", "config", "github_token_secret"],
              msg: "No such secret",
            },
          ],
        },
      }),
    );
    const { user } = renderPage(SECRET_NAME_BUNDLE_ENTRY);
    const toggle = screen.getByTestId("template-setup-options-toggle");
    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    await fillForm(user);

    // Act
    await create(user);

    // Assert
    await waitFor(() =>
      expect(toggle).toHaveAttribute("aria-expanded", "true"),
    );
    expect(
      screen.getByTestId("setup-field-githubTokenSecret-error"),
    ).toHaveTextContent("No such secret");
    expect(screen.getByTestId("setup-field-githubTokenSecret")).toHaveFocus();
  });

  it("omits a connected provider's secret-name field on a self-hosted instance and still names the default", async () => {
    // Arrange — OpenHands Enterprise with GitHub connected under
    // Settings > Integrations: the bundle will use that account's token, so
    // there is nothing to ask, but its config must still name a secret.
    mocks.nativeIntegrations.mockReturnValue(selfHostedGithub(true));
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([GITHUB_TOKEN_SECRET_ROW]),
    );
    mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
    const { user } = renderPage(SECRET_NAME_BUNDLE_ENTRY);

    // Assert — not asked.
    expect(screen.queryByTestId("setup-field-githubTokenSecret")).toBeNull();
    await fillForm(user);

    // Act
    await create(user);

    // Assert — the declared default still reaches the bundle and its config.
    await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
    expect(mocks.runAction.mock.calls[0][1]).toMatchObject({
      githubTokenSecret: "GITHUB_PERSONAL_ACCESS_TOKEN",
    });
    expect(mocks.runAction.mock.calls[0][2]).toMatchObject({
      template: {
        config: { github_token_secret: "GITHUB_PERSONAL_ACCESS_TOKEN" },
      },
    });
  });

  it.each([
    [
      "GitHub is not connected on a self-hosted instance",
      selfHostedGithub(false),
    ],
    [
      "GitHub is connected on OpenHands Cloud",
      { ...selfHostedGithub(true), deploymentMode: "cloud" },
    ],
  ])("keeps asking for the secret name when %s", (_case, integrations) => {
    // Arrange — without the connected account's token to fall back on, or
    // outside Enterprise, the field is shown as the manifest declares it.
    mocks.nativeIntegrations.mockReturnValue(integrations);
    mocks.prerequisites.mockReturnValue(
      prerequisitesFor([GITHUB_TOKEN_SECRET_ROW]),
    );
    renderPage(SECRET_NAME_BUNDLE_ENTRY);

    // Assert — a defaulted field, so it is under Template Options.
    expect(screen.getByTestId("template-setup-options")).toContainElement(
      screen.getByTestId("setup-field-githubTokenSecret"),
    );
    expect(screen.getByTestId("setup-field-githubTokenSecret")).toHaveValue(
      "GITHUB_PERSONAL_ACCESS_TOKEN",
    );
  });

  it("hands a prompt template's answers to the automation editor", async () => {
    // Arrange
    const { user } = renderPage();
    await fillForm(user);

    // Act
    await user.click(screen.getByTestId("template-setup-customize"));

    // Assert
    expect(mocks.navigate).toHaveBeenCalledWith("/automations/setup");
    expect(getAutomationFormSession(PENDING_AUTOMATION_SETUP_ID)).toMatchObject(
      {
        kind: "prompt",
        prompt: PROMPT_PAYLOAD.prompt,
        form: {
          name: PROMPT_PAYLOAD.name,
          repository: "OpenHands/agent-server-gui",
          triggerKind: "cron",
          frequency: "custom",
          customSchedule: "*/15 * * * *",
        },
      },
    );
  });

  it("offers no Customize for a template that ships a script", () => {
    // Act
    renderPage(BUNDLE_ENTRY);

    // Assert
    expect(screen.getByTestId("setup-create-button")).toBeInTheDocument();
    expect(screen.queryByTestId("template-setup-customize")).toBeNull();
  });

  it("says what is left before Create, then asks an agent for help seeded with the template", async () => {
    // Arrange
    mocks.startConversation.mockResolvedValue({
      conversation_id: "conv-help",
    });
    const entry = createSetupEntry({
      setup: createSetup({ message: "Configure the widget monitor." }),
    });
    const { user } = renderPage(entry);
    const callToAction = screen.getByTestId("agent-call-to-action");
    expect(callToAction).toHaveAttribute("data-state", "help-needs-fields");

    // Act
    await fillForm(user);
    await user.click(screen.getByTestId("agent-call-to-action-start"));

    // Assert — the form is ready to create, and help starts from it.
    expect(callToAction).toHaveAttribute("data-state", "help-ready");
    await waitFor(() =>
      expect(mocks.navigate).toHaveBeenCalledWith("/conversations/conv-help"),
    );
    expect(mocks.startConversation).toHaveBeenCalledWith(
      expect.objectContaining({
        query: expect.stringContaining("Configure the widget monitor."),
        automationSetupContext: expect.stringContaining(PROMPT_PAYLOAD.prompt),
      }),
    );
    expect(getAutomationFormSession("conv-help")).toMatchObject({
      templateId: entry.id,
      prompt: PROMPT_PAYLOAD.prompt,
    });
  });

  it("sends fork sync options that are absent from the generated prompt", async () => {
    mocks.startConversation.mockResolvedValue({ conversation_id: "conv-fork" });
    const { user } = renderPage(SETUP_REGISTRY.findById("upstream-fork-sync")!);
    const upstreamRemote = "https://github.com/example/upstream.git";
    const verifyCommand = "npm run verify-fork";

    await user.click(screen.getByTestId("template-setup-options-toggle"));
    fireEvent.change(screen.getByTestId("setup-field-upstreamRemote"), {
      target: { value: upstreamRemote },
    });
    fireEvent.change(screen.getByTestId("setup-field-verifyCommand"), {
      target: { value: verifyCommand },
    });
    await user.click(screen.getByTestId("agent-call-to-action-start"));

    await waitFor(() =>
      expect(mocks.navigate).toHaveBeenCalledWith("/conversations/conv-fork"),
    );
    const { automationSetupContext } = mocks.startConversation.mock.calls[0][0];
    expect(JSON.parse(automationSetupContext.split("\n")[1])).toMatchObject({
      templateAnswers: { upstreamRemote, verifyCommand },
    });
  });

  it("sends digest answers to the agent without making a runnable prompt preset", async () => {
    mocks.startConversation.mockResolvedValue({
      conversation_id: "conv-digest",
    });
    const entry = SETUP_REGISTRY.findById("news-digest")!;
    const { user } = renderPage(entry);
    const feed = "https://example.org/edited.rss";

    await user.click(screen.getByTestId("template-setup-options-toggle"));
    fireEvent.change(screen.getByTestId("setup-field-feeds"), {
      target: { value: feed },
    });
    await user.click(screen.getByTestId("agent-call-to-action-start"));

    await waitFor(() =>
      expect(mocks.navigate).toHaveBeenCalledWith("/conversations/conv-digest"),
    );
    expect(mocks.startConversation).toHaveBeenCalledWith(
      expect.objectContaining({
        automationSetupContext: expect.stringContaining(feed),
      }),
    );
    expect(getAutomationFormSession("conv-digest")).toMatchObject({
      templateId: entry.id,
      prompt: "",
      form: { triggerKind: "cron", frequency: "daily" },
    });
  });
});

it("creates a bundle with an optional selected agent profile", async () => {
  mocks.capabilities.mockReturnValue({
    capabilities: {
      ...CRON_ONLY_CAPABILITIES,
      features: ["agentProfiles", "customTarball"],
    },
    supported: true,
    unmet: [],
    isLoading: false,
  });
  mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
  const entry = {
    ...BUNDLE_ENTRY,
    requires: {
      ...BUNDLE_ENTRY.requires,
      features: ["agentProfiles", "customTarball"],
    },
  };
  const { user } = renderPage(entry);
  await fillForm(user);
  await user.click(screen.getByTestId("automation-agent-profile"));
  await user.click(await screen.findByRole("option", { name: "Reviewer" }));
  await create(user);
  await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
  expect(mocks.runAction.mock.calls[0][1]).toMatchObject({
    agent_profile_id: "review-profile",
  });
});

it.each([false, true])(
  "respects backend profile availability (%s) in template setup",
  async (enabled) => {
    mocks.backendKind = "cloud";
    mocks.instanceConfig.mockReturnValue({
      data: { deploymentMode: "self_hosted", isAgentProfilesEnabled: enabled },
    });
    mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
    renderPage(BUNDLE_ENTRY);
    expect(Boolean(screen.queryByTestId("automation-agent-profile"))).toBe(
      enabled,
    );
  },
);

it("drops a selected profile from submission when backend availability changes", async () => {
  mocks.backendKind = "cloud";
  mocks.instanceConfig.mockReturnValue({
    data: { deploymentMode: "self_hosted", isAgentProfilesEnabled: true },
  });
  mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
  mocks.runAction.mockResolvedValue({ response: { id: "automation-1" } });
  const { user } = renderPage(BUNDLE_ENTRY);
  await fillForm(user);
  await user.click(screen.getByTestId("automation-agent-profile"));
  await user.click(await screen.findByRole("option", { name: "Reviewer" }));
  mocks.instanceConfig.mockReturnValue({
    data: { deploymentMode: "self_hosted", isAgentProfilesEnabled: false },
  });
  await user.type(screen.getByTestId("setup-field-widgetName"), " updated");
  expect(
    screen.queryByTestId("automation-agent-profile"),
  ).not.toBeInTheDocument();
  await create(user);
  await waitFor(() => expect(mocks.runAction).toHaveBeenCalled());
  expect(mocks.runAction.mock.calls[0][1].agent_profile_id).toBe("");
  expect(mocks.runAction.mock.calls[0][2]).not.toHaveProperty(
    "agent_profile_id",
  );
});

it("cancels queued profile preflight when eligibility changes", async () => {
  mocks.backendKind = "cloud";
  mocks.instanceConfig.mockReturnValue({
    data: { deploymentMode: "self_hosted", isAgentProfilesEnabled: true },
  });
  mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
  const { user, rerender } = renderPage(BUNDLE_ENTRY);
  await fillForm(user);
  await user.click(screen.getByTestId("automation-agent-profile"));
  await user.click(await screen.findByRole("option", { name: "Reviewer" }));
  await user.click(screen.getByTestId("setup-field-widgetName"));
  await user.tab();
  vi.mocked(AutomationService.validateDraft).mockClear();
  mocks.instanceConfig.mockReturnValue({
    data: { deploymentMode: "self_hosted", isAgentProfilesEnabled: false },
  });
  rerender();
  await new Promise((resolve) => setTimeout(resolve, 500));
  expect(AutomationService.validateDraft).not.toHaveBeenCalled();
});

it("does not create when execution inputs change while preflight runs", async () => {
  // Arrange — preflight is held open while the backend withdraws profiles.
  mocks.backendKind = "cloud";
  mocks.instanceConfig.mockReturnValue({
    data: { deploymentMode: "self_hosted", isAgentProfilesEnabled: true },
  });
  mocks.capabilities.mockReturnValue(ACTION_DISCOVERED);
  let finishPreflight: (value: {
    valid: boolean;
    errors: [];
  }) => void = () => {};
  vi.mocked(AutomationService.validateDraft).mockImplementation(
    () =>
      new Promise((resolve) => {
        finishPreflight = resolve;
      }),
  );
  const { user, rerender } = renderPage(BUNDLE_ENTRY);
  await fillForm(user);
  await user.click(screen.getByTestId("automation-agent-profile"));
  await user.click(await screen.findByRole("option", { name: "Reviewer" }));
  vi.mocked(AutomationService.validateDraft).mockClear();

  // Act
  await create(user);
  await waitFor(() =>
    expect(AutomationService.validateDraft).toHaveBeenCalled(),
  );
  mocks.instanceConfig.mockReturnValue({
    data: { deploymentMode: "self_hosted", isAgentProfilesEnabled: false },
  });
  rerender();
  finishPreflight({ valid: true, errors: [] });

  // Assert — what was checked is no longer what would be sent.
  await waitFor(() =>
    expect(screen.getByTestId("setup-create-button")).toBeEnabled(),
  );
  expect(mocks.runAction).not.toHaveBeenCalled();
});
