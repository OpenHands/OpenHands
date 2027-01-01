import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { getAcpProvider as getClientAcpProvider } from "@openhands/typescript-client";
import {
  AgentSettingsScreen,
  type AgentSettingsSaveControl,
} from "#/routes/agent-settings";
import SettingsService from "#/api/settings-service/settings-service.api";
import { SecretsService } from "#/api/secrets-service";
import SkillsService from "#/api/skills-service";
import MetaProfilesService from "#/api/meta-profiles-service/meta-profiles-service.api";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import { Settings, SkillInfo } from "#/types/settings";
import {
  ACP_PROVIDERS,
  ACP_VERTEX_SAFE_MODEL,
} from "#/constants/acp-providers";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { parseCommand } from "#/utils/acp-command";
import { I18nKey } from "#/i18n/declaration";

const CLAUDE_COMMAND = getClientAcpProvider("claude-code")!.default_command;
const CODEX_COMMAND = getClientAcpProvider("codex")!.default_command;
const OPENCODE_PROVIDER = getClientAcpProvider("opencode")!;

// Stub the login-detection probe so the ACP credentials section doesn't spin a
// subprocess; default to no detected session so existing tests are unaffected.
const acpAuthStatusMock = vi.hoisted(() => vi.fn());
vi.mock("#/hooks/query/use-acp-auth-status", () => ({
  useAcpAuthStatus: (...args: unknown[]) => acpAuthStatusMock(...args),
}));

// What the provider's own server reports; empty unless a test sets it.
const acpModelDiscoveryMock = vi.hoisted(() => vi.fn());
vi.mock("#/hooks/query/use-acp-model-discovery", () => ({
  useAcpModelDiscovery: (...args: unknown[]) => ({
    effortsFor: () => [],
    defaultEffort: null,
    ...acpModelDiscoveryMock(...args),
  }),
}));
const NO_DISCOVERY = {
  discovery: null,
  models: [],
  source: "none",
  defaultModelId: null,
  isDiscovering: false,
};
const CLAUDE_MODELS = [
  { id: "default", label: "Default (recommended)" },
  { id: "haiku", label: "Haiku" },
];

const profileSupportsSecretRefsMock = vi.hoisted(() => vi.fn(() => true));
const profileSupportsInstructionsMock = vi.hoisted(() => vi.fn(() => false));
const profileSupportsSkillsMock = vi.hoisted(() => vi.fn(() => true));
const profileSupportsRouterMock = vi.hoisted(() => vi.fn(() => true));
vi.mock("#/api/agent-profiles-service/profile-field-support", () => ({
  agentProfileSupportsSecretRefs: () => profileSupportsSecretRefsMock(),
  agentProfileSupportsInstructions: () => profileSupportsInstructionsMock(),
  agentProfileSupportsSkills: () => profileSupportsSkillsMock(),
  agentProfileSupportsTools: () => true,
  agentProfileSupportsRouter: () => profileSupportsRouterMock(),
}));

// The secret picker lists the user's saved secrets; stub the query so these
// tests don't need a live secrets store.
const savedSecretsMock = vi.hoisted(() =>
  vi.fn<
    () => { name: string; description?: string; system_managed?: boolean }[]
  >(),
);
vi.mock("#/hooks/query/use-get-secrets", () => ({
  useSearchSecrets: () => ({ data: savedSecretsMock() }),
}));

// Observe toasts so a silent credential save can be asserted as silent.
const toastMocks = vi.hoisted(() => ({
  success: vi.fn(),
  error: vi.fn(),
  warning: vi.fn(),
}));
vi.mock("#/utils/custom-toast-handlers", () => ({
  displaySuccessToast: toastMocks.success,
  displayErrorToast: toastMocks.error,
  displayWarningToast: toastMocks.warning,
}));

function buildSettings(overrides: Partial<Settings> = {}): Settings {
  return {
    ...MOCK_DEFAULT_USER_SETTINGS,
    ...overrides,
    agent_settings:
      overrides.agent_settings ?? MOCK_DEFAULT_USER_SETTINGS.agent_settings,
  };
}

function renderAgentSettingsScreen(
  props: Partial<React.ComponentProps<typeof AgentSettingsScreen>> = {},
) {
  let control: AgentSettingsSaveControl | null = null;
  const view = render(
    <AgentSettingsScreen
      onSaveControlChange={(next) => {
        control = next;
      }}
      {...props}
    />,
    {
      wrapper: ({ children }) => (
        <MemoryRouter>
          <QueryClientProvider
            client={
              new QueryClient({ defaultOptions: { queries: { retry: false } } })
            }
          >
            {children}
          </QueryClientProvider>
        </MemoryRouter>
      ),
    },
  );
  return { ...view, control: () => control! };
}

const CLAUDE_PROFILE = {
  agent_kind: "acp",
  acp_server: "claude-code",
  acp_command: [],
  acp_args: [],
  acp_model: "",
};

describe("AgentSettingsScreen", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    // The form owns the ACP credential form, which reads secrets on mount.
    vi.spyOn(SecretsService, "getSecrets").mockResolvedValue([]);
    vi.spyOn(SecretsService, "createSecret").mockResolvedValue();
    acpAuthStatusMock.mockReturnValue({
      status: "unknown",
      isChecking: false,
      isSupported: true,
    });
    acpModelDiscoveryMock.mockReturnValue(NO_DISCOVERY);
    toastMocks.success.mockClear();
    toastMocks.error.mockClear();
    toastMocks.warning.mockClear();
    profileSupportsSecretRefsMock.mockReturnValue(true);
    savedSecretsMock.mockReturnValue([
      { name: "GITHUB_TOKEN", description: "repo access" },
      { name: "DATADOG_API_KEY" },
      { name: "PROD_DB_URL" },
    ]);
  });

  it("adds a reusable secret inline without narrowing the agent's secret scope", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands", secret_refs: null },
    });
    await screen.findByTestId("agent-settings-screen");
    await user.click(
      screen.getByTestId("agent-secrets-section").querySelector("summary")!,
    );
    await user.click(screen.getByTestId("agent-add-secret"));
    await user.type(screen.getByTestId("name-input"), "NEW_SECRET");
    await user.type(screen.getByTestId("value-input"), "test-value");
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() => expect(SecretsService.createSecret).toHaveBeenCalled());
    expect(control().buildAgentProfileFields()).toMatchObject({
      secret_refs: null,
    });
  });

  it("confirms shared secret deletion, keeps it on cancel, and clears this agent's custom selection on confirm", async () => {
    const user = userEvent.setup();
    const deleteSecret = vi
      .spyOn(SecretsService, "deleteSecret")
      .mockResolvedValue();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        secret_refs: ["GITHUB_TOKEN"],
      },
    });
    await screen.findByTestId("agent-settings-screen");
    await user.click(
      screen.getByTestId("agent-secrets-section").querySelector("summary")!,
    );
    await user.click(
      screen.getByTestId("agent-settings-secret-delete-GITHUB_TOKEN"),
    );
    expect(screen.getByTestId("confirmation-modal")).toHaveTextContent(
      "SETTINGS$SHARED_RESOURCE_DELETE_WARNING",
    );
    await user.click(screen.getByTestId("cancel-button"));
    expect(deleteSecret).not.toHaveBeenCalled();
    expect(control().buildAgentProfileFields()).toMatchObject({
      secret_refs: ["GITHUB_TOKEN"],
    });

    await user.click(
      screen.getByTestId("agent-settings-secret-delete-GITHUB_TOKEN"),
    );
    await user.click(screen.getByTestId("confirm-button"));
    await waitFor(() =>
      expect(deleteSecret).toHaveBeenCalledWith("GITHUB_TOKEN"),
    );
    await waitFor(() =>
      expect(control().buildAgentProfileFields()).toMatchObject({
        secret_refs: [],
      }),
    );
    expect(
      screen.queryByTestId("agent-settings-secret-GITHUB_TOKEN"),
    ).not.toBeInTheDocument();
  });

  it("keeps the secret and current agent selection when global deletion fails", async () => {
    const user = userEvent.setup();
    vi.spyOn(SecretsService, "deleteSecret").mockRejectedValue(
      new Error("Cannot delete secret"),
    );
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        secret_refs: ["GITHUB_TOKEN"],
      },
    });
    await screen.findByTestId("agent-settings-screen");
    await user.click(
      screen.getByTestId("agent-secrets-section").querySelector("summary")!,
    );
    await user.click(
      screen.getByTestId("agent-settings-secret-delete-GITHUB_TOKEN"),
    );
    await user.click(screen.getByTestId("confirm-button"));

    await waitFor(() => expect(toastMocks.error).toHaveBeenCalled());
    expect(screen.getByTestId("confirmation-modal")).toBeInTheDocument();
    expect(
      screen.getByTestId("agent-settings-secret-GITHUB_TOKEN"),
    ).toBeChecked();
    expect(control().buildAgentProfileFields()).toMatchObject({
      secret_refs: ["GITHUB_TOKEN"],
    });
  });

  it("offers global secret deletion even on the default agent without letting its shared scope be toggled", async () => {
    const user = userEvent.setup();
    renderAgentSettingsScreen({
      isDefaultProfile: true,
      agentSettingsOverride: { agent_kind: "openhands", secret_refs: null },
    });
    await screen.findByTestId("agent-settings-screen");
    await user.click(
      screen.getByTestId("agent-secrets-section").querySelector("summary")!,
    );

    expect(
      screen.getByTestId("agent-settings-secret-GITHUB_TOKEN"),
    ).toBeDisabled();
    await user.click(
      screen.getByTestId("agent-settings-secret-delete-GITHUB_TOKEN"),
    );
    expect(screen.getByTestId("confirmation-modal")).toHaveTextContent(
      "SETTINGS$SHARED_RESOURCE_DELETE_WARNING",
    );
  });

  it("opens MCP server setup inside the agent form", async () => {
    const user = userEvent.setup();
    renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands" },
    });
    await screen.findByTestId("agent-settings-screen");
    await user.click(
      screen.getByTestId("agent-mcp-section").querySelector("summary")!,
    );
    expect(screen.getByTestId("agent-mcp-setup")).toBeVisible();
    await user.click(screen.getByTestId("agent-mcp-add-custom"));
    expect(screen.getByTestId("mcp-custom-editor")).toBeInTheDocument();
  });

  it("includes a new secret in a custom scope before its catalog reloads", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands", secret_refs: [] },
    });
    await screen.findByTestId("agent-settings-screen");
    await user.click(
      screen.getByTestId("agent-secrets-section").querySelector("summary")!,
    );
    await user.click(screen.getByTestId("agent-add-secret"));
    await user.type(screen.getByTestId("name-input"), "NEW_SECRET");
    await user.type(screen.getByTestId("value-input"), "test-value");
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() =>
      expect(control().buildAgentProfileFields()).toMatchObject({
        secret_refs: ["NEW_SECRET"],
      }),
    );
  });

  it("can save a new secret without adding it to a custom profile scope", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands", secret_refs: [] },
      selectAddedSecretOnSave: false,
    });
    await screen.findByTestId("agent-settings-screen");
    await user.click(
      screen.getByTestId("agent-secrets-section").querySelector("summary")!,
    );
    await user.click(screen.getByTestId("agent-add-secret"));
    await user.type(screen.getByTestId("name-input"), "NEW_SECRET");
    await user.type(screen.getByTestId("value-input"), "test-value");
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() => expect(SecretsService.createSecret).toHaveBeenCalled());
    expect(control().buildAgentProfileFields()).toMatchObject({
      secret_refs: [],
    });
  });

  it("builds tool_concurrency_limit from the input on the OpenHands path", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        tool_concurrency_limit: 1,
      },
    });
    await screen.findByTestId("agent-settings-screen");

    const input = screen.getByTestId("sdk-settings-tool_concurrency_limit");
    await user.clear(input);
    await user.type(input, "4");

    // Coerced to a number (not the raw input string) via the shared
    // schema-driven coercion.
    expect(control().buildAgentProfileFields()).toMatchObject({
      tool_concurrency_limit: 4,
    });
  });

  it("opens a stored ACP profile on its command and saved model", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...CLAUDE_PROFILE,
        acp_command: ["npx", "-y", "@agentclientprotocol/claude-agent-acp"],
        acp_model: "my-pinned-fork-model",
      },
    });

    const commandInput = (await screen.findByTestId(
      "agent-command-input",
    )) as HTMLTextAreaElement;
    expect(commandInput.value).toBe(
      "npx -y @agentclientprotocol/claude-agent-acp",
    );
    expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
      "my-pinned-fork-model",
    );
    expect(screen.queryByTestId("agent-model-input")).toBeNull();
  });

  it("starts a built-in provider on the agent's own default before any model list", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });

    await screen.findByTestId("agent-command-input");
    expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
      "SETTINGS$AGENT_MODEL_AGENT_DEFAULT",
    );
    expect(
      screen.getByTestId("agent-model-list-after-first-conversation"),
    ).toBeInTheDocument();
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_model: null,
    });
  });

  it("says when the models come from the last conversation", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      models: CLAUDE_MODELS,
      source: "remembered",
    });
    renderAgentSettingsScreen({ agentSettingsOverride: CLAUDE_PROFILE });

    expect(
      await screen.findByTestId("agent-model-list-remembered"),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("agent-model-list-after-first-conversation"),
    ).toBeNull();
  });

  it("keeps Gemini on its Vertex-safe model instead of offering its own default", async () => {
    const user = userEvent.setup();
    renderAgentSettingsScreen({
      agentSettingsOverride: { ...CLAUDE_PROFILE, acp_server: "gemini-cli" },
    });

    await screen.findByTestId("agent-command-input");
    expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
      ACP_VERTEX_SAFE_MODEL,
    );
    await user.click(screen.getByLabelText("SETTINGS$AGENT_MODEL"));
    expect(
      screen.queryByRole("option", {
        name: "SETTINGS$AGENT_MODEL_AGENT_DEFAULT",
      }),
    ).toBeNull();
  });

  it("puts the credentials before the model, since the models depend on them", async () => {
    renderAgentSettingsScreen({ agentSettingsOverride: CLAUDE_PROFILE });

    const model = await screen.findByTestId("agent-model-selector");
    const credentials = screen.getByText("SETTINGS$ACP_CREDENTIALS_TITLE");
    expect(
      credentials.compareDocumentPosition(model) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("builds the selected built-in ACP model", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      models: CLAUDE_MODELS,
      source: "live",
    });
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });

    await screen.findByTestId("agent-command-input");
    await user.click(screen.getByLabelText("SETTINGS$AGENT_MODEL"));
    await user.click(await screen.findByText("Haiku"));

    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_model: "haiku",
    });
  });

  it("saves the reasoning effort the chosen model offers", async () => {
    const efforts = [
      { value: "low", label: "Low" },
      { value: "high", label: "High" },
    ];
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      discovery: { efforts_by_model: { default: [], haiku: [] } },
      models: CLAUDE_MODELS,
      source: "live",
      defaultModelId: "default",
      defaultEffort: "high",
      effortsFor: (model: string | null) => (model === "haiku" ? [] : efforts),
    });
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...CLAUDE_PROFILE,
        acp_model: "default",
        acp_effort: "low",
      },
    });

    await screen.findByTestId("agent-effort-selector");
    expect(
      screen.getByLabelText("SCHEMA$LLM$REASONING_EFFORT$LABEL"),
    ).toHaveValue("Low");

    await user.click(
      screen.getByLabelText("SCHEMA$LLM$REASONING_EFFORT$LABEL"),
    );
    await user.click(await screen.findByRole("option", { name: "High" }));
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_model: "default",
      acp_effort: "high",
    });

    // Haiku offers no effort: the stored one is cleared explicitly.
    await user.click(screen.getByLabelText("SETTINGS$AGENT_MODEL"));
    await user.click(await screen.findByRole("option", { name: "Haiku" }));
    expect(screen.queryByTestId("agent-effort-selector")).toBeNull();
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_model: "haiku",
      acp_effort: null,
    });
  });

  it("preserves stored effort when discovery has no result for the model", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      discovery: { efforts_by_model: { haiku: [] } },
      models: CLAUDE_MODELS,
      source: "live",
    });
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...CLAUDE_PROFILE,
        acp_model: "default",
        acp_effort: "high",
      },
    });

    await screen.findByTestId("agent-model-selector");
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_effort: "high",
    });
  });

  it("sends no effort for a profile that never had one", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      models: CLAUDE_MODELS,
      source: "live",
    });
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });

    await screen.findByTestId("agent-model-selector");
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "acp_effort",
    );
  });

  it("offers OpenCode and leaves its default command to the profile resolver", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });
    await screen.findByTestId("agent-command-input");
    await user.click(screen.getByTestId("agent-preset-selector"));
    await user.click(await screen.findByRole("option", { name: "OpenCode" }));

    expect(screen.getByTestId("agent-command-input")).toHaveValue(
      OPENCODE_PROVIDER.default_command.join(" "),
    );
    expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
      "SETTINGS$AGENT_MODEL_AGENT_DEFAULT",
    );

    expect(control().buildAgentProfileFields()).toMatchObject({
      agent_kind: "acp",
      acp_server: "opencode",
      acp_command: null,
      acp_args: null,
      acp_model: null,
    });
  });

  it.each([null, [...OPENCODE_PROVIDER.default_command]])(
    "reloads OpenCode with command %j without losing its preset or model",
    async (command) => {
      const { control } = renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "acp",
          acp_server: "opencode",
          acp_command: command,
          acp_model: "opencode/big-pickle",
        },
      });

      expect(await screen.findByTestId("agent-preset-selector")).toHaveValue(
        "OpenCode",
      );
      expect(screen.getByTestId("agent-command-input")).toHaveValue(
        OPENCODE_PROVIDER.default_command.join(" "),
      );
      expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
        "opencode/big-pickle",
      );
      // Old explicit defaults are cleared on the next save; new profiles
      // resolve the current registry command rather than pinning a CLI version.
      expect(control().buildAgentProfileFields()).toMatchObject({
        acp_server: "opencode",
        acp_command: null,
        acp_model: "opencode/big-pickle",
      });
    },
  );

  it.each(["opencode-go/kimi-k3"])(
    "preserves the OpenCode preset when reopening and changing Go model %s",
    async (model) => {
      const user = userEvent.setup();
      const { control } = renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "acp",
          acp_server: "opencode",
          acp_command: null,
          acp_model: model,
        },
      });

      expect(await screen.findByTestId("agent-preset-selector")).toHaveValue(
        "OpenCode",
      );
      expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(model);
      expect(control().buildAgentProfileFields()).toMatchObject({
        acp_server: "opencode",
        acp_command: null,
        acp_model: model,
      });

      // Changing the model must not turn the provider into a Custom ACP command.
      await user.click(screen.getByLabelText("SETTINGS$AGENT_MODEL"));
      await user.click(
        await screen.findByRole("option", {
          name: "SETTINGS$AGENT_PRESET_CUSTOM",
        }),
      );
      await user.type(
        screen.getByTestId("agent-model-input"),
        "opencode-go/deepseek-v4-flash",
      );
      expect(control().buildAgentProfileFields()).toMatchObject({
        acp_server: "opencode",
        acp_command: null,
        acp_model: "opencode-go/deepseek-v4-flash",
      });
    },
  );

  it("clears the model when switching from a built-in provider to Custom", async () => {
    // Picking Custom must not leak the built-in default model onto an
    // unrelated wrapper.
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });
    await screen.findByTestId("agent-command-input");
    expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
      "SETTINGS$AGENT_MODEL_AGENT_DEFAULT",
    );

    await user.click(screen.getByTestId("agent-preset-selector"));
    await user.click(
      await screen.findByRole("option", {
        name: "SETTINGS$AGENT_PRESET_CUSTOM",
      }),
    );
    const commandInput = screen.getByTestId("agent-command-input");
    await user.clear(commandInput);
    await user.type(commandInput, "my-custom-acp --flag");

    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_server: "custom",
      acp_command: "my-custom-acp --flag",
      acp_model: null,
    });
  });

  it("offers the Pi preset and leaves its model to Pi", async () => {
    const pi = getClientAcpProvider("pi")!;
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });
    await screen.findByTestId("agent-command-input");

    await user.click(screen.getByTestId("agent-preset-selector"));
    await user.click(await screen.findByRole("option", { name: "Pi" }));

    expect(screen.getByTestId("agent-command-input")).toHaveValue(
      pi.default_command.join(" "),
    );
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_server: "pi",
      acp_command: null,
      acp_model: null,
    });
  });

  it("lists the models the agent reports and names its own default", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      source: "live",
      models: [
        { id: "default", label: "Default (recommended)" },
        { id: "claude-fable-5[1m]", label: "Fable 5 (1M)" },
        { id: "sonnet", label: "Sonnet" },
      ],
      defaultModelId: "default",
    });
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });
    await screen.findByTestId("agent-command-input");
    expect(acpModelDiscoveryMock).toHaveBeenLastCalledWith("claude-code", {
      secretRefs: null,
    });

    await user.click(screen.getByLabelText("SETTINGS$AGENT_MODEL"));
    await user.click(
      await screen.findByRole("option", { name: "Fable 5 (1M)" }),
    );
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_model: "claude-fable-5[1m]",
    });

    await user.click(screen.getByLabelText("SETTINGS$AGENT_MODEL"));
    await user.click(
      await screen.findByRole("option", {
        name: "SETTINGS$AGENT_MODEL_AGENT_DEFAULT_IS",
      }),
    );
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_model: null,
    });
  });

  it("keeps a saved model selectable when the agent no longer lists it", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      source: "live",
      models: [{ id: "gpt-6-astra", label: "GPT-6 Astra" }],
      defaultModelId: "gpt-6-astra",
    });
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...CLAUDE_PROFILE,
        acp_server: "codex",
        acp_model: "gpt-5.5",
      },
    });

    await screen.findByTestId("agent-command-input");
    expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
      "gpt-5.5",
    );
    expect(screen.queryByTestId("agent-model-input")).toBeNull();
  });

  it("offers Pi's own default and saves no model for it", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      models: [
        { id: "anthropic/claude-opus-4-8", label: "Claude Opus 4.8" },
        { id: "anthropic/claude-sonnet-5", label: "Claude Sonnet 5" },
      ],
      defaultModelId: "anthropic/claude-opus-4-8",
    });
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { ...CLAUDE_PROFILE, acp_server: "pi" },
    });

    await screen.findByTestId("agent-command-input");
    expect(screen.getByLabelText("SETTINGS$AGENT_MODEL")).toHaveValue(
      "SETTINGS$AGENT_MODEL_AGENT_DEFAULT_IS",
    );
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_server: "pi",
      acp_model: null,
    });

    await user.click(screen.getByLabelText("SETTINGS$AGENT_MODEL"));
    await user.click(
      await screen.findByRole("option", { name: "Claude Sonnet 5" }),
    );
    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_model: "anthropic/claude-sonnet-5",
    });
  });

  it("asks for models with only the secrets the profile allows", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...CLAUDE_PROFILE,
        secret_refs: ["ANTHROPIC_API_KEY"],
      },
    });

    await screen.findByTestId("agent-command-input");
    expect(acpModelDiscoveryMock).toHaveBeenLastCalledWith("claude-code", {
      secretRefs: ["ANTHROPIC_API_KEY"],
    });
  });

  it("asks a custom command for its models", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...CLAUDE_PROFILE,
        acp_server: "custom",
        acp_command: ["my-acp-wrapper"],
      },
    });

    await screen.findByTestId("agent-command-input");
    expect(acpModelDiscoveryMock).toHaveBeenLastCalledWith("custom", {
      secretRefs: null,
      command: ["my-acp-wrapper"],
    });
  });

  it("does not ask an empty custom command for its models", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...CLAUDE_PROFILE,
        acp_server: "custom",
        acp_command: [],
      },
    });

    await screen.findByTestId("agent-command-input");
    expect(acpModelDiscoveryMock).toHaveBeenLastCalledWith(null, {
      secretRefs: null,
    });
  });

  it("asks for credentials when the agent needs a login to list models", async () => {
    acpModelDiscoveryMock.mockReturnValue({
      ...NO_DISCOVERY,
      discovery: {
        agent_name: null,
        agent_version: null,
        current_model_id: null,
        available_models: [],
        supports_runtime_model_switch: false,
        error: { code: "ACPAuthRequired", detail: "log in" },
      },
    });
    acpAuthStatusMock.mockReturnValue({
      status: "authenticated",
      isChecking: false,
      isSupported: true,
    });
    renderAgentSettingsScreen({
      agentSettingsOverride: { ...CLAUDE_PROFILE, acp_server: "gemini-cli" },
    });

    expect(
      await screen.findByTestId("agent-model-discovery-needs-auth"),
    ).toBeInTheDocument();
    // The agent refused the login a local file check counted as signed in.
    expect(screen.queryByTestId("settings-acp-auth-detected")).toBeNull();
  });

  it("hides the local-only presets on a cloud backend", async () => {
    __resetActiveStoreForTests();
    setRegisteredBackends([
      {
        id: "cloud-1",
        name: "Cloud",
        host: "https://app.example.com",
        apiKey: "key",
        kind: "cloud",
      },
    ]);
    setActiveSelection({ backendId: "cloud-1", orgId: null });
    try {
      render(
        <AgentSettingsScreen
          agentSettingsOverride={CLAUDE_PROFILE}
          onSaveControlChange={() => {}}
        />,
        {
          wrapper: ({ children }) => (
            <MemoryRouter>
              <QueryClientProvider
                client={
                  new QueryClient({
                    defaultOptions: { queries: { retry: false } },
                  })
                }
              >
                <ActiveBackendProvider>{children}</ActiveBackendProvider>
              </QueryClientProvider>
            </MemoryRouter>
          ),
        },
      );
      await screen.findByTestId("agent-command-input");
      await userEvent
        .setup()
        .click(screen.getByTestId("agent-preset-selector"));

      expect(
        await screen.findByRole("option", { name: "Codex" }),
      ).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: "Pi" })).toBeNull();
      expect(screen.queryByRole("option", { name: "OpenCode" })).toBeNull();
    } finally {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    }
  });

  it("reconciles the model when the command is retyped to a different provider", async () => {
    // The textarea is the other way to change provider, so it must drop the
    // previous provider's model just like the preset dropdown does.
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { ...CLAUDE_PROFILE, acp_model: "haiku" },
    });
    await screen.findByTestId("agent-command-input");

    const commandInput = screen.getByTestId("agent-command-input");
    await user.clear(commandInput);
    await user.type(commandInput, CODEX_COMMAND.join(" "));

    expect(control().buildAgentProfileFields()).toMatchObject({
      acp_server: "codex",
      acp_command: null,
      acp_model: null,
    });
  });

  it("shows OpenHands and ACP as direct agent type choices", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands" },
    });

    const selector = await screen.findByTestId("agent-type-selector");
    const openHandsOption = within(selector).getByRole("radio", {
      name: "SETTINGS$AGENT_TYPE_OPENHANDS",
    });
    const acpOption = within(selector).getByRole("radio", {
      name: "SETTINGS$AGENT_TYPE_ACP",
    });

    expect(openHandsOption).toHaveAttribute("aria-checked", "true");
    expect(acpOption).toHaveAttribute("aria-checked", "false");
    expect(
      within(selector).queryByLabelText("COMMON$CLEAR_SELECTION"),
    ).toBeNull();
  });

  it("prefills Claude Code when switching to ACP", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands" },
    });
    await screen.findByTestId("agent-settings-screen");

    await user.click(screen.getByTestId("agent-type-selector-option-acp"));

    const commandInput = (await screen.findByTestId(
      "agent-command-input",
    )) as HTMLTextAreaElement;
    expect(commandInput.value).toBe(CLAUDE_COMMAND.join(" "));
    expect(control().buildAgentProfileFields()).toEqual({
      agent_kind: "acp",
      mcp_server_refs: null,
      secret_refs: null,
      acp_server: "claude-code",
      // The default command is left to the registry rather than pinned.
      acp_command: null,
      acp_args: null,
      acp_model: null,
    });
  });

  it("drops the ACP fields when switching back to OpenHands", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });
    await screen.findByTestId("agent-command-input");

    await user.click(
      screen.getByTestId("agent-type-selector-option-openhands"),
    );

    const fields = control().buildAgentProfileFields();
    expect(fields).not.toHaveProperty("acp_server");
    expect(fields).toMatchObject({
      agent_kind: "openhands",
      mcp_server_refs: null,
      secret_refs: null,
      tools: null,
      tool_concurrency_limit: 1,
    });
    // Like a new profile, the OpenHands variant starts from the global values.
    expect(fields).toHaveProperty("condenser");
    expect(fields).toHaveProperty("verification");
  });

  it.each(["", "   \t   "])(
    "is invalid when the ACP command is %j",
    async (command) => {
      // The agent-server cannot spawn an empty command.
      const user = userEvent.setup();
      const { control } = renderAgentSettingsScreen({
        agentSettingsOverride: CLAUDE_PROFILE,
      });
      const cmd = await screen.findByTestId("agent-command-input");
      expect(control().isValid).toBe(true);

      await user.clear(cmd);
      if (command) await user.type(cmd, command);

      expect(control().isValid).toBe(false);
    },
  );

  it("round-trips a Custom command with quoted args", async () => {
    // ``bash -c "echo hi"`` must not tokenise as
    // ``["bash","-c","\"echo","hi\""]``.
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });
    const cmd = await screen.findByTestId("agent-command-input");
    await user.clear(cmd);
    await user.type(cmd, 'bash -c "echo hi"');

    const fields = control().buildAgentProfileFields();
    expect(fields).toMatchObject({ acp_server: "custom" });
    expect(
      parseCommand((fields as { acp_command: string }).acp_command),
    ).toEqual(["bash", "-c", "echo hi"]);
  });

  it("keeps the registry default when a profile stores only acp_args", async () => {
    // The default command must be expanded before the args are appended, or
    // an edit would save the bare args and drop the provider's command.
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { ...CLAUDE_PROFILE, acp_args: ["--extra-arg"] },
    });
    const cmd = (await screen.findByTestId(
      "agent-command-input",
    )) as HTMLTextAreaElement;
    expect(cmd.value).toBe(`${CLAUDE_COMMAND.join(" ")} --extra-arg`);

    await user.click(cmd);
    await user.keyboard("{End} --saved");

    const fields = control().buildAgentProfileFields();
    expect(fields).toMatchObject({ acp_server: "custom", acp_args: null });
    expect(
      parseCommand((fields as { acp_command: string }).acp_command),
    ).toEqual([...CLAUDE_COMMAND, "--extra-arg", "--saved"]);
  });

  it("is clean again after reverting an agent-type change", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands" },
    });
    await screen.findByTestId("agent-type-selector");
    expect(control().isDirty).toBe(false);

    await user.click(screen.getByTestId("agent-type-selector-option-acp"));
    expect(control().isDirty).toBe(true);

    await user.click(
      screen.getByTestId("agent-type-selector-option-openhands"),
    );
    expect(control().isDirty).toBe(false);
  });

  it("saves typed ACP credentials through the save control", async () => {
    const user = userEvent.setup();
    const createSecret = vi.spyOn(SecretsService, "createSecret");
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands" },
    });
    await screen.findByTestId("agent-settings-screen");

    await user.click(screen.getByTestId("agent-type-selector-option-acp"));
    await user.type(
      await screen.findByTestId("settings-acp-secret-ANTHROPIC_API_KEY"),
      "sk-ant-xyz",
    );
    expect(control().credentials.isDirty).toBe(true);

    let saved = false;
    await act(async () => {
      saved = await control().credentials.save({ silent: true });
    });

    expect(saved).toBe(true);
    expect(createSecret).toHaveBeenCalledWith(
      "ANTHROPIC_API_KEY",
      "sk-ant-xyz",
      undefined,
    );
    // The editor owns the single "saved" toast.
    expect(toastMocks.success).not.toHaveBeenCalled();
  });

  it("a credentials-only edit marks the form dirty", async () => {
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
    });
    await screen.findByTestId("agent-command-input");
    expect(control().isDirty).toBe(false);

    await user.type(
      await screen.findByTestId("settings-acp-secret-ANTHROPIC_API_KEY"),
      "sk-ant-only",
    );

    expect(control().isDirty).toBe(true);
  });

  it("shows the 'already signed in' banner in the credentials section when authenticated", async () => {
    acpAuthStatusMock.mockReturnValue({
      status: "authenticated",
      isChecking: false,
      isSupported: true,
    });

    renderAgentSettingsScreen({ agentSettingsOverride: CLAUDE_PROFILE });
    await screen.findByTestId("agent-settings-screen");

    expect(
      await screen.findByTestId("settings-acp-auth-detected"),
    ).toBeInTheDocument();
  });
});

describe("AgentSettingsScreen — MCP server scope", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  function seedWithMcp(mcpConfig: Record<string, unknown>) {
    // `useSettings` prefers `agent_settings.mcp_config` over the top-level
    // field, so seed it where the hook actually reads.
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      buildSettings({
        agent_settings: {
          ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
          agent_kind: "openhands",
          mcp_config: mcpConfig,
        },
      } as never),
    );
  }

  const TWO_SERVERS = {
    github: { url: "https://mcp.example/github", transport: "shttp" },
    postgres: { url: "https://mcp.example/pg", transport: "shttp" },
  };

  it("lists configured servers read-only and persists null by default", async () => {
    seedWithMcp(TWO_SERVERS);
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        mcp_server_refs: null,
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });
    await screen.findByTestId("agent-settings-screen");

    const github = screen.getByTestId("agent-settings-mcp-github");
    expect(github).toBeChecked();
    expect(github).toBeDisabled();
    expect(control!.buildAgentProfileFields()).toMatchObject({
      mcp_server_refs: null,
    });
  });

  it("seeds from a stored scope and persists the selection", async () => {
    seedWithMcp(TWO_SERVERS);
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        mcp_server_refs: ["github"],
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });
    await screen.findByTestId("agent-settings-screen");

    expect(screen.getByTestId("agent-settings-mcp-github")).toBeChecked();
    expect(screen.getByTestId("agent-settings-mcp-postgres")).not.toBeChecked();
    expect(control!.buildAgentProfileFields()).toMatchObject({
      mcp_server_refs: ["github"],
    });
  });

  it("does not restore a globally deleted MCP server when saving an open agent form", async () => {
    seedWithMcp(TWO_SERVERS);
    const deleteServer = vi
      .spyOn(SettingsService, "deleteMcpServer")
      .mockResolvedValue(true);
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        mcp_server_refs: ["github", "postgres"],
      },
    });
    await screen.findByTestId("agent-settings-screen");
    const user = userEvent.setup();
    await user.click(
      screen.getByTestId("agent-mcp-section").querySelector("summary")!,
    );
    await user.click(
      screen
        .getByTestId("agent-mcp-setup")
        .querySelector('[data-server-id="github"]')!,
    );
    await user.click(await screen.findByTestId("mcp-custom-editor-delete"));
    expect(screen.getByTestId("confirmation-modal")).toHaveTextContent(
      "SETTINGS$SHARED_RESOURCE_DELETE_WARNING",
    );
    await user.click(screen.getByTestId("confirm-button"));

    await waitFor(() => expect(deleteServer).toHaveBeenCalledWith("github"));
    await waitFor(() =>
      expect(control().buildAgentProfileFields()).toMatchObject({
        mcp_server_refs: ["postgres"],
      }),
    );
  });

  it("seeds a switch to custom with every configured server", async () => {
    // Turning the control on should narrow from the default rather than cut
    // the agent off from every server at once.
    seedWithMcp(TWO_SERVERS);
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        mcp_server_refs: null,
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });
    await screen.findByTestId("agent-settings-screen");

    const user = userEvent.setup();
    const combo = screen.getByTestId("agent-settings-mcp-mode");
    combo.focus();
    await user.keyboard("{ArrowDown}");
    await user.click(
      await screen.findByRole("option", {
        name: "SETTINGS$AGENT_PROFILE_MCP_CHOOSE",
      }),
    );

    await waitFor(() => {
      expect(control!.buildAgentProfileFields()).toMatchObject({
        mcp_server_refs: ["github", "postgres"],
      });
    });
    expect(screen.getByTestId("agent-settings-mcp-github")).toBeChecked();
    expect(screen.getByTestId("agent-settings-mcp-postgres")).toBeChecked();
  });

  it("warns about a ref whose server is gone, which would fail the launch", async () => {
    seedWithMcp(TWO_SERVERS);
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        mcp_server_refs: ["github", "deleted-server"],
      },
    });
    await screen.findByTestId("agent-settings-screen");

    expect(
      screen.getByTestId("agent-settings-mcp-deleted-server"),
    ).toBeChecked();
    expect(
      screen.getByTestId("agent-settings-mcp-dangling"),
    ).toBeInTheDocument();
  });

  it("scopes an ACP profile too, since the field lives on the profile base", async () => {
    seedWithMcp(TWO_SERVERS);
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "acp",
        acp_server: "claude-code",
        mcp_server_refs: ["github"],
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });
    await screen.findByTestId("agent-settings-screen");

    expect(screen.getByTestId("agent-settings-mcp-github")).toBeChecked();
    expect(control!.buildAgentProfileFields()).toMatchObject({
      agent_kind: "acp",
      mcp_server_refs: ["github"],
    });
  });

  it("explains the empty state when no server is configured", async () => {
    seedWithMcp({});
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
      },
    });
    await screen.findByTestId("agent-settings-screen");
    expect(
      screen.queryByTestId("agent-settings-mcp-list"),
    ).not.toBeInTheDocument();
    expect(
      screen.getByText("SETTINGS$AGENT_PROFILE_MCP_NONE"),
    ).toBeInTheDocument();
  });
});

describe("AgentSettingsScreen — MCP scope dirty tracking", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      buildSettings({
        agent_settings: {
          ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
          agent_kind: "openhands",
          mcp_config: {
            github: { url: "https://mcp.example/github", transport: "shttp" },
            postgres: { url: "https://mcp.example/pg", transport: "shttp" },
          },
        },
      } as never),
    );
  });

  async function dirtyForStoredRefs(refs: string[]) {
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        mcp_server_refs: refs,
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });
    await screen.findByTestId("agent-settings-screen");
    await screen.findByTestId("agent-settings-mcp-list");
    return () => control!.isDirty;
  }

  it("is clean on load when the stored order matches the config order", async () => {
    const isDirty = await dirtyForStoredRefs(["github", "postgres"]);
    await waitFor(() => expect(isDirty()).toBe(false));
  });

  it("is clean on load when the stored order differs from the config order", async () => {
    const isDirty = await dirtyForStoredRefs(["postgres", "github"]);
    await waitFor(() => expect(isDirty()).toBe(false));
  });
  describe("secret scope", () => {
    beforeEach(() => {
      acpAuthStatusMock.mockReturnValue({
        status: "unknown",
        isChecking: false,
        isSupported: true,
      });
      profileSupportsSecretRefsMock.mockReturnValue(true);
      savedSecretsMock.mockReturnValue([
        { name: "GITHUB_TOKEN", description: "repo access" },
        { name: "DATADOG_API_KEY" },
        { name: "PROD_DB_URL" },
      ]);
    });
    function seedOpenHandsSettings() {
      vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
        buildSettings({
          agent_settings: {
            ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
            agent_kind: "openhands",
          },
        }),
      );
    }

    it("lists every saved secret read-only and persists null by default", async () => {
      seedOpenHandsSettings();
      let control: AgentSettingsSaveControl | null = null;
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "openhands",
          secret_refs: null,
        },
        onSaveControlChange: (next) => {
          control = next;
        },
      });
      await screen.findByTestId("agent-settings-screen");

      expect(
        screen.getByTestId("agent-settings-secret-list"),
      ).toBeInTheDocument();
      const github = screen.getByTestId("agent-settings-secret-GITHUB_TOKEN");
      expect(github).toBeChecked();
      expect(github).toBeDisabled();
      expect(
        screen.getByTestId("agent-settings-secret-PROD_DB_URL"),
      ).toBeChecked();
      expect(control!.buildAgentProfileFields()).toMatchObject({
        secret_refs: null,
      });
    });

    it("seeds from a stored scope and persists the selection", async () => {
      seedOpenHandsSettings();
      let control: AgentSettingsSaveControl | null = null;
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "openhands",
          secret_refs: ["DATADOG_API_KEY"],
        },
        onSaveControlChange: (next) => {
          control = next;
        },
      });
      await screen.findByTestId("agent-settings-screen");

      expect(
        screen.getByTestId("agent-settings-secret-DATADOG_API_KEY"),
      ).toBeChecked();
      expect(
        screen.getByTestId("agent-settings-secret-PROD_DB_URL"),
      ).not.toBeChecked();
      expect(control!.buildAgentProfileFields()).toMatchObject({
        secret_refs: ["DATADOG_API_KEY"],
      });
    });

    it("keeps a stored ref whose secret no longer exists", async () => {
      // The save is a whole-profile overwrite, so dropping it here would
      // silently rewrite the user's scope.
      seedOpenHandsSettings();
      let control: AgentSettingsSaveControl | null = null;
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "openhands",
          secret_refs: ["DELETED_SECRET"],
        },
        onSaveControlChange: (next) => {
          control = next;
        },
      });
      await screen.findByTestId("agent-settings-screen");

      expect(
        screen.getByTestId("agent-settings-secret-DELETED_SECRET"),
      ).toBeChecked();
      expect(control!.buildAgentProfileFields()).toMatchObject({
        secret_refs: ["DELETED_SECRET"],
      });
    });

    it.each([{ secretRefs: [] }, { secretRefs: ["PROD_DB_URL"] }])(
      "preserves an existing ACP secret scope $secretRefs through an unrelated edit",
      async ({ secretRefs }) => {
        savedSecretsMock.mockReturnValue([
          { name: "ANTHROPIC_API_KEY" },
          { name: "PROD_DB_URL" },
        ]);
        seedOpenHandsSettings();
        let control: AgentSettingsSaveControl | null = null;
        renderAgentSettingsScreen({
          agentSettingsOverride: {
            agent_kind: "acp",
            acp_server: "claude-code",
            acp_command: [...CLAUDE_COMMAND],
            acp_args: [],
            acp_model: "haiku",
            secret_refs: secretRefs,
          },
          onSaveControlChange: (next) => {
            control = next;
          },
        });
        await screen.findByTestId("agent-command-input");
        expect(control!.isDirty).toBe(false);
        expect(
          screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
        ).not.toBeChecked();

        const user = userEvent.setup();
        await user.click(screen.getByTestId("agent-settings-mcp-mode"));
        await user.click(
          await screen.findByRole("option", {
            name: "SETTINGS$AGENT_PROFILE_MCP_CHOOSE",
          }),
        );
        expect(control!.buildAgentProfileFields()).toMatchObject({
          mcp_server_refs: [],
          secret_refs: secretRefs,
        });
      },
    );

    it("keeps a provider credential deselected when the saved ACP profile is reopened", async () => {
      savedSecretsMock.mockReturnValue([
        { name: "ANTHROPIC_API_KEY" },
        { name: "PROD_DB_URL" },
      ]);
      seedOpenHandsSettings();
      let control: AgentSettingsSaveControl | null = null;
      const onSaveControlChange = (next: AgentSettingsSaveControl | null) => {
        control = next;
      };
      const view = renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "acp",
          acp_server: "claude-code",
          acp_command: [...CLAUDE_COMMAND],
          acp_args: [],
          acp_model: "haiku",
          secret_refs: ["ANTHROPIC_API_KEY", "PROD_DB_URL"],
        },
        onSaveControlChange,
      });
      await screen.findByTestId("agent-command-input");
      const user = userEvent.setup();
      await user.click(
        screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
      );
      const saved = control!.buildAgentProfileFields();
      expect(saved).toMatchObject({ secret_refs: ["PROD_DB_URL"] });
      view.unmount();
      renderAgentSettingsScreen({
        agentSettingsOverride: saved,
        onSaveControlChange,
      });
      await screen.findByTestId("agent-command-input");
      expect(
        screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
      ).not.toBeChecked();
      expect(control!.isDirty).toBe(false);
      expect(control!.buildAgentProfileFields()).toMatchObject({
        secret_refs: ["PROD_DB_URL"],
      });
    });

    it.each([true, false])(
      "selects provider credentials before saving (already stored: %s)",
      async (alreadyStored) => {
        // Scoping is strict server-side, so an ACP profile that omits its
        // credential cannot authenticate. Seed it visibly rather than re-adding
        // it behind the user's back.
        savedSecretsMock.mockReturnValue([
          ...(alreadyStored
            ? [{ name: "ANTHROPIC_API_KEY" }, { name: "ANTHROPIC_BASE_URL" }]
            : []),
          { name: "PROD_DB_URL" },
        ]);
        seedOpenHandsSettings();
        let control: AgentSettingsSaveControl | null = null;
        renderAgentSettingsScreen({
          agentSettingsOverride: {
            agent_kind: "acp",
            acp_server: "claude-code",
            // From the registry, not a literal: the pinned command carries a
            // version that moves, and a stale one detects as `custom` (no
            // provider credentials) instead of failing loudly.
            acp_command: [...CLAUDE_COMMAND],
            acp_args: [],
            acp_model: "",
          },
          onSaveControlChange: (next) => {
            control = next;
          },
        });
        await screen.findByTestId("agent-settings-screen");

        const user = userEvent.setup();
        await user.click(screen.getByTestId("agent-settings-secrets-mode"));
        await user.click(
          await screen.findByRole("option", {
            name: "SETTINGS$AGENT_PROFILE_SECRETS_CHOOSE",
          }),
        );

        await waitFor(() => {
          expect(
            screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
          ).toBeChecked();
        });
        // Seeded, not forced: an unrelated secret stays off.
        expect(
          screen.getByTestId("agent-settings-secret-PROD_DB_URL"),
        ).not.toBeChecked();

        await user.click(
          screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
        );
        expect(
          screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
        ).not.toBeChecked();
        expect(control!.buildAgentProfileFields()).toMatchObject({
          secret_refs: expect.not.arrayContaining(["ANTHROPIC_API_KEY"]),
        });
        await user.click(
          screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
        );
        const refs = (
          control!.buildAgentProfileFields() as { secret_refs?: string[] }
        ).secret_refs;
        expect(refs).toContain("ANTHROPIC_API_KEY");
      },
    );

    it.each(["preset", "command"])(
      "selects the new provider credential after an explicit %s change",
      async (input) => {
        savedSecretsMock.mockReturnValue([
          { name: "ANTHROPIC_API_KEY" },
          { name: "OPENAI_API_KEY" },
        ]);
        seedOpenHandsSettings();
        renderAgentSettingsScreen({
          agentSettingsOverride: {
            agent_kind: "acp",
            acp_server: "claude-code",
            acp_command: [...CLAUDE_COMMAND],
            acp_args: [],
            acp_model: "haiku",
            secret_refs: [],
          },
        });
        await screen.findByTestId("agent-command-input");
        const user = userEvent.setup();
        const codex = ACP_PROVIDERS.find(
          (provider) => provider.key === "codex",
        )!;
        if (input === "preset") {
          await user.click(screen.getByTestId("agent-preset-selector"));
          await user.click(
            await screen.findByRole("option", { name: codex.display_name }),
          );
        } else {
          const command = screen.getByTestId("agent-command-input");
          await user.clear(command);
          await user.type(command, codex.default_command.join(" "));
        }
        expect(
          screen.getByTestId("agent-settings-secret-OPENAI_API_KEY"),
        ).toBeChecked();
        expect(
          screen.getByTestId("agent-settings-secret-ANTHROPIC_API_KEY"),
        ).not.toBeChecked();
      },
    );

    it("selects Cloud launch secrets by name without offering to delete org secrets", async () => {
      profileSupportsSecretRefsMock.mockReturnValue(false);
      acpModelDiscoveryMock.mockReturnValue(NO_DISCOVERY);
      seedOpenHandsSettings();
      const user = userEvent.setup();
      const { control } = renderAgentSettingsScreen({
        agentSettingsOverride: { agent_kind: "openhands", secret_refs: [] },
        cloudSecretOptions: [
          { name: "PERSONAL_SECRET", description: "Personal credentials" },
          { name: "SHARED_SECRET", description: "Organization credentials" },
        ],
      });
      const section = await screen.findByTestId("agent-secrets-section");
      await user.click(section.querySelector("summary")!);
      await user.click(
        screen.getByTestId("agent-settings-secret-SHARED_SECRET"),
      );

      expect(
        screen.getByTestId("agent-settings-secret-PERSONAL_SECRET"),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId("agent-settings-secret-delete-SHARED_SECRET"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("agent-settings-secret-PROD_DB_URL"),
      ).not.toBeInTheDocument();
      expect(control().buildAgentProfileFields()).toMatchObject({
        secret_refs: ["SHARED_SECRET"],
      });
    });

    it("adds a personal Cloud secret and refreshes the catalog without changing the profile's scope", async () => {
      profileSupportsSecretRefsMock.mockReturnValue(false);
      acpModelDiscoveryMock.mockReturnValue(NO_DISCOVERY);
      seedOpenHandsSettings();
      savedSecretsMock.mockReturnValue([
        { name: "OPENHANDS_API_KEY", system_managed: true },
      ]);
      const createSecret = vi
        .spyOn(SecretsService, "createSecret")
        .mockResolvedValue();
      const refreshCatalog = vi.fn();
      const user = userEvent.setup();
      const { control } = renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "openhands",
          secret_refs: ["SHARED_SECRET"],
        },
        cloudSecretOptions: [{ name: "SHARED_SECRET" }],
        onCloudSecretAdded: refreshCatalog,
        selectAddedSecretOnSave: false,
      });
      const section = await screen.findByTestId("agent-secrets-section");
      await user.click(section.querySelector("summary")!);
      const systemKey = screen.getByTestId(
        "agent-settings-system-secret-OPENHANDS_API_KEY",
      );
      expect(systemKey).toBeChecked();
      expect(systemKey).toBeDisabled();
      await user.click(screen.getByTestId("agent-add-secret"));
      const name = screen.getByTestId("name-input");
      await user.type(name, "SHARED_SECRET");
      await user.type(screen.getByTestId("value-input"), "test-value");
      await user.click(screen.getByTestId("submit-button"));
      expect(createSecret).not.toHaveBeenCalled();

      await user.clear(name);
      await user.type(name, "NEW_SECRET");
      await user.click(screen.getByTestId("submit-button"));

      await waitFor(() => expect(refreshCatalog).toHaveBeenCalledTimes(1));
      expect(createSecret).toHaveBeenCalledWith(
        "NEW_SECRET",
        "test-value",
        undefined,
      );
      expect(control().buildAgentProfileFields().secret_refs).toEqual([
        "SHARED_SECRET",
      ]);
    });

    it("leaves an OpenHands profile's scope empty when scoping starts", async () => {
      // Nothing an OpenHands agent needs rides this channel, so there is
      // nothing to seed.
      seedOpenHandsSettings();
      let control: AgentSettingsSaveControl | null = null;
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "openhands",
        },
        onSaveControlChange: (next) => {
          control = next;
        },
      });
      await screen.findByTestId("agent-settings-screen");

      const user = userEvent.setup();
      await user.click(screen.getByTestId("agent-settings-secrets-mode"));
      await user.click(
        await screen.findByRole("option", {
          name: "SETTINGS$AGENT_PROFILE_SECRETS_CHOOSE",
        }),
      );

      await waitFor(() => {
        expect(control!.buildAgentProfileFields()).toMatchObject({
          secret_refs: [],
        });
      });
    });

    it("omits the key on a backend whose profile model predates it", async () => {
      profileSupportsSecretRefsMock.mockReturnValue(false);
      seedOpenHandsSettings();
      let control: AgentSettingsSaveControl | null = null;
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "openhands",
        },
        onSaveControlChange: (next) => {
          control = next;
        },
      });
      await screen.findByTestId("agent-settings-screen");

      expect(
        screen.queryByTestId("agent-settings-secrets-mode"),
      ).not.toBeInTheDocument();
      expect(control!.buildAgentProfileFields()).not.toHaveProperty(
        "secret_refs",
      );
    });

    it("explains the empty state when nothing is saved", async () => {
      savedSecretsMock.mockReturnValue([]);
      seedOpenHandsSettings();
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "openhands",
        },
      });
      await screen.findByTestId("agent-settings-screen");
      expect(
        screen.queryByTestId("agent-settings-secret-list"),
      ).not.toBeInTheDocument();
      expect(
        screen.getByText("SETTINGS$AGENT_PROFILE_SECRETS_NONE"),
      ).toBeInTheDocument();
      // The control itself stays, so the user can still see the scope mode.
      expect(
        screen.getByTestId("agent-settings-secrets-mode"),
      ).toBeInTheDocument();
    });

    it("keeps the secrets picker on an ACP default", async () => {
      seedOpenHandsSettings();
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "acp",
          acp_server: "claude-code",
          acp_command: [...CLAUDE_COMMAND],
          acp_args: [],
          acp_model: "",
          secret_refs: ["PROD_DB_URL"],
        },
        isDefaultProfile: true,
      });
      await screen.findByTestId("agent-settings-screen");

      expect(
        screen.getByTestId("agent-settings-secrets-mode"),
      ).toBeInTheDocument();
      expect(
        screen.queryByTestId("agent-settings-secrets-default-note"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("agent-settings-mcp-default-note"),
      ).not.toBeInTheDocument();
    });

    it("moves an ACP default switched to OpenHands onto the MCP page's switches", async () => {
      vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
        buildSettings({
          agent_settings: {
            ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
            agent_kind: "openhands",
            mcp_config: {
              github: { transport: "http", url: "https://github.example/mcp" },
              slack: {
                transport: "http",
                url: "https://slack.example/mcp",
                enabled: false,
              },
            },
          },
        }),
      );
      let control: AgentSettingsSaveControl | null = null;
      renderAgentSettingsScreen({
        agentSettingsOverride: {
          agent_kind: "acp",
          acp_server: "claude-code",
          acp_command: [...CLAUDE_COMMAND],
          acp_args: [],
          acp_model: "",
          mcp_server_refs: ["slack"],
          secret_refs: ["PROD_DB_URL"],
        },
        isDefaultProfile: true,
        onSaveControlChange: (next) => {
          control = next;
        },
      });
      await screen.findByTestId("agent-command-input");
      expect(control!.buildAgentProfileFields()).toMatchObject({
        mcp_server_refs: ["slack"],
      });

      const user = userEvent.setup();
      await user.click(
        screen.getByTestId("agent-type-selector-option-openhands"),
      );

      await waitFor(() =>
        expect(control!.buildAgentProfileFields()).toMatchObject({
          agent_kind: "openhands",
          mcp_server_refs: ["github"],
        }),
      );
      expect(
        screen.queryByTestId("agent-settings-secrets-mode"),
      ).not.toBeInTheDocument();
      expect(
        screen.getByTestId("agent-settings-mcp-default-note"),
      ).toBeInTheDocument();
    });

    it("gives the default profile every secret, with no picker", async () => {
      seedOpenHandsSettings();
      let control: AgentSettingsSaveControl | null = null;
      renderAgentSettingsScreen({
        agentSettingsOverride: { agent_kind: "openhands", secret_refs: null },
        isDefaultProfile: true,
        onSaveControlChange: (next) => {
          control = next;
        },
      });
      await screen.findByTestId("agent-settings-screen");

      expect(
        screen.queryByTestId("agent-settings-secrets-mode"),
      ).not.toBeInTheDocument();
      expect(
        screen.getByTestId("agent-settings-secrets-default-note"),
      ).toHaveTextContent("SETTINGS$AGENT_PROFILE_DEFAULT_SECRETS_NOTE");
      expect(
        screen.getByTestId("agent-settings-mcp-default-note"),
      ).toHaveTextContent("SETTINGS$AGENT_PROFILE_DEFAULT_MCP_NOTE");
      expect(control!.buildAgentProfileFields()).toMatchObject({
        secret_refs: null,
      });
    });
  });
});

describe("AgentSettingsScreen — skills", () => {
  const CATALOG: SkillInfo[] = [
    { name: "alpha", type: "knowledge", source: null, origin: "public" },
    { name: "beta", type: "knowledge", source: null, origin: "public" },
    { name: "mine", type: "knowledge", source: null, origin: "user" },
  ];

  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    vi.spyOn(SecretsService, "getSecrets").mockResolvedValue([]);
    vi.spyOn(SkillsService, "getSkillCatalog").mockResolvedValue(CATALOG);
    profileSupportsSkillsMock.mockReturnValue(true);
    acpAuthStatusMock.mockReturnValue({
      status: "unknown",
      isChecking: false,
      isSupported: true,
    });
    acpModelDiscoveryMock.mockReturnValue(NO_DISCOVERY);
  });

  it("opens on the stored list and saves an edit to it", async () => {
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        public_skills: ["alpha"],
        disabled_skills: [],
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });
    const beta = await screen.findByTestId("agent-settings-skills-beta");
    expect(screen.getByTestId("agent-settings-skills-alpha")).toBeChecked();
    expect(beta).not.toBeChecked();
    expect(screen.getByTestId("agent-settings-skills-mine")).toBeChecked();

    const user = userEvent.setup();
    await user.click(beta);
    await user.click(screen.getByTestId("agent-settings-skills-mine"));

    await waitFor(() => expect(control!.isDirty).toBe(true));
    expect(control!.buildAgentProfileFields()).toMatchObject({
      public_skills: ["alpha", "beta"],
      disabled_skills: ["mine"],
    });
  });

  it("filters a long skill list by name, description or trigger", async () => {
    const many: SkillInfo[] = Array.from({ length: 12 }, (_, i) => ({
      name: `skill-${i}`,
      type: "knowledge" as const,
      source: null,
      origin: "public" as const,
      description: i === 3 ? "Reviews pull requests" : null,
      triggers: i === 7 ? ["deploy"] : [],
    }));
    vi.spyOn(SkillsService, "getSkillCatalog").mockResolvedValue(many);
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        public_skills: [],
        disabled_skills: [],
      },
    });
    const search = await screen.findByTestId("agent-settings-skills-search");
    const user = userEvent.setup();

    await user.click(
      screen
        .getByTestId("agent-settings-skills-section")
        .querySelector("summary")!,
    );
    await user.type(search, "review");
    expect(screen.getByTestId("agent-settings-skills-skill-3")).toBeVisible();
    expect(
      screen.queryByTestId("agent-settings-skills-skill-1"),
    ).not.toBeInTheDocument();

    await user.clear(search);
    await user.type(search, "deploy");
    expect(screen.getByTestId("agent-settings-skills-skill-7")).toBeVisible();
  });

  it("keeps the required fields visible while optional settings are collapsed", async () => {
    const user = userEvent.setup();
    renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands" },
      profileNameField: (
        <input aria-label={I18nKey.SETTINGS$PROFILE_NAME_LABEL} />
      ),
      llmPicker: <div data-testid="llm-picker-slot" />,
    });

    await screen.findByTestId("agent-settings-screen");
    expect(
      screen.getByLabelText(I18nKey.SETTINGS$PROFILE_NAME_LABEL),
    ).toBeVisible();
    expect(screen.getByTestId("llm-picker-slot")).toBeVisible();
    for (const section of [
      "agent-secrets-section",
      "agent-mcp-section",
      "agent-settings-skills-section",
      "agent-behavior-section",
    ]) {
      expect(screen.getByTestId(section)).not.toHaveAttribute("open");
    }
    await user.click(
      screen.getByTestId("agent-mcp-section").querySelector("summary")!,
    );
    expect(screen.getByTestId("agent-mcp-setup")).toBeVisible();
    await user.click(
      screen.getByTestId("agent-behavior-section").querySelector("summary")!,
    );
    expect(screen.getByTestId("agent-settings-tools-mode")).toBeVisible();
  });

  it("shows the LLM picker for OpenHands profiles only", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: CLAUDE_PROFILE,
      llmPicker: <div data-testid="llm-picker-slot" />,
    });
    await screen.findByTestId("agent-command-input");
    expect(screen.queryByTestId("llm-picker-slot")).not.toBeInTheDocument();
  });

  it("shows the required LLM directly after the profile name, before optional sections", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: { agent_kind: "openhands" },
      profileNameField: (
        <input aria-label={I18nKey.SETTINGS$PROFILE_NAME_LABEL} />
      ),
      llmPicker: <div data-testid="llm-picker-slot" />,
    });
    const slot = await screen.findByTestId("llm-picker-slot");
    const name = screen.getByLabelText(I18nKey.SETTINGS$PROFILE_NAME_LABEL);

    expect(
      name.compareDocumentPosition(slot) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    expect(
      slot.compareDocumentPosition(screen.getByTestId("agent-mcp-section")) &
        Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
  });

  it("tells the default profile its list is the Skills page", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        public_skills: ["alpha"],
        disabled_skills: [],
      },
      isDefaultProfile: true,
    });
    await screen.findByTestId("agent-settings-skills-alpha");

    expect(
      screen.getByTestId("agent-settings-skills-default-note"),
    ).toHaveTextContent("SETTINGS$AGENT_PROFILE_DEFAULT_SKILLS_NOTE");
  });

  it("keeps a profile without a list unset until the user edits it", async () => {
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        public_skills: null,
        disabled_skills: [],
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });

    // No stored list loads every catalog skill.
    expect(
      await screen.findByTestId("agent-settings-skills-beta"),
    ).toBeChecked();
    expect(control!.isDirty).toBe(false);
    expect(control!.buildAgentProfileFields()).not.toHaveProperty(
      "public_skills",
    );
  });

  const cloudSkills = {
    canSelect: true,
    isLoading: false,
    isError: false,
    onRetry: () => {},
    options: [
      { id: "opaque-8", name: "review", scope: "instance", source: "Built-in" },
      { id: "opaque-72", name: "review", scope: "org", source: "Team tools" },
    ] satisfies NonNullable<
      React.ComponentProps<typeof AgentSettingsScreen>["cloudSkillCatalog"]
    >["options"],
  };

  async function openCloudSkills(user: ReturnType<typeof userEvent.setup>) {
    const section = await screen.findByTestId(
      "agent-settings-cloud-skills-section",
    );
    await user.click(section.querySelector("summary")!);
    return within(section);
  }

  it("defaults to inherit and saves only the selected source's opaque ID or an empty exact list", async () => {
    profileSupportsSkillsMock.mockReturnValue(false);
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      cloudSkillCatalog: cloudSkills,
    });
    const skills = await openCloudSkills(user);
    const exact = skills.getByRole("checkbox", {
      name: I18nKey.SETTINGS$AGENT_PROFILE_CLOUD_SKILLS_EXACT,
    });
    expect(exact).not.toBeChecked();
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "skill_refs",
    );

    await user.click(exact);
    expect(control().isDirty).toBe(true);
    expect(control().buildAgentProfileFields()).toHaveProperty(
      "skill_refs",
      [],
    );
    const instance = skills.getByRole("checkbox", { name: /review.*Built-in/ });
    const org = skills.getByRole("checkbox", { name: /review.*Team tools/ });
    await user.click(org);
    expect(instance).not.toBeChecked();
    expect(control().buildAgentProfileFields()).toHaveProperty("skill_refs", [
      "opaque-72",
    ]);

    await user.click(screen.getByTestId("agent-type-selector-option-acp"));
    expect(
      screen.queryByTestId("agent-settings-cloud-skills-section"),
    ).not.toBeInTheDocument();
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "skill_refs",
    );
  });

  it("labels Cloud skill sources and filters by name without changing the saved selection", async () => {
    profileSupportsSkillsMock.mockReturnValue(false);
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      cloudSkillCatalog: {
        ...cloudSkills,
        options: [
          ...cloudSkills.options,
          { id: "triage", name: "triage", scope: "org", source: "Team tools" },
        ],
      },
      initialCloudSkillRefs: ["opaque-72"],
    });
    const skills = await openCloudSkills(user);
    const instance = skills.getByRole("checkbox", { name: /review.*Built-in/ });
    const org = skills.getByRole("checkbox", { name: /review.*Team tools/ });
    expect(instance).toHaveAccessibleName(/MARKETPLACES\$SCOPE_INSTANCE/);
    expect(org).toHaveAccessibleName(
      /AUTOMATION_SETUP\$VISIBILITY_ORGANIZATION/,
    );
    expect(org).toBeChecked();

    const search = skills.getByRole("searchbox", {
      name: I18nKey.SETTINGS$SKILLS_FILTERS_MODAL_TITLE,
    });
    await user.type(search, " TRI ");
    expect(
      skills.getByRole("checkbox", { name: /triage/ }),
    ).toBeInTheDocument();
    expect(instance).not.toBeInTheDocument();
    expect(org).not.toBeInTheDocument();
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "skill_refs",
    );

    await user.clear(search);
    await user.type(search, "missing-skill");
    expect(skills.getByRole("status")).toHaveTextContent(
      I18nKey.SETTINGS$SKILLS_NO_MATCH,
    );
    await user.clear(search);
    expect(
      skills.getByRole("checkbox", { name: /review.*Team tools/ }),
    ).toBeChecked();
  });

  it("keeps unavailable references when editing, unless the user explicitly removes them or switches to inherit", async () => {
    profileSupportsSkillsMock.mockReturnValue(false);
    const user = userEvent.setup();
    const { control } = renderAgentSettingsScreen({
      cloudSkillCatalog: cloudSkills,
      initialCloudSkillRefs: ["no-longer-listed"],
    });
    const skills = await openCloudSkills(user);
    const missing = skills.getByRole("checkbox", { name: "no-longer-listed" });
    expect(missing).toBeChecked();

    await user.click(
      skills.getByRole("checkbox", { name: /review.*Built-in/ }),
    );
    expect(control().buildAgentProfileFields()).toHaveProperty("skill_refs", [
      "no-longer-listed",
      "opaque-8",
    ]);
    await user.click(missing);
    expect(control().buildAgentProfileFields()).toHaveProperty("skill_refs", [
      "opaque-8",
    ]);
    await user.click(
      skills.getByRole("checkbox", {
        name: I18nKey.SETTINGS$AGENT_PROFILE_CLOUD_SKILLS_EXACT,
      }),
    );
    expect(control().buildAgentProfileFields()).toHaveProperty(
      "skill_refs",
      null,
    );
  });

  it("shows stored references read-only and offers retry when the Cloud catalog fails", async () => {
    profileSupportsSkillsMock.mockReturnValue(false);
    const user = userEvent.setup();
    const onRetry = vi.fn();
    const { control } = renderAgentSettingsScreen({
      cloudSkillCatalog: {
        canSelect: false,
        isLoading: false,
        isError: true,
        onRetry,
      },
      initialCloudSkillRefs: ["saved:skill"],
    });
    const skills = await openCloudSkills(user);
    const stored = skills.getByRole("checkbox", { name: "saved:skill" });
    expect(stored).toBeChecked();
    expect(stored).toBeDisabled();
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "skill_refs",
    );
    await user.click(
      skills.getByRole("button", {
        name: I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_RETRY,
      }),
    );
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it("hides skills and leaves them out of the save when Cloud does not advertise the capability", async () => {
    profileSupportsSkillsMock.mockReturnValue(false);
    let control: AgentSettingsSaveControl | null = null;
    renderAgentSettingsScreen({
      agentSettingsOverride: {
        agent_kind: "openhands",
        public_skills: ["alpha"],
        disabled_skills: [],
      },
      onSaveControlChange: (next) => {
        control = next;
      },
    });

    await screen.findByTestId("agent-settings-screen");
    await waitFor(() => expect(control).not.toBeNull());
    expect(
      screen.queryByTestId("agent-settings-skills-section"),
    ).not.toBeInTheDocument();
    expect(SkillsService.getSkillCatalog).not.toHaveBeenCalled();
    expect(control!.buildAgentProfileFields()).not.toHaveProperty(
      "public_skills",
    );
  });
});

describe("AgentSettingsScreen — condenser and verification", () => {
  const STORED = {
    agent_kind: "openhands",
    mcp_server_refs: null,
    condenser: { enable_default_condenser: true, condenser_max_size: 100 },
    verification: {
      critic_enabled: true,
      critic_mode: "finish_and_message",
      enable_iterative_refinement: false,
      critic_threshold: 0.6,
      max_refinement_iterations: 3,
      critic_server_url: null,
      critic_model_name: null,
    },
  };

  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    vi.spyOn(SecretsService, "getSecrets").mockResolvedValue([]);
    acpAuthStatusMock.mockReturnValue({
      status: "unknown",
      isChecking: false,
      isSupported: true,
    });
    acpModelDiscoveryMock.mockReturnValue(NO_DISCOVERY);
  });

  it("opens on the profile's values and saves an edit to them", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: STORED,
    });
    const maxSize = await screen.findByTestId(
      "sdk-settings-condenser.condenser_max_size",
    );
    expect(maxSize).toHaveValue(100);
    expect(control().isDirty).toBe(false);
    expect(control().buildAgentProfileFields()).not.toHaveProperty("condenser");

    const user = userEvent.setup();
    await user.clear(maxSize);
    await user.type(maxSize, "120");

    await waitFor(() => expect(control().isDirty).toBe(true));
    expect(control().buildAgentProfileFields()).toMatchObject({
      condenser: { enable_default_condenser: true, condenser_max_size: 120 },
    });
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "verification",
    );
  });

  it("keeps the critic API key out of the profile", async () => {
    renderAgentSettingsScreen({ agentSettingsOverride: STORED });

    expect(
      await screen.findByTestId("sdk-settings-verification.critic_enabled"),
    ).toBeChecked();
    expect(
      screen.queryByTestId("sdk-settings-verification.critic_api_key"),
    ).not.toBeInTheDocument();
  });
});

describe("AgentSettingsScreen — Model Router", () => {
  const WITH_ROUTER = {
    agent_kind: "openhands",
    mcp_server_refs: null,
    enable_classify_and_switch_llm_tool: true,
    meta_profile_ref: "fast-router",
  };

  beforeEach(() => {
    vi.restoreAllMocks();
    profileSupportsRouterMock.mockReturnValue(true);
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    vi.spyOn(SecretsService, "getSecrets").mockResolvedValue([]);
    vi.spyOn(MetaProfilesService, "listMetaProfiles").mockResolvedValue({
      meta_profiles: [
        { name: "fast-router", classifier_model: null, num_classes: 2 },
        { name: "pro-router", classifier_model: null, num_classes: 3 },
      ],
      active_meta_profile: null,
    });
    acpAuthStatusMock.mockReturnValue({
      status: "unknown",
      isChecking: false,
      isSupported: true,
    });
    acpModelDiscoveryMock.mockReturnValue(NO_DISCOVERY);
  });

  async function choose(
    user: ReturnType<typeof userEvent.setup>,
    name: string,
  ) {
    const section = await screen.findByTestId("agent-model-router-section");
    if (!section.hasAttribute("open")) {
      await user.click(section.querySelector("summary")!);
    }
    await user.click(await screen.findByRole("radio", { name }));
  }

  it("opens on the profile's router and saves a change to it", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: WITH_ROUTER,
    });
    const user = userEvent.setup();
    await choose(user, "fast-router");
    expect(
      screen.getByTestId("agent-settings-router-choices-option-fast-router"),
    ).toBeChecked();
    expect(control().isDirty).toBe(false);

    await choose(user, "pro-router");
    await waitFor(() => expect(control().isDirty).toBe(true));
    expect(control().buildAgentProfileFields()).toMatchObject({
      enable_classify_and_switch_llm_tool: true,
      meta_profile_ref: "pro-router",
    });

    await choose(user, "SETTINGS$AGENT_PROFILE_ROUTER_OFF");
    expect(control().buildAgentProfileFields()).toMatchObject({
      enable_classify_and_switch_llm_tool: false,
      meta_profile_ref: null,
    });
  });

  it("offers one router radio list with actions on every saved row", async () => {
    vi.spyOn(MetaProfilesService, "getMetaProfile").mockResolvedValue({
      name: "fast-router",
      config: {
        classifier_model: "fast",
        prompt_template: "{{ instance_text }}",
        model_table: "",
      },
    } as never);
    renderAgentSettingsScreen({ agentSettingsOverride: WITH_ROUTER });
    const user = userEvent.setup();

    const section = await screen.findByTestId("agent-model-router-section");
    await user.click(section.querySelector("summary")!);
    expect(await screen.findByTestId("add-meta-profile")).toBeInTheDocument();
    expect(
      screen.getByTestId("agent-settings-router-choices-option-fast-router"),
    ).toBeChecked();
    expect(screen.queryByTestId("meta-profile-list")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("heading", {
        name: "SETTINGS$META_PROFILES_AVAILABLE",
      }),
    ).not.toBeInTheDocument();

    expect(
      screen.getByTestId("agent-settings-router-choices-delete-pro-router"),
    ).toBeInTheDocument();
    await user.click(
      screen.getByTestId("agent-settings-router-choices-edit-fast-router"),
    );
    expect(
      await screen.findByTestId("meta-profile-editor"),
    ).toBeInTheDocument();
    expect(MetaProfilesService.getMetaProfile).toHaveBeenCalledWith(
      "fast-router",
    );
  });

  it("selects a new router and offers it in the same list after creation", async () => {
    const routers = [
      { name: "fast-router", classifier_model: null, num_classes: 2 },
      { name: "pro-router", classifier_model: null, num_classes: 3 },
    ];
    vi.spyOn(MetaProfilesService, "listMetaProfiles").mockImplementation(
      async () => ({ meta_profiles: [...routers], active_meta_profile: null }),
    );
    vi.spyOn(MetaProfilesService, "saveMetaProfile").mockImplementation(
      async (name) => {
        routers.push({ name, classifier_model: null, num_classes: 0 });
        return { name } as never;
      },
    );
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: WITH_ROUTER,
    });
    const user = userEvent.setup();
    await user.click(
      (await screen.findByTestId("agent-model-router-section")).querySelector(
        "summary",
      )!,
    );
    await user.click(await screen.findByTestId("add-meta-profile"));
    await user.click(screen.getByTestId("meta-profile-template-router-pro"));
    await user.clear(screen.getByTestId("meta-profile-name-input"));
    await user.type(
      screen.getByTestId("meta-profile-name-input"),
      "new-router",
    );
    await user.click(screen.getByTestId("meta-profile-save"));

    await waitFor(() =>
      expect(
        screen.getByTestId("agent-settings-router-choices-option-new-router"),
      ).toBeChecked(),
    );
    expect(control().buildAgentProfileFields()).toMatchObject({
      meta_profile_ref: "new-router",
    });
    await choose(user, "pro-router");
    await choose(user, "new-router");
    expect(
      screen.getByTestId("agent-settings-router-choices-option-new-router"),
    ).toBeChecked();
  });

  it("leaves the stored router alone when saving other changes", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: WITH_ROUTER,
    });
    const user = userEvent.setup();
    await choose(user, "fast-router");
    expect(
      screen.getByTestId("agent-settings-router-choices-option-fast-router"),
    ).toBeChecked();

    const fields = control().buildAgentProfileFields();
    expect(fields).not.toHaveProperty("enable_classify_and_switch_llm_tool");
    expect(fields).not.toHaveProperty("meta_profile_ref");
  });

  it("shows a router left on without a name as the first saved router and keeps it", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { ...WITH_ROUTER, meta_profile_ref: null },
    });
    const user = userEvent.setup();
    await choose(user, "SETTINGS$AGENT_PROFILE_ROUTER_FIRST");
    expect(
      screen.getByTestId("agent-settings-router-choices-option-__first__"),
    ).toBeChecked();
    expect(
      screen.queryByTestId("agent-settings-router-dangling"),
    ).not.toBeInTheDocument();
    expect(control().isDirty).toBe(false);
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "enable_classify_and_switch_llm_tool",
    );

    await choose(user, "SETTINGS$AGENT_PROFILE_ROUTER_OFF");
    await waitFor(() => expect(control().isDirty).toBe(true));
    expect(control().buildAgentProfileFields()).toMatchObject({
      enable_classify_and_switch_llm_tool: false,
      meta_profile_ref: null,
    });
  });

  it("is not offered on Cloud, which keeps routers per organization", async () => {
    profileSupportsRouterMock.mockReturnValue(false);
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: WITH_ROUTER,
    });
    await screen.findByTestId("agent-settings-screen");

    expect(
      screen.queryByTestId("agent-settings-router"),
    ).not.toBeInTheDocument();
    expect(control().buildAgentProfileFields()).not.toHaveProperty(
      "meta_profile_ref",
    );
  });

  it("warns about a router that no longer exists, which would fail the launch", async () => {
    renderAgentSettingsScreen({
      agentSettingsOverride: { ...WITH_ROUTER, meta_profile_ref: "gone" },
    });

    expect(
      await screen.findByTestId("agent-settings-router-dangling"),
    ).toHaveTextContent("SETTINGS$AGENT_PROFILE_ROUTER_DANGLING");
  });
});

describe("AgentSettingsScreen — system prompt", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(buildSettings());
    vi.spyOn(SecretsService, "getSecrets").mockResolvedValue([]);
    profileSupportsInstructionsMock.mockReturnValue(true);
  });

  const OPENHANDS_PROFILE = {
    agent_kind: "openhands",
    mcp_server_refs: null,
  };

  async function openModes() {
    const user = userEvent.setup();
    const combo = screen.getByTestId("agent-settings-system-prompt-mode");
    combo.focus();
    await user.keyboard("{ArrowDown}");
    return user;
  }

  async function chooseMode(name: string) {
    const user = await openModes();
    await user.click(await screen.findByRole("option", { name }));
    return user;
  }

  it("is hidden where launches would not apply it", async () => {
    profileSupportsInstructionsMock.mockReturnValue(false);
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: OPENHANDS_PROFILE,
    });
    await screen.findByTestId("agent-settings-screen");

    expect(
      screen.queryByTestId("agent-settings-system-prompt-mode"),
    ).not.toBeInTheDocument();
    const fields = control().buildAgentProfileFields();
    expect(fields).not.toHaveProperty("persona");
    expect(fields).not.toHaveProperty("system_message_suffix");
  });

  it("persists null for both fields on the OpenHands default", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: OPENHANDS_PROFILE,
    });
    await screen.findByTestId("agent-settings-system-prompt-mode");

    expect(
      screen.queryByTestId("agent-settings-system-prompt"),
    ).not.toBeInTheDocument();
    expect(control().buildAgentProfileFields()).toMatchObject({
      persona: null,
      system_message_suffix: null,
    });
  });

  it.each([
    ["system_message_suffix", "append"],
    ["persona", "custom"],
  ])("opens a stored %s in %s mode, clean", async (field, mode) => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: { ...OPENHANDS_PROFILE, [field]: "Stored text." },
    });

    expect(
      await screen.findByTestId("agent-settings-system-prompt"),
    ).toHaveValue("Stored text.");
    expect(
      screen.getByTestId("agent-settings-system-prompt-hint"),
    ).toHaveTextContent(
      mode === "append"
        ? "SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_APPEND_HINT"
        : "SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_CUSTOM_HINT",
    );
    expect(control().isDirty).toBe(false);
    expect(control().buildAgentProfileFields()).toMatchObject({
      [field]: "Stored text.",
    });
  });

  it("saves typed instructions as the suffix, not an override", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: OPENHANDS_PROFILE,
    });
    await screen.findByTestId("agent-settings-system-prompt-mode");

    const user = await chooseMode(
      "SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_APPEND",
    );
    await user.type(
      screen.getByTestId("agent-settings-system-prompt"),
      "Be terse.",
    );
    await waitFor(() => expect(control().isDirty).toBe(true));
    expect(control().buildAgentProfileFields()).toMatchObject({
      persona: null,
      system_message_suffix: "Be terse.",
    });
  });

  it("blocks saving empty text, then saves the typed custom persona", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: OPENHANDS_PROFILE,
    });
    await screen.findByTestId("agent-settings-system-prompt-mode");

    const user = await chooseMode(
      "SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_CUSTOM",
    );
    await waitFor(() => expect(control().isValid).toBe(false));
    expect(
      screen.getByTestId("agent-settings-system-prompt-required"),
    ).toBeInTheDocument();

    await user.type(
      screen.getByTestId("agent-settings-system-prompt"),
      "You review PRs.",
    );
    await waitFor(() => expect(control().isValid).toBe(true));
    expect(control().buildAgentProfileFields()).toMatchObject({
      persona: "You review PRs.",
      system_message_suffix: null,
    });
  });

  it("clears a stored persona when switched back to the default", async () => {
    const { control } = renderAgentSettingsScreen({
      agentSettingsOverride: {
        ...OPENHANDS_PROFILE,
        persona: "You triage issues.",
      },
    });
    await screen.findByTestId("agent-settings-system-prompt");

    await chooseMode("SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_STANDARD");
    await waitFor(() => expect(control().isDirty).toBe(true));
    expect(control().buildAgentProfileFields()).toMatchObject({
      persona: null,
      system_message_suffix: null,
    });
  });
});
