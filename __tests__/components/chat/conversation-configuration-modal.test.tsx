import { http, HttpResponse } from "msw";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { renderWithProviders } from "test-utils";
import SettingsService from "#/api/settings-service/settings-service.api";
import { server } from "#/mocks/node";
import { I18nKey } from "#/i18n/declaration";
import { ConversationConfigurationModal } from "#/components/features/chat/conversation-configuration-modal";
import { useFreeModelsStore } from "#/stores/free-models-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";

import { setStoredConversationMetadata } from "#/api/conversation-metadata-store";

const conversationId = "11111111-1111-4111-8111-111111111111";
const cloudBackend = {
  id: "cloud-backend",
  name: "Cloud",
  host: "https://cloud.example",
  apiKey: "cloud-api-key",
  kind: "cloud" as const,
};
const cloudRuntimeUrl = `https://runtime.example/api/conversations/${conversationId}`;

function renderCloudConfigurationModal(
  section: "secrets" | "mcp" | "models" = "models",
) {
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  return renderWithProviders(
    <ActiveBackendProvider>
      <ConversationConfigurationModal
        conversationId={conversationId}
        section={section}
        onClose={() => {}}
      />
    </ActiveBackendProvider>,
  );
}

function mockCloudRuntimeConversation() {
  server.use(
    http.get("https://cloud.example/api/v1/app-conversations", () =>
      HttpResponse.json([
        {
          id: conversationId,
          conversation_url: cloudRuntimeUrl,
          session_api_key: "runtime-session-key",
        },
      ]),
    ),
  );
}

function organizationMcpServer(
  name: string,
  overrides: Record<string, unknown> = {},
) {
  return {
    id: `org:${name}`,
    name,
    scope: "org",
    editable: false,
    type: "http",
    managed_by: "org",
    connected: null,
    ...overrides,
  };
}

/** A cloud member with their own `fetch` server, in an org with `servers`. */
function mockCloudMcpServers(servers: Record<string, unknown>[]) {
  server.use(
    http.get("https://cloud.example/api/v1/settings", () =>
      HttpResponse.json({
        agent_settings: {
          mcp_config: {
            fetch: { command: "python3", args: ["-m", "fetch"], enabled: true },
          },
        },
      }),
    ),
    http.get("https://cloud.example/api/agent-profiles/launch-options", () =>
      HttpResponse.json({
        llm_profiles: [],
        mcp_servers: [
          {
            id: "personal:fetch",
            name: "fetch",
            scope: "personal",
            editable: true,
            type: "stdio",
          },
          ...servers,
        ],
        secrets: [],
      }),
    ),
  );
}

describe("conversation additions", () => {
  beforeEach(() => {
    __resetActiveStoreForTests();
    setRegisteredBackends([
      {
        id: "local-backend",
        name: "Local",
        host: "http://localhost:3000",
        apiKey: "test-key",
        kind: "local",
      },
    ]);
    setActiveSelection({ backendId: "local-backend" });
    SettingsService.invalidateCache();
    useFreeModelsStore.getState().setFlags({
      freeModels: new Set(),
      defaultModel: "openai/gpt-4o",
    });
  });

  afterEach(() => {
    window.localStorage.clear();

    __resetActiveStoreForTests();
  });

  it("adds a secret only to the current conversation without revealing it", async () => {
    const requests: unknown[] = [];
    server.use(
      http.post(
        "*/api/conversations/:id/secrets",
        async ({ request, params }) => {
          expect(params.id).toBe(conversationId);
          requests.push(await request.json());
          return HttpResponse.json({ success: true });
        },
      ),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="secrets"
        onClose={() => {}}
      />,
    );

    await user.click(
      screen.getByRole("button", { name: I18nKey.SECRETS$ADD_NEW_SECRET }),
    );
    await user.type(screen.getByTestId("conversation-secret-name"), "MY_TOKEN");
    await user.type(
      screen.getByTestId("conversation-secret-value"),
      "private-value",
    );
    await user.click(
      screen.getByRole("button", { name: I18nKey.SECRETS$ADD_SECRET }),
    );

    await waitFor(() =>
      expect(requests).toEqual([
        {
          secrets: {
            MY_TOKEN: { kind: "StaticSecret", value: "private-value" },
          },
        },
      ]),
    );
    expect(screen.queryByText("private-value")).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("conversation-mcp-section"),
    ).not.toBeInTheDocument();
  });

  it("validates a conversation secret name inline before submit", async () => {
    const requests: unknown[] = [];
    server.use(
      http.post("*/api/conversations/:id/secrets", async ({ request }) => {
        requests.push(await request.json());
        return HttpResponse.json({ success: true });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="secrets"
        onClose={() => {}}
      />,
    );

    await user.click(
      screen.getByRole("button", { name: I18nKey.SECRETS$ADD_NEW_SECRET }),
    );
    expect(
      screen.getByTestId("conversation-secret-name-rule"),
    ).toHaveTextContent(I18nKey.SETTINGS$SECRET_NAME_PATTERN_TITLE);

    await user.type(screen.getByTestId("conversation-secret-name"), "bad-name");
    await user.type(
      screen.getByTestId("conversation-secret-value"),
      "private-value",
    );

    expect(screen.getByTestId("conversation-secret-name")).toHaveAttribute(
      "aria-invalid",
      "true",
    );
    expect(screen.getByTestId("conversation-secret-name-rule")).toHaveClass(
      "text-danger",
    );
    expect(
      screen.getByRole("button", { name: I18nKey.SECRETS$ADD_SECRET }),
    ).toBeDisabled();
    expect(requests).toEqual([]);

    await user.clear(screen.getByTestId("conversation-secret-name"));
    await user.type(
      screen.getByTestId("conversation-secret-name"),
      "GOOD_NAME",
    );

    expect(screen.getByTestId("conversation-secret-name")).toHaveAttribute(
      "aria-invalid",
      "false",
    );
    expect(screen.getByTestId("conversation-secret-name-rule")).toHaveClass(
      "text-muted",
    );
    await user.click(
      screen.getByRole("button", { name: I18nKey.SECRETS$ADD_SECRET }),
    );

    await waitFor(() =>
      expect(requests).toEqual([
        {
          secrets: {
            GOOD_NAME: { kind: "StaticSecret", value: "private-value" },
          },
        },
      ]),
    );
  });

  it("keeps the secret form retryable after a conversation-scoped failure", async () => {
    const requests: unknown[] = [];
    server.use(
      http.post("*/api/conversations/:id/secrets", async ({ request }) => {
        requests.push(await request.json());
        if (requests.length === 1) {
          return HttpResponse.json({ detail: "Forbidden" }, { status: 403 });
        }
        return HttpResponse.json({ success: true });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="secrets"
        onClose={() => {}}
      />,
    );

    await user.click(
      screen.getByRole("button", { name: I18nKey.SECRETS$ADD_NEW_SECRET }),
    );
    await user.type(
      screen.getByTestId("conversation-secret-name"),
      "RETRY_TOKEN",
    );
    await user.type(
      screen.getByTestId("conversation-secret-value"),
      "retry-value",
    );
    const submit = screen.getByRole("button", {
      name: I18nKey.SECRETS$ADD_SECRET,
    });
    await user.click(submit);

    expect(await screen.findByRole("alert")).toBeInTheDocument();
    expect(screen.getByTestId("conversation-secret-name")).toHaveValue(
      "RETRY_TOKEN",
    );
    expect(screen.getByTestId("conversation-secret-value")).toHaveValue(
      "retry-value",
    );
    expect(submit).toBeEnabled();

    await user.click(submit);

    await waitFor(() => expect(requests).toHaveLength(2));
    expect(await screen.findByRole("status")).toBeInTheDocument();
    expect(requests).toEqual([
      {
        secrets: {
          RETRY_TOKEN: { kind: "StaticSecret", value: "retry-value" },
        },
      },
      {
        secrets: {
          RETRY_TOKEN: { kind: "StaticSecret", value: "retry-value" },
        },
      },
    ]);
  });

  it("attaches saved global secrets that were not launched with the conversation", async () => {
    const requests: unknown[] = [];
    server.use(
      http.get("*/api/settings/secrets", () =>
        HttpResponse.json({
          secrets: [
            { name: "EXISTING_TOKEN", description: "Already scoped" },
            { name: "NEW_TOKEN", description: "Available globally" },
          ],
        }),
      ),
      http.get("*/api/conversations/:id", () =>
        HttpResponse.json({
          id: conversationId,
          created_at: "2024-01-01T00:00:00Z",
          updated_at: "2024-01-01T00:00:00Z",
          agent: { kind: "Agent", llm: { model: "openai/gpt-4o" } },
          launched_agent_profile: {
            agent_profile_id: "restricted-profile",
            revision: 1,
            secret_refs: ["EXISTING_TOKEN"],
          },
        }),
      ),
      http.post("*/api/conversations/:id/secrets", async ({ request }) => {
        requests.push(await request.json());
        return HttpResponse.json({ success: true });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="secrets"
        onClose={() => {}}
      />,
    );

    const existing = await screen.findByTestId(
      "conversation-secret-EXISTING_TOKEN",
    );
    expect(
      await screen.findByTestId("conversation-secret-NEW_TOKEN"),
    ).toBeInTheDocument();
    expect(within(existing).getByRole("checkbox")).toBeChecked();
    expect(within(existing).getByRole("checkbox")).toBeDisabled();
    expect(
      within(existing).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
      ),
    ).toBeInTheDocument();
    expect(
      screen.queryByTestId("conversation-secret-name"),
    ).not.toBeInTheDocument();

    await user.click(
      screen.getByRole("button", { name: I18nKey.SECRETS$ADD_NEW_SECRET }),
    );
    expect(
      screen.queryByTestId("conversation-saved-secrets-section"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("conversation-secret-name")).toBeInTheDocument();

    await user.click(screen.getByTestId("conversation-secret-cancel-new"));
    expect(
      await screen.findByTestId("conversation-saved-secrets-section"),
    ).toBeInTheDocument();

    const availableAfterCancel = await screen.findByTestId(
      "conversation-secret-NEW_TOKEN",
    );
    await user.click(within(availableAfterCancel).getByRole("checkbox"));
    await user.click(screen.getByTestId("conversation-secret-add-selected"));

    await waitFor(() => expect(requests).toHaveLength(1));
    expect(requests).toEqual([
      {
        secrets: {
          NEW_TOKEN: expect.objectContaining({
            kind: "LookupSecret",
            url: "/api/settings/secrets/NEW_TOKEN",
            description: "Available globally",
          }),
        },
      },
    ]);
    await waitFor(() =>
      expect(within(availableAfterCancel).getByRole("checkbox")).toBeDisabled(),
    );
    expect(
      within(availableAfterCancel).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
      ),
    ).toBeInTheDocument();
  });

  it("shows conversation-only secrets alongside saved global secrets", async () => {
    server.use(
      http.get("*/api/settings/secrets", () =>
        HttpResponse.json({
          secrets: [
            { name: "GLOBAL_TOKEN", description: "Available globally" },
          ],
        }),
      ),
      http.get("*/api/conversations/:id", () =>
        HttpResponse.json({
          id: conversationId,
          created_at: "2024-01-01T00:00:00Z",
          updated_at: "2024-01-01T00:00:00Z",
          agent: { kind: "Agent", llm: { model: "openai/gpt-4o" } },
          secret_registry: {
            secret_sources: {
              CONVERSATION_ONLY_TOKEN: { kind: "StaticSecret" },
            },
          },
        }),
      ),
    );

    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="secrets"
        onClose={() => {}}
      />,
    );

    const conversationOnly = await screen.findByTestId(
      "conversation-secret-CONVERSATION_ONLY_TOKEN",
    );
    expect(
      await screen.findByTestId("conversation-secret-GLOBAL_TOKEN"),
    ).toBeInTheDocument();
    expect(within(conversationOnly).getByRole("checkbox")).toBeChecked();
    expect(within(conversationOnly).getByRole("checkbox")).toBeDisabled();
    expect(
      within(conversationOnly).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
      ),
    ).toBeInTheDocument();
  });

  it("marks cloud runtime secrets as attached while listing global secrets", async () => {
    const requests: unknown[] = [];
    mockCloudRuntimeConversation();
    server.use(
      http.get("https://cloud.example/api/v1/secrets/search", () =>
        HttpResponse.json({
          items: [
            { name: "EXISTING_TOKEN", description: "Already scoped" },
            { name: "NEW_TOKEN", description: "Available globally" },
          ],
          next_page_id: null,
        }),
      ),
      http.get(
        "https://runtime.example/api/conversations/:id",
        ({ request }) => {
          expect(request.headers.get("X-Session-API-Key")).toBe(
            "runtime-session-key",
          );
          return HttpResponse.json({
            id: conversationId,
            created_at: "2024-01-01T00:00:00Z",
            updated_at: "2024-01-01T00:00:00Z",
            agent: { kind: "Agent", llm: { model: "openai/gpt-4o" } },
            secret_registry: {
              secret_sources: {
                EXISTING_TOKEN: { kind: "LookupSecret" },
                CONVERSATION_ONLY_TOKEN: { kind: "StaticSecret" },
              },
            },
          });
        },
      ),
      http.post(
        "https://cloud.example/api/v1/app-conversations/:id/secrets",
        async ({ request }) => {
          requests.push(await request.json());
          return HttpResponse.json({ success: true });
        },
      ),
    );
    const user = userEvent.setup();

    renderCloudConfigurationModal("secrets");

    const existing = await screen.findByTestId(
      "conversation-secret-EXISTING_TOKEN",
    );
    const conversationOnly = await screen.findByTestId(
      "conversation-secret-CONVERSATION_ONLY_TOKEN",
    );
    const available = await screen.findByTestId(
      "conversation-secret-NEW_TOKEN",
    );

    expect(within(existing).getByRole("checkbox")).toBeChecked();
    expect(within(existing).getByRole("checkbox")).toBeDisabled();
    expect(within(conversationOnly).getByRole("checkbox")).toBeChecked();
    expect(within(conversationOnly).getByRole("checkbox")).toBeDisabled();
    expect(within(available).getByRole("checkbox")).not.toBeChecked();
    expect(within(available).getByRole("checkbox")).toBeEnabled();

    await user.click(within(available).getByRole("checkbox"));
    await user.click(screen.getByTestId("conversation-secret-add-selected"));

    await waitFor(() =>
      expect(requests).toEqual([{ secret_names: ["NEW_TOKEN"] }]),
    );
  });

  it("labels saved secrets as personal or organization on a cloud backend", async () => {
    // Arrange
    mockCloudRuntimeConversation();
    server.use(
      http.get("https://cloud.example/api/v1/secrets/search", () =>
        HttpResponse.json({
          items: [
            { name: "MY_TOKEN", scope: "personal" },
            { name: "TEAM_TOKEN", scope: "organization" },
          ],
          next_page_id: null,
        }),
      ),
    );

    // Act
    renderCloudConfigurationModal("secrets");

    // Assert
    const personal = await screen.findByTestId("conversation-secret-MY_TOKEN");
    const organization = await screen.findByTestId(
      "conversation-secret-TEAM_TOKEN",
    );
    expect(
      within(personal).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE_PERSONAL,
      ),
    ).toBeInTheDocument();
    expect(
      within(organization).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE_ORGANIZATION,
      ),
    ).toBeInTheDocument();
  });

  it("attaches only enabled, supported saved MCPs without updating settings", async () => {
    server.use(
      http.get("*/api/settings", () =>
        HttpResponse.json({
          agent_settings: {
            mcp_config: {
              fetch: {
                command: "python3",
                args: ["-m", "fetch"],
                enabled: true,
              },
              legacy: {
                url: "https://example.com/sse",
                transport: "sse",
                enabled: true,
              },
              disabled: { command: "python3", enabled: false },
            },
          },
        }),
      ),
    );
    const requests: unknown[] = [];
    server.use(
      http.post("*/api/conversations/:id/mcp", async ({ request }) => {
        requests.push(await request.json());
        return HttpResponse.json({ success: true });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="mcp"
        onClose={() => {}}
      />,
    );

    const item = await screen.findByTestId("conversation-mcp-fetch");
    expect(
      screen.queryByTestId("conversation-mcp-legacy"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("conversation-mcp-disabled"),
    ).not.toBeInTheDocument();
    await user.click(within(item).getByRole("checkbox"));
    await user.click(screen.getByTestId("conversation-mcp-add-selected"));

    await waitFor(() =>
      expect(requests).toEqual([
        {
          mcp_servers: {
            fetch: {
              transport: "stdio",
              command: "python3",
              args: ["-m", "fetch"],
            },
          },
        },
      ]),
    );
    expect(
      screen.queryByTestId("conversation-secret-value"),
    ).not.toBeInTheDocument();
  });

  it("marks saved MCPs that are already attached to the conversation", async () => {
    server.use(
      http.get("*/api/settings", () =>
        HttpResponse.json({
          agent_settings: {
            mcp_config: {
              fetch: {
                command: "python3",
                args: ["-m", "fetch"],
                enabled: true,
              },
            },
          },
        }),
      ),
      http.get("*/api/conversations/:id", () =>
        HttpResponse.json({
          id: conversationId,
          created_at: "2024-01-01T00:00:00Z",
          updated_at: "2024-01-01T00:00:00Z",
          agent: {
            kind: "Agent",
            llm: { model: "openai/gpt-4o" },
            mcp_config: {
              fetch: {
                transport: "stdio",
                command: "python3",
                args: ["-m", "fetch"],
              },
            },
          },
        }),
      ),
    );
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="mcp"
        onClose={() => {}}
      />,
    );

    const item = await screen.findByTestId("conversation-mcp-fetch");
    const checkbox = within(item).getByRole("checkbox");
    await waitFor(() => expect(checkbox).toBeDisabled());
    expect(checkbox).toBeChecked();
    expect(
      within(item).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
      ),
    ).toBeInTheDocument();
    expect(screen.getByTestId("conversation-mcp-add-selected")).toBeDisabled();
  });

  it("labels the member's own and the organization's MCP servers on a cloud backend", async () => {
    // Arrange
    mockCloudMcpServers([organizationMcpServer("jira")]);

    // Act
    renderCloudConfigurationModal("mcp");

    // Assert
    const personal = await screen.findByTestId("conversation-mcp-fetch");
    const organization = await screen.findByTestId("conversation-mcp-jira");
    expect(
      within(personal).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE_PERSONAL,
      ),
    ).toBeInTheDocument();
    expect(
      within(organization).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE_ORGANIZATION,
      ),
    ).toBeInTheDocument();
  });

  it("attaches an organization MCP server to a cloud conversation by name", async () => {
    // Arrange
    const requests: unknown[] = [];
    mockCloudMcpServers([organizationMcpServer("jira")]);
    server.use(
      http.post(
        "https://cloud.example/api/v1/app-conversations/:id/mcp",
        async ({ request }) => {
          requests.push(await request.json());
          return HttpResponse.json({ success: true });
        },
      ),
    );
    const user = userEvent.setup();
    renderCloudConfigurationModal("mcp");

    // Act
    const organization = await screen.findByTestId("conversation-mcp-jira");
    await user.click(within(organization).getByRole("checkbox"));
    await user.click(screen.getByTestId("conversation-mcp-add-selected"));

    // Assert
    await waitFor(() =>
      expect(requests).toEqual([{ mcp_server_names: ["jira"] }]),
    );
  });

  it("leaves out organization MCP servers the member cannot add", async () => {
    // Arrange: one the member has not authorized, one on SSE, and one that
    // shares its name with the member's own server.
    mockCloudMcpServers([
      organizationMcpServer("jira"),
      organizationMcpServer("unauthorized", {
        managed_by: "user",
        connected: false,
      }),
      organizationMcpServer("legacy", { type: "sse" }),
      organizationMcpServer("fetch"),
    ]);

    // Act
    renderCloudConfigurationModal("mcp");

    // Assert
    await screen.findByTestId("conversation-mcp-jira");
    expect(
      screen.queryByTestId("conversation-mcp-unauthorized"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("conversation-mcp-legacy"),
    ).not.toBeInTheDocument();
    expect(
      within(screen.getByTestId("conversation-mcp-fetch")).getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE_PERSONAL,
      ),
    ).toBeInTheDocument();
  });

  it("installs a marketplace template into this conversation without saving settings", async () => {
    const requests: unknown[] = [];
    server.use(
      http.post("*/api/mcp/test", () =>
        HttpResponse.json({ ok: true, tools: [] }),
      ),
      http.post("*/api/conversations/:id/mcp", async ({ request }) => {
        requests.push(await request.json());
        return HttpResponse.json({ success: true });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="mcp"
        onClose={() => {}}
      />,
    );

    await user.click(
      within(
        await screen.findByTestId("mcp-marketplace-card-tavily"),
      ).getByRole("checkbox"),
    );
    await user.click(screen.getByTestId("conversation-mcp-install-selected"));
    await user.type(
      await screen.findByTestId("mcp-install-field-TAVILY_API_KEY"),
      "scoped-token",
    );
    await user.click(screen.getByTestId("mcp-install-submit"));

    await waitFor(() =>
      expect(requests).toEqual([
        {
          mcp_servers: {
            tavily: expect.objectContaining({
              transport: "stdio",
              env: { TAVILY_API_KEY: "scoped-token" },
            }),
          },
        },
      ]),
    );
    expect(screen.queryByText("scoped-token")).not.toBeInTheDocument();
  });

  it("defaults custom MCP additions to supported HTTP transport", async () => {
    const requests: unknown[] = [];
    server.use(
      http.post("*/api/conversations/:id/mcp", async ({ request }) => {
        requests.push(await request.json());
        return HttpResponse.json({ success: true });
      }),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="mcp"
        onClose={() => {}}
      />,
    );

    await user.click(
      screen.getByRole("button", { name: I18nKey.MCP$ADD_CUSTOM }),
    );
    await user.type(screen.getByTestId("server-name-input"), "ephemeral");
    await user.type(
      screen.getByTestId("url-input"),
      "https://mcp.example.com/api",
    );
    await user.click(screen.getByTestId("submit-button"));

    await waitFor(() =>
      expect(requests).toEqual([
        {
          mcp_servers: {
            ephemeral: {
              transport: "http",
              url: "https://mcp.example.com/api",
            },
          },
        },
      ]),
    );
  });

  it("adds an existing LLM profile and confirms the conversation-scoped route", async () => {
    const actions: string[] = [];
    server.use(
      http.get("*/api/profiles", () =>
        HttpResponse.json({
          profiles: [{ name: "qa-profile", model: "openai/gpt-4o" }],
          active_profile: null,
        }),
      ),
      http.get("*/api/conversations/:id/model_router", () =>
        HttpResponse.json({ enabled: true, routes: [] }),
      ),
      http.post(
        "*/api/conversations/:id/model_router/routes",
        async ({ request }) => {
          const body = (await request.json()) as { profile_name: string };
          actions.push(`add-route:${body.profile_name}`);
          return HttpResponse.json({
            enabled: true,
            routes: [{ name: body.profile_name }],
          });
        },
      ),
      http.patch(
        "*/api/conversations/:id/model_router",
        async ({ request }) => {
          const body = (await request.json()) as {
            selection: { manual_route_name?: string };
          };
          actions.push(`switch-route:${body.selection.manual_route_name}`);
          return HttpResponse.json({
            enabled: true,
            selection: body.selection,
          });
        },
      ),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="models"
        onClose={() => {}}
      />,
    );

    expect(
      await screen.findByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_AVAILABLE_LLM_PROFILE,
      ),
    ).toBeInTheDocument();
    await user.click(
      await screen.findByRole("button", { name: "qa-profile · openai/gpt-4o" }),
    );

    await waitFor(() => expect(actions).toEqual(["add-route:qa-profile"]));
    expect(await screen.findByRole("status")).toBeInTheDocument();
    const addedProfileButton = await screen.findByRole("button", {
      name: /qa-profile/,
    });
    expect(addedProfileButton).toHaveTextContent(
      I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
    );
    expect(addedProfileButton).toBeDisabled();
  });

  it("marks a global profile already added when another route shares its model", async () => {
    server.use(
      http.get("*/api/profiles", () =>
        HttpResponse.json({
          profiles: [{ name: "custom-gpt-52", model: "openhands/gpt-5.2" }],
          active_profile: null,
        }),
      ),
      http.get("*/api/conversations/:id/model_router", () =>
        HttpResponse.json({
          enabled: true,
          routes: [{ name: "managed-route", model: "openhands/gpt-5.2" }],
        }),
      ),
    );

    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="models"
        onClose={() => {}}
      />,
    );

    const profileButton = await screen.findByRole("button", {
      name: /custom-gpt-52 · openhands\/gpt-5\.2/,
    });
    await waitFor(() => expect(profileButton).toBeDisabled());
    expect(profileButton).toHaveTextContent(
      I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
    );
  });

  it("marks the current active LLM profile already added before it has a router route", async () => {
    setStoredConversationMetadata(conversationId, {
      selected_repository: null,
      selected_branch: null,
      git_provider: null,
      active_profile: "started-profile",
    });
    server.use(
      http.get("*/api/profiles", () =>
        HttpResponse.json({
          profiles: [
            { name: "started-profile", model: "openhands/gpt-6-sol" },
            { name: "same-model-profile", model: "openhands/gpt-6-sol" },
          ],
          active_profile: null,
        }),
      ),
      http.get("*/api/conversations", () =>
        HttpResponse.json([
          {
            id: conversationId,
            title: "Conversation",
            agent: { kind: "Agent", llm: { model: "openhands/gpt-6-sol" } },
          },
        ]),
      ),
      http.get("*/api/conversations/:id/model_router", () =>
        HttpResponse.json({ enabled: true, routes: [] }),
      ),
    );

    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="models"
        onClose={() => {}}
      />,
    );

    const activeProfileButton = await screen.findByRole("button", {
      name: /started-profile · openhands\/gpt-6-sol/,
    });
    await waitFor(() => expect(activeProfileButton).toBeDisabled());
    expect(activeProfileButton).toHaveTextContent(
      I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
    );

    expect(
      screen.queryByRole("button", {
        name: "same-model-profile · openhands/gpt-6-sol",
      }),
    ).not.toBeInTheDocument();
  });

  it("opens and cancels the new LLM profile form from a secondary action", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="models"
        onClose={() => {}}
      />,
    );

    expect(screen.queryByTestId("llm-settings-screen")).not.toBeInTheDocument();
    expect(
      screen.queryByRole("link", { name: I18nKey.SETTINGS$AVAILABLE_PROFILES }),
    ).not.toBeInTheDocument();
    expect(
      await screen.findByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_AVAILABLE_LLM_PROFILE,
      ),
    ).toBeInTheDocument();
    await user.click(screen.getByTestId("conversation-llm-open-new"));

    expect(
      await screen.findByTestId("llm-settings-screen"),
    ).toBeInTheDocument();
    expect(
      screen.queryByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_AVAILABLE_LLM_PROFILE,
      ),
    ).not.toBeInTheDocument();
    await user.click(screen.getByTestId("conversation-llm-cancel-new"));

    expect(screen.queryByTestId("llm-settings-screen")).not.toBeInTheDocument();
    expect(
      screen.getByText(
        I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_AVAILABLE_LLM_PROFILE,
      ),
    ).toBeInTheDocument();
  });

  it("shows global and conversation-only Cloud profiles, routing selected global profiles through the runtime", async () => {
    const actions: string[] = [];
    mockCloudRuntimeConversation();
    server.use(
      http.get("https://runtime.example/api/profiles", () =>
        HttpResponse.json({
          profiles: [
            { name: "runtime-gpt-52", model: "openhands/gpt-5.2" },
            { name: "shared-name", model: "openhands/gpt-6-sol" },
          ],
          active_profile: null,
        }),
      ),
      http.get("https://cloud.example/api/organizations/org-1/profiles", () => {
        actions.push("list-global-profiles");
        return HttpResponse.json({
          profiles: [
            { name: "global-only", model: "openai/gpt-4o" },
            { name: "shared-name", model: "openhands/gpt-6-sol" },
          ],
          active_profile: null,
        });
      }),
      http.get(
        "https://runtime.example/api/conversations/:id/model_router",
        () => HttpResponse.json({ enabled: true, routes: [] }),
      ),
      http.post(
        "https://runtime.example/api/conversations/:id/model_router/routes",
        async ({ request }) => {
          expect(request.headers.get("X-Session-API-Key")).toBe(
            "runtime-session-key",
          );
          const body = (await request.json()) as { profile_name: string };
          actions.push(`add-runtime-route:${body.profile_name}`);
          return HttpResponse.json({
            enabled: true,
            routes: [{ name: body.profile_name }],
          });
        },
      ),
    );
    const user = userEvent.setup();

    renderCloudConfigurationModal();

    const runtimeOnlyButton = await screen.findByRole("button", {
      name: /runtime-gpt-52 · openhands\/gpt-5\.2/,
    });
    await waitFor(() => expect(runtimeOnlyButton).toBeDisabled());
    expect(runtimeOnlyButton).toHaveTextContent(
      I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
    );

    const globalButton = await screen.findByRole("button", {
      name: "global-only · openai/gpt-4o",
    });
    expect(globalButton).toBeEnabled();
    expect(
      screen.getByRole("button", {
        name: "shared-name · openhands/gpt-6-sol",
      }),
    ).toBeEnabled();

    await user.click(globalButton);

    await waitFor(() =>
      expect(actions).toEqual([
        "list-global-profiles",
        "add-runtime-route:global-only",
      ]),
    );
  });

  it("saves a new Cloud LLM profile only to the conversation runtime", async () => {
    const actions: string[] = [];
    mockCloudRuntimeConversation();
    server.use(
      http.get("https://runtime.example/api/profiles", () =>
        HttpResponse.json({ profiles: [], active_profile: null }),
      ),
      http.post(
        "https://runtime.example/api/profiles/:name",
        async ({ params, request }) => {
          expect(request.headers.get("X-Session-API-Key")).toBe(
            "runtime-session-key",
          );
          const body = (await request.json()) as {
            llm: { model: string; stream: boolean };
            include_secrets: boolean;
          };
          actions.push(
            `save-runtime:${String(params.name)}:${body.llm.model}:${body.llm.stream}:${body.include_secrets}`,
          );
          return HttpResponse.json({
            name: String(params.name),
            message: "Saved",
          });
        },
      ),
      http.post(
        "https://cloud.example/api/organizations/org-1/profiles/:name",
        async ({ params }) => {
          actions.push(`save-global:${String(params.name)}`);
          return HttpResponse.json({ status: "unexpected" });
        },
      ),
      http.get(
        "https://runtime.example/api/conversations/:id/model_router",
        () => HttpResponse.json({ enabled: true, routes: [] }),
      ),
      http.post(
        "https://runtime.example/api/conversations/:id/model_router/routes",
        async ({ request }) => {
          expect(request.headers.get("X-Session-API-Key")).toBe(
            "runtime-session-key",
          );
          const body = (await request.json()) as { profile_name: string };
          actions.push(`add-runtime-route:${body.profile_name}`);
          return HttpResponse.json({
            enabled: true,
            routes: [{ name: body.profile_name }],
          });
        },
      ),
    );
    const user = userEvent.setup();
    renderCloudConfigurationModal();

    await user.click(await screen.findByTestId("conversation-llm-open-new"));
    await screen.findByTestId("llm-settings-screen");
    const profileNameInput = screen.getByTestId("conversation-llm-name");
    await waitFor(() => expect(profileNameInput).toHaveValue("gpt-4o"));
    await user.clear(profileNameInput);
    await waitFor(() => expect(profileNameInput).toHaveValue(""));
    await user.type(profileNameInput, "test-model");
    await user.click(screen.getByTestId("conversation-llm-submit-new"));

    await waitFor(() =>
      expect(actions).toEqual([
        "save-runtime:test-model:openai/gpt-4o:true:true",
        "add-runtime-route:test-model",
      ]),
    );
    expect(screen.queryByTestId("llm-settings-screen")).not.toBeInTheDocument();
    expect(await screen.findByRole("status")).toBeInTheDocument();
  });

  it("saves a new LLM profile then routes the conversation through the model router", async () => {
    const actions: string[] = [];
    server.use(
      http.post("*/api/profiles/:name", async ({ request }) => {
        const body = (await request.json()) as {
          llm: { model: string; stream: boolean };
        };
        actions.push(`save:${body.llm.model}:${body.llm.stream}`);
        return HttpResponse.json({ name: "test-model", message: "Saved" });
      }),
      http.get("*/api/conversations/:id/model_router", () =>
        HttpResponse.json({ enabled: true, routes: [] }),
      ),

      http.post(
        "*/api/conversations/:id/model_router/routes",
        async ({ request }) => {
          const body = (await request.json()) as { profile_name: string };
          actions.push(`add-route:${body.profile_name}`);
          return HttpResponse.json({
            enabled: true,
            routes: [{ name: body.profile_name }],
          });
        },
      ),
      http.patch(
        "*/api/conversations/:id/model_router",
        async ({ request }) => {
          const body = (await request.json()) as {
            selection: { manual_route_name?: string };
          };
          actions.push(`switch-route:${body.selection.manual_route_name}`);
          return HttpResponse.json({
            enabled: true,
            selection: body.selection,
          });
        },
      ),
    );
    const user = userEvent.setup();
    renderWithProviders(
      <ConversationConfigurationModal
        conversationId={conversationId}
        section="models"
        onClose={() => {}}
      />,
    );

    expect(screen.queryByTestId("llm-settings-screen")).not.toBeInTheDocument();
    await user.click(screen.getByTestId("conversation-llm-open-new"));
    await screen.findByTestId("llm-settings-screen");
    const profileNameInput = screen.getByTestId("conversation-llm-name");
    await waitFor(() => expect(profileNameInput).toHaveValue("gpt-4o"));
    await user.clear(profileNameInput);
    await waitFor(() => expect(profileNameInput).toHaveValue(""));
    await user.type(profileNameInput, "test-model");
    await user.click(screen.getByTestId("conversation-llm-submit-new"));

    await waitFor(() =>
      expect(actions).toEqual([
        "save:openai/gpt-4o:true",
        "add-route:test-model",
      ]),
    );
    expect(screen.queryByTestId("llm-settings-screen")).not.toBeInTheDocument();
    expect(await screen.findByRole("status")).toBeInTheDocument();
  });
});
