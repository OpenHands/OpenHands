import React from "react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { http, HttpResponse } from "msw";
import { useSetupPrerequisites } from "#/hooks/query/use-manifest-prerequisites";
import SettingsService from "#/api/settings-service/settings-service.api";
import { SecretsService } from "#/api/secrets-service";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { server } from "#/mocks/node";
import {
  createSetup,
  createSetupEntry,
} from "../../manifests/manifest-test-data";
import type { SetupEntry, SetupFormValues } from "#/manifests/types";

vi.mock("#/api/settings-service/settings-service.api", () => ({
  default: { getSettings: vi.fn() },
}));

const localBackend: Backend = {
  id: "test-backend",
  name: "Local",
  host: "http://localhost:8000",
  apiKey: "",
  kind: "local",
};

const cloudBackend: Backend = {
  id: "cloud-backend",
  name: "Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "cloud-key",
  kind: "cloud",
};

/** The endpoint the packaged GitHub integration is installed against. */
const GITHUB_MCP_URL = "https://api.githubcopilot.com/mcp/";

function createWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>
      <ActiveBackendProvider>{children}</ActiveBackendProvider>
    </QueryClientProvider>
  );
}

function withIntegrations(
  integrations: SetupEntry["requires"]["integrations"],
): SetupEntry {
  return createSetupEntry({ requires: { integrations } });
}

function renderPrerequisites(entry: SetupEntry, values?: SetupFormValues) {
  return renderHook(() => useSetupPrerequisites(entry, values), {
    wrapper: createWrapper(),
  });
}

describe("useSetupPrerequisites", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.clearAllMocks();
    window.localStorage.clear();
    __resetActiveStoreForTests();
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
    // Nothing connected, unless a test says otherwise.
    vi.mocked(SettingsService.getSettings).mockResolvedValue({} as never);
  });

  it("blocks setup while a required integration is not connected", async () => {
    // Arrange
    const entry = withIntegrations({
      github: { message: "Reads pull requests." },
    });

    // Act
    const { result } = renderPrerequisites(entry);

    // Assert
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.isBlocked).toBe(true);
  });

  it("lets setup continue when an unconnected integration is only advisory", async () => {
    // Arrange
    // No repository field, so nothing beyond what the manifest names.
    const setup = createSetup();
    const { repository: _repository, ...args } = setup.form.args;
    const entry = createSetupEntry({
      requires: {
        integrations: {
          notion: { message: "Publishes the result.", required: false },
        },
      },
      setup: { ...setup, form: { ...setup.form, args } },
    });

    // Act
    const { result } = renderPrerequisites(entry);

    // Assert
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect({
      isBlocked: result.current.isBlocked,
      warned: result.current.warningIntegrations.map(({ id }) => id),
    }).toEqual({ isBlocked: false, warned: ["notion"] });
  });

  it("has nothing to block on once the integration is connected", async () => {
    // Arrange
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      agent_settings: {
        mcp_config: { mcpServers: { github: { url: GITHUB_MCP_URL } } },
      },
    } as never);
    const entry = withIntegrations({
      github: { message: "Reads pull requests." },
    });

    // Act
    const { result } = renderPrerequisites(entry);

    // Assert
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect({
      isBlocked: result.current.isBlocked,
      blocking: result.current.blockingIntegrations,
    }).toEqual({ isBlocked: false, blocking: [] });
  });

  it("reports every named integration with its status, reading the top-level MCP config Cloud settings carry", async () => {
    // Arrange
    // Already parsed, keyed by server name.
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      mcp_config: { github: { url: GITHUB_MCP_URL } },
    } as never);
    const entry = withIntegrations({
      github: { message: "Reads pull requests." },
      notion: { message: "Publishes the result.", required: false },
    });

    // Act
    const { result } = renderPrerequisites(entry);

    // Assert
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(
      result.current.integrations.map(({ id, isConnected }) => [
        id,
        isConnected,
      ]),
    ).toEqual([
      ["github", true],
      ["notion", false],
    ]);
  });

  it("does not count a disabled MCP server as connected", async () => {
    // Arrange — a disabled server is withheld from the agent.
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      agent_settings: {
        mcp_config: {
          mcpServers: { github: { url: GITHUB_MCP_URL, enabled: false } },
        },
      },
    } as never);
    const entry = withIntegrations({
      github: { message: "Reads pull requests." },
    });

    // Act
    const { result } = renderPrerequisites(entry);

    // Assert
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.isBlocked).toBe(true);
  });

  /**
   * A GitHub template whose script reads its token from a saved secret: the
   * field defaults to the secret GitHub's connection saves the token as.
   * Before `OpenHands/extensions#996` such templates named no integration.
   */
  function githubTokenEntry(namesGithub: boolean): SetupEntry {
    const setup = createSetup();
    return createSetupEntry({
      requires: {
        integrations: namesGithub
          ? { github: { message: "Reads pull requests." } }
          : {},
      },
      setup: {
        ...setup,
        form: {
          ...setup.form,
          args: {
            ...setup.form.args,
            githubTokenSecret: {
              type: "text",
              label: "Token secret",
              help: "Secret holding the token.",
              default: "GITHUB_PERSONAL_ACCESS_TOKEN",
              required: true,
            },
          },
        },
      },
    });
  }

  it.each([
    ["no secret holds the token", [], undefined, true],
    [
      "the default secret holds it",
      ["GITHUB_PERSONAL_ACCESS_TOKEN"],
      undefined,
      false,
    ],
    [
      "the secret the answers name holds it",
      ["MY_TOKEN"],
      { githubTokenSecret: "MY_TOKEN" },
      false,
    ],
  ])(
    "lists the repository provider a template leaves unnamed, blocking when %s",
    async (_case, secretNames, values, isBlocked) => {
      // Arrange
      vi.spyOn(SecretsService, "getSecretsOrThrow").mockResolvedValue(
        secretNames.map((name) => ({ name })) as never,
      );

      // Act
      const { result } = renderPrerequisites(githubTokenEntry(false), values);

      // Assert
      await waitFor(() => expect(result.current.isLoading).toBe(false));
      expect({
        isBlocked: result.current.isBlocked,
        derived: result.current.integrations.map(({ id, derivedFromField }) => [
          id,
          derivedFromField,
        ]),
      }).toEqual({ isBlocked, derived: [["github", "Repository"]] });
    },
  );

  it("does not report a missing token when the secret list is unavailable", async () => {
    server.use(
      http.get(
        `${localBackend.host}/api/settings/secrets`,
        () => new HttpResponse(null, { status: 500 }),
      ),
    );

    const { result } = renderPrerequisites(githubTokenEntry(true));

    await waitFor(() => expect(result.current.isLoading).toBe(false), {
      timeout: 3000,
    });
    expect(result.current.integrations[0]).toMatchObject({
      isConnected: false,
      isTokenSecretUnknown: true,
    });
    expect(result.current.isBlocked).toBe(false);
  });

  it("lists a provider the manifest names as declared, still connected by its token secret", async () => {
    // Arrange — the template names GitHub; only the token secret is saved,
    // with no MCP server and no connected account.
    vi.spyOn(SecretsService, "getSecretsOrThrow").mockResolvedValue([
      { name: "GITHUB_PERSONAL_ACCESS_TOKEN" },
    ] as never);

    // Act
    const { result } = renderPrerequisites(githubTokenEntry(true));

    // Assert — one row, without the derived explanation, and not blocking.
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current.isBlocked).toBe(false);
    expect(result.current.integrations).toMatchObject([
      {
        id: "github",
        tokenSecret: "GITHUB_PERSONAL_ACCESS_TOKEN",
        tokenSecretDefault: "GITHUB_PERSONAL_ACCESS_TOKEN",
      },
    ]);
    expect(result.current.integrations[0]).not.toHaveProperty(
      "derivedFromField",
    );
  });

  it("lists a repository provider this page cannot connect without blocking", async () => {
    // Arrange — no catalog entry offers Bitbucket Data Center.
    const setup = createSetup();
    const entry = createSetupEntry({
      requires: { integrations: {} },
      setup: {
        ...setup,
        form: {
          ...setup.form,
          args: {
            ...setup.form.args,
            repository: {
              ...setup.form.args.repository,
              provider: "bitbucket_data_center",
            },
          } as SetupEntry["setup"]["form"]["args"],
        },
      },
    });

    // Act
    const { result } = renderPrerequisites(entry);

    // Assert
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect({
      isBlocked: result.current.isBlocked,
      warned: result.current.warningIntegrations.map(({ id }) => id),
    }).toEqual({ isBlocked: false, warned: ["bitbucket_data_center"] });
  });

  it("has nothing to block on when the integration is connected natively on cloud", async () => {
    // Arrange
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    server.use(
      http.get("*/api/v1/web-client/config", () =>
        HttpResponse.json({ providers_configured: ["github"] }),
      ),
    );
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      provider_tokens_set: { github: null },
    } as never);
    const entry = withIntegrations({
      github: { message: "Reads pull requests." },
    });

    // Act
    const { result } = renderPrerequisites(entry);

    // Assert
    await waitFor(() => expect(result.current.isBlocked).toBe(false));
  });
});
