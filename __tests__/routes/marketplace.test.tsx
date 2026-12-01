import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { HttpError } from "@openhands/typescript-client";
import MarketplaceScreen from "#/routes/marketplace";
import SettingsService from "#/api/settings-service/settings-service.api";
import PluginsService from "#/api/plugins-service";
import PluginsManagementService, {
  type InstalledPluginInfo,
} from "#/api/plugins-management-service";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import MarketplacesService from "#/api/marketplaces-service";
import SkillsService from "#/api/skills-service";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import type {
  CatalogEntry,
  CombinedMarketplaceCatalog,
  MarketplaceSource,
} from "#/types/marketplaces";
import { server } from "#/mocks/node";

const navigateMock = vi.fn();
const managed = {
  canManageApps: true,
  orgMcpSettingsUrl: null as string | null,
  selfHosted: false,
};

vi.mock("#/hooks/use-can-manage-canvas-apps", () => ({
  useCanManageCanvasApps: () => managed.canManageApps,
}));
vi.mock("#/hooks/query/use-native-git-integrations", async (importOriginal) => {
  const actual =
    await importOriginal<
      typeof import("#/hooks/query/use-native-git-integrations")
    >();
  return {
    ...actual,
    useNativeGitIntegrations: () => {
      const real = actual.useNativeGitIntegrations();
      return managed.selfHosted
        ? { ...real, deploymentMode: "self_hosted" as const }
        : real;
    },
  };
});
vi.mock("#/hooks/use-cloud-mcp-settings-url", () => ({
  useCloudMcpSettingsUrl: () => ({
    url: managed.orgMcpSettingsUrl,
    isLoading: false,
  }),
}));

vi.mock("#/context/navigation-context", () => ({
  useNavigation: () => ({
    navigate: navigateMock,
    currentPath: "/marketplace",
    conversationId: null,
    isNavigating: false,
  }),
  NavigationProvider: ({ children }: { children: React.ReactNode }) => children,
}));

const cloudBackend: Backend = {
  id: "cloud",
  name: "Cloud",
  host: "https://app.example.test",
  apiKey: "",
  kind: "cloud",
};

const localBackend: Backend = {
  id: "local",
  name: "Local",
  host: "http://127.0.0.1:8001",
  apiKey: "",
  kind: "local",
};

function installedPlugin(name: string): InstalledPluginInfo {
  return {
    name,
    version: "1.0.0",
    description: "",
    enabled: true,
    source: "github:OpenHands/extensions",
    resolved_ref: null,
    repo_path: `plugins/${name}`,
    installed_at: "2026-12-01T00:00:00Z",
    install_path: `/home/.openhands/plugins/installed/${name}`,
  };
}

function renderScreen() {
  return render(<MarketplaceScreen />, {
    wrapper: ({ children }) => (
      <QueryClientProvider
        client={
          new QueryClient({ defaultOptions: { queries: { retry: false } } })
        }
      >
        <ActiveBackendProvider>{children}</ActiveBackendProvider>
      </QueryClientProvider>
    ),
  });
}

async function search(text: string) {
  const user = userEvent.setup();
  const input = await screen.findByTestId("marketplace-search-input");
  await user.clear(input);
  await user.type(input, text);
  return user;
}

function setUpLocalBackend() {
  vi.restoreAllMocks();
  navigateMock.mockReset();
  managed.canManageApps = true;
  managed.orgMcpSettingsUrl = null;
  managed.selfHosted = false;
  __resetActiveStoreForTests();
  setRegisteredBackends([localBackend]);
  setActiveSelection({ backendId: localBackend.id });
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
    MOCK_DEFAULT_USER_SETTINGS,
  );
  vi.spyOn(PluginsService, "getPluginsMarketplace").mockResolvedValue([
    {
      name: "pr-review",
      description: null,
      source: "github:OpenHands/extensions",
      ref: "main",
      repo_path: "plugins/pr-review",
      installed: false,
    },
  ]);
  vi.spyOn(PluginsManagementService, "listInstalledPlugins").mockResolvedValue([
    installedPlugin("release-notes"),
  ]);
  vi.spyOn(CanvasExtensionsService, "listInstalled").mockResolvedValue([]);
  // An agent-server without /api/marketplaces: the bundled catalog.
  vi.spyOn(MarketplacesService, "list").mockRejectedValue(
    new HttpError(404, "Not Found", {}, "HTTP request failed (404 Not Found)"),
  );
  vi.spyOn(SkillsService, "getSkillCatalog").mockResolvedValue([]);
}

describe("MarketplaceScreen", () => {
  beforeEach(setUpLocalBackend);

  it("lists every kind of the default catalog in one place", async () => {
    renderScreen();

    expect(await screen.findByTestId("catalog-entry-mcp-github")).toBeVisible();
    expect(screen.getByTestId("catalog-entry-skill-github")).toBeVisible();
    expect(screen.getByTestId("catalog-entry-plugin-pr-review")).toBeVisible();
    expect(screen.getByTestId("catalog-entry-app-whiteboard")).toBeVisible();
    expect(
      screen.getByTestId("catalog-entry-automation-github-pr-reviewer"),
    ).toBeVisible();
  });

  it("installs a plugin with the agent-server's coordinates", async () => {
    const install = vi
      .spyOn(PluginsManagementService, "installPlugin")
      .mockResolvedValue(installedPlugin("pr-review"));
    renderScreen();
    const user = await search("pr-review");

    await user.click(
      await screen.findByTestId("catalog-entry-action-plugin-pr-review"),
    );

    expect(install).toHaveBeenCalledWith({
      source: "github:OpenHands/extensions",
      ref: "main",
      repo_path: "plugins/pr-review",
    });
  });

  it("marks an installed plugin and opens its page to manage it", async () => {
    renderScreen();
    const user = await search("release-notes");

    expect(
      await screen.findByTestId("catalog-entry-installed-plugin-release-notes"),
    ).toBeVisible();
    await user.click(
      screen.getByTestId("catalog-entry-action-plugin-release-notes"),
    );

    expect(navigateMock).toHaveBeenCalledWith("/plugins");
  });

  it("installs an App from the extensions repository", async () => {
    const install = vi
      .spyOn(CanvasExtensionsService, "install")
      .mockResolvedValue({} as never);
    renderScreen();
    const user = await search("whiteboard");

    await user.click(
      await screen.findByTestId("catalog-entry-action-app-whiteboard"),
    );

    expect(install).toHaveBeenCalledWith({
      source: "github:OpenHands/extensions",
      ref: null,
      repo_path: "apps/whiteboard",
    });
  });

  it("sends organization-managed MCP servers and Apps to their pages", async () => {
    managed.orgMcpSettingsUrl = "https://ohe.example/settings/mcp";
    managed.canManageApps = false;
    const install = vi.spyOn(CanvasExtensionsService, "install");
    renderScreen();
    let user = await search("linear");
    await user.click(
      await screen.findByTestId("catalog-entry-action-mcp-linear"),
    );
    user = await search("whiteboard");
    await user.click(
      await screen.findByTestId("catalog-entry-action-app-whiteboard"),
    );

    expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
    expect(install).not.toHaveBeenCalled();
    expect(navigateMock.mock.calls).toEqual([["/mcp"], ["/apps"]]);
  });

  it("hides the templates a self-hosted instance does not offer", async () => {
    managed.selfHosted = true;
    renderScreen();

    expect(
      await screen.findByTestId("catalog-entry-automation-github-pr-reviewer"),
    ).toBeVisible();
    expect(
      screen.queryByTestId("catalog-entry-automation-custom-automation"),
    ).not.toBeInTheDocument();
  });

  it("opens the MCP install form in place", async () => {
    renderScreen();
    const user = await search("linear");

    await user.click(
      await screen.findByTestId("catalog-entry-action-mcp-linear"),
    );

    expect(await screen.findByTestId("mcp-install-modal")).toBeVisible();
  });

  it("opens skills and templates on their own pages", async () => {
    renderScreen();
    const user = await search("github");

    await user.click(
      await screen.findByTestId("catalog-entry-action-skill-github"),
    );
    await user.click(
      screen.getByTestId("catalog-entry-action-automation-github-pr-reviewer"),
    );

    expect(navigateMock).toHaveBeenNthCalledWith(1, "/skills?q=github");
    expect(navigateMock.mock.calls[1][0]).toMatch(
      /^\/automations\/templates\?q=/,
    );
  });

  it.each<[string, boolean, string[]]>([
    ["local", false, ["plugin", "app"]],
    ["cloud with Apps", true, ["app"]],
    ["cloud without Apps", false, []],
  ])(
    "on a %s backend shows only the kinds it installs",
    async (label, appsEnabled, shown) => {
      if (label !== "local") {
        setRegisteredBackends([cloudBackend]);
        setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
        server.use(
          http.get("*/api/v1/web-client/config", () =>
            HttpResponse.json({
              providers_configured: [],
              feature_flags: { enable_canvas_apps: appsEnabled },
            }),
          ),
        );
      }
      renderScreen();

      expect(
        await screen.findByTestId("catalog-entry-skill-github"),
      ).toBeVisible();
      await waitFor(() => {
        for (const [kind, testId] of [
          ["plugin", "catalog-entry-plugin-pr-review"],
          ["app", "catalog-entry-app-whiteboard"],
        ]) {
          expect(Boolean(screen.queryByTestId(testId))).toBe(
            shown.includes(kind),
          );
        }
      });
    },
  );

  it("falls back to the catalog's coordinates for a plugin the server does not list", async () => {
    vi.spyOn(PluginsService, "getPluginsMarketplace").mockResolvedValue([]);
    const install = vi
      .spyOn(PluginsManagementService, "installPlugin")
      .mockResolvedValue(installedPlugin("pr-review"));
    renderScreen();
    const user = await search("pr-review");

    await user.click(
      await screen.findByTestId("catalog-entry-action-plugin-pr-review"),
    );

    expect(install).toHaveBeenCalledWith({
      source: "github:OpenHands/extensions",
      ref: null,
      repo_path: "plugins/pr-review",
    });
  });

  it("installs once while a request is running and frees the card when it fails", async () => {
    let fail: (error: Error) => void = () => {};
    const install = vi
      .spyOn(PluginsManagementService, "installPlugin")
      .mockImplementation(
        () =>
          new Promise((_resolve, reject) => {
            fail = reject;
          }),
      );
    renderScreen();
    const user = await search("pr-review");
    const action = await screen.findByTestId(
      "catalog-entry-action-plugin-pr-review",
    );

    await user.click(action);
    await user.click(action);
    expect(action).toBeDisabled();
    fail(new Error("clone failed"));

    await waitFor(() => expect(action).toBeEnabled());
    expect(install).toHaveBeenCalledTimes(1);
    expect(
      screen.queryByTestId("catalog-entry-installed-plugin-pr-review"),
    ).not.toBeInTheDocument();
  });

  it("does not offer Install before it knows what is installed", async () => {
    vi.spyOn(PluginsManagementService, "listInstalledPlugins").mockReturnValue(
      new Promise(() => {}),
    );
    const install = vi.spyOn(PluginsManagementService, "installPlugin");
    renderScreen();
    const user = await search("pr-review");

    const action = await screen.findByTestId(
      "catalog-entry-action-plugin-pr-review",
    );
    await user.click(action);

    expect(action).toBeDisabled();
    expect(install).not.toHaveBeenCalled();
    // Skills have no install state and stay usable.
    await search("github");
    expect(
      await screen.findByTestId("catalog-entry-action-skill-github"),
    ).toBeEnabled();
  });

  it("says so when nothing matches the search", async () => {
    renderScreen();

    await search("no extension is called this");

    expect(
      screen.queryByTestId("catalog-entry-skill-github"),
    ).not.toBeInTheDocument();
    expect(screen.getByText("MARKETPLACES$NO_MATCH")).toBeVisible();
  });
});

function source(overrides: Partial<MarketplaceSource>): MarketplaceSource {
  return {
    name: "acme",
    source: "github:acme/extensions",
    ref: null,
    repo_path: null,
    scope: "personal",
    trusted: false,
    auto_load: false,
    token_secret: null,
    is_default: false,
    resolved_ref: "a".repeat(40),
    last_refreshed_at: null,
    counts: {},
    error_count: 0,
    ...overrides,
  };
}

function catalogEntry(
  overrides: Partial<CatalogEntry> & Pick<CatalogEntry, "kind" | "name">,
): CatalogEntry {
  return {
    id: `${overrides.kind}:${overrides.name}@${overrides.marketplace ?? "acme"}`,
    marketplace: "acme",
    title: overrides.name,
    description: null,
    tags: [],
    version: null,
    runs_code: false,
    install_source: null,
    requires: [],
    manifest: null,
    ...overrides,
  };
}

describe("MarketplaceScreen with agent-server marketplaces", () => {
  const catalog: CombinedMarketplaceCatalog = {
    marketplaces: [],
    entries: [
      catalogEntry({
        kind: "plugin",
        name: "pr-review",
        marketplace: "openhands-extensions",
        runs_code: true,
      }),
      catalogEntry({ kind: "skill", name: "lint" }),
      catalogEntry({ kind: "plugin", name: "hooky", runs_code: true }),
      catalogEntry({ kind: "automation", name: "nightly", runs_code: true }),
      catalogEntry({ kind: "skill", name: "secret", marketplace: "private" }),
    ],
    errors: [
      {
        marketplace: "acme",
        kind: "mcp",
        entry: "broken.json",
        message: "Cannot read JSON",
      },
    ],
  };

  beforeEach(() => {
    setUpLocalBackend();
    vi.spyOn(MarketplacesService, "list").mockResolvedValue([
      source({
        name: "openhands-extensions",
        scope: "instance",
        trusted: true,
        is_default: true,
      }),
      source({}),
      source({ name: "private", trusted: true, token_secret: "GH_TOKEN" }),
    ]);
    vi.spyOn(MarketplacesService, "getCatalog").mockResolvedValue(catalog);
  });

  it("shows every marketplace together, with their errors", async () => {
    renderScreen();

    expect(await screen.findByTestId("catalog-entry-skill-lint")).toBeVisible();
    expect(screen.getByTestId("catalog-entry-plugin-pr-review")).toBeVisible();
    expect(screen.getByTestId("marketplace-picker-bar")).toBeVisible();
    expect(screen.getByTestId("marketplace-catalog-errors")).toHaveTextContent(
      "broken.json",
    );
    expect(
      screen.queryByTestId("marketplace-needs-newer-server"),
    ).not.toBeInTheDocument();
  });

  it("installs a skill from an added marketplace through the agent-server", async () => {
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockResolvedValue();
    const user = userEvent.setup();
    renderScreen();

    await user.click(
      await screen.findByTestId("catalog-entry-action-skill-lint"),
    );

    expect(install).toHaveBeenCalledWith("acme", "skill", "lint");
  });

  it("blocks code from an untrusted marketplace and templates from added ones", async () => {
    renderScreen();

    expect(
      await screen.findByTestId("catalog-entry-blocked-plugin-hooky"),
    ).toHaveTextContent("MARKETPLACES$TRUST_REQUIRED");
    expect(
      screen.getByTestId("catalog-entry-action-plugin-hooky"),
    ).toBeDisabled();
    expect(
      screen.getByTestId("catalog-entry-blocked-automation-nightly"),
    ).toHaveTextContent("MARKETPLACES$TEMPLATE_FROM_ADDED_REPO");
    expect(
      screen.queryByTestId("catalog-entry-blocked-plugin-pr-review"),
    ).not.toBeInTheDocument();
  });

  it("blocks installs from a marketplace that needs a token", async () => {
    renderScreen();

    expect(
      await screen.findByTestId("catalog-entry-blocked-skill-secret"),
    ).toHaveTextContent("MARKETPLACES$TOKEN_INSTALL_UNSUPPORTED");
    expect(
      screen.getByTestId("catalog-entry-action-skill-secret"),
    ).toBeDisabled();
  });

  it("shows a skill installed from an added marketplace as installed", async () => {
    vi.spyOn(SkillsService, "getSkillCatalog").mockResolvedValue([
      { name: "lint", origin: "user" } as never,
    ]);
    const user = userEvent.setup();
    renderScreen();

    const action = await screen.findByTestId("catalog-entry-action-skill-lint");
    await screen.findByTestId("catalog-entry-installed-skill-lint");
    await user.click(action);

    expect(navigateMock).toHaveBeenCalledWith("/skills");
  });

  it("says when the catalog cannot be loaded and offers a retry", async () => {
    vi.spyOn(MarketplacesService, "getCatalog").mockRejectedValue(
      new Error("clone timed out"),
    );
    renderScreen();

    const error = await screen.findByTestId("marketplace-catalog-load-error");
    expect(error).toHaveTextContent("clone timed out");
    expect(
      screen.queryByTestId("marketplace-no-match"),
    ).not.toBeInTheDocument();
  });

  it("asks before trusting a marketplace", async () => {
    const update = vi
      .spyOn(MarketplacesService, "update")
      .mockResolvedValue(source({ trusted: true }));
    const user = userEvent.setup();
    renderScreen();
    await screen.findByTestId("marketplace-picker-bar");

    // Select the untrusted personal marketplace, then turn trust on.
    await user.click(screen.getByTestId("marketplace-picker"));
    await user.click(await screen.findByRole("option", { name: /^acme/ }));
    await user.click(
      within(screen.getByTestId("marketplace-trust-control")).getByRole(
        "switch",
      ),
    );

    expect(update).not.toHaveBeenCalled();
    await user.click(await screen.findByTestId("confirm-button"));
    expect(update).toHaveBeenCalledWith("acme", { trusted: true });
  });

  it("adds a marketplace untrusted by default", async () => {
    const add = vi
      .spyOn(MarketplacesService, "add")
      .mockResolvedValue(source({ name: "tools" }));
    const user = userEvent.setup();
    renderScreen();

    await user.click(await screen.findByTestId("marketplace-add-button"));
    await user.type(
      screen.getByTestId("add-marketplace-source-input"),
      "github:acme/tools",
    );
    await user.click(screen.getByTestId("add-marketplace-submit"));

    expect(add).toHaveBeenCalledWith({
      source: "github:acme/tools",
      name: undefined,
      ref: null,
      trusted: false,
      token_secret: null,
    });
  });

  async function pick(name: RegExp) {
    const user = userEvent.setup();
    await user.click(await screen.findByTestId("marketplace-picker"));
    await user.click(await screen.findByRole("option", { name }));
    return user;
  }

  const mcpOption = {
    provider: "mcp",
    transport: { kind: "http", url: "https://mcp.acme.test" },
    auth: { strategy: "none" },
  };

  it.each<[string, unknown, boolean]>([
    [
      "a valid MCP server",
      { id: "db", name: "DB", connectionOptions: [mcpOption] },
      true,
    ],
    ["no manifest", null, false],
    ["a string manifest", "db", false],
    [
      "connectionOptions that is not a list",
      { id: "db", name: "DB", connectionOptions: "x" },
      false,
    ],
    [
      "an option with a string transport",
      {
        id: "db",
        name: "DB",
        connectionOptions: [{ provider: "mcp", transport: "http" }],
      },
      false,
    ],
    [
      "only non-MCP options",
      { id: "db", name: "DB", connectionOptions: [{ provider: "http" }] },
      false,
    ],
  ])(
    "lists an added marketplace's MCP server with %s only when it can be installed",
    async (_description, manifest, shown) => {
      vi.spyOn(MarketplacesService, "getCatalog").mockResolvedValue({
        ...catalog,
        entries: [
          ...catalog.entries,
          catalogEntry({ kind: "mcp", name: "db", manifest }),
        ],
      });
      renderScreen();

      expect(
        await screen.findByTestId("catalog-entry-skill-lint"),
      ).toBeVisible();
      expect(Boolean(screen.queryByTestId("catalog-entry-mcp-db"))).toBe(shown);
    },
  );

  it("installs once from an added marketplace and frees the card when it fails", async () => {
    let fail: (error: Error) => void = () => {};
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockImplementation(
        () =>
          new Promise((_resolve, reject) => {
            fail = reject;
          }),
      );
    const user = userEvent.setup();
    renderScreen();

    const action = await screen.findByTestId("catalog-entry-action-skill-lint");
    await user.click(action);
    await user.click(action);
    expect(action).toBeDisabled();
    fail(new HttpError(403, "Forbidden", {}, "not trusted"));

    await waitFor(() => expect(action).toBeEnabled());
    expect(install).toHaveBeenCalledTimes(1);
    expect(
      screen.queryByTestId("catalog-entry-installed-skill-lint"),
    ).not.toBeInTheDocument();
  });

  it("does not trust a marketplace when the confirmation is cancelled", async () => {
    const update = vi.spyOn(MarketplacesService, "update");
    renderScreen();
    const user = await pick(/^acme/);

    await user.click(
      within(screen.getByTestId("marketplace-trust-control")).getByRole(
        "switch",
      ),
    );
    await user.click(await screen.findByTestId("cancel-button"));

    expect(update).not.toHaveBeenCalled();
    expect(screen.queryByTestId("confirm-button")).not.toBeInTheDocument();
  });

  it("stops trusting a marketplace without asking", async () => {
    const update = vi
      .spyOn(MarketplacesService, "update")
      .mockResolvedValue(source({ name: "private", trusted: false }));
    renderScreen();
    const user = await pick(/^private/);

    await user.click(
      within(screen.getByTestId("marketplace-trust-control")).getByRole(
        "switch",
      ),
    );

    expect(update).toHaveBeenCalledWith("private", { trusted: false });
    expect(screen.queryByTestId("confirm-button")).not.toBeInTheDocument();
  });

  it("does not let an instance marketplace be untrusted or removed", async () => {
    renderScreen();
    await pick(/^openhands-extensions/);

    expect(
      within(screen.getByTestId("marketplace-trust-control")).getByRole(
        "switch",
      ),
    ).toBeDisabled();
    expect(screen.queryByTestId("marketplace-remove")).not.toBeInTheDocument();
  });

  it.each<[string, boolean]>([
    ["cancel-button", false],
    ["confirm-button", true],
  ])(
    "removes a personal marketplace only after %s",
    async (button, removed) => {
      const remove = vi
        .spyOn(MarketplacesService, "remove")
        .mockResolvedValue();
      renderScreen();
      const user = await pick(/^acme/);

      await user.click(screen.getByTestId("marketplace-remove"));
      await user.click(await screen.findByTestId(button));

      expect(remove.mock.calls).toEqual(removed ? [["acme"]] : []);
    },
  );

  it("keeps the add form open when the agent-server refuses the repository", async () => {
    const add = vi
      .spyOn(MarketplacesService, "add")
      .mockRejectedValue(
        new HttpError(409, "Conflict", {}, "Marketplace 'acme' already exists"),
      );
    const user = userEvent.setup();
    renderScreen();

    await user.click(await screen.findByTestId("marketplace-add-button"));
    await user.type(
      screen.getByTestId("add-marketplace-source-input"),
      "github:acme/extensions",
    );
    await user.click(screen.getByTestId("add-marketplace-submit"));

    await waitFor(() => expect(add).toHaveBeenCalledTimes(1));
    // Let the rejected request settle into the mutation's error state.
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(screen.getByTestId("add-marketplace-modal")).toBeVisible();
    expect(screen.getByTestId("add-marketplace-source-input")).toHaveValue(
      "github:acme/extensions",
    );
    expect(screen.getByTestId("add-marketplace-submit")).toBeEnabled();
  });

  it("cannot add a blank repository", async () => {
    const add = vi.spyOn(MarketplacesService, "add");
    const user = userEvent.setup();
    renderScreen();

    await user.click(await screen.findByTestId("marketplace-add-button"));
    await user.type(screen.getByTestId("add-marketplace-source-input"), "   ");

    expect(screen.getByTestId("add-marketplace-submit")).toBeDisabled();
    await user.type(
      screen.getByTestId("add-marketplace-source-input"),
      "{Enter}",
    );
    expect(add).not.toHaveBeenCalled();
  });
});

describe("MarketplaceScreen on an older agent-server", () => {
  beforeEach(setUpLocalBackend);

  it("does not blame the agent-server version for other errors", async () => {
    const list = vi
      .spyOn(MarketplacesService, "list")
      .mockRejectedValue(
        new HttpError(500, "Server Error", {}, "HTTP request failed (500)"),
      );
    renderScreen();

    expect(await screen.findByTestId("catalog-entry-mcp-github")).toBeVisible();
    await waitFor(() => expect(list).toHaveBeenCalled());
    // Let the rejected request settle into the query's error state.
    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(
      screen.queryByTestId("marketplace-needs-newer-server"),
    ).not.toBeInTheDocument();
  });

  it("keeps the bundled catalog and says why repositories cannot be added", async () => {
    renderScreen();

    expect(
      await screen.findByTestId("marketplace-needs-newer-server"),
    ).toBeVisible();
    expect(await screen.findByTestId("catalog-entry-mcp-github")).toBeVisible();
    expect(
      screen.queryByTestId("marketplace-add-button"),
    ).not.toBeInTheDocument();
  });
});
