import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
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
