import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import { http, HttpResponse } from "msw";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { BundledMarketplace } from "#/components/features/marketplaces/bundled-marketplace";
import { ServerMarketplace } from "#/components/features/marketplaces/server-marketplace";
import MarketplacesService from "#/api/marketplaces-service";
import SettingsService from "#/api/settings-service/settings-service.api";
import PluginsService from "#/api/plugins-service";
import PluginsManagementService, {
  type InstalledPluginInfo,
} from "#/api/plugins-management-service";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import type { InstalledCanvasExtensionInfo } from "#/types/canvas-extension";
import { buildDefaultMarketplaceCatalog } from "#/utils/default-marketplace-catalog";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { server } from "#/mocks/node";

const navigateMock = vi.fn();
const managed = {
  canManageApps: true,
  orgMcpSettingsUrl: null as string | null,
  selfHosted: false,
  unifiedAgentProfiles: true,
};

const templatesPage = { served: true };
vi.mock("#/manifests/automation-interface", async (importOriginal) => {
  const actual =
    await importOriginal<typeof import("#/manifests/automation-interface")>();
  return {
    ...actual,
    getTemplatesPageSpec: () =>
      templatesPage.served ? actual.getTemplatesPageSpec() : undefined,
  };
});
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
vi.mock("#/hooks/use-agent-profile-availability", () => ({
  useAgentProfileAvailability: () => managed.unifiedAgentProfiles,
}));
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

function renderScreen(screenContent = <BundledMarketplace />) {
  return render(screenContent, {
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

/** Opens an entry's details panel and runs its action there. */
async function runFromPanel(
  user: ReturnType<typeof userEvent.setup>,
  testId: string,
) {
  await user.click(await screen.findByTestId(`catalog-entry-action-${testId}`));
  const panel = await screen.findByTestId("marketplace-entry-panel");
  await user.click(within(panel).getByTestId("marketplace-entry-panel-action"));
}

async function closePanel(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByTestId("marketplace-entry-panel-close"));
}

const CARD_TEST_ID = /^catalog-entry-(mcp|skill|plugin|app|automation)-[^-]/;

function cardKinds() {
  return new Set(
    screen
      .queryAllByTestId(CARD_TEST_ID)
      .map((card) => card.dataset.testid?.split("-")[2]),
  );
}

async function search(text: string) {
  const user = userEvent.setup();
  const input = await screen.findByTestId("skills-search-input");
  await user.clear(input);
  await user.type(input, text);
  return user;
}

describe("BundledMarketplace", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    navigateMock.mockReset();
    managed.canManageApps = true;
    managed.orgMcpSettingsUrl = null;
    managed.selfHosted = false;
    managed.unifiedAgentProfiles = true;
    templatesPage.served = true;
    __resetActiveStoreForTests();
    setRegisteredBackends([localBackend]);
    setActiveSelection({ backendId: localBackend.id });
    vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
      MOCK_DEFAULT_USER_SETTINGS,
    );
    vi.spyOn(PluginsService, "getPluginsMarketplaceCatalog").mockResolvedValue({
      plugins: [
        {
          name: "pr-review",
          description: null,
          source: "github:OpenHands/extensions",
          ref: "main",
          repo_path: "plugins/pr-review",
          installed: false,
        },
      ],
      disabled: false,
    });
    vi.spyOn(
      PluginsManagementService,
      "listInstalledPlugins",
    ).mockResolvedValue([installedPlugin("release-notes")]);
    vi.spyOn(CanvasExtensionsService, "listInstalled").mockResolvedValue([]);
  });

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

  it.each(["bundled", "server"])(
    "lists a disabled local App outside the %s catalog and opens Apps to manage it",
    async (catalog) => {
      const customApp: InstalledCanvasExtensionInfo = {
        name: "status-app",
        version: "1.0.0",
        enabled: false,
        source: "github:example/status-app",
        installed_at: "2026-12-01T00:00:00Z",
        install_path: "/home/.openhands/apps/status-app",
      };
      vi.mocked(CanvasExtensionsService.listInstalled).mockResolvedValue([
        customApp,
        { ...customApp, name: "whiteboard" },
      ]);
      if (catalog === "server") {
        vi.spyOn(MarketplacesService, "getCatalog").mockResolvedValue({
          marketplaces: [],
          entries: buildDefaultMarketplaceCatalog()
            .filter((entry) => entry.kind === "app")
            .map((entry) => ({
              ...entry,
              manifest: null,
              install_state:
                entry.name === "whiteboard" ? "installed" : "not_installed",
            })),
          errors: [],
        });
        renderScreen(<ServerMarketplace marketplaces={[]} />);
      } else {
        renderScreen();
      }
      const user = userEvent.setup();

      expect(
        await screen.findByTestId("catalog-entry-app-status-app"),
      ).toBeVisible();
      await user.click(screen.getByTestId("marketplace-tab-app"));
      await user.click(screen.getByTestId("skill-facet-status-installed"));

      expect(
        screen.getByTestId("catalog-entry-installed-app-status-app"),
      ).toBeVisible();
      expect(
        screen.getAllByTestId("catalog-entry-installed-app-whiteboard"),
      ).toHaveLength(1);
      expect(
        screen.queryByTestId("catalog-entry-app-vscode"),
      ).not.toBeInTheDocument();
      await user.click(
        screen.getByTestId("catalog-entry-action-app-status-app"),
      );
      const panel = screen.getByTestId("marketplace-entry-panel");
      expect(
        within(panel).getByTestId("marketplace-panel-source"),
      ).toBeVisible();
      const action = within(panel).getByTestId(
        "marketplace-entry-panel-action",
      );
      expect(action).toHaveTextContent("MARKETPLACES$ACTION_MANAGE");
      await user.click(action);
      expect(navigateMock).toHaveBeenCalledWith("/apps");
    },
  );

  it("installs a plugin with the agent-server's coordinates", async () => {
    const install = vi
      .spyOn(PluginsManagementService, "installPlugin")
      .mockResolvedValue(installedPlugin("pr-review"));
    renderScreen();
    const user = await search("pr-review");

    await runFromPanel(user, "plugin-pr-review");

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
    await runFromPanel(user, "plugin-release-notes");

    expect(navigateMock).toHaveBeenCalledWith("/plugins");
  });

  it("installs an App from the extensions repository", async () => {
    const install = vi
      .spyOn(CanvasExtensionsService, "install")
      .mockResolvedValue({} as never);
    renderScreen();
    const user = await search("whiteboard");

    await runFromPanel(user, "app-whiteboard");

    expect(install).toHaveBeenCalledWith({
      source: "github:OpenHands/extensions",
      ref: null,
      repo_path: "apps/whiteboard",
    });
  });

  it("sends organization-managed MCP servers and Apps to their pages", async () => {
    managed.orgMcpSettingsUrl = "https://ohe.example/settings/mcp";
    managed.canManageApps = false;
    managed.unifiedAgentProfiles = false;
    const install = vi.spyOn(CanvasExtensionsService, "install");
    renderScreen();
    let user = await search("linear");
    await runFromPanel(user, "mcp-linear");
    await closePanel(user);
    user = await search("whiteboard");
    await runFromPanel(user, "app-whiteboard");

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

    await runFromPanel(user, "mcp-linear");

    expect(await screen.findByTestId("mcp-install-modal")).toBeVisible();
    expect(
      screen.queryByTestId("marketplace-entry-panel"),
    ).not.toBeInTheDocument();
  });

  it.each([
    [true, "/agents"],
    [false, "/skills?q=github"],
  ])(
    "with unified agent profiles %s, opens a skill at %s",
    async (unified, path) => {
      managed.unifiedAgentProfiles = unified;
      renderScreen();
      const user = await search("github");

      await runFromPanel(user, "skill-github");

      expect(navigateMock.mock.calls).toEqual([[path]]);
    },
  );

  it("opens every template on Templates, whose launcher runs its setup checks", async () => {
    renderScreen();
    let user = await search("GitHub code review");
    // It ships a setup form; Templates still opens first.
    await runFromPanel(user, "automation-github-pr-reviewer");
    await closePanel(user);
    user = await search("research");
    await runFromPanel(user, "automation-research-brief-writer");

    expect(navigateMock.mock.calls).toEqual([
      ["/automations/templates?q=GitHub+code+review"],
      [expect.stringMatching(/^\/automations\/templates\?q=/)],
    ]);
  });

  it("hides templates where the automation service serves no Templates page", async () => {
    templatesPage.served = false;
    renderScreen();

    expect(
      await screen.findByTestId("catalog-entry-skill-github"),
    ).toBeVisible();
    expect(cardKinds().has("automation")).toBe(false);
  });

  it("filters by kind tab and counts every entry under All", async () => {
    renderScreen();
    await screen.findByTestId("catalog-entry-skill-github");
    const total = screen.queryAllByTestId(CARD_TEST_ID).length;

    expect(screen.getByTestId("marketplace-tab-all")).toHaveTextContent(
      `(${total})`,
    );
    await userEvent.setup().click(screen.getByTestId("marketplace-tab-app"));

    expect(screen.getByTestId("marketplace-tab-app")).toHaveTextContent("(3)");
    expect(cardKinds()).toEqual(new Set(["app"]));
    expect(screen.queryAllByTestId(CARD_TEST_ID)).toHaveLength(3);
  });

  it("applies a facet and clears it without clearing the search", async () => {
    renderScreen();
    const user = await search("github");
    expect(
      await screen.findByTestId("catalog-entry-skill-github"),
    ).toBeVisible();

    await user.click(screen.getByTestId("skill-facet-content-runs_code"));
    expect(
      screen.queryByTestId("catalog-entry-skill-github"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("marketplace-clear-filters"));
    expect(screen.getByTestId("catalog-entry-skill-github")).toBeVisible();
    expect(screen.getByTestId("skills-search-input")).toHaveValue("github");
  });

  it.each([
    [
      "a flat MCP config",
      {
        agent_settings: {
          ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
          mcp_config: undefined,
        },
        mcp_config: {
          linear: { transport: "http", url: "https://mcp.linear.app/mcp" },
        },
      },
    ],
    [
      "the agent settings' MCP config",
      {
        mcp_config: undefined,
        agent_settings: {
          ...MOCK_DEFAULT_USER_SETTINGS.agent_settings,
          mcp_config: {
            mcpServers: { linear: { url: "https://mcp.linear.app/mcp" } },
          },
        },
      },
    ],
  ])(
    "marks an MCP server configured in %s as installed",
    async (_label, settings) => {
      vi.spyOn(SettingsService, "getSettings").mockResolvedValue({
        ...MOCK_DEFAULT_USER_SETTINGS,
        ...settings,
      } as never);
      renderScreen();
      const user = await search("linear");

      expect(
        await screen.findByTestId("catalog-entry-installed-mcp-linear"),
      ).toBeVisible();
      await runFromPanel(user, "mcp-linear");

      expect(navigateMock).toHaveBeenCalledWith("/agents");
      expect(screen.queryByTestId("mcp-install-modal")).not.toBeInTheDocument();
    },
  );

  it("marks an installed App and opens Apps to manage it", async () => {
    vi.spyOn(CanvasExtensionsService, "listInstalled").mockResolvedValue([
      { name: "whiteboard" },
    ] as never);
    const install = vi.spyOn(CanvasExtensionsService, "install");
    renderScreen();
    const user = await search("whiteboard");

    expect(
      await screen.findByTestId("catalog-entry-installed-app-whiteboard"),
    ).toBeVisible();
    await runFromPanel(user, "app-whiteboard");

    expect(navigateMock).toHaveBeenCalledWith("/apps");
    expect(install).not.toHaveBeenCalled();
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
          // A kind with no entries keeps its tab, disabled.
          expect(
            screen.getByTestId(`marketplace-tab-${kind}`).closest("button"),
          ).toHaveProperty("disabled", !shown.includes(kind));
        }
      });
    },
  );

  it("falls back to the catalog's coordinates for a plugin the server does not list", async () => {
    vi.spyOn(PluginsService, "getPluginsMarketplaceCatalog").mockResolvedValue({
      plugins: [],
      disabled: false,
    });
    const install = vi
      .spyOn(PluginsManagementService, "installPlugin")
      .mockResolvedValue(installedPlugin("pr-review"));
    renderScreen();
    const user = await search("pr-review");

    await runFromPanel(user, "plugin-pr-review");

    expect(install).toHaveBeenCalledWith({
      source: "github:OpenHands/extensions",
      ref: null,
      repo_path: "plugins/pr-review",
    });
  });

  it.each([
    [false, true],
    [true, false],
  ])(
    "with the public catalog disabled %s, offers plugins %s",
    async (disabled, shown) => {
      vi.spyOn(
        PluginsService,
        "getPluginsMarketplaceCatalog",
      ).mockResolvedValue({ plugins: [], disabled });
      renderScreen();

      expect(
        await screen.findByTestId("catalog-entry-skill-github"),
      ).toBeVisible();
      await waitFor(() => {
        expect(
          screen.getByTestId("marketplace-tab-plugin").closest("button"),
        ).toHaveProperty("disabled", !shown);
      });
      expect(
        Boolean(screen.queryByTestId("catalog-entry-plugin-pr-review")),
      ).toBe(shown);
    },
  );

  it("does not install a plugin before the agent-server's catalog answers", async () => {
    vi.spyOn(PluginsService, "getPluginsMarketplaceCatalog").mockReturnValue(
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
    await user.click(
      await screen.findByTestId("catalog-entry-action-plugin-pr-review"),
    );
    const action = within(
      await screen.findByTestId("marketplace-entry-panel"),
    ).getByTestId("marketplace-entry-panel-action");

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

  it("keeps each card busy until its own install settles", async () => {
    const settle: Array<() => void> = [];
    vi.spyOn(PluginsManagementService, "installPlugin").mockImplementation(
      ({ repo_path }) =>
        new Promise((resolve) => {
          settle.push(() =>
            resolve(installedPlugin(String(repo_path).replace("plugins/", ""))),
          );
        }),
    );
    renderScreen();
    const user = userEvent.setup();
    await user.click(await screen.findByTestId("marketplace-tab-plugin"));

    await runFromPanel(user, "plugin-pr-review");
    await closePanel(user);
    await runFromPanel(user, "plugin-qa-changes");
    const first = screen.getByTestId("catalog-entry-action-plugin-pr-review");
    const second = screen.getByTestId("catalog-entry-action-plugin-qa-changes");
    expect(first).toBeDisabled();
    expect(second).toBeDisabled();
    settle[0]();

    await waitFor(() => expect(first).toBeEnabled());
    expect(second).toBeDisabled();
    // The first install's success does not close the second entry's panel.
    expect(screen.getByTestId("marketplace-entry-panel")).toBeVisible();
    settle[1]();
    await waitFor(() => expect(second).toBeEnabled());
    await waitFor(() =>
      expect(
        screen.queryByTestId("marketplace-entry-panel"),
      ).not.toBeInTheDocument(),
    );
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
