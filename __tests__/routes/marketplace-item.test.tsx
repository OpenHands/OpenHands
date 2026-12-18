import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import MarketplaceItemScreen from "#/routes/marketplace-item";
import { INTEGRATION_CATALOG } from "@openhands/extensions/integrations";
import PluginsManagementService from "#/api/plugins-management-service";
import AgentProfilesService from "#/api/agent-profiles-service/agent-profiles-service.api";
import SkillsService from "#/api/skills-service";
import PluginsService from "#/api/plugins-service";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import McpService from "#/api/mcp-service/mcp-service.api";
import MarketplacesService from "#/api/marketplaces-service";
import SettingsService from "#/api/settings-service/settings-service.api";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  HttpError,
  type MarketplaceCatalogEntry,
} from "@openhands/typescript-client";
import type {
  CombinedMarketplaceCatalog,
  MarketplaceSource,
} from "#/types/marketplaces";

import { mockMarketplaceFeature } from "../fixtures/marketplace-feature";

const navigateMock = vi.fn();
let mockCurrentSearch = "";

vi.mock("#/context/navigation-context", () => ({
  useNavigation: () => ({
    navigate: navigateMock,
    currentPath: "/marketplace/openhands-extensions/apps/kanban-manager",
    currentSearch: mockCurrentSearch,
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

const SOURCES: MarketplaceSource[] = [
  {
    name: "openhands-extensions",
    source: "/Users/dev/node_modules/@openhands/extensions",
    ref: "main",
    repo_path: null,
    scope: "instance",
    trusted: true,
    auto_load: false,
    token_secret: null,
    is_default: true,
    resolved_ref: "9a0e51d1234567890",
    last_refreshed_at: null,
    error_count: 0,
  },
];

const KANBAN_ENTRY: MarketplaceCatalogEntry = {
  id: "app:kanban-manager@openhands-extensions",
  kind: "app",
  name: "kanban-manager",
  marketplace: "openhands-extensions",
  title: "Kanban Manager",
  description: "Visual Kanban board synced with agent tasks.",
  tags: ["beta", "board"],
  version: "0.2.0",
  runs_code: true,
  install_source: {
    source: "/Users/dev/node_modules/@openhands/extensions",
    ref: "main",
    repo_path:
      "/Users/dev/node_modules/@openhands/extensions/apps/kanban-manager",
  },
  requires: ["github"],
  manifest: {
    id: "kanban-manager",
    name: "Kanban Manager",
    beta: true,
  },
  install_state: "not_installed",
  installed_from: null,
};

const CATALOG: CombinedMarketplaceCatalog = {
  marketplaces: SOURCES,
  entries: [KANBAN_ENTRY],
  errors: [],
};

function renderItemRoute(url: string) {
  const [, qs = ""] = url.split("?");
  mockCurrentSearch = qs ? `?${qs}` : "";
  return render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <ActiveBackendProvider>
        <MemoryRouter initialEntries={[url]}>
          <Routes>
            <Route
              path="/marketplace/:source/:kind/:name"
              element={<MarketplaceItemScreen />}
            />
          </Routes>
        </MemoryRouter>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.restoreAllMocks();
  mockMarketplaceFeature(true);
  navigateMock.mockReset();
  mockCurrentSearch = "";
  __resetActiveStoreForTests();
  setRegisteredBackends([localBackend]);
  setActiveSelection({ backendId: localBackend.id });
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
    MOCK_DEFAULT_USER_SETTINGS,
  );
  vi.spyOn(SkillsService, "getSkillCatalog").mockResolvedValue([]);
  vi.spyOn(PluginsService, "getLocalPlugins").mockResolvedValue([]);
  vi.spyOn(CanvasExtensionsService, "listInstalled").mockResolvedValue([]);
  vi.spyOn(MarketplacesService, "list").mockResolvedValue(SOURCES);
  vi.spyOn(MarketplacesService, "getCatalog").mockResolvedValue(CATALOG);
});

describe("MarketplaceItemScreen (/marketplace/:source/:kind/:name)", () => {
  it("opens a local skill directly without Git metadata or a host path", async () => {
    vi.mocked(SkillsService.getSkillCatalog).mockResolvedValue([
      {
        name: "personal",
        type: "agentskills",
        origin: "user",
        source: "/private/.agents/skills/personal",
      },
    ]);
    renderItemRoute("/marketplace/@local/skills/personal");

    const page = await screen.findByTestId("marketplace-item-page");
    expect(page).toHaveTextContent("personal");
    expect(screen.queryByTestId("marketplace-item-uninstall")).toBeNull();
    expect(page).not.toHaveTextContent("/private");
    expect(screen.queryByTestId("marketplace-item-github-link")).toBeNull();
    expect(screen.getByTestId("marketplace-item-source")).not.toHaveTextContent(
      "main",
    );
  });

  it("shows only OpenHands profiles with the installed skill enabled", async () => {
    const summary = {
      id: "p1",
      name: "reviewer",
      revision: 1,
      llm_profile_ref: "default",
      agent_kind: "openhands" as const,
      mcp_server_refs: null,
    };
    vi.spyOn(AgentProfilesService, "listProfiles").mockResolvedValue({
      active_agent_profile_id: null,
      profiles: [
        summary,
        { ...summary, id: "p2", name: "writer" },
        { ...summary, id: "p3", name: "external", agent_kind: "acp" },
      ],
    });
    const details = vi
      .spyOn(AgentProfilesService, "getProfile")
      .mockImplementation(async (name) => ({
        name,
        profile: {
          ...summary,
          name,
          agent: "CodeActAgent",
          tools: null,
          tool_concurrency_limit: 1,
          condenser: null,
          system_message_suffix: null,
          verification: {
            critic_enabled: false,
            critic_mode: "off",
            enable_iterative_refinement: false,
            critic_threshold: 0.5,
            max_refinement_iterations: 3,
            critic_server_url: null,
            critic_model_name: null,
          },
          public_skills: [],
          disabled_skills: name === "writer" ? ["personal"] : [],
        },
      }));
    vi.mocked(SkillsService.getSkillCatalog).mockResolvedValue([
      {
        name: "personal",
        type: "agentskills",
        origin: "user",
        source: "/private/.agents/skills/personal",
      },
    ]);
    renderItemRoute("/marketplace/@local/skills/personal");
    const user = userEvent.setup();
    await user.click(await screen.findByTestId("marketplace-item-tab-usage"));
    expect(await screen.findByText("reviewer")).toBeVisible();
    expect(screen.queryByText("writer")).toBeNull();
    expect(details).toHaveBeenCalledTimes(2);
  });

  it("requires approval before enabling an app and can disable it again", async () => {
    const app = {
      name: KANBAN_ENTRY.name,
      enabled: false,
      version: "1",
      source: "local",
      installed_at: "",
      install_path: "",
    };
    vi.mocked(CanvasExtensionsService.listInstalled).mockImplementation(
      async () => [{ ...app }],
    );
    const update = vi
      .spyOn(CanvasExtensionsService, "setEnabled")
      .mockImplementation(async (_, enabled) => {
        app.enabled = enabled;
        return { ...app };
      });
    vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
      ...CATALOG,
      entries: [{ ...KANBAN_ENTRY, install_state: "installed" }],
    });
    const user = userEvent.setup();
    renderItemRoute("/marketplace/openhands-extensions/apps/kanban-manager");
    await user.click(
      await screen.findByRole("button", { name: "COMMON$ENABLE" }),
    );
    expect(update).not.toHaveBeenCalled();
    await user.click(screen.getByTestId("confirm-button"));
    await user.click(
      await screen.findByRole("button", { name: "COMMON$DISABLE" }),
    );
    await screen.findByRole("button", { name: "COMMON$ENABLE" });
    expect(update.mock.calls.map(([name, enabled]) => [name, enabled])).toEqual(
      [
        [app.name, true],
        [app.name, false],
      ],
    );
  });

  it("confirms uninstall and refreshes the installed app state", async () => {
    vi.mocked(MarketplacesService.getCatalog).mockResolvedValueOnce({
      ...CATALOG,
      entries: [{ ...KANBAN_ENTRY, install_state: "installed" }],
    });
    const remove = vi
      .spyOn(CanvasExtensionsService, "uninstall")
      .mockResolvedValue({ message: "ok" });
    const user = userEvent.setup();
    renderItemRoute("/marketplace/openhands-extensions/apps/kanban-manager");
    await user.click(await screen.findByTestId("marketplace-item-uninstall"));
    expect(remove).not.toHaveBeenCalled();
    await user.click(screen.getByTestId("confirm-button"));
    expect(remove).toHaveBeenCalledWith("kanban-manager");
    await waitFor(() =>
      expect(
        screen.getByTestId("marketplace-item-primary-action"),
      ).toHaveTextContent("MARKETPLACES$ACTION_INSTALL"),
    );
  });

  it.each(["skill", "plugin"] as const)(
    "uninstalls a managed %s by its catalog name",
    async (kind) => {
      const remove =
        kind === "skill"
          ? vi
              .spyOn(SkillsService, "uninstallSkill")
              .mockResolvedValue({ message: "ok" })
          : vi
              .spyOn(PluginsManagementService, "uninstallPlugin")
              .mockResolvedValue({ message: "ok" });
      const entry = {
        ...KANBAN_ENTRY,
        kind,
        name: "review",
        title: "Review",
        install_state: "installed" as const,
      };
      vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
        ...CATALOG,
        entries: [entry],
      });
      renderItemRoute(`/marketplace/openhands-extensions/${kind}s/review`);
      const user = userEvent.setup();
      await user.click(await screen.findByTestId("marketplace-item-uninstall"));
      await user.click(screen.getByTestId("confirm-button"));
      expect(remove).toHaveBeenCalledWith("review");
    },
  );

  function renderInstalledLinear() {
    const summary = {
      id: null,
      agent_kind: "openhands" as const,
      revision: null,
      llm_profile_ref: null,
    };
    vi.spyOn(AgentProfilesService, "listProfiles").mockResolvedValue({
      active_agent_profile_id: null,
      profiles: [
        { ...summary, name: "all-servers", mcp_server_refs: null },
        { ...summary, name: "default", mcp_server_refs: null },
        { ...summary, name: "team", mcp_server_refs: ["team-linear"] },
        { ...summary, name: "private", mcp_server_refs: ["personal-linear"] },
        { ...summary, name: "offline", mcp_server_refs: [] },
      ],
    });
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      ...MOCK_DEFAULT_USER_SETTINGS,
      agent_settings: {
        mcp_config: {
          "personal-linear": {
            transport: "http",
            url: "https://mcp.linear.app/mcp",
            enabled: false,
          },
          unrelated: { transport: "http", url: "https://example.com/mcp" },
          "team-linear": {
            transport: "http",
            url: "https://mcp.linear.app/mcp",
          },
        },
      },
    });
    vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
      ...CATALOG,
      entries: [
        {
          ...KANBAN_ENTRY,
          kind: "mcp",
          name: "linear",
          title: "Linear",
          manifest: {
            ...INTEGRATION_CATALOG.find((item) => item.id === "linear"),
          },
          install_state: "installed",
        },
      ],
    });
    renderItemRoute("/marketplace/openhands-extensions/mcp/linear");
  }

  it("groups installations by settings key with their own profile assignments", async () => {
    renderInstalledLinear();
    const user = userEvent.setup();
    const team = await screen.findByRole("row", { name: /team-linear/ });
    const personal = screen.getByRole("row", { name: /personal-linear/ });
    expect(await within(team).findByText("team")).toBeVisible();
    expect(team).toHaveTextContent("all-servers");
    expect(team).toHaveTextContent("default");
    expect(team).not.toHaveTextContent("private");
    expect(personal).toHaveTextContent("private");
    expect(personal).toHaveTextContent("all-servers");
    expect(personal).not.toHaveTextContent("default");
    expect(screen.queryByText("offline")).toBeNull();
    expect(screen.queryByText("unrelated")).toBeNull();
    await user.click(
      within(personal).getByRole("button", { name: "BUTTON$EDIT" }),
    );
    expect(await screen.findByTestId("mcp-custom-editor")).toBeVisible();
  });

  it("keeps documentation accessible from Files and offers another MCP installation", async () => {
    renderInstalledLinear();
    const user = userEvent.setup();
    await user.click(await screen.findByTestId("marketplace-item-tab-files"));
    expect(
      screen.getByRole("link", { name: "MARKETPLACES$EXTERNAL_DOCS" }),
    ).toHaveAttribute("href", "https://linear.app/docs/mcp");
    await user.click(
      screen.getByRole("button", { name: "MARKETPLACES$INSTALL_ANOTHER" }),
    );
    expect(await screen.findByTestId("mcp-install-modal")).toBeVisible();
  });

  it.each(["deepwiki_2", "Work-Wiki__2"])(
    "installs another MCP server as %s",
    async (key) => {
      const server = { transport: "http", url: "https://mcp.deepwiki.com/mcp" };
      vi.mocked(SettingsService.getSettings).mockResolvedValue({
        ...MOCK_DEFAULT_USER_SETTINGS,
        agent_settings: {
          mcp_config: { deepwiki: server, deepwiki_1: server },
        },
      });
      vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
        ...CATALOG,
        entries: [
          {
            ...KANBAN_ENTRY,
            kind: "mcp",
            name: "deepwiki",
            title: "DeepWiki",
            install_state: "installed",
            manifest: {
              ...INTEGRATION_CATALOG.find((item) => item.id === "deepwiki"),
            },
          },
        ],
      });
      vi.spyOn(AgentProfilesService, "listProfiles").mockResolvedValue({
        profiles: [],
        active_agent_profile_id: null,
      });
      vi.spyOn(McpService, "testServer").mockResolvedValue({
        ok: true,
        tools: [],
      });
      const install = vi
        .spyOn(MarketplacesService, "installEntry")
        .mockResolvedValue();
      renderItemRoute("/marketplace/openhands-extensions/mcp/deepwiki");
      const user = userEvent.setup();
      await user.click(
        await screen.findByRole("button", {
          name: "MARKETPLACES$INSTALL_ANOTHER",
        }),
      );
      const input = await screen.findByTestId("mcp-install-name");
      expect(input).toHaveValue("deepwiki_2");
      if (key === "Work-Wiki__2") {
        await user.clear(input);
        await user.type(input, "deepwiki");
        expect(screen.getByTestId("mcp-install-submit")).toBeDisabled();
        await user.clear(input);
        await user.type(input, key);
      }
      await user.click(await screen.findByTestId("mcp-install-submit"));
      await waitFor(() =>
        expect(install).toHaveBeenCalledWith(
          "openhands-extensions",
          expect.objectContaining({
            kind: "mcp",
            name: "deepwiki",
            settings_key: key,
          }),
        ),
      );
    },
  );

  it("uninstalls only the chosen MCP settings key", async () => {
    const remove = vi
      .spyOn(SettingsService, "deleteMcpServer")
      .mockResolvedValue(true);
    renderInstalledLinear();
    const user = userEvent.setup();
    const team = await screen.findByRole("row", { name: /team-linear/ });
    await within(team).findByText("team");
    await user.click(
      within(team).getByRole("button", { name: "SETTINGS$PLUGINS_UNINSTALL" }),
    );
    const dialog = within(screen.getByTestId("confirmation-modal"));
    expect(dialog.getByText("team")).toBeVisible();
    expect(dialog.queryByText("private")).toBeNull();
    await user.click(dialog.getByTestId("confirm-button"));
    expect(remove).toHaveBeenCalledExactlyOnceWith("team-linear");
  });

  it("identifies the other source before replacing a managed copy", async () => {
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockResolvedValue();
    vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
      ...CATALOG,
      entries: [
        {
          ...KANBAN_ENTRY,
          install_state: "other_source",
          installed_from: "github:team/tools",
        },
      ],
    });
    renderItemRoute("/marketplace/openhands-extensions/apps/kanban-manager");
    expect(
      await screen.findByTestId("marketplace-item-other-source"),
    ).toBeVisible();
    await userEvent.click(
      screen.getByTestId("marketplace-item-primary-action"),
    );
    expect(install).not.toHaveBeenCalled();
    await userEvent.click(screen.getByTestId("confirm-button"));
    expect(install).toHaveBeenCalledWith(
      "openhands-extensions",
      expect.objectContaining({ force: true }),
    );
  });

  it("does not expose the legacy custom template through a Marketplace detail link", async () => {
    vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
      ...CATALOG,
      entries: [
        {
          ...KANBAN_ENTRY,
          kind: "automation",
          name: "custom-automation",
          title: "Custom automation",
          install_state: null,
        },
      ],
    });
    renderItemRoute(
      "/marketplace/openhands-extensions/automations/custom-automation",
    );
    expect(
      await screen.findByTestId("marketplace-item-not-found"),
    ).toBeVisible();
  });

  it("opens the selected template from the full page", async () => {
    vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
      ...CATALOG,
      entries: [
        {
          ...KANBAN_ENTRY,
          kind: "automation",
          name: "review",
          title: "Review",
          install_state: null,
        },
      ],
    });
    renderItemRoute("/marketplace/openhands-extensions/automations/review");
    await userEvent.click(
      await screen.findByTestId("marketplace-item-primary-action"),
    );
    expect(navigateMock).toHaveBeenCalledWith(
      expect.stringMatching(/^\/automations\/templates\?q=Review/),
    );
  });

  it("renders the unified full-page layout without leaking host filesystem paths", async () => {
    renderItemRoute(
      "/marketplace/openhands-extensions/apps/kanban-manager?from=kind%3Dapp%26group%3Dsource",
    );

    const page = await screen.findByTestId("marketplace-item-page");
    expect(page).toHaveTextContent("Kanban Manager");
    expect(page).not.toHaveTextContent("/Users/dev/node_modules");

    expect(within(page).getByText(KANBAN_ENTRY.description!)).toBeVisible();
    expect(within(page).getByText("v0.2.0")).toBeVisible();
    expect(screen.getByTestId("marketplace-item-panel-files")).toBeVisible();

    const tags = screen.getByTestId("marketplace-item-tags-rail");
    expect(within(tags).getByText("beta")).toBeVisible();
    expect(within(tags).getByText("board")).toBeVisible();
    expect(tags).not.toHaveTextContent(/requires|requirements|github/i);

    const sourceCard = screen.getByTestId("marketplace-item-source");
    expect(sourceCard).toHaveTextContent("OpenHands/extensions");
    expect(sourceCard).toHaveTextContent("apps/kanban-manager");
    expect(sourceCard).toHaveTextContent("9a0e51d");

    const user = userEvent.setup();
    // The server serves the installed package, so its real files are shown.
    expect(
      await screen.findByTestId("marketplace-file-viewer-name"),
    ).toHaveTextContent("canvas-extension.json");
    const script = screen.getByRole("button", { name: "src/manager.js" });
    expect(
      screen.queryByTestId("marketplace-file-tree-catalog-metadata.json"),
    ).toBeNull();
    expect(
      screen.getByTestId("marketplace-file-viewer-content"),
    ).toHaveTextContent('"kanban-manager"');
    await user.click(script);
    expect(
      screen.getByTestId("marketplace-file-viewer-name"),
    ).toHaveTextContent(/^src\/manager\.js\s*\d+ KB$/);

    await user.click(screen.getByTestId("marketplace-item-tab-security"));
    expect(screen.getByTestId("marketplace-item-panel-security")).toBeVisible();

    expect(screen.queryByTestId("marketplace-item-tab-usage")).toBeNull();

    // Back button preserves catalog query params
    await user.click(screen.getByTestId("marketplace-item-back"));
    expect(navigateMock).toHaveBeenCalledWith(
      "/marketplace?kind=app&group=source",
      { replace: false },
    );
  });

  it.each([true, false])(
    "shows execution guidance once for runs_code=%s",
    async (runsCode) => {
      vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
        ...CATALOG,
        entries: [{ ...KANBAN_ENTRY, runs_code: runsCode }],
      });
      renderItemRoute(
        "/marketplace/openhands-extensions/apps/kanban-manager?tab=security",
      );

      const panel = within(
        await screen.findByTestId("marketplace-item-panel-security"),
      );
      expect(
        panel.getByText(
          runsCode
            ? "MARKETPLACES$RUNS_CODE_HELP"
            : "MARKETPLACES$STATIC_EXECUTION_HELP",
        ),
      ).toBeVisible();
    },
  );

  it("opens directly to the Files tab when requested in the URL and installs from hero CTA", async () => {
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockResolvedValue();
    renderItemRoute(
      "/marketplace/openhands-extensions/apps/kanban-manager?tab=files&file=README.md",
    );

    expect(
      await screen.findByTestId("marketplace-item-panel-files"),
    ).toBeVisible();
    expect(
      await screen.findByTestId("marketplace-file-viewer-name"),
    ).toHaveTextContent("README.md");

    const user = userEvent.setup();
    await user.click(screen.getByTestId("marketplace-item-primary-action"));
    expect(install).toHaveBeenCalledWith("openhands-extensions", {
      kind: "app",
      name: "kanban-manager",
      force: false,
    });

    // Clicking "Browse all from source" navigates to filtered catalog
    const sourceCard = screen.getByTestId("marketplace-item-source");
    await user.click(
      within(sourceCard).getByTestId("marketplace-item-browse-source"),
    );
    expect(navigateMock).toHaveBeenCalledWith(
      "/marketplace?source=openhands-extensions",
      { replace: false },
    );
  });

  it("shows a clean not-found state when an item does not exist", async () => {
    renderItemRoute("/marketplace/openhands-extensions/apps/does-not-exist");

    expect(
      await screen.findByTestId("marketplace-item-not-found"),
    ).toBeVisible();
  });
});

describe("MarketplaceItemScreen: bundled catalog", () => {
  const PLUGIN_PATH = "/marketplace/openhands-extensions/plugins/pr-review";

  beforeEach(() => {
    vi.spyOn(MarketplacesService, "list").mockRejectedValue(
      new HttpError(404, "Not Found", {}, "HTTP request failed (404)"),
    );
  });

  it("shows the bundled source's trust like its catalog card does", async () => {
    vi.spyOn(PluginsService, "getPluginsMarketplaceCatalog").mockResolvedValue({
      plugins: [],
      disabled: false,
    });
    renderItemRoute(PLUGIN_PATH);

    const source = await screen.findByTestId("marketplace-item-source");
    expect(
      within(source).getByText("MARKETPLACES$TRUSTED_BADGE"),
    ).toBeVisible();
  });

  it("does not open an entry the bundled catalog hides on this backend", async () => {
    vi.spyOn(PluginsService, "getPluginsMarketplaceCatalog").mockResolvedValue({
      plugins: [],
      disabled: true,
    });
    renderItemRoute(PLUGIN_PATH);

    expect(
      await screen.findByTestId("marketplace-item-not-found"),
    ).toBeVisible();
  });
});
