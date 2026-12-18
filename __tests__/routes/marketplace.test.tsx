import { http, HttpResponse } from "msw";
import { server } from "#/mocks/node";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { HttpError } from "@openhands/typescript-client";
import { INTEGRATION_CATALOG } from "@openhands/extensions/integrations";
import MarketplaceScreen from "#/routes/marketplace";
import SettingsService from "#/api/settings-service/settings-service.api";
import McpService from "#/api/mcp-service/mcp-service.api";
import SkillsService from "#/api/skills-service";
import PluginsService from "#/api/plugins-service";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import MarketplacesService from "#/api/marketplaces-service";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { MOCK_DEFAULT_USER_SETTINGS } from "#/mocks/handlers";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  DISCOVERABLE_AUTOMATION_TEMPLATES,
  SETUP_REGISTRY,
} from "#/manifests/manifest-sources";
import { __resetHiddenMarketplaceSourcesForTests } from "#/components/features/marketplaces/use-hidden-marketplace-sources";
import type { MarketplaceCatalogEntry } from "@openhands/typescript-client";
import type {
  CombinedMarketplaceCatalog,
  MarketplaceSource,
} from "#/types/marketplaces";

import { mockMarketplaceFeature } from "../fixtures/marketplace-feature";

const navigateMock = vi.fn();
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

const DEFAULT = "openhands-extensions";
const linear = INTEGRATION_CATALOG.find((entry) => entry.id === "linear")!;
const withSetup = DISCOVERABLE_AUTOMATION_TEMPLATES.find((automation) =>
  SETUP_REGISTRY.findById(automation.id),
)!;

const withoutSetup = {
  id: "unregistered-automation",
  name: "Unregistered automation",
};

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
    error_count: 0,
    ...overrides,
  };
}

function catalogEntry(
  overrides: Partial<MarketplaceCatalogEntry> &
    Pick<MarketplaceCatalogEntry, "kind" | "name">,
): MarketplaceCatalogEntry {
  const marketplace = overrides.marketplace ?? "acme";
  return {
    id: `${overrides.kind}:${overrides.name}@${marketplace}`,
    marketplace,
    title: overrides.name,
    description: null,
    tags: [],
    version: null,
    runs_code: false,
    install_source: {
      source: "github:acme/extensions",
      ref: null,
      repo_path: `${overrides.kind}s/${overrides.name}`,
    },
    requires: [],
    manifest: null,
    install_state: overrides.kind === "automation" ? null : "not_installed",
    installed_from: null,
    ...overrides,
  };
}

const MARKETPLACES = [
  source({ name: DEFAULT, scope: "instance", trusted: true, is_default: true }),
  source({}),
  source({ name: "private", trusted: true, token_secret: "GH_TOKEN" }),
];

const CATALOG: CombinedMarketplaceCatalog = {
  marketplaces: MARKETPLACES,
  entries: [
    catalogEntry({
      kind: "mcp",
      name: "linear",
      marketplace: DEFAULT,
      install_source: null,
      manifest: { ...linear },
    }),
    catalogEntry({
      kind: "skill",
      name: "github",
      marketplace: DEFAULT,
      install_state: "installed",
    }),
    catalogEntry({
      kind: "plugin",
      name: "pr-review",
      marketplace: DEFAULT,
      runs_code: true,
    }),
    catalogEntry({
      kind: "app",
      name: "whiteboard",
      marketplace: DEFAULT,
      runs_code: true,
    }),
    catalogEntry({
      kind: "automation",
      name: withSetup.id,
      title: withSetup.name,
      marketplace: DEFAULT,
      runs_code: true,
    }),
    catalogEntry({
      kind: "automation",
      name: withoutSetup.id,
      title: withoutSetup.name,
      marketplace: DEFAULT,
      runs_code: true,
    }),
    catalogEntry({ kind: "skill", name: "lint", tags: ["quality"] }),
    catalogEntry({
      kind: "skill",
      name: "shared",
      install_state: "other_source",
      installed_from: "github:OpenHands/extensions",
    }),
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
    {
      marketplace: "acme",
      kind: "agent_profile",
      entry: "profiles/bad.json",
      message: "Invalid glob",
    },
  ],
};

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

async function pick(name: string) {
  const user = userEvent.setup();
  await user.click(
    await screen.findByTestId("marketplace-manage-sources-button"),
  );
  const modal = await screen.findByTestId("manage-sources-modal");
  await user.click(within(modal).getByTestId(`manage-source-browse-${name}`));
  return user;
}

async function openManageSources() {
  const user = userEvent.setup();
  await user.click(
    await screen.findByTestId("marketplace-manage-sources-button"),
  );
  const modal = await screen.findByTestId("manage-sources-modal");
  return { user, modal };
}

function withEntries(...entries: MarketplaceCatalogEntry[]) {
  vi.spyOn(MarketplacesService, "getCatalog").mockResolvedValue({
    ...CATALOG,
    entries: [...CATALOG.entries, ...entries],
  });
}

beforeEach(() => {
  vi.restoreAllMocks();
  mockMarketplaceFeature(true);
  navigateMock.mockReset();
  __resetActiveStoreForTests();
  __resetHiddenMarketplaceSourcesForTests();
  if (typeof window !== "undefined") {
    window.history.replaceState(null, "", "/marketplace");
  }
  setRegisteredBackends([localBackend]);
  setActiveSelection({ backendId: localBackend.id });
  vi.spyOn(SettingsService, "getSettings").mockResolvedValue(
    MOCK_DEFAULT_USER_SETTINGS,
  );
  vi.spyOn(SkillsService, "getSkillCatalog").mockResolvedValue([]);
  vi.spyOn(PluginsService, "getLocalPlugins").mockResolvedValue([]);
  vi.spyOn(CanvasExtensionsService, "listInstalled").mockResolvedValue([]);
  vi.spyOn(MarketplacesService, "list").mockResolvedValue(MARKETPLACES);
  vi.spyOn(MarketplacesService, "getCatalog").mockResolvedValue(CATALOG);
});

describe("MarketplaceScreen: catalog actions", () => {
  it("excludes only the built-in Custom automation from browsing, counts and search", async () => {
    const custom = {
      kind: "automation",
      name: "custom-automation",
      title: "Custom automation",
    } as const;
    vi.mocked(MarketplacesService.getCatalog).mockResolvedValue({
      ...CATALOG,
      entries: [
        catalogEntry({ ...custom, marketplace: DEFAULT }),
        catalogEntry({ ...custom, title: "Team workflow" }),
        catalogEntry({
          kind: "skill",
          name: custom.name,
          marketplace: DEFAULT,
          title: "Workflow helper",
        }),
      ],
    });
    renderScreen();
    expect(await screen.findByText("Team workflow")).toBeVisible();
    expect(screen.getByText("Workflow helper")).toBeVisible();
    expect(screen.getByTestId("marketplace-tab-all")).toHaveTextContent("(2)");
    expect(screen.getByTestId("marketplace-tab-automation")).toHaveTextContent(
      "(1)",
    );
    await userEvent.type(
      screen.getByTestId("skills-search-input"),
      "Custom automation",
    );
    expect(screen.queryByText("Custom automation")).toBeNull();
  });

  it("includes local discoveries without duplicating public or installed entries", async () => {
    vi.mocked(SkillsService.getSkillCatalog).mockResolvedValue([
      {
        name: "personal",
        type: "agentskills",
        origin: "user",
        source: "/private/.agents/skills/personal",
      },
      {
        name: "public-only",
        type: "agentskills",
        origin: "public",
        source: null,
      },
      { name: "github", type: "agentskills", origin: "user", source: null },
    ]);
    vi.mocked(PluginsService.getLocalPlugins).mockResolvedValue([
      { name: "helpers", description: "Local helpers", version: "1" },
    ]);
    vi.mocked(CanvasExtensionsService.listInstalled).mockResolvedValue([
      {
        name: "planner",
        enabled: true,
        version: "1",
        source: "/private/planner",
        install_path: "/private/planner",
        installed_at: "2026-01-01",
      },
    ]);

    renderScreen();

    for (const id of ["skill-personal", "plugin-helpers", "app-planner"]) {
      expect(
        await screen.findByTestId(`catalog-entry-action-${id}`),
      ).toHaveAccessibleName("MARKETPLACES$ACTION_MANAGE");
    }
    expect(screen.queryByTestId("catalog-entry-skill-public-only")).toBeNull();
    expect(screen.getAllByTestId("catalog-entry-skill-github")).toHaveLength(1);
    await userEvent.click(screen.getByTestId("catalog-entry-skill-personal"));
    expect(navigateMock).toHaveBeenCalledWith(
      "/marketplace/%40local/skills/personal",
    );
  });

  it("counts Local as a browsable source with visibility controls and no Git actions", async () => {
    vi.mocked(PluginsService.getLocalPlugins).mockResolvedValue([
      { name: "helpers", description: "Local helpers", version: "1" },
    ]);
    renderScreen();
    await screen.findByTestId("catalog-entry-plugin-helpers");
    const button = screen.getByTestId("marketplace-manage-sources-button");
    expect(button).toHaveTextContent(String(MARKETPLACES.length + 1));

    const { user, modal } = await openManageSources();
    await user.type(
      within(modal).getByTestId("manage-sources-search"),
      ".agents",
    );
    const row = within(modal).getByTestId("manage-source-row-@local");
    expect(within(modal).queryByTestId("manage-source-row-acme")).toBeNull();
    expect(
      within(row).queryByTestId(/manage-source-(trust|refresh|remove)-/),
    ).toBeNull();
    await user.click(
      within(
        within(row).getByTestId("manage-source-visibility-@local"),
      ).getByRole("switch"),
    );
    expect(screen.queryByTestId("catalog-entry-plugin-helpers")).toBeNull();
    await user.click(within(row).getByTestId("manage-source-browse-@local"));
    expect(screen.getByTestId("catalog-entry-plugin-helpers")).toBeVisible();
    expect(screen.queryByTestId("catalog-entry-skill-lint")).toBeNull();
  });

  it("shows every marketplace together, with their errors", async () => {
    renderScreen();

    const skill = await screen.findByTestId("catalog-entry-skill-lint");
    expect(skill).toBeVisible();
    expect(skill).not.toHaveTextContent("quality");
    expect(screen.getByTestId("catalog-entry-mcp-linear")).toBeVisible();
    expect(screen.getByTestId("catalog-entry-plugin-pr-review")).toBeVisible();
    const errors = screen.getByTestId("marketplace-catalog-errors");
    expect(errors).toHaveTextContent("broken.json (MARKETPLACES$KIND_MCP)");
    // A kind Canvas has no tab for is named as the server sent it.
    expect(errors).toHaveTextContent("profiles/bad.json (agent_profile)");
  });

  it.each([
    ["mcp-linear", "MARKETPLACES$ACTION_INSTALL"],
    ["plugin-pr-review", "MARKETPLACES$ACTION_INSTALL"],
    ["app-whiteboard", "MARKETPLACES$ACTION_INSTALL"],
    [`automation-${withSetup.id}`, "MARKETPLACES$ACTION_SET_UP"],
    ["skill-shared", "MARKETPLACES$ACTION_REPLACE"],
  ])(
    "the %s card opens its full page independently of %s",
    async (testId, label) => {
      const install = vi.spyOn(MarketplacesService, "installEntry");
      renderScreen();

      const card = await screen.findByTestId(`catalog-entry-action-${testId}`);
      expect(card).toHaveAccessibleName(
        label === "MARKETPLACES$ACTION_INSTALL"
          ? "MARKETPLACES$ACTION_INSTALL_NAMED"
          : label,
      );
      expect(card.textContent).toBe("");
      const listing = screen.getByTestId(`catalog-entry-${testId}`);
      expect(listing).not.toHaveTextContent(
        /MARKETPLACES\$(STATUS_INSTALLED|RUNS_CODE)/,
      );
      await userEvent.click(listing);
      expect(navigateMock).toHaveBeenCalledWith(
        screen
          .getByTestId(`catalog-entry-full-page-${testId}`)
          .getAttribute("href"),
      );
      expect(install).not.toHaveBeenCalled();
    },
  );

  it.each([
    ["skill-lint", "acme", "skill", "lint"],
    ["plugin-pr-review", DEFAULT, "plugin", "pr-review"],
    ["app-whiteboard", DEFAULT, "app", "whiteboard"],
  ])(
    "installs %s through the marketplace",
    async (testId, marketplace, kind, name) => {
      const install = vi
        .spyOn(MarketplacesService, "installEntry")
        .mockResolvedValue();
      renderScreen();
      const user = userEvent.setup();
      await user.click(
        await screen.findByTestId(`catalog-entry-action-${testId}`),
      );

      expect(install).toHaveBeenCalledWith(marketplace, {
        kind,
        name,
        force: false,
      });
    },
  );

  it("replaces a copy installed from another repository", async () => {
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockResolvedValue();
    renderScreen();
    await userEvent.click(
      await screen.findByTestId("catalog-entry-action-skill-shared"),
    );

    await userEvent.click(screen.getByTestId("cancel-button"));
    expect(install).not.toHaveBeenCalled();
    await userEvent.click(
      screen.getByTestId("catalog-entry-action-skill-shared"),
    );
    await userEvent.click(screen.getByTestId("confirm-button"));
    expect(install).toHaveBeenCalledWith("acme", {
      kind: "skill",
      name: "shared",
      force: true,
    });
  });

  it.each([
    ["plugin-hooky", "MARKETPLACES$TRUST_REQUIRED"],
    ["automation-nightly", "MARKETPLACES$TEMPLATE_FROM_ADDED_REPO"],
    ["skill-secret", "MARKETPLACES$TOKEN_INSTALL_UNSUPPORTED"],
  ])(
    "explains why %s cannot be installed and offers no action",
    async (testId, reason) => {
      const install = vi.spyOn(MarketplacesService, "installEntry");
      renderScreen();

      expect(
        await screen.findByTestId(`catalog-entry-blocked-${testId}`),
      ).toHaveTextContent(reason);
      expect(
        screen.getByTestId(`catalog-entry-action-${testId}`),
      ).toBeDisabled();
      expect(install).not.toHaveBeenCalled();
    },
  );

  it("installs once and re-enables the action when the install fails", async () => {
    let fail: (error: Error) => void = () => {};
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockImplementation(
        () =>
          new Promise((_resolve, reject) => {
            fail = reject;
          }),
      );
    renderScreen();
    const user = userEvent.setup();
    const action = await screen.findByTestId("catalog-entry-action-skill-lint");
    await user.click(action);
    await user.click(action);
    expect(action).toBeDisabled();
    fail(new HttpError(403, "Forbidden", {}, "not trusted"));

    await waitFor(() => expect(action).toBeEnabled());
    expect(install).toHaveBeenCalledTimes(1);
  });

  it("opens the MCP form, which installs through the marketplace", async () => {
    renderScreen();
    const user = userEvent.setup();
    await user.click(
      await screen.findByTestId("catalog-entry-action-mcp-linear"),
    );

    expect(await screen.findByTestId("mcp-install-modal")).toBeVisible();
  });

  it.each([
    ["skill", "github", "skills"],
    ["mcp", "linear", "mcp"],
    ["app", "whiteboard", "apps"],
  ])("manages an installed %s %s on its own page", async (kind, name, page) => {
    vi.spyOn(MarketplacesService, "getCatalog").mockResolvedValue({
      ...CATALOG,
      entries: CATALOG.entries.map((entry) =>
        entry.kind === kind && entry.name === name
          ? { ...entry, install_state: "installed" }
          : entry,
      ),
    });
    const install = vi.spyOn(MarketplacesService, "installEntry");
    renderScreen();
    const user = userEvent.setup();
    await user.click(
      await screen.findByTestId(`catalog-entry-action-${kind}-${name}`),
    );

    expect(navigateMock).toHaveBeenCalledWith(
      `/marketplace/${DEFAULT}/${page}/${name}`,
    );
    expect(install).not.toHaveBeenCalled();
  });

  it("opens the full page from the keyboard", async () => {
    renderScreen();
    (await screen.findByTestId("catalog-entry-skill-github")).focus();
    await userEvent.keyboard("{Enter}");
    expect(navigateMock).toHaveBeenCalledWith(
      `/marketplace/${DEFAULT}/skills/github`,
    );
  });

  // Even one that ships a setup form: the Templates launcher checks first.
  it.each([withSetup.id, withoutSetup.id])(
    "opens template %s on Templates",
    async (id) => {
      renderScreen();
      const user = userEvent.setup();
      await user.click(
        await screen.findByTestId(`catalog-entry-action-automation-${id}`),
      );

      expect(navigateMock.mock.calls).toEqual([
        [expect.stringMatching(/^\/automations\/templates\?q=/)],
      ]);
    },
  );

  const mcpOption = {
    provider: "mcp",
    transport: { kind: "shttp", url: "https://mcp.acme.test" },
    auth: { strategy: "none" },
  };

  it.each<[string, unknown, boolean]>([
    [
      "a valid MCP server",
      { id: "db", name: "DB", connectionOptions: [mcpOption] },
      true,
    ],
    [
      "an option without auth",
      {
        id: "db",
        name: "DB",
        connectionOptions: [{ ...mcpOption, auth: undefined }],
      },
      false,
    ],
    [
      "an auth without a strategy",
      { id: "db", name: "DB", connectionOptions: [{ ...mcpOption, auth: {} }] },
      false,
    ],
    ["no manifest", null, false],
    ["a string manifest", "db", false],
    [
      "connectionOptions that is not a list",
      { id: "db", name: "DB", connectionOptions: "x" },
      false,
    ],
    [
      "only non-MCP options",
      { id: "db", name: "DB", connectionOptions: [{ provider: "http" }] },
      false,
    ],
  ])(
    "lists an MCP server with %s only when it can be installed",
    async (_description, manifest, shown) => {
      // A malformed manifest from an added marketplace, whatever its type says.
      withEntries(
        catalogEntry({
          kind: "mcp",
          name: "db",
          manifest: manifest as MarketplaceCatalogEntry["manifest"],
        }),
      );
      renderScreen();

      expect(
        await screen.findByTestId("catalog-entry-skill-lint"),
      ).toBeVisible();
      expect(Boolean(screen.queryByTestId("catalog-entry-mcp-db"))).toBe(shown);
    },
  );

  it("says so when nothing matches the search", async () => {
    const user = userEvent.setup();
    renderScreen();

    await user.type(
      await screen.findByTestId("skills-search-input"),
      "no extension is called this",
    );

    expect(screen.getByTestId("marketplace-no-match")).toBeVisible();
    expect(
      screen.queryByTestId("catalog-entry-skill-lint"),
    ).not.toBeInTheDocument();
  });
});

/** In the catalog bundled with Canvas, not in the server catalog above. */
const BUNDLED_ONLY_ENTRY = "catalog-entry-mcp-github";

describe("MarketplaceScreen: loading", () => {
  it("shows the bundled catalog when /api/marketplaces answers 404", async () => {
    vi.spyOn(MarketplacesService, "list").mockRejectedValue(
      new HttpError(404, "Not Found", {}, "HTTP request failed (404)"),
    );
    vi.mocked(PluginsService.getLocalPlugins).mockResolvedValue([
      { name: "personal-tools", version: "1", description: "Personal tools" },
    ]);
    const catalog = vi.spyOn(MarketplacesService, "getCatalog");
    renderScreen();

    expect(await screen.findByTestId(BUNDLED_ONLY_ENTRY)).toBeVisible();
    expect(screen.queryByTestId("marketplace-add-button")).toBeNull();
    expect(catalog).not.toHaveBeenCalled();
    expect(
      await screen.findByTestId("catalog-entry-plugin-personal-tools"),
    ).toBeVisible();
  });

  it.each([
    new HttpError(409, "Conflict", {}, "Settings file is corrupted"),
    new HttpError(500, "Error", {}, "HTTP request failed (500)"),
    new Error("Failed to fetch"),
  ])(
    "says when the marketplaces cannot be listed ($message) and offers a retry",
    async (failure) => {
      const list = vi
        .spyOn(MarketplacesService, "list")
        .mockRejectedValueOnce(failure);
      const user = userEvent.setup();
      renderScreen();

      const error = await screen.findByTestId("marketplace-sources-load-error");
      expect(error).toHaveTextContent(failure.message);
      expect(screen.queryByTestId(BUNDLED_ONLY_ENTRY)).toBeNull();
      await user.click(within(error).getByRole("button"));

      expect(
        await screen.findByTestId("catalog-entry-skill-lint"),
      ).toBeVisible();
      expect(list).toHaveBeenCalledTimes(2);
    },
  );

  it("shows the bundled catalog on a Cloud backend", async () => {
    const cloud: Backend = {
      id: "cloud",
      name: "Cloud",
      host: "https://app.example.com",
      apiKey: "token",
      kind: "cloud",
    };
    mockMarketplaceFeature(false);
    server.use(
      http.get("*/api/v1/web-client/config", () =>
        HttpResponse.json({ feature_flags: { enable_marketplace: true } }),
      ),
    );
    setRegisteredBackends([cloud]);
    setActiveSelection({ backendId: cloud.id });
    const list = vi.spyOn(MarketplacesService, "list");
    renderScreen();

    expect(await screen.findByTestId(BUNDLED_ONLY_ENTRY)).toBeVisible();
    expect(screen.queryByTestId("marketplace-add-button")).toBeNull();
    expect(list).not.toHaveBeenCalled();
    expect(SkillsService.getSkillCatalog).not.toHaveBeenCalled();
    expect(PluginsService.getLocalPlugins).not.toHaveBeenCalled();
  });

  it("says when the catalog cannot be loaded and offers a retry", async () => {
    const getCatalog = vi
      .spyOn(MarketplacesService, "getCatalog")
      .mockRejectedValueOnce(new Error("clone timed out"));
    const user = userEvent.setup();
    renderScreen();

    const error = await screen.findByTestId("marketplace-catalog-load-error");
    expect(error).toHaveTextContent("clone timed out");
    expect(screen.queryByTestId("marketplace-no-match")).toBeNull();
    await user.click(within(error).getByRole("button"));

    expect(await screen.findByTestId("catalog-entry-skill-lint")).toBeVisible();
    expect(getCatalog).toHaveBeenCalledTimes(2);
  });
});

describe("MarketplaceScreen: managing marketplaces", () => {
  it("asks before trusting a marketplace", async () => {
    const update = vi
      .spyOn(MarketplacesService, "update")
      .mockResolvedValue(source({ trusted: true }));
    renderScreen();
    const { user, modal } = await openManageSources();

    await user.click(
      within(within(modal).getByTestId("manage-source-trust-acme")).getByRole(
        "switch",
      ),
    );
    expect(update).not.toHaveBeenCalled();
    await user.click(await screen.findByTestId("confirm-button"));

    expect(update).toHaveBeenCalledWith("acme", { trusted: true });
  });

  it("does not trust a marketplace when the confirmation is cancelled", async () => {
    const update = vi.spyOn(MarketplacesService, "update");
    renderScreen();
    const { user, modal } = await openManageSources();

    await user.click(
      within(within(modal).getByTestId("manage-source-trust-acme")).getByRole(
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
    const { user, modal } = await openManageSources();

    await user.click(
      within(
        within(modal).getByTestId("manage-source-trust-private"),
      ).getByRole("switch"),
    );

    expect(update).toHaveBeenCalledWith("private", { trusted: false });
    expect(screen.queryByTestId("confirm-button")).not.toBeInTheDocument();
  });

  it("does not let an instance marketplace be untrusted or removed", async () => {
    renderScreen();
    const { modal } = await openManageSources();

    expect(
      within(
        within(modal).getByTestId(`manage-source-trust-${DEFAULT}`),
      ).getByRole("switch"),
    ).toBeDisabled();
    const removeButton = within(modal).getByTestId(
      `manage-source-remove-${DEFAULT}`,
    );
    expect(removeButton).toBeDisabled();
    expect(removeButton).toHaveAttribute(
      "aria-label",
      "MARKETPLACES$REMOVE_DISABLED_DEFAULT",
    );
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
      const { user, modal } = await openManageSources();

      await user.click(within(modal).getByTestId("manage-source-remove-acme"));
      await user.click(await screen.findByTestId(button));

      expect(remove.mock.calls).toEqual(removed ? [["acme"]] : []);
    },
  );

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
      repo_path: null,
      trusted: false,
      token_secret: null,
    });
  });

  it("keeps the add form open when the agent-server refuses the repository", async () => {
    const add = vi
      .spyOn(MarketplacesService, "add")
      .mockRejectedValue(
        new HttpError(
          409,
          "Conflict",
          {},
          "Marketplace 'acme' already lists this repository",
        ),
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

describe("MarketplaceScreen: review follow-ups", () => {
  const deepwiki = INTEGRATION_CATALOG.find(
    (entry) => entry.id === "deepwiki",
  )!;

  it("installs an MCP server through its marketplace, not into settings", async () => {
    withEntries(
      catalogEntry({
        kind: "mcp",
        name: "deepwiki",
        install_source: null,
        manifest: { ...deepwiki },
      }),
    );
    vi.spyOn(McpService, "testServer").mockResolvedValue({
      ok: true,
      tools: [],
    });
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockResolvedValue();
    const createMcpServer = vi.spyOn(SettingsService, "createMcpServer");
    renderScreen();
    const user = userEvent.setup();
    await user.click(
      await screen.findByTestId("catalog-entry-action-mcp-deepwiki"),
    );
    await user.click(await screen.findByTestId("mcp-install-submit"));

    await waitFor(() =>
      expect(install).toHaveBeenCalledWith(
        "acme",
        expect.objectContaining({ kind: "mcp", name: "deepwiki" }),
      ),
    );
    expect(createMcpServer).not.toHaveBeenCalled();
  });

  it("keeps each entry busy until its own install settles", async () => {
    const settle: Array<() => void> = [];
    vi.spyOn(MarketplacesService, "installEntry").mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          settle.push(resolve);
        }),
    );
    renderScreen();
    const user = userEvent.setup();
    await user.click(
      await screen.findByTestId("catalog-entry-action-skill-lint"),
    );
    await user.click(
      screen.getByTestId("catalog-entry-action-plugin-pr-review"),
    );
    const lint = screen.getByTestId("catalog-entry-action-skill-lint");
    const prReview = screen.getByTestId(
      "catalog-entry-action-plugin-pr-review",
    );
    expect(lint).toBeDisabled();
    expect(prReview).toBeDisabled();

    act(() => settle[0]());

    await waitFor(() => expect(lint).toBeEnabled());
    expect(prReview).toBeDisabled();

    act(() => settle[1]());
    await waitFor(() => expect(prReview).toBeEnabled());
  });

  it("shows only the picked marketplace's entries and errors", async () => {
    renderScreen();
    expect(
      await screen.findByTestId("catalog-entry-skill-github"),
    ).toBeVisible();

    await pick("private");
    expect(
      await screen.findByTestId("catalog-entry-skill-secret"),
    ).toBeVisible();
    expect(
      screen.queryByTestId("catalog-entry-skill-github"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("marketplace-catalog-errors"),
    ).not.toBeInTheDocument();

    await pick("acme");
    expect(await screen.findByTestId("catalog-entry-skill-lint")).toBeVisible();
    expect(screen.getByTestId("marketplace-catalog-errors")).toBeVisible();
  });

  it("refreshes a marketplace from Manage Sources", async () => {
    const refresh = vi
      .spyOn(MarketplacesService, "refresh")
      .mockResolvedValue(source({}));
    renderScreen();
    const { user, modal } = await openManageSources();

    await user.click(within(modal).getByTestId("manage-source-refresh-acme"));

    expect(refresh).toHaveBeenCalledWith("acme");
  });

  it("clears the removed marketplace from the active selection", async () => {
    vi.spyOn(MarketplacesService, "remove").mockResolvedValue();
    renderScreen();
    await pick("acme");
    expect(screen.getByTestId("marketplace-clear-sources")).toBeVisible();

    const { user, modal } = await openManageSources();
    await user.click(within(modal).getByTestId("manage-source-remove-acme"));
    await user.click(await screen.findByTestId("confirm-button"));

    await waitFor(() =>
      expect(
        screen.queryByTestId("marketplace-clear-sources"),
      ).not.toBeInTheDocument(),
    );
  });

  it("closes the trust confirmation when trusting fails", async () => {
    vi.spyOn(MarketplacesService, "update").mockRejectedValue(
      new Error("denied"),
    );
    renderScreen();
    const { user, modal } = await openManageSources();

    await user.click(
      within(within(modal).getByTestId("manage-source-trust-acme")).getByRole(
        "switch",
      ),
    );
    await user.click(await screen.findByTestId("confirm-button"));

    await waitFor(() =>
      expect(screen.queryByTestId("confirm-button")).not.toBeInTheDocument(),
    );
  });

  it("selects a marketplace once it is added", async () => {
    vi.spyOn(MarketplacesService, "add").mockResolvedValue(
      source({ name: "tools" }),
    );
    const user = userEvent.setup();
    renderScreen();
    await user.click(await screen.findByTestId("marketplace-add-button"));
    await user.type(
      screen.getByTestId("add-marketplace-source-input"),
      "github:acme/tools",
    );
    vi.spyOn(MarketplacesService, "list").mockResolvedValue([
      ...MARKETPLACES,
      source({ name: "tools" }),
    ]);

    await user.click(screen.getByTestId("add-marketplace-submit"));

    await waitFor(() =>
      expect(
        screen.queryByTestId("add-marketplace-modal"),
      ).not.toBeInTheDocument(),
    );
    expect(screen.getByTestId("marketplace-clear-sources")).toBeVisible();
  });

  it("shows Group radio options only on the All tab, collapses groups, and hides/unhides sources", async () => {
    const user = userEvent.setup();
    renderScreen();
    expect(await screen.findByTestId("catalog-entry-skill-lint")).toBeVisible();

    expect(screen.getByTestId("marketplace-group-rail")).toBeVisible();
    await user.click(screen.getByTestId("marketplace-group-source"));
    expect(screen.getByTestId("marketplace-source-group-acme")).toBeVisible();
    expect(
      screen.getByTestId(`marketplace-source-group-${DEFAULT}`),
    ).toBeVisible();

    // Switching to a specific kind tab hides Group options and shows flat cards
    await user.click(screen.getByTestId("marketplace-tab-skill"));
    expect(
      screen.queryByTestId("marketplace-group-rail"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("marketplace-source-groups"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("catalog-entry-skill-lint")).toBeVisible();

    // Returning to All restores By Source grouping
    await user.click(screen.getByTestId("marketplace-tab-all"));
    expect(screen.getByTestId("marketplace-source-group-acme")).toBeVisible();

    // Collapse a source group
    await user.click(
      screen.getByTestId("marketplace-source-group-toggle-acme"),
    );
    expect(
      screen.queryByTestId("catalog-entry-skill-lint"),
    ).not.toBeInTheDocument();

    // Hide a source via the visibility toggle in Manage Sources, then unhide it
    const { modal } = await openManageSources();
    const visibilitySwitch = within(
      within(modal).getByTestId("manage-source-visibility-acme"),
    ).getByRole("switch");
    expect(visibilitySwitch).toHaveAttribute("aria-checked", "true");
    await user.click(visibilitySwitch);
    expect(visibilitySwitch).toHaveAttribute("aria-checked", "false");
    await user.click(within(modal).getByTestId("manage-sources-done"));

    expect(
      screen.queryByTestId("marketplace-source-group-acme"),
    ).not.toBeInTheDocument();

    const reopened = await openManageSources();
    await user.click(
      within(reopened.modal).getByTestId("manage-sources-unhide-all"),
    );
    await user.click(within(reopened.modal).getByTestId("manage-sources-done"));

    expect(screen.getByTestId("marketplace-source-group-acme")).toBeVisible();
  });

  it("shows installed status when hovering the check", async () => {
    const user = userEvent.setup();
    renderScreen();

    await user.hover(
      await screen.findByTestId("catalog-entry-action-skill-github"),
    );

    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "MARKETPLACES$STATUS_INSTALLED",
    );
  });

  it("supports direct card CTA install and full-page navigation", async () => {
    const install = vi
      .spyOn(MarketplacesService, "installEntry")
      .mockResolvedValue();
    const user = userEvent.setup();
    renderScreen();

    await user.click(
      await screen.findByTestId("catalog-entry-action-skill-lint"),
    );

    expect(install).toHaveBeenCalledWith("acme", {
      kind: "skill",
      name: "lint",
      force: false,
    });

    await user.click(screen.getByTestId("catalog-entry-full-page-skill-lint"));
    expect(navigateMock).toHaveBeenCalledWith(
      expect.stringMatching(/^\/marketplace\/acme\/skills\/lint/),
      { replace: false },
    );
  });

  it.each([
    [
      "trusted, from a repository link with a ref",
      "https://github.com/acme/tools/tree/v2",
      true,
      {
        source: "https://github.com/acme/tools",
        ref: "v2",
        repo_path: null,
        trusted: true,
      },
    ],
    [
      "in a folder, from a link into that folder",
      "https://github.com/acme/tools/tree/main/sub",
      false,
      {
        source: "https://github.com/acme/tools",
        ref: "main",
        repo_path: "sub",
        trusted: false,
      },
    ],
  ])("adds a marketplace %s", async (_label, typed, trust, expected) => {
    const add = vi
      .spyOn(MarketplacesService, "add")
      .mockResolvedValue(source({ name: "tools" }));
    const user = userEvent.setup();
    renderScreen();

    await user.click(await screen.findByTestId("marketplace-add-button"));
    await user.type(screen.getByTestId("add-marketplace-source-input"), typed);
    if (trust) {
      await user.click(
        within(screen.getByTestId("add-marketplace-modal")).getByRole("switch"),
      );
    }
    await user.click(screen.getByTestId("add-marketplace-submit"));

    expect(add).toHaveBeenCalledWith({
      name: undefined,
      token_secret: null,
      ...expected,
    });
  });

  it.each([
    ["the marketplaces", "list", "marketplace-sources-loading"],
    ["the catalog", "getCatalog", "marketplace-catalog-loading"],
  ] as const)(
    "shows a placeholder while %s load",
    async (_label, method, testId) => {
      vi.spyOn(MarketplacesService, method).mockReturnValue(
        new Promise<never>(() => {}),
      );
      renderScreen();

      expect(await screen.findByTestId(testId)).toBeVisible();
    },
  );
});
