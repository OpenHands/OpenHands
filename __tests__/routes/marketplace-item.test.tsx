import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router";
import { beforeEach, describe, expect, it, vi } from "vitest";
import MarketplaceItemScreen from "#/routes/marketplace-item";
import SkillsService from "#/api/skills-service";
import PluginsService from "#/api/plugins-service";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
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
import type { MarketplaceCatalogEntry } from "@openhands/typescript-client";
import type {
  CombinedMarketplaceCatalog,
  MarketplaceSource,
} from "#/types/marketplaces";

vi.mock("#/hooks/query/use-marketplace-enabled", () => ({
  useMarketplaceEnabled: () => ({ isEnabled: true, isLoading: false }),
}));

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
    expect(page).not.toHaveTextContent("/private");
    expect(screen.queryByTestId("marketplace-item-github-link")).toBeNull();
    expect(screen.getByTestId("marketplace-item-source")).not.toHaveTextContent(
      "main",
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
    expect(screen.queryByTestId("marketplace-item-tab-overview")).toBeNull();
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
    expect(
      screen.getByTestId("marketplace-file-tree-src/manager.js"),
    ).toBeVisible();
    expect(
      screen.queryByTestId("marketplace-file-tree-catalog-metadata.json"),
    ).toBeNull();
    expect(
      screen.getByTestId("marketplace-file-viewer-content"),
    ).toHaveTextContent('"kanban-manager"');

    await user.click(screen.getByTestId("marketplace-item-tab-security"));
    expect(screen.getByTestId("marketplace-item-panel-security")).toBeVisible();

    await user.click(screen.getByTestId("marketplace-item-tab-usage"));
    expect(screen.getByTestId("marketplace-item-panel-usage")).toBeVisible();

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
