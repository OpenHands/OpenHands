import type { ReactNode } from "react";
import { render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { http, HttpResponse } from "msw";
import { server } from "#/mocks/node";
import { MemoryRouter } from "react-router";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ExtensionsMobileHub } from "#/components/features/skills/extensions-mobile-hub";

const marketplace = vi.hoisted(() => ({ isEnabled: true }));

vi.mock("#/hooks/query/use-marketplace-enabled", () => ({
  useMarketplaceEnabled: () => ({
    isEnabled: marketplace.isEnabled,
    isLoading: false,
  }),
}));

const cloudBackend: Backend = {
  id: "cloud-1",
  name: "OpenHands Cloud",
  host: "https://app.all-hands.dev",
  apiKey: "token",
  kind: "cloud",
};

function renderMobileHub(ui: ReactNode) {
  return render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <ActiveBackendProvider>
        <MemoryRouter>{ui}</MemoryRouter>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

describe("ExtensionsMobileHub", () => {
  beforeEach(() => {
    marketplace.isEnabled = true;
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  afterEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  it.each([
    [true, "shows"],
    [false, "hides"],
  ])("with the Marketplace on=%s, %s its item", (isEnabled) => {
    marketplace.isEnabled = isEnabled;

    renderMobileHub(<ExtensionsMobileHub />);

    const hub = screen.getByTestId("extensions-mobile-hub");
    expect(
      within(hub).queryByTestId("sidebar-extensions-/marketplace") !== null,
    ).toBe(isEnabled);
  });

  it("renders the Plugins item as an enabled link", () => {
    renderMobileHub(<ExtensionsMobileHub />);

    const hub = screen.getByTestId("extensions-mobile-hub");
    const pluginsItem = within(hub).getByTestId("sidebar-extensions-/plugins");
    expect(pluginsItem).not.toHaveAttribute("aria-disabled");
  });

  it("links Apps to its management page", () => {
    renderMobileHub(<ExtensionsMobileHub />);

    const hub = screen.getByTestId("extensions-mobile-hub");
    expect(within(hub).getByTestId("sidebar-extensions-/apps")).toHaveAttribute(
      "href",
      "/apps",
    );
  });

  it("keeps Cloud MCP and Skills links on self-hosted instances when unified Agent Profiles are off", async () => {
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    server.use(
      http.get("*/api/v1/web-client/config", () =>
        HttpResponse.json({
          providers_configured: [],
          feature_flags: {
            deployment_mode: "self_hosted",
            enable_agent_profiles_page: false,
          },
        }),
      ),
    );
    renderMobileHub(<ExtensionsMobileHub />);
    const hub = screen.getByTestId("extensions-mobile-hub");
    await waitFor(() =>
      expect(
        within(hub).getByTestId("sidebar-extensions-/mcp"),
      ).toHaveAttribute("href", "/mcp"),
    );
    expect(
      within(hub).getByTestId("sidebar-extensions-/skills"),
    ).toHaveAttribute("href", "https://app.all-hands.dev/settings/skills");
  });

  describe("cloud backend", () => {
    it("hides old MCP and Skills once unified Agent Profiles are on", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      server.use(
        http.get("*/api/v1/web-client/config", () =>
          HttpResponse.json({
            providers_configured: [],
            feature_flags: { enable_unified_agent_profiles: true },
          }),
        ),
      );

      renderMobileHub(<ExtensionsMobileHub />);

      const hub = screen.getByTestId("extensions-mobile-hub");
      await waitFor(() =>
        expect(
          within(hub).queryByTestId("sidebar-extensions-/mcp"),
        ).not.toBeInTheDocument(),
      );
      expect(
        within(hub).queryByTestId("sidebar-extensions-/skills"),
      ).not.toBeInTheDocument();
      expect(
        within(hub).queryByTestId("sidebar-extensions-/plugins"),
      ).not.toBeInTheDocument();
      expect(
        within(hub).queryByTestId("sidebar-extensions-/apps"),
      ).not.toBeInTheDocument();
    });

    it("shows the Apps item on an instance that serves organization-approved Apps", async () => {
      const unhandledApps = vi.fn();
      const observeUnhandledApps = ({ request }: { request: Request }) => {
        if (
          new URL(request.url).pathname.endsWith("/canvas-extensions/installed")
        ) {
          unhandledApps();
        }
      };
      server.events.on("request:unhandled", observeUnhandledApps);
      // Arrange
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
      server.use(
        http.get("*/api/organizations/org-1/canvas-extensions/installed", () =>
          HttpResponse.json({ canvas_extensions: [] }),
        ),
        http.get("*/api/v1/web-client/config", () =>
          HttpResponse.json({
            providers_configured: [],
            feature_flags: {
              enable_canvas_apps: true,
              enable_unified_agent_profiles: true,
            },
          }),
        ),
        // Without this the request is not mocked and goes to the real host.
        http.get("*/api/organizations/:orgId/canvas-extensions/installed", () =>
          HttpResponse.json({ canvas_extensions: [] }),
        ),
      );

      try {
        // Act
        renderMobileHub(<ExtensionsMobileHub />);

        // Assert
        const hub = screen.getByTestId("extensions-mobile-hub");
        expect(
          await within(hub).findByTestId("sidebar-extensions-/apps"),
        ).toHaveAttribute("href", "/apps");
        expect(
          within(hub).queryByTestId("sidebar-extensions-/plugins"),
        ).not.toBeInTheDocument();
        expect(unhandledApps).not.toHaveBeenCalled();
      } finally {
        server.events.removeListener("request:unhandled", observeUnhandledApps);
      }
    });
  });
});
