import type { ReactNode } from "react";
import { render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { http, HttpResponse } from "msw";
import { server } from "#/mocks/node";
import { NavigationProvider } from "#/context/navigation-context";
import { MemoryRouter } from "react-router";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";

import {
  ExtensionsNavigation,
  ExtensionsCompactNavigation,
  extensionManagementPath,
  isExtensionPathVisible,
} from "#/components/features/skills/extensions-navigation";

vi.mock("react-i18next", async (importOriginal) => ({
  ...(await importOriginal<typeof import("react-i18next")>()),
  useTranslation: () => ({
    t: (key: string) => (key === "NAV$EXTENSIONS" ? "Apps" : key),
    i18n: { language: "en", exists: () => false },
  }),
}));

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

function renderExtensionsNavigation(
  ui: ReactNode,
  currentPath = "/plugins",
  navigate = vi.fn(),
) {
  return render(
    <QueryClientProvider
      client={
        new QueryClient({ defaultOptions: { queries: { retry: false } } })
      }
    >
      <ActiveBackendProvider>
        <MemoryRouter>
          <NavigationProvider
            value={{
              currentPath,
              navigate,
              isNavigating: false,
              conversationId: null,
            }}
          >
            {ui}
          </NavigationProvider>
        </MemoryRouter>
      </ActiveBackendProvider>
    </QueryClientProvider>,
  );
}

describe("ExtensionsNavigation", () => {
  beforeEach(() => {
    marketplace.isEnabled = false;
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  afterEach(() => {
    window.localStorage.clear();
    __resetActiveStoreForTests();
  });

  it("keeps only Plugins and Apps in Customize", () => {
    renderExtensionsNavigation(<ExtensionsNavigation />);
    const nav = screen.getByTestId("extensions-navbar-desktop");
    expect(
      within(nav)
        .getAllByRole("link")
        .map((link) => link.getAttribute("href")),
    ).toEqual(["/plugins", "/apps"]);
    expect(
      within(nav).queryByTestId("sidebar-extensions-/mcp"),
    ).not.toBeInTheDocument();
    expect(
      within(nav).queryByTestId("sidebar-extensions-/skills"),
    ).not.toBeInTheDocument();
  });

  it("lists the Marketplace first while it is switched on", () => {
    marketplace.isEnabled = true;

    renderExtensionsNavigation(<ExtensionsNavigation />);

    const nav = screen.getByTestId("extensions-navbar-desktop");
    expect(
      within(nav)
        .getAllByRole("link")
        .map((link) => link.getAttribute("href")),
    ).toEqual(["/marketplace", "/plugins", "/apps"]);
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
    renderExtensionsNavigation(<ExtensionsNavigation />);
    const nav = screen.getByTestId("extensions-navbar-desktop");

    await waitFor(() =>
      expect(
        within(nav).getByTestId("sidebar-extensions-/mcp"),
      ).toHaveAttribute("href", "/mcp"),
    );
    expect(
      within(nav).getByTestId("sidebar-extensions-/skills"),
    ).toHaveAttribute("href", "https://app.all-hands.dev/settings/skills");
    expect(
      within(nav).queryByTestId("sidebar-extensions-/plugins"),
    ).not.toBeInTheDocument();
    expect(
      within(nav).queryByTestId("sidebar-extensions-/apps"),
    ).not.toBeInTheDocument();
  });

  describe("cloud backend", () => {
    it("hides the old MCP and Skills links once unified Agent Profiles are on", async () => {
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

      renderExtensionsNavigation(<ExtensionsNavigation />);

      const nav = screen.getByTestId("extensions-navbar-desktop");
      await waitFor(() =>
        expect(
          within(nav).queryByTestId("sidebar-extensions-/mcp"),
        ).not.toBeInTheDocument(),
      );
      expect(
        within(nav).queryByTestId("sidebar-extensions-/skills"),
      ).not.toBeInTheDocument();
      expect(
        within(nav).queryByTestId("sidebar-extensions-/plugins"),
      ).not.toBeInTheDocument();
      expect(
        within(nav).queryByTestId("sidebar-extensions-/apps"),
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
        renderExtensionsNavigation(<ExtensionsNavigation />);

        // Assert
        const nav = screen.getByTestId("extensions-navbar-desktop");
        expect(
          await within(nav).findByTestId("sidebar-extensions-/apps"),
        ).toHaveAttribute("href", "/apps");
        expect(
          within(nav).queryByTestId("sidebar-extensions-/plugins"),
        ).not.toBeInTheDocument();
        expect(unhandledApps).not.toHaveBeenCalled();
      } finally {
        server.events.removeListener("request:unhandled", observeUnhandledApps);
      }
    });
  });

  describe("tablet section selector", () => {
    const originalInnerWidth = window.innerWidth;
    beforeEach(() => {
      window.innerWidth = 820;
    });
    afterEach(() => {
      window.innerWidth = originalInnerWidth;
    });

    it("navigates from Plugins to Apps", async () => {
      const user = userEvent.setup();
      const navigate = vi.fn();
      renderExtensionsNavigation(
        <ExtensionsCompactNavigation />,
        "/plugins",
        navigate,
      );
      const trigger = screen.getByRole("button", {
        name: "NAV$CUSTOMIZE: Plugins",
      });
      await user.click(trigger);
      const nav = screen.getByRole("navigation", { name: "NAV$CUSTOMIZE" });
      expect(
        within(nav)
          .getAllByRole("link")
          .map((link) => link.getAttribute("href")),
      ).toEqual(["/plugins", "/apps"]);
      await user.click(within(nav).getByRole("link", { name: "Apps" }));
      expect(navigate).toHaveBeenCalledWith("/apps", { replace: false });
    });

    it("supports keyboard opening, Escape focus return, and outside dismissal", async () => {
      const user = userEvent.setup();
      renderExtensionsNavigation(<ExtensionsCompactNavigation />);
      const trigger = screen.getByRole("button");
      trigger.focus();
      await user.keyboard("{Enter}{Tab}");
      expect(screen.getByRole("link", { name: "Plugins" })).toHaveFocus();
      await user.keyboard("{Escape}");
      expect(trigger).toHaveFocus();
      await user.click(trigger);
      await user.click(document.body);
      expect(trigger).toHaveAttribute("aria-expanded", "false");
    });

    it.each([767, 1024])("hides compact navigation at %i px", (width) => {
      window.innerWidth = width;
      renderExtensionsNavigation(<ExtensionsCompactNavigation />);
      expect(screen.queryByRole("button")).not.toBeInTheDocument();
    });
  });
});

describe("isExtensionPathVisible", () => {
  const on = {
    isCloudBackend: false,
    areAppsSupported: false,
    isMarketplaceEnabled: true,
  };

  it.each<[string, Partial<typeof on>, boolean]>([
    ["/marketplace", {}, true],
    ["/marketplace", { isMarketplaceEnabled: false }, false],
    ["/plugins", {}, true],
    ["/plugins", { isCloudBackend: true }, false],
    ["/apps", { isCloudBackend: true }, false],
    ["/apps", { isCloudBackend: true, areAppsSupported: true }, true],
    ["/mcp", { isCloudBackend: true }, true],
    ["/skills", { isCloudBackend: true }, true],
  ])("%s with %j is %s", (path, overrides, expected) => {
    expect(isExtensionPathVisible(path, { ...on, ...overrides })).toBe(
      expected,
    );
  });
});

describe("extensionManagementPath", () => {
  it.each<[string, boolean, string]>([
    ["/mcp", true, "/agents"],
    ["/skills", true, "/agents"],
    ["/plugins", true, "/plugins"],
    ["/apps", true, "/apps"],
    ["/mcp", false, "/mcp"],
    ["/skills", false, "/skills"],
  ])(
    "%s with unified agent profiles %s is managed at %s",
    (to, unified, path) => {
      expect(extensionManagementPath(to, unified)).toBe(path);
    },
  );
});
