import { screen, waitFor } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import ExtensionsHub from "#/routes/extensions-hub";
import { mockMarketplaceFeature } from "../fixtures/marketplace-feature";

const mockUnifiedAgentProfiles = vi.fn(() => true);

vi.mock("#/hooks/use-agent-profile-availability", () => ({
  useUnifiedAgentProfilesAvailability: () => mockUnifiedAgentProfiles(),
}));

function openCustomize(width: number) {
  vi.stubGlobal("innerWidth", width);
  const router = createMemoryRouter(
    [
      { path: "/customize", element: <ExtensionsHub /> },
      { path: "*", element: null },
    ],
    { initialEntries: ["/customize"] },
  );
  renderWithProviders(
    <ActiveBackendProvider>
      <RouterProvider router={router} />
    </ActiveBackendProvider>,
  );
  return router;
}

describe("Customize", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    mockUnifiedAgentProfiles.mockReset();
    vi.restoreAllMocks();
  });

  it.each([
    [true, "/apps"],
    [false, "/mcp"],
  ] as const)(
    "uses the default desktop destination when unified profiles are %s",
    async (unified, destination) => {
      mockUnifiedAgentProfiles.mockReturnValue(unified);
      mockMarketplaceFeature(false);
      const router = openCustomize(1440);
      await waitFor(() =>
        expect(router.state.location.pathname).toBe(destination),
      );
      expect(router.state.historyAction).toBe("REPLACE");
    },
  );

  it("keeps the mobile Customize list when Marketplace is disabled", async () => {
    mockMarketplaceFeature(false);
    const router = openCustomize(390);
    expect(await screen.findByTestId("extensions-mobile-hub")).toBeVisible();
    expect(screen.queryByTestId("sidebar-extensions-/marketplace")).toBeNull();
    expect(router.state.location.pathname).toBe("/customize");
  });

  it.each([390, 1440])(
    "waits for opt-in before opening Marketplace at %ipx",
    async (width) => {
      mockMarketplaceFeature(true);
      const router = openCustomize(width);
      expect(router.state.location.pathname).toBe("/customize");
      expect(screen.queryByTestId("extensions-mobile-hub")).toBeNull();
      await waitFor(() =>
        expect(router.state.location.pathname).toBe("/marketplace"),
      );
      expect(router.state.historyAction).toBe("REPLACE");
    },
  );
});
