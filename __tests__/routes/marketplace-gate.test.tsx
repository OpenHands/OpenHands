import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import MarketplaceScreen from "#/routes/marketplace";

const mockNavigate = vi.fn();
const marketplace = vi.hoisted(() => ({ isEnabled: true, isLoading: false }));

vi.mock("react-router", () => ({
  Navigate: (props: { to: string; replace?: boolean }) => {
    mockNavigate(props);
    return null;
  },
}));

vi.mock("#/hooks/query/use-marketplace-enabled", () => ({
  useMarketplaceEnabled: () => marketplace,
}));

vi.mock("#/components/features/skills/extensions-navigation", () => ({
  ExtensionsNavigation: () => <nav data-testid="customize-menu" />,
  ExtensionsCompactNavigation: () => (
    <nav data-testid="customize-compact-menu" />
  ),
}));

// No marketplaces API (Cloud), so the switch shows the bundled catalog.
vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({ backend: { kind: "cloud" } }),
}));

vi.mock("#/hooks/query/use-marketplaces", () => ({
  useMarketplaces: () => ({ data: undefined, isLoading: false }),
}));

vi.mock("#/components/features/marketplaces/bundled-marketplace", () => ({
  BundledMarketplace: () => <div data-testid="bundled-marketplace" />,
}));

describe("MarketplaceScreen behind the Marketplace switch", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    marketplace.isEnabled = true;
    marketplace.isLoading = false;
  });

  it("shows the catalog while the switch is on", () => {
    render(<MarketplaceScreen />);

    expect(screen.getByTestId("bundled-marketplace")).toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("has no Customize menu: Customize is just the Marketplace", () => {
    render(<MarketplaceScreen />);

    expect(screen.queryByTestId("customize-menu")).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("customize-compact-menu"),
    ).not.toBeInTheDocument();
  });

  it("sends a visit to MCP Servers while the switch is off", () => {
    marketplace.isEnabled = false;

    render(<MarketplaceScreen />);

    expect(mockNavigate).toHaveBeenCalledWith({ to: "/mcp", replace: true });
    expect(screen.queryByTestId("bundled-marketplace")).not.toBeInTheDocument();
  });

  it("shows no catalog and stays put while the switch is loading", () => {
    marketplace.isEnabled = false;
    marketplace.isLoading = true;

    render(<MarketplaceScreen />);

    expect(screen.getByTestId("marketplace-screen")).toBeInTheDocument();
    expect(screen.queryByTestId("bundled-marketplace")).not.toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });
});
