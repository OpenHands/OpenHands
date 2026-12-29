import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const mockNavigate = vi.fn();
const mockUseBreakpoint = vi.fn();
const mockUseAgentProfileAvailability = vi.fn();

vi.mock("react-router", () => ({
  Navigate: (props: { to: string; replace?: boolean }) => {
    mockNavigate(props);
    return null;
  },
}));

vi.mock("#/hooks/use-breakpoint", async (importOriginal) => ({
  ...(await importOriginal<typeof import("#/hooks/use-breakpoint")>()),
  useBreakpoint: () => mockUseBreakpoint(),
}));

const marketplace = vi.hoisted(() => ({ isEnabled: true, isLoading: false }));

vi.mock("#/hooks/query/use-marketplace-enabled", () => ({
  useMarketplaceEnabled: () => marketplace,
}));

vi.mock("#/hooks/use-agent-profile-availability", () => ({
  useUnifiedAgentProfilesAvailability: () => mockUseAgentProfileAvailability(),
}));

vi.mock("#/components/features/skills/extensions-mobile-hub", () => ({
  ExtensionsMobileHub: () => <div data-testid="extensions-mobile-hub" />,
}));

import ExtensionsHub from "#/routes/extensions-hub";

describe("ExtensionsHub", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockUseBreakpoint.mockReturnValue(false);
    marketplace.isEnabled = true;
    marketplace.isLoading = false;
    mockUseAgentProfileAvailability.mockReset();
    mockUseAgentProfileAvailability.mockReturnValue(true);
  });

  it("redirects desktop Customize navigation to the Marketplace", () => {
    render(<ExtensionsHub />);

    expect(mockNavigate).toHaveBeenCalledWith({
      to: "/marketplace",
      replace: true,
    });
  });

  it("redirects desktop Customize navigation to Apps when the Marketplace is off and unified Agent Profiles are on", () => {
    marketplace.isEnabled = false;

    render(<ExtensionsHub />);

    expect(mockNavigate).toHaveBeenCalledWith({ to: "/apps", replace: true });
  });

  it("redirects desktop Customize navigation to MCP when the Marketplace and unified Agent Profiles are off", () => {
    marketplace.isEnabled = false;
    mockUseAgentProfileAvailability.mockReturnValue(false);

    render(<ExtensionsHub />);

    expect(mockNavigate).toHaveBeenCalledWith({ to: "/mcp", replace: true });
  });

  it("waits for the Marketplace switch before redirecting", () => {
    marketplace.isLoading = true;

    render(<ExtensionsHub />);

    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("sends phones straight to the Marketplace instead of the Customize list", () => {
    mockUseBreakpoint.mockReturnValue(true);

    render(<ExtensionsHub />);

    expect(mockNavigate).toHaveBeenCalledWith({
      to: "/marketplace",
      replace: true,
    });
    expect(
      screen.queryByTestId("extensions-mobile-hub"),
    ).not.toBeInTheDocument();
  });

  it("shows phones the Customize list while the Marketplace is switched off", () => {
    mockUseBreakpoint.mockReturnValue(true);
    marketplace.isEnabled = false;

    render(<ExtensionsHub />);

    expect(screen.getByTestId("extensions-mobile-hub")).toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it("shows phones nothing until the Marketplace switch is known", () => {
    mockUseBreakpoint.mockReturnValue(true);
    marketplace.isLoading = true;

    render(<ExtensionsHub />);

    expect(
      screen.queryByTestId("extensions-mobile-hub"),
    ).not.toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();
  });
});
