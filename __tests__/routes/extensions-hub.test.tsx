import { render } from "@testing-library/react";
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

vi.mock("#/hooks/use-agent-profile-availability", () => ({
  useAgentProfileAvailability: () => mockUseAgentProfileAvailability(),
}));

vi.mock("#/components/features/skills/extensions-mobile-hub", () => ({
  ExtensionsMobileHub: () => <div data-testid="extensions-mobile-hub" />,
}));

import ExtensionsHub from "#/routes/extensions-hub";

describe("ExtensionsHub", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockUseBreakpoint.mockReturnValue(false);
    mockUseAgentProfileAvailability.mockReset();
    mockUseAgentProfileAvailability.mockReturnValue(true);
  });

  it("redirects desktop Customize navigation to Apps when unified Agent Profiles are on", () => {
    render(<ExtensionsHub />);

    expect(mockNavigate).toHaveBeenCalledWith({ to: "/apps", replace: true });
  });

  it("redirects desktop Customize navigation to MCP when unified Agent Profiles are off", () => {
    mockUseAgentProfileAvailability.mockReturnValue(false);

    render(<ExtensionsHub />);

    expect(mockNavigate).toHaveBeenCalledWith({ to: "/mcp", replace: true });
  });
});
