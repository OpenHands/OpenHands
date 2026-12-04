import { render } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const mockNavigate = vi.fn();
const mockUseBreakpoint = vi.fn();
const mockBackendKind = vi.fn();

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

vi.mock("#/components/features/skills/extensions-mobile-hub", () => ({
  ExtensionsMobileHub: () => <div data-testid="extensions-mobile-hub" />,
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({ backend: { kind: mockBackendKind() } }),
}));

import ExtensionsHub from "#/routes/extensions-hub";

describe("ExtensionsHub", () => {
  beforeEach(() => {
    mockNavigate.mockReset();
    mockUseBreakpoint.mockReturnValue(false);
    mockBackendKind.mockReturnValue("local");
  });

  it.each([
    ["local", "/marketplace"],
    ["cloud", "/mcp"],
  ])("redirects desktop Customize on a %s backend to %s", (kind, to) => {
    mockBackendKind.mockReturnValue(kind);
    render(<ExtensionsHub />);

    expect(mockNavigate).toHaveBeenCalledWith({ to, replace: true });
  });
});
