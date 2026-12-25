import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ProjectBadge } from "#/components/features/conversation/project-badge";

vi.mock("#/hooks/query/use-project-names", () => ({
  useProjectNames: () => ({
    names: new Map([["aa11", "Quarterly migration of the billing service"]]),
    enabled: true,
  }),
}));

describe("ProjectBadge", () => {
  it("keeps the project's name accessible while phone widths show only the icon", () => {
    render(<ProjectBadge tags={{ project: "aa11" }} />);
    const badge = screen.getByTestId("conversation-project-badge");
    // The link's name and tooltip both name the project, so the icon-only
    // badge still says where it leads.
    expect(badge.getAttribute("title")).toBeTruthy();
    expect(badge).toHaveAttribute("aria-label", badge.getAttribute("title"));
    const name = screen.getByText("Quarterly migration of the billing service");
    expect(name).toHaveClass("hidden", "sm:inline");
  });
});
