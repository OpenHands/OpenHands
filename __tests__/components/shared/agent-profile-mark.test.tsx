import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  AgentProfileMark,
  deriveAgentProfileMonogram,
  resolveAgentProfileBrand,
} from "#/components/shared/agent-profile-mark";

describe("AgentProfileMark", () => {
  it("renders the OpenHands brand mark for default and OpenHands profiles", () => {
    render(<AgentProfileMark name="default" agentKind="openhands" />);
    expect(
      screen.getByTestId("agent-brand-icon-openhands"),
    ).toBeInTheDocument();
  });

  it("renders shipped ACP brand marks by acpServer or profile name", () => {
    const { rerender } = render(
      <AgentProfileMark
        name="My Claude"
        agentKind="acp"
        acpServer="claude-code"
      />,
    );
    expect(
      screen.getByTestId("agent-brand-icon-claude-code"),
    ).toBeInTheDocument();

    rerender(<AgentProfileMark name="Codex" agentKind="acp" />);
    expect(screen.getByTestId("agent-brand-icon-codex")).toBeInTheDocument();
  });

  it("falls back to a 1-2 letter monogram for custom profiles without a brand mark", () => {
    render(<AgentProfileMark name="PR Reviewer" agentKind="openhands" />);
    const badge = screen.getByTestId("agent-profile-monogram");
    expect(badge).toHaveTextContent("PR");
  });

  it("supports explicit monogram mode even when a brand mark exists", () => {
    render(
      <AgentProfileMark
        name="default"
        agentKind="openhands"
        markStyle="monogram"
      />,
    );
    expect(screen.getByTestId("agent-profile-monogram")).toHaveTextContent(
      "OH",
    );
    expect(
      screen.queryByTestId("agent-brand-icon-openhands"),
    ).not.toBeInTheDocument();
  });

  it("derives deterministic monograms for single-word and multi-word names", () => {
    expect(deriveAgentProfileMonogram("default", "openhands")).toBe("OH");
    expect(deriveAgentProfileMonogram("Doc Writer", "openhands")).toBe("DW");
    expect(deriveAgentProfileMonogram("Custom", "acp")).toBe("CU");
    expect(resolveAgentProfileBrand({ name: "Custom", agentKind: "acp" })).toBe(
      null,
    );
  });
});
