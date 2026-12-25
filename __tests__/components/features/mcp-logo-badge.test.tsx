import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  McpLogoBadge,
  type McpLogoEntry,
} from "#/components/features/mcp-logo-badge";

const entry = (overrides: Partial<McpLogoEntry>): McpLogoEntry => ({
  id: "github",
  name: "GitHub",
  iconBg: "var(--oh-surface)",
  logoUrl: "https://cdn.simpleicons.org/github/FFFFFF",
  ...overrides,
});

describe("McpLogoBadge", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("paints a white mark on a theme surface with the theme ink", () => {
    render(<McpLogoBadge entry={entry({})} testId="badge" />);

    const mark = screen.getByTestId("mcp-logo-tinted-mark");
    expect(mark.style.getPropertyValue("--mcp-logo-mask")).toBe(
      'url("https://cdn.simpleicons.org/github/FFFFFF")',
    );
    expect(mark).toHaveClass("bg-current");

    expect(screen.queryByRole("img")).toBeNull();
  });

  it("keeps white marks as images on brand backgrounds", () => {
    render(
      <McpLogoBadge
        entry={entry({
          id: "linear",
          name: "Linear",
          iconBg: "#5E6AD2",
          logoUrl: "https://cdn.simpleicons.org/linear/FFFFFF",
        })}
        testId="badge"
      />,
    );

    expect(screen.queryByTestId("mcp-logo-tinted-mark")).toBeNull();
    expect(screen.getByAltText("Linear logo")).toHaveAttribute(
      "src",
      "https://cdn.simpleicons.org/linear/FFFFFF",
    );
  });

  it("keeps brand-colored marks on theme surfaces as images", () => {
    render(
      <McpLogoBadge
        entry={entry({
          id: "gitlab",
          name: "GitLab",
          logoUrl: "https://cdn.simpleicons.org/gitlab/FC6D26",
        })}
      />,
    );

    expect(screen.queryByTestId("mcp-logo-tinted-mark")).toBeNull();
    expect(screen.getByAltText("GitLab logo")).toBeInTheDocument();
  });

  it("renders the bundled local SVG instead of the remote logo", () => {
    render(
      <McpLogoBadge
        entry={entry({
          id: "slack",
          name: "Slack",
          iconBg: "#4A154B",
          logoUrl: "https://cdn.simpleicons.org/slack/FFFFFF",
        })}
        testId="badge"
      />,
    );

    const badge = screen.getByTestId("badge");
    expect(badge.querySelector("svg")).not.toBeNull();
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryByTestId("mcp-logo-tinted-mark")).toBeNull();
  });

  it("falls back to the default mark on the tertiary surface without a logo", () => {
    render(<McpLogoBadge entry={null} testId="badge" />);

    const badge = screen.getByTestId("badge");
    expect(badge.querySelector("svg.lucide-bot")).not.toBeNull();
    expect(screen.queryByRole("img")).toBeNull();
    expect(badge.style.getPropertyValue("--mcp-badge-background")).toBe(
      "var(--oh-color-tertiary)",
    );
  });

  it("passes catalog paint values to the badge, keeping caller layout classes", () => {
    render(
      <McpLogoBadge
        entry={entry({ iconBg: "#123456", iconColor: "#abcdef" })}
        className="m-2 text-danger bg-danger"
        testId="badge"
      />,
    );
    const badge = screen.getByTestId("badge");
    expect(badge.style.getPropertyValue("--mcp-badge-background")).toBe(
      "#123456",
    );
    expect(badge.style.getPropertyValue("--mcp-badge-foreground")).toBe(
      "#abcdef",
    );
    expect(badge).toHaveClass("m-2");
    expect(badge).not.toHaveClass("text-danger", "bg-danger");
  });

  it("renders a custom fallback for entries without a logo URL", () => {
    render(
      <McpLogoBadge
        entry={entry({ id: "custom", name: "Custom", logoUrl: undefined })}
        fallback={<span data-testid="custom-fallback" />}
      />,
    );

    expect(screen.getByTestId("custom-fallback")).toBeInTheDocument();
    expect(screen.queryByRole("img")).toBeNull();
    expect(screen.queryByTestId("mcp-logo-tinted-mark")).toBeNull();
  });

  it("shows the default mark when a brand logo fails to load", () => {
    render(
      <McpLogoBadge
        entry={entry({
          id: "superhuman-mail",
          name: "Superhuman Mail",
          iconBg: "#FF5C28",
          logoUrl: "https://cdn.simpleicons.org/superhuman/FFFFFF",
        })}
        testId="badge"
      />,
    );

    fireEvent.error(screen.getByAltText("Superhuman Mail logo"));

    const badge = screen.getByTestId("badge");
    expect(screen.queryByRole("img")).toBeNull();
    expect(badge.querySelector("svg.lucide-bot")).not.toBeNull();
  });

  it("shows the caller's fallback when a tinted mark fails to load", () => {
    class FailingImage {
      onerror: (() => void) | null = null;

      set src(_url: string) {
        queueMicrotask(() => this.onerror?.());
      }
    }
    vi.stubGlobal("Image", FailingImage);

    render(
      <McpLogoBadge
        entry={entry({})}
        fallback={<span data-testid="custom-fallback" />}
      />,
    );

    return screen.findByTestId("custom-fallback").then(() => {
      expect(screen.queryByTestId("mcp-logo-tinted-mark")).toBeNull();
    });
  });
});
