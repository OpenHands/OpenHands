import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ConversationGitActionsToggle } from "#/components/features/conversation/conversation-git-actions-toggle";
import { useConversationStore } from "#/stores/conversation-store";

const { breakpointIsMobile } = vi.hoisted(() => ({
  breakpointIsMobile: { value: false },
}));

vi.mock("#/hooks/use-breakpoint", () => ({
  useBreakpoint: () => breakpointIsMobile.value,
}));

vi.mock("#/hooks/use-is-archived-conversation", () => ({
  useIsArchivedConversation: () => false,
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({
    data: {
      id: "conv-1",
      git_provider: "github",
    },
  }),
}));

describe("ConversationGitActionsMenu keyboard operation (#20817)", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    breakpointIsMobile.value = false;
    useConversationStore.setState({ messageToSend: null });
  });

  it("exposes menu and menuitem roles", async () => {
    const user = userEvent.setup();
    render(<ConversationGitActionsToggle />);
    await user.click(screen.getByTestId("conversation-git-actions-toggle"));
    await screen.findByTestId("conversation-git-actions-menu");

    expect(screen.getByTestId("conversation-git-actions-menu")).toHaveAttribute(
      "role",
      "menu",
    );
    expect(
      screen.getByTestId("conversation-git-actions-commit"),
    ).toHaveAttribute("role", "menuitem");
    expect(screen.getAllByRole("menuitem")).toHaveLength(5);
    await user.keyboard("{Escape}");
  });

  it("moves focus to the first item when the menu opens", async () => {
    const user = userEvent.setup();
    render(<ConversationGitActionsToggle />);
    await user.click(screen.getByTestId("conversation-git-actions-toggle"));
    await screen.findByTestId("conversation-git-actions-menu");

    expect(document.activeElement).toBe(
      screen.getByTestId("conversation-git-actions-commit"),
    );
    await user.keyboard("{Escape}");
  });

  it("moves between items with the arrow keys and closes with Escape, returning focus to the button", async () => {
    const user = userEvent.setup();
    render(<ConversationGitActionsToggle />);
    const toggle = screen.getByTestId("conversation-git-actions-toggle");
    await user.click(toggle);
    await screen.findByTestId("conversation-git-actions-menu");

    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(
      screen.getByTestId("conversation-git-actions-pull"),
    );
    await user.keyboard("{ArrowDown}");
    expect(document.activeElement).toBe(
      screen.getByTestId("conversation-git-actions-push"),
    );
    await user.keyboard("{ArrowUp}");
    expect(document.activeElement).toBe(
      screen.getByTestId("conversation-git-actions-pull"),
    );

    await user.keyboard("{Escape}");
    expect(
      screen.queryByTestId("conversation-git-actions-menu"),
    ).not.toBeInTheDocument();
    expect(document.activeElement).toBe(toggle);
  });
});
