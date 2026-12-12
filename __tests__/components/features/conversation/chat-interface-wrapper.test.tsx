import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";
import { act, render, screen } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { ChatInterfaceWrapper } from "#/components/features/conversation/conversation-main/chat-interface-wrapper";
import { useConversationStore } from "#/stores/conversation-store";
import { useChatColumnWidthStore } from "#/stores/chat-column-width-store";

vi.mock("#/components/features/chat/chat-interface", () => ({
  ChatInterface: () => <div data-testid="chat-interface" />,
}));

vi.mock(
  "#/components/features/conversation/conversation-overview-panel",
  () => ({
    ConversationOverviewPanel: () => (
      <div data-testid="conversation-overview-panel" />
    ),
  }),
);

vi.mock("#/hooks/use-breakpoint", () => ({
  useBreakpoint: () => false,
}));

const mockUseConversationOverviewColumnSpace = vi.fn(() => true);

vi.mock("#/hooks/use-conversation-overview-column-space", () => ({
  useConversationOverviewColumnSpace: () =>
    mockUseConversationOverviewColumnSpace(),
}));

describe("ChatInterfaceWrapper", () => {
  beforeEach(() => {
    mockUseConversationOverviewColumnSpace.mockReturnValue(true);
    useConversationStore.setState({
      isOverviewPanelShown: false,
      isOverviewPanelPeeked: false,
      isRightPanelShown: false,
    });
  });

  it("renders the chat interface when the right panel is hidden", () => {
    render(<ChatInterfaceWrapper isRightPanelShown={false} />);

    expect(screen.getByTestId("chat-interface")).toBeInTheDocument();
  });

  it("renders the chat interface when the right panel is shown", () => {
    render(<ChatInterfaceWrapper isRightPanelShown />);

    expect(screen.getByTestId("chat-interface")).toBeInTheDocument();
  });

  it("uses the overview grid layout when space is available", () => {
    useConversationStore.setState({ isOverviewPanelShown: true });
    render(<ChatInterfaceWrapper isRightPanelShown={false} />);

    expect(
      screen.getByTestId("conversation-overview-column"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("conversation-overview-panel"),
    ).toBeInTheDocument();
  });

  it("keeps the thread in a height-constrained flex column when overview is shown", () => {
    useConversationStore.setState({ isOverviewPanelShown: true });
    const { container } = render(
      <ChatInterfaceWrapper isRightPanelShown={false} />,
    );

    const threadColumn = container.querySelector(".overflow-hidden.flex-1");
    expect(threadColumn).toBeInTheDocument();
    expect(threadColumn).toHaveClass("min-h-0");
  });

  it("falls back to the centered thread layout when the right column is too narrow", () => {
    mockUseConversationOverviewColumnSpace.mockReturnValue(false);
    useConversationStore.setState({ isOverviewPanelShown: true });

    render(<ChatInterfaceWrapper isRightPanelShown={false} />);

    expect(
      screen.queryByTestId("conversation-overview-column"),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByTestId("conversation-overview-panel"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("chat-interface")).toBeInTheDocument();
  });
});

describe("ChatInterfaceWrapper transcript column width", () => {
  beforeEach(() => {
    mockUseConversationOverviewColumnSpace.mockReturnValue(true);
    window.localStorage.clear();
    useConversationStore.setState({
      isOverviewPanelShown: false,
      isOverviewPanelPeeked: false,
      isRightPanelShown: false,
    });
  });

  it("renders the default width column without a saved preference", () => {
    render(<ChatInterfaceWrapper isRightPanelShown={false} />);

    expect(screen.getByTestId("chat-thread-column")).toHaveAttribute(
      "data-chat-column-width",
      "normal",
    );
  });

  it("applies the saved width immediately", async () => {
    const { rerender } = render(
      <ChatInterfaceWrapper isRightPanelShown={false} />,
    );
    const column = () =>
      screen
        .getByTestId("chat-thread-column")
        .getAttribute("data-chat-column-width");
    expect(column()).toBe("normal");

    // The settings control writes straight to the persisted store: no reload,
    // no save button, and every mounted conversation view re-renders.
    await act(async () => {
      useChatColumnWidthStore.getState().setChatColumnWidth("wide");
    });
    expect(column()).toBe("wide");

    await act(async () => {
      useChatColumnWidthStore.getState().setChatColumnWidth("narrow");
    });
    expect(column()).toBe("narrow");

    rerender(<ChatInterfaceWrapper isRightPanelShown={false} />);
    expect(column()).toBe("narrow");
  });

  it("compiles the preset width classes into a bounded max-width", async () => {
    const { container } = render(
      <ChatInterfaceWrapper isRightPanelShown={false} />,
    );
    const column = container.querySelector(
      '[data-testid="chat-thread-column"]',
    ) as HTMLElement | null;
    expect(column).not.toBeNull();
    const classes = [...column!.classList].filter((name) =>
      name.startsWith("max-w-"),
    );
    expect(classes).toHaveLength(1);

    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency() {} },
    );
    const selectors = new Set(
      classes.map((name) => `.${name.replace(/([^\w-])/g, "\\$1")}`),
    );
    const maxWidths: string[] = [];
    parse(compiler.build(classes)).walkRules((rule) => {
      if (!rule.selectors.some((selector) => selectors.has(selector))) return;
      rule.walkDecls((declaration) => {
        if (declaration.prop === "max-width") maxWidths.push(declaration.value);
      });
    });

    // The existing `max-w-200` cap, so existing users keep the same width.
    expect(maxWidths).toEqual(["calc(var(--spacing) * 200)"]);
  });
});
