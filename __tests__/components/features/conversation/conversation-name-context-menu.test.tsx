import React from "react";
import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders } from "test-utils";
import { ConversationNameContextMenu } from "#/components/features/conversation/conversation-name-context-menu";

const { useBreakpointMock } = vi.hoisted(() => ({
  useBreakpointMock: vi.fn(() => false),
}));

vi.mock("#/hooks/use-breakpoint", () => ({
  useBreakpoint: () => useBreakpointMock(),
}));

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: {
      id: "bundled",
      name: "Bundled",
      host: "http://localhost:3000",
      apiKey: "",
      kind: "local",
    },
    orgId: null,
  }),
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({
    data: {
      public: false,
    },
  }),
}));

function createAnchor(rect: Partial<DOMRect> = {}) {
  const anchor = document.createElement("button");
  anchor.dataset.testAnchor = "true";
  Object.defineProperty(anchor, "getBoundingClientRect", {
    value: () => ({
      x: 12,
      y: 20,
      top: 20,
      right: 112,
      bottom: 48,
      left: 12,
      width: 100,
      height: 28,
      toJSON: () => ({}),
      ...rect,
    }),
  });
  document.body.appendChild(anchor);
  return anchor;
}

// The custom-property assertions in this file verify the numeric
// output of the portal positioning math (anchor rect → menu coordinates).
// The library CSS contract separately verifies their fixed-position consumers.
describe("ConversationNameContextMenu portal rendering", () => {
  const originalInnerWidth = window.innerWidth;

  afterEach(() => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: originalInnerWidth,
    });
    useBreakpointMock.mockReturnValue(false);
    document
      .querySelectorAll('[data-test-anchor="true"]')
      .forEach((anchor) => anchor.remove());
    vi.restoreAllMocks();
  });

  it("renders inline when no anchor ref is provided", () => {
    const { container } = renderWithProviders(
      <ConversationNameContextMenu onClose={vi.fn()} onRename={vi.fn()} />,
    );

    expect(
      container.contains(screen.getByTestId("conversation-name-context-menu")),
    ).toBe(true);
  });

  it("renders in a portal and positions below the anchor when provided", () => {
    const anchor = createAnchor();
    const { container } = renderWithProviders(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        onRename={vi.fn()}
        anchorRef={{ current: anchor }}
      />,
    );

    const menu = screen.getByTestId("conversation-name-context-menu");
    expect(container.contains(menu)).toBe(false);

    const wrapper = menu.parentElement as HTMLDivElement;
    expect(wrapper.style.getPropertyValue("--name-menu-left")).toBe("12px");
    expect(wrapper.style.getPropertyValue("--name-menu-top")).toBe("56px");
  });

  it("positions above the anchor for top-aligned menus", () => {
    const anchor = createAnchor({ top: 120, bottom: 148 });
    Object.defineProperty(window, "innerHeight", {
      configurable: true,
      value: 800,
    });

    renderWithProviders(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        onRename={vi.fn()}
        position="top"
        anchorRef={{ current: anchor }}
      />,
    );

    const wrapper = screen.getByTestId("conversation-name-context-menu")
      .parentElement as HTMLDivElement;
    expect(wrapper.style.getPropertyValue("--name-menu-bottom")).toBe("688px");
  });

  it("keeps the menu inside a phone-width viewport when the trigger sits near the right edge", () => {
    useBreakpointMock.mockReturnValue(true);
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: 390,
    });
    vi.spyOn(
      HTMLUListElement.prototype,
      "getBoundingClientRect",
    ).mockReturnValue({ width: 237 } as DOMRect);
    const anchor = createAnchor({ left: 193, right: 217 });

    renderWithProviders(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        onRename={vi.fn()}
        anchorRef={{ current: anchor }}
      />,
    );

    const menu = screen.getByTestId("conversation-name-context-menu");
    const wrapper = menu.parentElement as HTMLDivElement;
    // 390 viewport - 8 gutter - 237 menu width.
    expect(wrapper.style.getPropertyValue("--name-menu-left")).toBe("145px");
    // A sideways transform would push the clamped box back past the edge.
    expect(menu.className).not.toMatch(/translate-x/);
  });

  it("closes on Escape and returns focus to the trigger", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const anchor = createAnchor();
    renderWithProviders(
      <ConversationNameContextMenu
        onClose={onClose}
        onRename={vi.fn()}
        anchorRef={{ current: anchor }}
      />,
    );
    screen.getByTestId("rename-button").focus();

    await user.keyboard("{Escape}");

    expect(onClose).toHaveBeenCalledTimes(1);
    expect(anchor).toHaveFocus();
  });

  it("repositions when the anchored element changes between renders", () => {
    const firstAnchor = createAnchor({ left: 12, top: 20, bottom: 48 });
    const secondAnchor = createAnchor({ left: 64, top: 80, bottom: 112 });
    const { rerender } = renderWithProviders(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        onRename={vi.fn()}
        anchorRef={{ current: firstAnchor }}
      />,
    );

    rerender(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        onRename={vi.fn()}
        anchorRef={{ current: secondAnchor }}
      />,
    );

    const wrapper = screen.getByTestId("conversation-name-context-menu")
      .parentElement as HTMLDivElement;
    expect(wrapper.style.getPropertyValue("--name-menu-left")).toBe("64px");
    expect(wrapper.style.getPropertyValue("--name-menu-top")).toBe("120px");
  });

  it("registers and cleans up resize/scroll listeners for anchored menus", () => {
    const addEventListenerSpy = vi.spyOn(window, "addEventListener");
    const removeEventListenerSpy = vi.spyOn(window, "removeEventListener");
    const anchor = createAnchor();

    const { unmount } = renderWithProviders(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        onRename={vi.fn()}
        anchorRef={{ current: anchor }}
      />,
    );

    expect(addEventListenerSpy).toHaveBeenCalledWith(
      "resize",
      expect.any(Function),
    );
    expect(addEventListenerSpy).toHaveBeenCalledWith(
      "scroll",
      expect.any(Function),
      true,
    );

    unmount();

    expect(removeEventListenerSpy).toHaveBeenCalledWith(
      "resize",
      expect.any(Function),
    );
    expect(removeEventListenerSpy).toHaveBeenCalledWith(
      "scroll",
      expect.any(Function),
      true,
    );
  });

  it("returns null during static rendering before portal coordinates exist", () => {
    const html = renderToStaticMarkup(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        onRename={vi.fn()}
        anchorRef={{ current: {} as HTMLElement }}
      />,
    );

    expect(html).toBe("");
  });
});

describe("ConversationNameContextMenu Turn into project", () => {
  it("offers the conversation's project command and runs it", async () => {
    const run = vi.fn();
    renderWithProviders(
      <ConversationNameContextMenu
        onClose={vi.fn()}
        turnIntoProject={{ action: "open", run }}
      />,
    );

    await userEvent.click(screen.getByTestId("turn-into-project-button"));

    expect(run).toHaveBeenCalledTimes(1);
  });

  it("has no project item without a command", () => {
    renderWithProviders(
      <ConversationNameContextMenu onClose={vi.fn()} onRename={vi.fn()} />,
    );
    expect(screen.queryByTestId("turn-into-project-button")).toBeNull();
  });
});
