import { render, screen } from "@testing-library/react";
import { useRef, useState } from "react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { ConversationTabsContextMenu } from "#/components/features/conversation/conversation-tabs/conversation-tabs-context-menu";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { useConversationStore } from "#/stores/conversation-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { __resetActiveStoreForTests } from "#/api/backend-registry/active-store";
import {
  ACTIVE_BACKEND_STORAGE_KEY,
  BACKENDS_STORAGE_KEY,
} from "#/api/backend-registry/storage";
import type { Backend } from "#/api/backend-registry/types";
import type { RegisteredCanvasExtensionConversationPanel } from "#/components/features/canvas-extensions/canvas-extensions-runtime";

const CONVERSATION_ID = "conv-abc123";

vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => ({ conversationId: CONVERSATION_ID }),
  useConversationId: () => ({ conversationId: CONVERSATION_ID }),
}));

let mockHasTaskList = false;
vi.mock("#/hooks/use-task-list", () => ({
  useTaskList: () => ({
    hasTaskList: mockHasTaskList,
    taskList: [],
  }),
}));

let mockProjectId: string | undefined;
vi.mock("#/hooks/query/use-conversation-project", () => ({
  useConversationProjectId: () => mockProjectId,
}));

vi.mock("#/hooks/use-is-archived-conversation", () => ({
  useIsArchivedConversation: () => false,
}));

let mockConversationPanels: RegisteredCanvasExtensionConversationPanel[] = [];
vi.mock(
  "#/components/features/canvas-extensions/canvas-extensions-runtime",
  () => ({
    useCanvasExtensionsRuntime: () => ({
      pages: [],
      conversationPanels: mockConversationPanels,
      activating: false,
      errors: new Map(),
    }),
  }),
);

function seedActiveBackend(backend: Backend): void {
  localStorage.setItem(BACKENDS_STORAGE_KEY, JSON.stringify([backend]));
  localStorage.setItem(
    ACTIVE_BACKEND_STORAGE_KEY,
    JSON.stringify({ backendId: backend.id, orgId: null }),
  );
  __resetActiveStoreForTests();
}

const MENU_WIDTH = 220;
const MENU_HEIGHT = 300;

/**
 * Renders the menu against a trigger pinned to a fixed viewport rect so the
 * portal's collision handling can be asserted. jsdom reports a 1024x768
 * viewport and zero-sized elements, so both rects are stubbed.
 */
function AnchoredMenu({
  top,
  bottom,
  left,
}: {
  top: number;
  bottom: number;
  left: number;
}) {
  const anchorRef = useRef<HTMLButtonElement>(null);

  const setAnchorRect = (node: HTMLButtonElement | null) => {
    anchorRef.current = node;
    if (!node) return;
    vi.spyOn(node, "getBoundingClientRect").mockReturnValue({
      top,
      bottom,
      left,
      right: left + 24,
      width: 24,
      height: bottom - top,
      x: left,
      y: top,
      toJSON: () => ({}),
    } as DOMRect);
  };

  return (
    <>
      <button type="button" ref={setAnchorRect} />
      <ConversationTabsContextMenu
        isOpen
        onClose={vi.fn()}
        anchorRef={anchorRef}
      />
    </>
  );
}

const renderAnchoredMenu = (rect: {
  top: number;
  bottom: number;
  left: number;
}) => {
  vi.spyOn(HTMLUListElement.prototype, "getBoundingClientRect").mockReturnValue(
    {
      width: MENU_WIDTH,
      height: MENU_HEIGHT,
      top: 0,
      bottom: MENU_HEIGHT,
      left: 0,
      right: MENU_WIDTH,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    } as DOMRect,
  );

  render(<AnchoredMenu {...rect} />);
  return document.querySelector<HTMLElement>('div[style*="--tabs-menu-left"]');
};

/** The ⋮ trigger toggles and anchors the menu, as in ConversationTabs. */
function MenuWithTrigger() {
  const [isOpen, setIsOpen] = useState(false);
  const anchorRef = useRef<HTMLButtonElement>(null);
  return (
    <>
      <button
        type="button"
        ref={anchorRef}
        data-testid="tabs-menu-trigger"
        onClick={() => setIsOpen(!isOpen)}
      />
      <ConversationTabsContextMenu
        isOpen={isOpen}
        onClose={() => setIsOpen(false)}
        ignoreOutsideClickRef={anchorRef}
        anchorRef={anchorRef}
      />
    </>
  );
}

// Stands in for a layer opened over the menu without an outside click, such
// as the command menu opened with Ctrl+K.
function LayerOverMenu({
  isOpen,
  onClose,
}: {
  isOpen: boolean;
  onClose: () => void;
}) {
  useCloseOnEscape(isOpen, onClose);
  return null;
}

describe("ConversationTabsContextMenu", () => {
  beforeEach(() => {
    localStorage.clear();
    __resetActiveStoreForTests();
    mockHasTaskList = false;
    mockProjectId = undefined;
    mockConversationPanels = [];
    useConversationStore.setState({
      selectedTab: "files",
      isRightPanelShown: true,
      hasRightPanelToggled: true,
    });
  });

  it("lists an App's panels and pins them like the conversation's own tabs", async () => {
    // Arrange
    const user = userEvent.setup();
    mockConversationPanels = [
      {
        extension: {
          name: "game-studio",
          version: "0.1.0",
          enabled: true,
          source: "github:example/apps",
          installed_at: "2026-12-01T00:00:00Z",
          install_path: "/tmp/game-studio",
        },
        tab: "app:game-studio:play",
        title: "Play",
        mount: () => undefined,
      },
    ];
    render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);

    // Act
    await user.click(
      screen.getByTestId("conversation-tabs-menu-pin-app:game-studio:play"),
    );

    // Assert
    expect(
      screen.getByTestId("conversation-tabs-menu-open-app:game-studio:play"),
    ).toHaveTextContent("Play");
    expect(
      JSON.parse(localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!)
        .unpinnedTabs,
    ).toEqual(["app:game-studio:play"]);
  });

  it("should render nothing when isOpen is false", () => {
    const { container } = render(
      <ConversationTabsContextMenu isOpen={false} onClose={vi.fn()} />,
    );

    expect(container.innerHTML).toBe("");
  });

  it("should render all default tabs when open", () => {
    render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);

    const expectedTabs = [
      "COMMON$FILES",
      "DIFF_VIEWER$COMMITS",
      "COMMON$TERMINAL",
      "COMMON$BROWSER",
      // Local planning is now supported, so the Planner tab is a default tab.
      "COMMON$PLANNER",
    ];
    for (const tab of expectedTabs) {
      expect(screen.getByText(tab)).toBeInTheDocument();
    }

    expect(screen.queryByText("FILES$DIFF_VIEW")).not.toBeInTheDocument();
  });

  it("lists the Project tab only in a project conversation", () => {
    const { unmount } = render(
      <ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />,
    );
    expect(screen.queryByText("PROJECTS$PROJECT_TAB")).not.toBeInTheDocument();
    unmount();

    mockProjectId = "aa000000000040008000000000000001";
    render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);
    expect(screen.getByText("PROJECTS$PROJECT_TAB")).toBeInTheDocument();
  });

  it("should show the Planner entry when the active backend is cloud", () => {
    seedActiveBackend({
      id: "cloud-test",
      name: "Cloud Test",
      host: "https://app.example.com",
      apiKey: "secret",
      kind: "cloud",
    });

    render(
      <ActiveBackendProvider>
        <ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />
      </ActiveBackendProvider>,
    );

    expect(screen.getByText("COMMON$PLANNER")).toBeInTheDocument();
  });

  it("should open a tab from the label button without changing pin state", async () => {
    const user = userEvent.setup();

    render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);

    await user.click(
      screen.getByTestId("conversation-tabs-menu-open-terminal"),
    );

    expect(useConversationStore.getState().selectedTab).toBe("terminal");
    const storedState = JSON.parse(
      localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!,
    );
    expect(storedState.unpinnedTabs).toEqual([]);
  });

  it("should re-pin a tab when clicking the pin control on an unpinned tab", async () => {
    const user = userEvent.setup();

    render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);

    await user.click(screen.getByTestId("conversation-tabs-menu-pin-terminal"));
    let storedState = JSON.parse(
      localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!,
    );
    expect(storedState.unpinnedTabs).toContain("terminal");

    await user.click(screen.getByTestId("conversation-tabs-menu-pin-terminal"));
    storedState = JSON.parse(
      localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!,
    );
    expect(storedState.unpinnedTabs).not.toContain("terminal");
  });

  it("should switch to another pinned tab when unpinning the currently active tab via pin control", async () => {
    const user = userEvent.setup();

    render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);

    expect(useConversationStore.getState().selectedTab).toBe("files");

    await user.click(screen.getByTestId("conversation-tabs-menu-pin-files"));

    const storeState = useConversationStore.getState();
    expect(storeState.hasRightPanelToggled).toBe(true);
    // Planner is first in the tab order, so it becomes active when files unpins.
    expect(storeState.selectedTab).toBe("planner");

    const storedState = JSON.parse(
      localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!,
    );
    expect(storedState.unpinnedTabs).toContain("files");
    expect(storedState.selectedTab).toBe("planner");
  });

  it("should not close the right panel when unpinning a non-active tab", async () => {
    const user = userEvent.setup();

    render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);

    await user.click(screen.getByTestId("conversation-tabs-menu-pin-terminal"));

    const storeState = useConversationStore.getState();
    expect(storeState.hasRightPanelToggled).toBe(true);
  });

  it.each(["tabs-menu-trigger", "conversation-tabs-menu-open-files"])(
    "closes with Escape from %s and returns focus to its trigger",
    async (focusedTestId) => {
      const user = userEvent.setup();
      render(<MenuWithTrigger />);
      const trigger = screen.getByTestId("tabs-menu-trigger");

      await user.click(trigger);
      screen.getByTestId(focusedTestId).focus();
      await user.keyboard("{Escape}");

      expect(
        screen.queryByTestId("conversation-tabs-menu-open-files"),
      ).not.toBeInTheDocument();
      expect(trigger).toHaveFocus();
    },
  );

  it("stays open while a layer opened over it takes Escape", async () => {
    const user = userEvent.setup();
    const closeLayer = vi.fn();
    const renderWithLayer = (isLayerOpen: boolean) => (
      <>
        <MenuWithTrigger />
        <LayerOverMenu isOpen={isLayerOpen} onClose={closeLayer} />
      </>
    );
    const { rerender } = render(renderWithLayer(false));
    await user.click(screen.getByTestId("tabs-menu-trigger"));
    rerender(renderWithLayer(true));

    await user.keyboard("{Escape}");
    expect(closeLayer).toHaveBeenCalledTimes(1);
    expect(
      screen.getByTestId("conversation-tabs-menu-open-files"),
    ).toBeInTheDocument();

    // Once the layer above has closed, the next Escape reaches the menu.
    rerender(renderWithLayer(false));
    await user.keyboard("{Escape}");
    expect(
      screen.queryByTestId("conversation-tabs-menu-open-files"),
    ).not.toBeInTheDocument();
  });

  describe("with tasklist", () => {
    beforeEach(() => {
      mockHasTaskList = true;
    });

    it("should show tasklist in context menu when hasTaskList is true", () => {
      render(<ConversationTabsContextMenu isOpen={true} onClose={vi.fn()} />);

      expect(screen.getByText("COMMON$TASK_LIST")).toBeInTheDocument();
    });
  });

  describe("portal placement", () => {
    it("anchors below and to the left of the trigger when the menu fits", () => {
      const portal = renderAnchoredMenu({ top: 20, bottom: 44, left: 300 });

      expect(portal?.style.getPropertyValue("--tabs-menu-top")).toBe("52px");
      expect(portal?.style.getPropertyValue("--tabs-menu-left")).toBe("300px");
      expect(portal?.style.getPropertyValue("--tabs-menu-bottom")).toBe("");
    });

    it("keeps the menu inside the viewport when the trigger hugs the right edge", () => {
      // An embedded canvas can sit hard against the viewport edge; left-aligning
      // on the trigger there would clip the labels and the pin controls.
      const portal = renderAnchoredMenu({ top: 20, bottom: 44, left: 1000 });

      // 1024 (jsdom viewport) - 220 (menu) - 8 (margin)
      expect(portal?.style.getPropertyValue("--tabs-menu-left")).toBe("796px");
    });

    it("flips above the trigger when the menu would clip at the viewport bottom", () => {
      const portal = renderAnchoredMenu({ top: 700, bottom: 724, left: 300 });

      // 768 (jsdom viewport) - 700 (trigger top) + 8 (gap)
      expect(portal?.style.getPropertyValue("--tabs-menu-bottom")).toBe("76px");
      expect(portal?.style.getPropertyValue("--tabs-menu-top")).toBe("");
    });
  });
});
