import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { RightPanelToggle } from "#/components/features/conversation/right-panel-toggle";
import { useConversationStore } from "#/stores/conversation-store";

const CONVERSATION_ID = "conv-abc123";

const { mockNavigate, breakpointIsMobile } = vi.hoisted(() => ({
  mockNavigate: vi.fn(),
  breakpointIsMobile: { value: false },
}));

vi.mock("react-router", async (importOriginal) => {
  const actual = await importOriginal<typeof import("react-router")>();
  return {
    ...actual,
    useNavigate: () => mockNavigate,
  };
});

vi.mock("#/hooks/use-breakpoint", () => ({
  useBreakpoint: () => breakpointIsMobile.value,
}));

vi.mock("#/hooks/use-conversation-id", () => ({
  useOptionalConversationId: () => ({ conversationId: "test-conversation-id" }),
  useConversationId: () => ({ conversationId: CONVERSATION_ID }),
}));

vi.mock("#/hooks/use-is-archived-conversation", () => ({
  useIsArchivedConversation: () => false,
}));

let mockProjectId: string | undefined;
vi.mock("#/hooks/query/use-conversation-project", () => ({
  useConversationProjectId: () => mockProjectId,
}));

describe("RightPanelToggle", () => {
  beforeEach(() => {
    localStorage.clear();
    mockNavigate.mockClear();
    breakpointIsMobile.value = false;
    mockProjectId = undefined;
    useConversationStore.setState({
      selectedTab: "files",
      isRightPanelShown: true,
      hasRightPanelToggled: true,
    });
  });

  it("should render the toggle button", () => {
    render(<RightPanelToggle />);
    expect(screen.getByTestId("right-panel-toggle")).toBeInTheDocument();
  });

  it("should hide the panel when clicked while panel is open", async () => {
    const user = userEvent.setup();

    render(<RightPanelToggle />);

    const button = screen.getByTestId("right-panel-toggle");
    await user.click(button);

    const storeState = useConversationStore.getState();
    expect(storeState.hasRightPanelToggled).toBe(false);
    expect(storeState.isRightPanelShown).toBe(false);

    const storedState = JSON.parse(
      localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!,
    );
    expect(storedState.rightPanelShown).toBe(false);
  });

  it("should show the panel when clicked while panel is hidden", async () => {
    const user = userEvent.setup();

    useConversationStore.setState({
      isRightPanelShown: false,
      hasRightPanelToggled: false,
    });

    render(<RightPanelToggle />);

    const button = screen.getByTestId("right-panel-toggle");
    await user.click(button);

    const storeState = useConversationStore.getState();
    expect(storeState.hasRightPanelToggled).toBe(true);
    expect(storeState.isRightPanelShown).toBe(true);

    const storedState = JSON.parse(
      localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!,
    );
    expect(storedState.rightPanelShown).toBe(true);
  });

  it("should have aria-pressed attribute reflecting panel state on desktop", () => {
    const { unmount } = render(<RightPanelToggle />);
    expect(screen.getByTestId("right-panel-toggle")).toHaveAttribute(
      "aria-pressed",
      "true",
    );

    unmount();

    useConversationStore.setState({ isRightPanelShown: false });
    render(<RightPanelToggle />);
    expect(screen.getByTestId("right-panel-toggle")).toHaveAttribute(
      "aria-pressed",
      "false",
    );
  });

  it("navigates to the full-screen panel route on mobile", async () => {
    breakpointIsMobile.value = true;
    const user = userEvent.setup();

    useConversationStore.setState({
      isRightPanelShown: false,
      hasRightPanelToggled: false,
    });

    render(<RightPanelToggle />);

    await user.click(screen.getByTestId("right-panel-toggle"));

    expect(mockNavigate).toHaveBeenCalledWith(
      `/conversations/${CONVERSATION_ID}/panel`,
    );
    const storeState = useConversationStore.getState();
    expect(storeState.hasRightPanelToggled).toBe(true);
    expect(storeState.isRightPanelShown).toBe(true);
  });

  describe("in a project conversation", () => {
    const openFrom = async (selectedTab: "files" | "browser" | null) => {
      mockProjectId = "aa000000000040008000000000000001";
      useConversationStore.setState({
        selectedTab,
        isRightPanelShown: false,
        hasRightPanelToggled: false,
      });
      render(<RightPanelToggle />);
      await userEvent.setup().click(screen.getByTestId("right-panel-toggle"));
    };

    it("opens on the Project tab instead of a hidden one", async () => {
      await openFrom("files");
      expect(useConversationStore.getState().selectedTab).toBe("project");
      const storedState = JSON.parse(
        localStorage.getItem(`conversation-state-${CONVERSATION_ID}`)!,
      );
      expect(storedState.selectedTab).toBe("project");
    });

    it("opens on the Project tab when none was used", async () => {
      await openFrom(null);
      expect(useConversationStore.getState().selectedTab).toBe("project");
    });

    it("keeps a tab the project shows", async () => {
      await openFrom("browser");
      expect(useConversationStore.getState().selectedTab).toBe("browser");
    });
  });
});
