import { beforeEach, describe, expect, it, vi } from "vitest";

import ConversationService from "#/api/conversation-service/conversation-service.api";
import {
  CANVAS_UI_CLIENT_ACTION_KIND,
  CANVAS_UI_CLIENT_TOOL_NAME,
  LEGACY_CANVAS_UI_TOOL_NAME,
} from "#/constants/canvas-ui";
import {
  handleCanvasUIAction,
  openWorkspaceFile,
  subscribeToPanelReveal,
} from "#/services/canvas-ui";
import { useConversationStore } from "#/stores/conversation-store";
import { useFilesTabStore } from "#/stores/files-tab-store";
import { useWorkspaceMutationCounter } from "#/stores/use-workspace-mutation-counter";
import type { CanvasUIAction } from "#/types/agent-server/core";
import { isCanvasUIActionEvent } from "#/types/agent-server/type-guards";
import {
  getConversationState,
  setConversationState,
} from "#/utils/conversation-local-storage";

// Helper: build a CanvasUIAction without repeating the literal `kind`
// discriminator in every test case.
function action(overrides: Partial<CanvasUIAction>): CanvasUIAction {
  return { kind: "CanvasUIAction", ...overrides } as CanvasUIAction;
}

describe("handleCanvasUIAction", () => {
  beforeEach(() => {
    localStorage.clear();
    ConversationService.setCurrentConversation(null);
    useConversationStore.setState({
      selectedTab: null,
      isRightPanelShown: false,
      hasRightPanelToggled: false,
    });
    useFilesTabStore.setState({
      selectedPath: null,
      selectedConversationId: null,
      openPaths: [],
    });
  });

  it("navigate_to_file selects the files tab, reveals the panel, and sets selectedPath", () => {
    handleCanvasUIAction(
      action({ command: "navigate_to_file", path: "docs/intro.html" }),
      "conv-1",
    );

    const conv = useConversationStore.getState();
    expect(conv.selectedTab).toBe("files");
    expect(conv.isRightPanelShown).toBe(true);
    expect(useFilesTabStore.getState().selectedPath).toBe("docs/intro.html");
    expect(useFilesTabStore.getState().selectedConversationId).toBe("conv-1");
    expect(useFilesTabStore.getState().openPaths).toEqual(["docs/intro.html"]);
  });

  it("show_preview selects the files tab and the requested path", () => {
    handleCanvasUIAction(
      action({ command: "show_preview", path: "report.html" }),
    );

    expect(useConversationStore.getState().selectedTab).toBe("files");
    expect(useFilesTabStore.getState().selectedPath).toBe("report.html");
  });

  it("open_tab switches to a valid tab without touching selectedPath", () => {
    handleCanvasUIAction(action({ command: "open_tab", tab: "terminal" }));

    expect(useConversationStore.getState().selectedTab).toBe("terminal");
    expect(useFilesTabStore.getState().selectedPath).toBeNull();
  });

  it("open_tab persists the agent's tab for the conversation, as a user tab click does", () => {
    handleCanvasUIAction(
      action({ command: "open_tab", tab: "terminal" }),
      "conv-1",
    );

    expect(getConversationState("conv-1").selectedTab).toBe("terminal");
  });

  it("asks panel-reveal subscribers to show the drawer until they unsubscribe", () => {
    const onReveal = vi.fn();
    const unsubscribe = subscribeToPanelReveal(onReveal);

    handleCanvasUIAction(
      action({ command: "open_tab", tab: "terminal" }),
      "conv-1",
    );
    expect(onReveal).toHaveBeenCalledTimes(1);

    unsubscribe();
    handleCanvasUIAction(
      action({ command: "navigate_to_file", path: "src/calc.py" }),
      "conv-1",
    );
    expect(onReveal).toHaveBeenCalledTimes(1);
  });

  it("open_tab ignores unknown tab values and surfaces a warning for debuggability", () => {
    const onReveal = vi.fn();
    const unsubscribe = subscribeToPanelReveal(onReveal);
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});

    try {
      handleCanvasUIAction(action({ command: "open_tab", tab: "not_a_tab" }));

      expect(useConversationStore.getState().selectedTab).toBeNull();
      expect(useConversationStore.getState().isRightPanelShown).toBe(false);
      expect(warnSpy).toHaveBeenCalledWith(
        expect.stringContaining("not_a_tab"),
      );
      expect(onReveal).not.toHaveBeenCalled();
    } finally {
      warnSpy.mockRestore();
      unsubscribe();
    }
  });

  it("open_tab routes the removed vscode tab to files", () => {
    handleCanvasUIAction(action({ command: "open_tab", tab: "vscode" }));

    expect(useConversationStore.getState().selectedTab).toBe("files");
    expect(useConversationStore.getState().isRightPanelShown).toBe(true);
    expect(useFilesTabStore.getState().selectedPath).toBeNull();
  });

  it("navigate_to_file leaves selectedPath alone when no path is supplied", () => {
    useFilesTabStore.setState({ selectedPath: "previous.txt" });

    handleCanvasUIAction(action({ command: "navigate_to_file", path: null }));

    expect(useFilesTabStore.getState().selectedPath).toBe("previous.txt");
    expect(useConversationStore.getState().selectedTab).toBe("files");
  });

  it("strips the conversation working dir from absolute host paths", () => {
    ConversationService.setCurrentConversation({
      id: "conv-abs",
      workspace: { working_dir: "/Users/me/ws" },
    } as never);

    handleCanvasUIAction(
      action({
        command: "navigate_to_file",
        path: "/Users/me/ws/agentic_ai.docx",
      }),
      "conv-abs",
    );

    expect(useFilesTabStore.getState().selectedPath).toBe("agentic_ai.docx");
  });

  it("strips a nested /workspace working dir before selecting the file", () => {
    ConversationService.setCurrentConversation({
      id: "conv-nested",
      workspace: { working_dir: "/workspace/project/packages/app" },
    } as never);

    handleCanvasUIAction(
      action({
        command: "navigate_to_file",
        path: "/workspace/project/packages/app/src/index.ts",
      }),
      "conv-nested",
    );

    expect(useFilesTabStore.getState().selectedPath).toBe("src/index.ts");
  });
});

describe("openWorkspaceFile", () => {
  beforeEach(() => {
    localStorage.clear();
    ConversationService.setCurrentConversation(null);
    useConversationStore.setState({
      selectedTab: null,
      isRightPanelShown: false,
      hasRightPanelToggled: false,
    });
    useFilesTabStore.setState({
      selectedPath: null,
      selectedConversationId: null,
      openPaths: [],
    });
  });

  it("delegates to navigate_to_file with the active conversation and bumps the workspace mutation counter", () => {
    ConversationService.setCurrentConversation({
      id: "conv-1",
      workspace: { working_dir: "/Users/me/project" },
    } as never);
    setConversationState("conv-1", { selectedTab: "terminal" });
    useWorkspaceMutationCounter.setState({ count: 3 });

    openWorkspaceFile("/Users/me/project/test.md");

    expect(useConversationStore.getState().selectedTab).toBe("files");
    expect(useConversationStore.getState().isRightPanelShown).toBe(true);
    expect(useFilesTabStore.getState().selectedPath).toBe("test.md");
    expect(useFilesTabStore.getState().selectedConversationId).toBe("conv-1");
    expect(useFilesTabStore.getState().openPaths).toEqual(["test.md"]);
    expect(getConversationState("conv-1").selectedTab).toBe("files");
    expect(useWorkspaceMutationCounter.getState().count).toBe(4);
  });
});

describe("isCanvasUIActionEvent", () => {
  function makeActionEvent(overrides: Record<string, unknown> = {}) {
    return {
      id: "evt-1",
      timestamp: "2026-05-13T00:00:00Z",
      source: "agent",
      action: { kind: "CanvasUIAction" },
      tool_name: LEGACY_CANVAS_UI_TOOL_NAME,
      tool_call_id: "call-1",
      ...overrides,
    };
  }

  it.each([
    ["CanvasUIAction", LEGACY_CANVAS_UI_TOOL_NAME],
    [CANVAS_UI_CLIENT_ACTION_KIND, CANVAS_UI_CLIENT_TOOL_NAME],
  ])("returns true for a %s ActionEvent from %s", (kind, toolName) => {
    expect(
      isCanvasUIActionEvent(
        makeActionEvent({
          action: { kind, command: "open_tab" },
          tool_name: toolName,
        }) as never,
      ),
    ).toBe(true);
  });

  it("returns false when tool_name belongs to a different tool", () => {
    expect(
      isCanvasUIActionEvent(
        makeActionEvent({ tool_name: "execute_bash" }) as never,
      ),
    ).toBe(false);
  });

  it("returns false for a non-action event (no action field)", () => {
    const observationEvent = {
      id: "evt-2",
      timestamp: "2026-05-13T00:00:00Z",
      source: "environment",
      observation: { kind: "ExecuteBashObservation" },
      tool_name: LEGACY_CANVAS_UI_TOOL_NAME,
      tool_call_id: "call-1",
    };

    expect(isCanvasUIActionEvent(observationEvent as never)).toBe(false);
  });
});
