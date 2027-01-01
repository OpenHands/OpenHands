import React from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import AgentServerGitService from "#/api/git-service/agent-server-git-service.api";
import type { GitChange } from "#/api/open-hands.types";
import { useConversationOverviewGitDiffStats } from "#/hooks/use-conversation-overview-git-diff-stats";

const conversation = {
  conversation_url: "https://runtime.example.test/conversations/conversation-1",
  session_api_key: "session-key",
  selected_repository: "OpenHands/agent-canvas",
  workspace: { working_dir: "/workspace/agent-canvas" },
};

vi.mock("#/hooks/use-conversation-id", () => ({
  useConversationId: () => ({ conversationId: "conversation-1" }),
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({ data: conversation }),
}));

vi.mock("#/hooks/use-runtime-is-ready", () => ({
  useRuntimeIsReady: () => true,
}));

const getGitChanges = vi.spyOn(AgentServerGitService, "getGitChanges");
const getGitChangeDiff = vi.spyOn(AgentServerGitService, "getGitChangeDiff");

const EDITED_A_DIFF = {
  original: "alpha\nbravo\ncharlie\ndelta",
  modified: "alpha\nBRAVO\ncharlie\nDELTA",
};

const EDITED_B_DIFF = {
  original: "one\ntwo\nthree\nfour",
  modified: "ONE\ntwo\nthree\nFOUR",
};

const DELETED_DIFF = {
  original: "import os\n\n\ndef legacy():\n    return os.getcwd()",
  modified: "",
};

const CHANGES: GitChange[] = [
  { path: "src/edited-a.ts", status: "M" },
  { path: "src/edited-b.ts", status: "M" },
  { path: "src/old-module.py", status: "D" },
];

function prepareHook() {
  getGitChanges.mockReset();
  getGitChangeDiff.mockReset();

  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        gcTime: Number.POSITIVE_INFINITY,
      },
    },
  });

  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );

  return { queryClient, wrapper };
}

describe("useConversationOverviewGitDiffStats", () => {
  it("counts a deleted file's lines as deletions in the Changes totals", async () => {
    // Arrange: the server diffs a working-tree deletion against its base text.
    const { wrapper } = prepareHook();
    getGitChanges.mockResolvedValue(CHANGES);
    getGitChangeDiff.mockImplementation(async (_id, _url, _key, path) => {
      if (path.endsWith("src/old-module.py")) return DELETED_DIFF;
      if (path.endsWith("src/edited-a.ts")) return EDITED_A_DIFF;
      return EDITED_B_DIFF;
    });

    // Act
    const { result } = renderHook(() => useConversationOverviewGitDiffStats(), {
      wrapper,
    });

    // Assert: two edited files add/remove 4 lines each, and the deleted file
    // removes its 5 base lines, matching `git diff --stat`.
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current).toMatchObject({
      additions: 4,
      deletions: 9,
      changeCount: 3,
      isError: false,
    });
    expect(getGitChangeDiff).toHaveBeenCalledWith(
      "conversation-1",
      conversation.conversation_url,
      "session-key",
      "/workspace/agent-canvas/src/old-module.py",
    );
  });

  it("keeps the other files' totals and no error when one diff request fails", async () => {
    // Arrange: the deleted file's request fails, but the edited files resolve.
    const { wrapper } = prepareHook();
    getGitChanges.mockResolvedValue(CHANGES);
    getGitChangeDiff.mockImplementation(async (_id, _url, _key, path) => {
      if (path.endsWith("src/old-module.py")) {
        throw new Error("diff request failed");
      }
      if (path.endsWith("src/edited-a.ts")) return EDITED_A_DIFF;
      return EDITED_B_DIFF;
    });

    // Act
    const { result } = renderHook(() => useConversationOverviewGitDiffStats(), {
      wrapper,
    });

    // Assert: the successful files still count and the row has no error state.
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current).toMatchObject({
      additions: 4,
      deletions: 4,
      changeCount: 3,
      isError: false,
    });
    expect(getGitChangeDiff).toHaveBeenCalledWith(
      "conversation-1",
      conversation.conversation_url,
      "session-key",
      "/workspace/agent-canvas/src/old-module.py",
    );
  });

  it("does not count a deleted binary file's decoded content as deletions", async () => {
    // Arrange: a deleted binary blob decodes with replacement characters and
    // a NUL byte instead of producing text lines.
    const { wrapper } = prepareHook();
    getGitChanges.mockResolvedValue([
      { path: "assets/logo.png", status: "D" },
      { path: "src/edited-a.ts", status: "M" },
    ]);
    getGitChangeDiff.mockImplementation(async (_id, _url, _key, path) => {
      if (path.endsWith("assets/logo.png")) {
        return { original: "PNG\uFFFD\uFFFDIHDR\u0000\u0001", modified: "" };
      }
      return EDITED_A_DIFF;
    });

    // Act
    const { result } = renderHook(() => useConversationOverviewGitDiffStats(), {
      wrapper,
    });

    // Assert: only the edited file contributes lines.
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current).toMatchObject({
      additions: 2,
      deletions: 2,
      changeCount: 2,
      isError: false,
    });
  });

  it("does not count a rename that the agent server reports without edits", async () => {
    // Arrange: Git's rename detection reports a MOVED change, whose diff holds
    // the old and the new blob.
    const content = "export const value = 1;\n";
    const { wrapper } = prepareHook();
    getGitChanges.mockResolvedValue([{ path: "src/new-name.ts", status: "R" }]);
    getGitChangeDiff.mockResolvedValue({
      original: content,
      modified: content,
    });

    // Act
    const { result } = renderHook(() => useConversationOverviewGitDiffStats(), {
      wrapper,
    });

    // Assert: a 100% rename has no line changes in git.
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current).toMatchObject({
      additions: 0,
      deletions: 0,
      changeCount: 1,
      isError: false,
    });
  });

  it("does not pair a deleted and an added file by their returned contents", async () => {
    // Arrange: a renamed file whose formatter added the missing final newline.
    // The server strips final line terminators, so both sides arrive equal,
    // but Git replaced the last line: equal strings do not prove a rename.
    const returned = "export const a = 1;\nexport const b = 2;";
    const { wrapper } = prepareHook();
    getGitChanges.mockResolvedValue([
      { path: "src/old-name.ts", status: "D" },
      { path: "src/new-name.ts", status: "A" },
    ]);
    getGitChangeDiff.mockImplementation(async (_id, _url, _key, path) => {
      if (path.endsWith("src/old-name.ts")) {
        return { original: returned, modified: "" };
      }
      return { original: "", modified: returned };
    });

    // Act
    const { result } = renderHook(() => useConversationOverviewGitDiffStats(), {
      wrapper,
    });

    // Assert: both sides keep their lines instead of disappearing.
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current).toMatchObject({
      additions: 2,
      deletions: 2,
      changeCount: 2,
      isError: false,
    });
  });

  it("counts a rename whose content changed", async () => {
    // Arrange: the added content differs, so git reports the edit rather than
    // a pure rename.
    const original = "export const a = 1;\nexport const b = 2;";
    const modified = "export const a = 1;\nexport const b = 3;";
    const { wrapper } = prepareHook();
    getGitChanges.mockResolvedValue([
      { path: "src/old-name.ts", status: "D" },
      { path: "src/new-name.ts", status: "A" },
    ]);
    getGitChangeDiff.mockImplementation(async (_id, _url, _key, path) => {
      if (path.endsWith("src/old-name.ts")) {
        return { original, modified: "" };
      }
      return { original: "", modified };
    });

    // Act
    const { result } = renderHook(() => useConversationOverviewGitDiffStats(), {
      wrapper,
    });

    // Assert: keep the existing per-file behavior for a modified rename.
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(result.current).toMatchObject({
      additions: 2,
      deletions: 2,
      changeCount: 2,
      isError: false,
    });
  });
});
