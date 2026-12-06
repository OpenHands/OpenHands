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
});
