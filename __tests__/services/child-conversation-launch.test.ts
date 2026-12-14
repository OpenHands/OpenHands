import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  CHILD_CONVERSATION_RESULT_PREFIX,
  LAUNCH_CHILD_CONVERSATION_ACTION_KIND,
  LAUNCH_CHILD_CONVERSATION_TOOL_NAME,
} from "#/constants/child-conversation";
import {
  getStoredConversationMetadata,
  setStoredConversationMetadata,
} from "#/api/conversation-metadata-store";
import { getQueryClient } from "#/query-client-config";
import { useGoalStore } from "#/stores/goal-store";
import type { LaunchChildConversationAction } from "#/types/agent-server/core";
import { isLaunchChildConversationActionEvent } from "#/types/agent-server/type-guards";
import {
  handleLaunchChildConversationAction,
  type LaunchChildConversationResult,
} from "#/services/child-conversation-launch";

const {
  mockCreateConversation,
  mockResolveWorkingDir,
  mockSendMessage,
  mockUpdateTitle,
  mockCreateCloudAppConversation,
  mockGetCloudStartTask,
  mockPickCloudBackend,
  mockGetCachedAgentServerVersion,
  mockGetSettings,
  mockListMetaProfiles,
  mockBatchGetAppConversations,
  mockListAgentProfiles,
  mockListLlmProfiles,
  mockSupportsLaunchLlmOverride,
  mockGetRuntimeConversation,
  mockSearchEvents,
  mockInterruptConversation,
  mockDeleteConversation,
  mockBatchGetCloudConversations,
} = vi.hoisted(() => ({
  mockCreateConversation: vi.fn(),
  mockResolveWorkingDir: vi.fn(),
  mockSendMessage: vi.fn(),
  mockUpdateTitle: vi.fn(),
  mockCreateCloudAppConversation: vi.fn(),
  mockGetCloudStartTask: vi.fn(),
  mockPickCloudBackend: vi.fn(),
  mockGetCachedAgentServerVersion: vi.fn(),
  mockGetSettings: vi.fn(),
  mockListMetaProfiles: vi.fn(),
  mockBatchGetAppConversations: vi.fn(),
  mockListAgentProfiles: vi.fn(),
  mockListLlmProfiles: vi.fn(),
  mockSupportsLaunchLlmOverride: vi.fn(),
  mockGetRuntimeConversation: vi.fn(),
  mockSearchEvents: vi.fn(),
  mockInterruptConversation: vi.fn(),
  mockDeleteConversation: vi.fn(),
  mockBatchGetCloudConversations: vi.fn(),
}));

vi.mock(
  "#/hooks/use-migrate-default-agent-profile",
  async (importOriginal) => ({
    ...(await importOriginal<
      typeof import("#/hooks/use-migrate-default-agent-profile")
    >()),
    ensureDefaultAgentProfileMigrated: vi.fn().mockResolvedValue(true),
  }),
);

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: {
      createConversation: mockCreateConversation,
      resolveConversationWorkingDir: mockResolveWorkingDir,
      sendMessage: mockSendMessage,
      updateConversationTitle: mockUpdateTitle,
      batchGetAppConversations: mockBatchGetAppConversations,
      getRuntimeConversation: mockGetRuntimeConversation,
      searchEvents: mockSearchEvents,
      interruptConversation: mockInterruptConversation,
      deleteConversation: mockDeleteConversation,
    },
  }),
);

vi.mock(
  "#/api/agent-profiles-service/agent-profiles-service.api",
  async (importOriginal) => ({
    ...(await importOriginal<
      typeof import("#/api/agent-profiles-service/agent-profiles-service.api")
    >()),
    default: { listProfiles: mockListAgentProfiles, getProfile: vi.fn() },
  }),
);

vi.mock("#/api/profiles-service/profiles-service.api", () => ({
  default: { listProfiles: mockListLlmProfiles },
}));

vi.mock("#/api/agent-server-adapter", async (importOriginal) => ({
  ...(await importOriginal<typeof import("#/api/agent-server-adapter")>()),
  backendSupportsLaunchLlmOverride: mockSupportsLaunchLlmOverride,
}));

vi.mock("#/api/cloud/conversation-service.api", () => ({
  batchGetCloudConversations: mockBatchGetCloudConversations,
  createCloudAppConversation: mockCreateCloudAppConversation,
  getCloudAppConversationStartTask: mockGetCloudStartTask,
  pickCloudBackendForLaunch: mockPickCloudBackend,
}));

vi.mock("#/api/agent-server-compatibility", () => ({
  getCachedAgentServerVersion: mockGetCachedAgentServerVersion,
  compareAgentServerVersions: (actual: string, required: string) => {
    const parse = (v: string) => v.split(".").map(Number);
    const [a, b] = [parse(actual), parse(required)];
    for (let i = 0; i < 3; i += 1) {
      if (a[i] > b[i]) return 1;
      if (a[i] < b[i]) return -1;
    }
    return 0;
  },
}));

vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: vi.fn(),
  displaySuccessToast: vi.fn(),
  displaySuccessToastWithLink: vi.fn(),
}));

vi.mock("#/api/settings-service/settings-service.api", () => ({
  default: { getSettings: mockGetSettings },
}));

vi.mock("#/api/meta-profiles-service/meta-profiles-service.api", () => ({
  default: { listMetaProfiles: mockListMetaProfiles },
}));

const PARENT_ID = "parent-conversation-id";

function action(
  overrides: Partial<LaunchChildConversationAction>,
): LaunchChildConversationAction {
  return {
    kind: LAUNCH_CHILD_CONVERSATION_ACTION_KIND,
    target: "local",
    task: "Add a regression test for the parser",
    ...overrides,
  } as LaunchChildConversationAction;
}

/** Read back the JSON payload the service posted into the parent conversation. */
function reportedResult(): LaunchChildConversationResult {
  const [, message] = mockSendMessage.mock.calls.at(-1) as [
    string,
    { content: { text: string }[] },
  ];
  return JSON.parse(
    message.content[0].text.slice(CHILD_CONVERSATION_RESULT_PREFIX.length),
  );
}

function finishActionEvent(message: string) {
  return {
    id: "finish-event",
    timestamp: "2026-12-15T00:00:00Z",
    source: "agent",
    action: { kind: "FinishAction", message },
    tool_name: "finish",
    tool_call_id: "finish-call",
  };
}

let toolCall = 0;
const nextToolCallId = () => {
  toolCall += 1;
  return `tool-call-${toolCall}`;
};

/** The repo fields the parent's metadata hands down to its children. */
const PARENT_REPO_METADATA = {
  selected_repository: "octocat/hello-world",
  selected_branch: "main",
  git_provider: null,
};

/**
 * Give the parent a repository/workspace, which is what marks its workspace as
 * able to host a worktree. Without stored metadata the parent is a scratch
 * directory and the worktree is skipped.
 */
function seedWorktreeCapableParent() {
  setStoredConversationMetadata(PARENT_ID, {
    ...PARENT_REPO_METADATA,
    selected_workspace: "/Users/jane/projects/foo",
  });
}

describe("handleLaunchChildConversationAction", () => {
  beforeEach(() => {
    window.localStorage.clear();
    useGoalStore.setState({ statusByConversation: {} });
    vi.clearAllMocks();
    mockResolveWorkingDir.mockResolvedValue("/Users/jane/projects/foo");
    mockCreateConversation.mockResolvedValue({
      id: "start-task-id",
      app_conversation_id: "child-id",
      status: "READY",
    });
    mockUpdateTitle.mockResolvedValue(undefined);
    mockSendMessage.mockResolvedValue(undefined);
    mockGetCachedAgentServerVersion.mockReturnValue("1.37.1");
    mockGetSettings.mockResolvedValue({
      run_router_at_conversation_start: false,
    });
    mockListMetaProfiles.mockResolvedValue({
      meta_profiles: [],
      active_meta_profile: null,
    });
    mockBatchGetAppConversations.mockResolvedValue([]);
    mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
    mockSearchEvents.mockResolvedValue({ items: [], next_page_id: null });
    mockInterruptConversation.mockResolvedValue(undefined);
    mockDeleteConversation.mockResolvedValue(undefined);
    mockBatchGetCloudConversations.mockResolvedValue([]);
    getQueryClient().clear();
    // A parent without a recorded profile launches its child from the active
    // one, the seeded `default` here.
    mockListAgentProfiles.mockResolvedValue({
      profiles: [
        {
          id: "profile-default",
          name: "default",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: "default",
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: "profile-default",
    });
    mockListLlmProfiles.mockResolvedValue({
      profiles: [],
      active_profile: null,
    });
    mockSupportsLaunchLlmOverride.mockResolvedValue(true);
  });

  describe("parameter validation", () => {
    // `enum` is advertised to the LLM but dropped when the agent-server builds
    // the action model, so these values arrive intact and must be caught here.
    it.each([
      [
        "an unknown target",
        { target: "clould" },
        '`target` must be exactly "local" or "cloud"',
      ],
      [
        "an unknown isolation",
        { isolation: "worktre" },
        '`isolation` must be exactly "worktree" or "shared"',
      ],
      [
        "a repository on a local target",
        { target: "local", repository: "octocat/hello-world" },
        "A local child always runs in this conversation's workspace",
      ],
      [
        "an isolation on a cloud target",
        { target: "cloud", isolation: "worktree" },
        "Cloud children always run in their own isolated sandbox",
      ],
      [
        "a branch without a repository",
        { target: "cloud", branch: "main" },
        'Pass `repository` as "owner/repo" alongside `branch`',
      ],
      [
        "an empty task",
        { task: "   " },
        "`task` must be a self-contained brief",
      ],
      [
        "a zero timeout_seconds",
        { wait_for_response: true, timeout_seconds: 0 },
        "`timeout_seconds` must be a positive number",
      ],
      [
        "a negative timeout_seconds",
        { wait_for_response: true, timeout_seconds: -10 },
        "`timeout_seconds` must be a positive number",
      ],
      [
        "a non-numeric timeout_seconds",
        { wait_for_response: true, timeout_seconds: Number.NaN },
        "`timeout_seconds` must be a positive number",
      ],
      [
        "delete_on_finish on a cloud target",
        { target: "cloud", wait_for_response: true, delete_on_finish: true },
        'only supported for target="local"',
      ],
      [
        "delete_on_timeout on a cloud target",
        { target: "cloud", wait_for_response: true, delete_on_timeout: true },
        'only supported for target="local"',
      ],
    ])(
      "rejects %s with corrective guidance and launches nothing",
      async (_label, overrides, guidance) => {
        await handleLaunchChildConversationAction(
          action(overrides),
          PARENT_ID,
          nextToolCallId(),
        );

        const result = reportedResult();
        expect(result.status).toBe("error");
        expect(result.status === "error" && result.guidance).toContain(
          guidance,
        );
        expect(mockCreateConversation).not.toHaveBeenCalled();
        expect(mockCreateCloudAppConversation).not.toHaveBeenCalled();
      },
    );
  });

  describe("wait_for_response and cleanup", () => {
    beforeEach(() => {
      seedWorktreeCapableParent();
    });

    it("launches immediately without waiting when wait_for_response is omitted", async () => {
      await handleLaunchChildConversationAction(
        action({ timeout_seconds: 0, delete_on_finish: true }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockGetRuntimeConversation).not.toHaveBeenCalled();
      expect(mockSearchEvents).not.toHaveBeenCalled();
      const result = reportedResult();
      expect(result).toMatchObject({
        status: "launched",
        conversation_id: "child-id",
      });
      expect(result).not.toHaveProperty("finished");
    });

    it("waits for the child to finish and returns its finish message", async () => {
      vi.useFakeTimers();
      try {
        mockGetRuntimeConversation
          .mockResolvedValueOnce({ status: "running" })
          .mockResolvedValueOnce({ status: "finished" });
        mockSearchEvents.mockResolvedValue({
          items: [finishActionEvent("Unit tests added and all passing.")],
          next_page_id: null,
        });

        const pending = handleLaunchChildConversationAction(
          action({ wait_for_response: true }),
          PARENT_ID,
          nextToolCallId(),
        );
        await vi.advanceTimersByTimeAsync(0);
        await vi.advanceTimersByTimeAsync(1_000);
        await pending;
      } finally {
        vi.useRealTimers();
      }

      const result = reportedResult();
      expect(result).toMatchObject({
        conversation_id: "child-id",
        finished: true,
        finish_message: "Unit tests added and all passing.",
        cleanup_outcome: "retained",
      });
      expect(mockSearchEvents).toHaveBeenCalledWith(
        "child-id",
        null,
        null,
        expect.objectContaining({
          sortOrder: "TIMESTAMP_DESC",
          limit: 100,
        }),
      );
      expect(mockDeleteConversation).not.toHaveBeenCalled();
    });

    it("paginates finish events newest-first until it finds the FinishAction", async () => {
      mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
      mockSearchEvents
        .mockResolvedValueOnce({ items: [], next_page_id: "page-2" })
        .mockResolvedValueOnce({
          items: [finishActionEvent("Found on the next page.")],
          next_page_id: null,
        });

      await handleLaunchChildConversationAction(
        action({ wait_for_response: true }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        finished: true,
        finish_message: "Found on the next page.",
      });
      expect(mockSearchEvents).toHaveBeenNthCalledWith(
        1,
        "child-id",
        null,
        null,
        expect.objectContaining({ sortOrder: "TIMESTAMP_DESC" }),
      );
      expect(mockSearchEvents).toHaveBeenNthCalledWith(
        2,
        "child-id",
        null,
        null,
        expect.objectContaining({
          sortOrder: "TIMESTAMP_DESC",
          pageId: "page-2",
        }),
      );
    });

    it("deletes the child after capturing its finish message when delete_on_finish is true", async () => {
      mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
      mockSearchEvents.mockResolvedValue({
        items: [finishActionEvent("Implementation complete.")],
        next_page_id: null,
      });

      await handleLaunchChildConversationAction(
        action({ wait_for_response: true, delete_on_finish: true }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        finished: true,
        finish_message: "Implementation complete.",
        cleanup_outcome: "deleted",
      });
      expect(mockDeleteConversation).toHaveBeenCalledWith("child-id");
    });

    it("reports delete failed while still returning the finish message", async () => {
      mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
      mockSearchEvents.mockResolvedValue({
        items: [finishActionEvent("Captured before cleanup.")],
        next_page_id: null,
      });
      mockDeleteConversation.mockRejectedValueOnce(new Error("cannot delete"));

      await handleLaunchChildConversationAction(
        action({ wait_for_response: true, delete_on_finish: true }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        finished: true,
        finish_message: "Captured before cleanup.",
        cleanup_outcome: "delete failed",
      });
    });

    it("returns an error when the child finish events cannot be read", async () => {
      mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
      mockSearchEvents.mockRejectedValueOnce(new Error("events unavailable"));

      await handleLaunchChildConversationAction(
        action({ wait_for_response: true, delete_on_finish: true }),
        PARENT_ID,
        nextToolCallId(),
      );

      const result = reportedResult();
      expect(result.status).toBe("error");
      expect(result.status === "error" && result.conversation_id).toBe(
        "child-id",
      );
      expect(result.status === "error" && result.error).toContain(
        "could not be read",
      );
      expect(result.status === "error" && result.error).not.toContain(
        "without a finish message",
      );
      expect(mockDeleteConversation).not.toHaveBeenCalled();
    });

    it("checks status once more after the final delay before timing out", async () => {
      vi.useFakeTimers();
      try {
        mockGetRuntimeConversation
          .mockResolvedValueOnce({ status: "running" })
          .mockResolvedValueOnce({ status: "finished" });
        mockSearchEvents.mockResolvedValue({
          items: [finishActionEvent("Finished at the deadline.")],
          next_page_id: null,
        });

        const pending = handleLaunchChildConversationAction(
          action({ wait_for_response: true, timeout_seconds: 0.05 }),
          PARENT_ID,
          nextToolCallId(),
        );
        await vi.advanceTimersByTimeAsync(0);
        await vi.advanceTimersByTimeAsync(50);
        await pending;
      } finally {
        vi.useRealTimers();
      }

      expect(reportedResult()).toMatchObject({
        finished: true,
        finish_message: "Finished at the deadline.",
      });
    });

    it("returns an error when the child finishes without a finish message", async () => {
      mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
      mockSearchEvents.mockResolvedValue({ items: [], next_page_id: null });

      await handleLaunchChildConversationAction(
        action({ wait_for_response: true }),
        PARENT_ID,
        nextToolCallId(),
      );

      const result = reportedResult();
      expect(result.status).toBe("error");
      expect(result.status === "error" && result.conversation_id).toBe(
        "child-id",
      );
      expect(result.status === "error" && result.error).toContain(
        "without a finish message",
      );
    });

    it.each(["error", "stuck"] as const)(
      "returns an error when the child stops with %s status",
      async (status) => {
        mockGetRuntimeConversation.mockResolvedValue({ status });

        await handleLaunchChildConversationAction(
          action({ wait_for_response: true }),
          PARENT_ID,
          nextToolCallId(),
        );

        const result = reportedResult();
        expect(result.status).toBe("error");
        expect(result.status === "error" && result.conversation_id).toBe(
          "child-id",
        );
        expect(result.status === "error" && result.error).toContain(status);
      },
    );

    it("stops and deletes the child on timeout when delete_on_timeout is true", async () => {
      mockGetRuntimeConversation.mockResolvedValue({ status: "running" });

      await handleLaunchChildConversationAction(
        action({
          wait_for_response: true,
          timeout_seconds: 0.05,
          delete_on_timeout: true,
        }),
        PARENT_ID,
        nextToolCallId(),
      );

      const result = reportedResult();
      expect(result.status).toBe("error");
      expect(result.status === "error" && result.conversation_id).toBe(
        "child-id",
      );
      expect(result.status === "error" && result.error).toMatch(/timed out/i);
      expect(result.status === "error" && result.cleanup_outcome).toBe(
        "deleted",
      );
      expect(mockInterruptConversation).toHaveBeenCalledWith(
        "child-id",
        null,
        null,
      );
      expect(mockDeleteConversation).toHaveBeenCalledWith("child-id");
    });

    it("leaves the child running on timeout when delete_on_timeout is false", async () => {
      mockGetRuntimeConversation.mockResolvedValue({ status: "running" });

      await handleLaunchChildConversationAction(
        action({
          wait_for_response: true,
          timeout_seconds: 0.05,
          delete_on_timeout: false,
        }),
        PARENT_ID,
        nextToolCallId(),
      );

      const result = reportedResult();
      expect(result.status).toBe("error");
      expect(result.status === "error" && result.error).toMatch(/timed out/i);
      expect(result.status === "error" && result.cleanup_outcome).toBe(
        "left running",
      );
      expect(mockInterruptConversation).not.toHaveBeenCalled();
      expect(mockDeleteConversation).not.toHaveBeenCalled();
    });

    it("deletes a timed-out child in the background when delete_on_finish is true and delete_on_timeout is false", async () => {
      vi.useFakeTimers();
      try {
        mockGetRuntimeConversation.mockResolvedValue({ status: "running" });

        const pending = handleLaunchChildConversationAction(
          action({
            wait_for_response: true,
            timeout_seconds: 0.05,
            delete_on_finish: true,
            delete_on_timeout: false,
          }),
          PARENT_ID,
          nextToolCallId(),
        );
        await vi.advanceTimersByTimeAsync(0);
        await vi.advanceTimersByTimeAsync(50);
        await pending;

        const result = reportedResult();
        expect(result.status).toBe("error");
        expect(result.status === "error" && result.cleanup_outcome).toBe(
          "left running",
        );
        expect(mockInterruptConversation).not.toHaveBeenCalled();
        expect(mockDeleteConversation).not.toHaveBeenCalled();

        mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
        await vi.advanceTimersByTimeAsync(1_000);
        expect(mockDeleteConversation).toHaveBeenCalledWith("child-id");
      } finally {
        vi.useRealTimers();
      }
    });
  });

  describe("local target", () => {
    // The agent server rejects a parent in a different workspace, so the child
    // has to request the parent's own directory and isolate via the worktree.
    it("launches into the parent's workspace as a linked, isolated child", async () => {
      seedWorktreeCapableParent();

      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateConversation).toHaveBeenCalledWith({
        agentProfileId: "profile-default",
        agentProfileKind: "openhands",
        agentLlmProfileRef: "default",
        initialUserMsg: "Add a regression test for the parser",
        metadata: PARENT_REPO_METADATA,
        workingDirOverride: "/Users/jane/projects/foo",
        workspaceMode: "new_worktree",
        parentConversationId: PARENT_ID,
      });
    });

    it("launches the child from the parent's agent profile and current LLM", async () => {
      seedWorktreeCapableParent();
      mockBatchGetAppConversations.mockResolvedValue([
        {
          agent_kind: "openhands",
          active_profile: "fast",
          launched_agent_profile: {
            agent_profile_id: "profile-1",
            revision: 3,
          },
        },
      ]);
      mockListAgentProfiles.mockResolvedValue({
        profiles: [
          {
            id: "profile-1",
            name: "reviewer",
            agent_kind: "openhands",
            revision: 3,
            llm_profile_ref: "slow",
            mcp_server_refs: null,
          },
        ],
        active_agent_profile_id: null,
      });
      mockListLlmProfiles.mockResolvedValue({
        profiles: [{ name: "slow" }, { name: "fast" }],
        active_profile: "slow",
      });

      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateConversation).toHaveBeenCalledWith(
        expect.objectContaining({
          agentProfileId: "profile-1",
          agentProfileKind: "openhands",
          agentLlmProfileOverride: "fast",
          parentConversationId: PARENT_ID,
        }),
      );
      expect(getStoredConversationMetadata("child-id")?.active_profile).toBe(
        "fast",
      );
    });

    it("reports the child's id, url and status back to the agent", async () => {
      seedWorktreeCapableParent();

      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        status: "launched",
        target: "local",
        conversation_id: "child-id",
        url: "http://localhost:3000/conversations/child-id",
        initial_status: "READY",
        workspace: "/Users/jane/projects/foo",
        isolation: "worktree",
        parent_link: true,
      });
    });

    // Local start requests carry no title field — only `autotitle` — so an
    // explicit title has to be applied as a follow-up rename.
    it("renames the child when a title is given", async () => {
      await handleLaunchChildConversationAction(
        action({ title: "Parser tests" }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockUpdateTitle).toHaveBeenCalledWith("child-id", "Parser tests");
    });

    it("runs a shared-isolation child in the parent's directory itself", async () => {
      await handleLaunchChildConversationAction(
        action({ isolation: "shared" }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateConversation).toHaveBeenCalledWith({
        agentProfileId: "profile-default",
        agentProfileKind: "openhands",
        agentLlmProfileRef: "default",
        initialUserMsg: expect.anything(),
        metadata: null,
        workingDirOverride: "/Users/jane/projects/foo",
        workspaceMode: "local_repo",
        parentConversationId: PARENT_ID,
      });
    });

    // `parent_conversation_id` landed in agent-server 1.37.1; older servers
    // drop it silently, so the agent must not be told the link exists.
    it("reports that an older agent server did not persist the parent link", async () => {
      mockGetCachedAgentServerVersion.mockReturnValue("1.37.0");

      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      const result = reportedResult();
      expect(result).toMatchObject({ status: "launched", parent_link: false });
      expect(result.status === "launched" && result.parent_link_note).toContain(
        "1.37.1",
      );
    });

    it("turns a failed launch into corrective guidance", async () => {
      mockCreateConversation.mockRejectedValue(new Error("boom"));

      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        status: "error",
        error: "boom",
      });
    });

    // A conversation started without a repository runs in a scratch directory
    // that is `git init`-ed but never committed to. `git worktree add` cannot
    // branch from an unborn HEAD, and the agent-server raises that as a 500
    // that used to take the whole launch down.
    it("skips the worktree when the parent workspace cannot host one", async () => {
      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateConversation).toHaveBeenCalledTimes(1);
      expect(mockCreateConversation).toHaveBeenCalledWith({
        agentProfileId: "profile-default",
        agentProfileKind: "openhands",
        agentLlmProfileRef: "default",
        initialUserMsg: expect.anything(),
        metadata: null,
        workingDirOverride: "/Users/jane/projects/foo",
        workspaceMode: "local_repo",
        parentConversationId: PARENT_ID,
      });

      const result = reportedResult();
      expect(result).toMatchObject({ status: "launched", isolation: "shared" });
      expect(result.status === "launched" && result.isolation_note).toContain(
        "no commits",
      );
    });

    // The metadata check cannot see the workspace's git state, so a worktree
    // that fails anyway must not lose the launch.
    it("falls back to a shared child when the worktree cannot be created", async () => {
      seedWorktreeCapableParent();
      mockCreateConversation.mockRejectedValueOnce(
        new Error("fatal: not a valid object name: 'HEAD'"),
      );

      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateConversation).toHaveBeenCalledTimes(2);
      expect(mockCreateConversation).toHaveBeenLastCalledWith({
        agentProfileId: "profile-default",
        agentProfileKind: "openhands",
        agentLlmProfileRef: "default",
        initialUserMsg: expect.anything(),
        metadata: PARENT_REPO_METADATA,
        workingDirOverride: "/Users/jane/projects/foo",
        workspaceMode: "local_repo",
        parentConversationId: PARENT_ID,
      });

      const result = reportedResult();
      expect(result).toMatchObject({
        status: "launched",
        conversation_id: "child-id",
        isolation: "shared",
      });
      // The agent promised the user an isolated child, so it has to learn that
      // this one shares the parent's directory after all.
      expect(result.status === "launched" && result.isolation_note).toContain(
        "not a valid object name",
      );
    });

    // Both attempts failing means the worktree was not the problem, so the
    // agent gets the original error rather than the fallback's.
    it("reports the original failure when the shared fallback also fails", async () => {
      seedWorktreeCapableParent();
      mockCreateConversation
        .mockRejectedValueOnce(new Error("worktree boom"))
        .mockRejectedValueOnce(new Error("fallback boom"));

      await handleLaunchChildConversationAction(
        action({}),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateConversation).toHaveBeenCalledTimes(2);
      expect(reportedResult()).toMatchObject({
        status: "error",
        error: "worktree boom",
      });
    });

    it("does not retry a child that never asked for a worktree", async () => {
      mockCreateConversation.mockRejectedValue(new Error("boom"));

      await handleLaunchChildConversationAction(
        action({ isolation: "shared" }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateConversation).toHaveBeenCalledTimes(1);
      expect(reportedResult()).toMatchObject({
        status: "error",
        error: "boom",
      });
    });
  });

  describe("cloud target", () => {
    const cloudBackend = {
      id: "cloud-1",
      kind: "cloud" as const,
      host: "https://app.all-hands.dev",
      apiKey: "secret",
      name: "Cloud",
    };

    beforeEach(() => {
      mockPickCloudBackend.mockReturnValue(cloudBackend);
    });

    it("starts the child on the connected cloud backend without a dangling parent link", async () => {
      mockCreateCloudAppConversation.mockResolvedValue({
        id: "start-task-id",
        app_conversation_id: "cloud-child-id",
        status: "READY",
      });

      await handleLaunchChildConversationAction(
        action({
          target: "cloud",
          repository: "octocat/hello-world",
          branch: "main",
        }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateCloudAppConversation).toHaveBeenCalledWith(
        expect.objectContaining({
          selected_repository: "octocat/hello-world",
          selected_branch: "main",
          // The parent lives on the local agent server, so Cloud has no
          // conversation to link the child to — and a dangling id would hide
          // the child from the Cloud conversation list.
          parent_conversation_id: null,
        }),
        cloudBackend,
      );
    });

    describe("git provider connection", () => {
      const startedTask = {
        id: "start-task-id",
        app_conversation_id: "cloud-child-id",
        status: "READY",
      };

      beforeEach(() => {
        mockCreateCloudAppConversation.mockResolvedValue(startedTask);
        setStoredConversationMetadata(PARENT_ID, {
          selected_repository: "team/app",
          selected_branch: "main",
          git_provider: "gitlab",
          git_provider_id: 9,
        });
      });

      it("inherits the parent's connection along with its repository", async () => {
        await handleLaunchChildConversationAction(
          action({ target: "cloud" }),
          PARENT_ID,
          nextToolCallId(),
        );

        expect(mockCreateCloudAppConversation).toHaveBeenCalledWith(
          expect.objectContaining({
            selected_repository: "team/app",
            git_provider: "gitlab",
            git_provider_id: 9,
          }),
          cloudBackend,
        );
      });

      it("does not apply the parent's connection to a repository the agent named", async () => {
        await handleLaunchChildConversationAction(
          action({ target: "cloud", repository: "other/repo" }),
          PARENT_ID,
          nextToolCallId(),
        );

        const [request] = mockCreateCloudAppConversation.mock.calls[0];
        expect(request.selected_repository).toBe("other/repo");
        expect(request).not.toHaveProperty("git_provider_id");
      });
    });

    it("skips the meta-profiles fetch and launch additions when the router toggle is off", async () => {
      mockCreateCloudAppConversation.mockResolvedValue({
        id: "start-task-id",
        app_conversation_id: "cloud-child-id",
        status: "READY",
      });

      await handleLaunchChildConversationAction(
        action({ target: "cloud" }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockListMetaProfiles).not.toHaveBeenCalled();
      const [request] = mockCreateCloudAppConversation.mock.calls.at(-1) as [
        Record<string, unknown>,
      ];
      expect(request).not.toHaveProperty("agent_launch_additions");
    });

    it("stamps the router instruction when the toggle is on and a meta-profile is active", async () => {
      mockGetSettings.mockResolvedValue({
        run_router_at_conversation_start: true,
      });
      mockListMetaProfiles.mockResolvedValue({
        meta_profiles: [{ name: "router" }],
        active_meta_profile: "router",
      });
      mockCreateCloudAppConversation.mockResolvedValue({
        id: "start-task-id",
        app_conversation_id: "cloud-child-id",
        status: "READY",
      });

      await handleLaunchChildConversationAction(
        action({ target: "cloud" }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(mockCreateCloudAppConversation).toHaveBeenCalledWith(
        expect.objectContaining({
          agent_launch_additions: {
            system_message_suffix_append: expect.stringContaining(
              "route_task_to_model",
            ),
          },
        }),
        cloudBackend,
      );
    });

    // Cloud provisions the sandbox asynchronously and only fills in
    // `app_conversation_id` at READY, so reporting the first response would
    // hand the agent a result with no conversation to open.
    it("waits for the sandbox to expose the conversation id before reporting", async () => {
      mockCreateCloudAppConversation.mockResolvedValue({
        id: "start-task-id",
        app_conversation_id: null,
        status: "WORKING",
      });
      mockGetCloudStartTask.mockResolvedValue({
        id: "start-task-id",
        app_conversation_id: "cloud-child-id",
        status: "READY",
      });

      await handleLaunchChildConversationAction(
        action({ target: "cloud" }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        status: "launched",
        target: "cloud",
        conversation_id: "cloud-child-id",
        url: "https://app.all-hands.dev/canvas/conversations/cloud-child-id",
        initial_status: "READY",
        parent_link: false,
      });
    });

    // Cloud and self-hosted Enterprise serve the legacy UI at the host root and
    // Agent Canvas under /canvas.
    it("links the child to the backend's Agent Canvas, not its legacy UI", async () => {
      mockPickCloudBackend.mockReturnValueOnce({
        ...cloudBackend,
        host: "https://openhands.example.com/",
      });
      mockCreateCloudAppConversation.mockResolvedValue({
        id: "start-task-id",
        app_conversation_id: "cloud-child-id",
        status: "READY",
      });

      await handleLaunchChildConversationAction(
        action({ target: "cloud" }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        url: "https://openhands.example.com/canvas/conversations/cloud-child-id",
      });
    });

    it("waits for a cloud child using its runtime URL and session key", async () => {
      mockCreateCloudAppConversation.mockResolvedValue({
        id: "start-task-id",
        app_conversation_id: "cloud-child-id",
        status: "READY",
        agent_server_url: "https://cloud-runtime.example.com",
      });
      mockBatchGetCloudConversations.mockResolvedValue([
        {
          id: "cloud-child-id",
          conversation_url: "https://cloud-runtime.example.com",
          session_api_key: "cloud-session-key",
        },
      ]);
      mockGetRuntimeConversation.mockResolvedValue({ status: "finished" });
      mockSearchEvents.mockResolvedValue({
        items: [finishActionEvent("Cloud child finished.")],
        next_page_id: null,
      });

      await handleLaunchChildConversationAction(
        action({
          target: "cloud",
          repository: "octocat/hello-world",
          branch: "main",
          wait_for_response: true,
        }),
        PARENT_ID,
        nextToolCallId(),
      );

      expect(reportedResult()).toMatchObject({
        target: "cloud",
        conversation_id: "cloud-child-id",
        finished: true,
        finish_message: "Cloud child finished.",
      });
      expect(mockBatchGetCloudConversations).toHaveBeenCalledWith(
        ["cloud-child-id"],
        expect.objectContaining({ backend: cloudBackend }),
      );
      expect(mockGetRuntimeConversation).toHaveBeenCalledWith(
        "cloud-child-id",
        "https://cloud-runtime.example.com",
        "cloud-session-key",
      );
      expect(mockSearchEvents).toHaveBeenCalledWith(
        "cloud-child-id",
        "https://cloud-runtime.example.com",
        "cloud-session-key",
        expect.objectContaining({ sortOrder: "TIMESTAMP_DESC" }),
      );
    });

    it("enforces wait_for_response timeout while the cloud child is still provisioning", async () => {
      vi.useFakeTimers();
      try {
        mockCreateCloudAppConversation.mockResolvedValue({
          id: "start-task-id",
          app_conversation_id: null,
          status: "WORKING",
        });
        mockGetCloudStartTask.mockResolvedValue({
          id: "start-task-id",
          app_conversation_id: null,
          status: "WORKING",
        });

        const pending = handleLaunchChildConversationAction(
          action({
            target: "cloud",
            repository: "octocat/hello-world",
            wait_for_response: true,
            timeout_seconds: 0.05,
          }),
          PARENT_ID,
          nextToolCallId(),
        );
        await vi.advanceTimersByTimeAsync(0);
        await vi.advanceTimersByTimeAsync(50);
        await pending;
      } finally {
        vi.useRealTimers();
      }

      const result = reportedResult();
      expect(result.status).toBe("error");
      expect(result.status === "error" && result.error).toContain(
        "start-task-id",
      );
      expect(result.status === "error" && result.guidance).toContain(
        "Do not launch another child",
      );
      expect(mockCreateCloudAppConversation).toHaveBeenCalledTimes(1);
    });

    it("guides the agent back to local when no cloud backend is connected", async () => {
      mockPickCloudBackend.mockReturnValueOnce(null);

      await handleLaunchChildConversationAction(
        action({ target: "cloud" }),
        PARENT_ID,
        nextToolCallId(),
      );

      const result = reportedResult();
      expect(result.status).toBe("error");
      expect(result.status === "error" && result.guidance).toContain(
        'target="local"',
      );
      expect(mockCreateCloudAppConversation).not.toHaveBeenCalled();
    });
  });

  // A replayed ActionEvent (socket reconnect, or a REST/WebSocket race after a
  // reload) must not start a second — on Cloud, billable — conversation.
  it("ignores a replayed tool call", async () => {
    const toolCallId = nextToolCallId();

    await handleLaunchChildConversationAction(
      action({}),
      PARENT_ID,
      toolCallId,
    );
    await handleLaunchChildConversationAction(
      action({}),
      PARENT_ID,
      toolCallId,
    );

    expect(mockCreateConversation).toHaveBeenCalledTimes(1);
    expect(mockSendMessage).toHaveBeenCalledTimes(1);
  });

  // The agent server cancels an active /goal loop on any inbound message, so
  // the result stays in the toast rather than ending the user's loop.
  it("does not post the result while a goal loop is running", async () => {
    useGoalStore.setState({
      statusByConversation: {
        [PARENT_ID]: {
          active: true,
          status: "running",
          iteration: 1,
          max_iterations: 5,
          objective: "ship it",
          verdict: null,
        },
      },
    });

    await handleLaunchChildConversationAction(
      action({}),
      PARENT_ID,
      nextToolCallId(),
    );

    expect(mockCreateConversation).toHaveBeenCalledTimes(1);
    expect(mockSendMessage).not.toHaveBeenCalled();
  });
});

describe("isLaunchChildConversationActionEvent", () => {
  const makeActionEvent = (toolName: string) =>
    ({
      id: "evt-1",
      timestamp: "2026-07-26T00:00:00Z",
      source: "agent",
      action: {
        kind: LAUNCH_CHILD_CONVERSATION_ACTION_KIND,
        target: "local",
        task: "do the thing",
      },
      tool_name: toolName,
      tool_call_id: "call-1",
    }) as never;

  it("returns true for an ActionEvent from the launch tool", () => {
    expect(
      isLaunchChildConversationActionEvent(
        makeActionEvent(LAUNCH_CHILD_CONVERSATION_TOOL_NAME),
      ),
    ).toBe(true);
  });

  it("returns false when tool_name belongs to a different tool", () => {
    expect(
      isLaunchChildConversationActionEvent(
        makeActionEvent("canvas_ui_control"),
      ),
    ).toBe(false);
  });
});
