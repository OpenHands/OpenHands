import { describe, expect, it } from "vitest";
import {
  applyAutomationConversationFilter,
  applyGroupFolderOrder,
  applyTagConversationFilter,
  collectAutomationNameFacets,
  collectTagFacets,
  formatTagFacetLabel,
  getGroupConversationPreview,
  getGroupDiscoveryConversationIds,
  groupConversations,
  groupConversationsByTag,
  GROUP_CONVERSATIONS_PREVIEW_LIMIT,
  isAutomationConversation,
  isOlderConversationCutoff,
  parseConversationTimeMs,
  partitionByCutoff,
  OLDER_CONVERSATION_CUTOFF_MS,
  moveGroupFolderOrder,
  resolvePinnedConversations,
  sortConversationsByField,
  UNNAMED_AUTOMATION_FACET,
} from "#/components/features/conversation-panel/conversation-panel-list-helpers";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { I18nKey } from "#/i18n/declaration";
import { ExecutionStatus } from "#/types/agent-server/core";

const base: Omit<AppConversation, "id" | "title" | "workspace"> = {
  selected_repository: null,
  selected_branch: null,
  git_provider: null,
  updated_at: "2024-01-02T00:00:00.000Z",
  created_at: "2024-01-01T00:00:00.000Z",
  execution_status: ExecutionStatus.FINISHED,
  conversation_url: null,
  created_by_user_id: null,
  metrics: null,
  llm_model: null,
  trigger: null,
  pr_number: [],
  session_api_key: null,
  sandbox_id: null,
  sub_conversation_ids: [],
};

describe("conversation-panel-list-helpers", () => {
  it("parseConversationTimeMs returns 0 for missing or unparseable timestamps and ms for ISO strings", () => {
    // Three branches in one assertion: missing input (undefined), malformed
    // string (NaN from Date.parse), and a real ISO timestamp.
    expect([
      parseConversationTimeMs(undefined),
      parseConversationTimeMs("not-a-date"),
      parseConversationTimeMs("2024-01-02T00:00:00.000Z"),
    ]).toEqual([0, 0, Date.UTC(2024, 0, 2)]);
  });

  it("sorts by updated desc", () => {
    const a: AppConversation = {
      ...base,
      id: "a",
      title: "a",
      updated_at: "2024-01-01T00:00:00.000Z",
      created_at: "2024-01-01T00:00:00.000Z",
    };
    const b: AppConversation = {
      ...base,
      id: "b",
      title: "b",
      updated_at: "2024-01-03T00:00:00.000Z",
      created_at: "2024-01-01T00:00:00.000Z",
    };
    expect(
      sortConversationsByField([a, b], "updated").map((c) => c.id),
    ).toEqual(["b", "a"]);
  });

  it("sorts by created desc independently of updated", () => {
    // Inverted: the newer `created_at` belongs to the older `updated_at`,
    // so a "created" sort must NOT fall through to `updated_at`.
    const a: AppConversation = {
      ...base,
      id: "a",
      title: "a",
      created_at: "2024-01-05T00:00:00.000Z",
      updated_at: "2024-01-01T00:00:00.000Z",
    };
    const b: AppConversation = {
      ...base,
      id: "b",
      title: "b",
      created_at: "2024-01-02T00:00:00.000Z",
      updated_at: "2024-01-10T00:00:00.000Z",
    };
    expect(
      sortConversationsByField([b, a], "created").map((c) => c.id),
    ).toEqual(["a", "b"]);
  });

  it("normalizes group keys and labels across edge-case inputs", () => {
    // Bundles edge cases the implementation must handle into one assertion
    // so each is covered without proliferating tests:
    //  - workspace paths with trailing slashes are normalized
    //  - whitespace-only `selected_workspace` falls back to "No workspace"
    //  - root-only paths ("/", "///") trim+strip to "" and bucket to the
    //    "no workspace" / "no repository" fallback instead of producing
    //    stray `ws:` / `repo:/` groups
    //  - repository paths ignore trailing slashes (so `org/repo` and
    //    `org/repo/` collapse into the same group)
    //  - repository names ending in `.git` strip the suffix in the label
    //  - missing/invalid timestamps don't break group ordering (they sort
    //    to the bottom rather than throwing)
    const trailingSlash: AppConversation = {
      ...base,
      id: "ws-trailing",
      title: "ws-trailing",
      selected_workspace: "/workspace/agent-server-gui///",
      updated_at: "2024-01-04T00:00:00.000Z",
    };
    const whitespaceOnly: AppConversation = {
      ...base,
      id: "ws-blank",
      title: "ws-blank",
      selected_workspace: "   ",
      updated_at: "2024-01-02T00:00:00.000Z",
    };
    const rootOnly: AppConversation = {
      ...base,
      id: "ws-root",
      title: "ws-root",
      selected_workspace: "/",
      updated_at: "2024-01-03T00:00:00.000Z",
    };
    const localGroups = groupConversations(
      [trailingSlash, whitespaceOnly, rootOnly],
      "local",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
    );
    expect(
      localGroups.map((g) => ({
        id: g.id,
        label: g.label,
        ids: g.conversations.map((c) => c.id),
      })),
    ).toEqual([
      {
        id: "ws:/workspace/agent-server-gui",
        label: "agent-server-gui",
        ids: ["ws-trailing"],
      },
      // Both whitespace-only and "/" collapse into the same fallback
      // bucket — ordered by updated_at desc within the group.
      {
        id: "__none_workspace",
        label: "No workspace",
        ids: ["ws-root", "ws-blank"],
      },
    ]);

    const dotGit: AppConversation = {
      ...base,
      id: "repo-git",
      title: "repo-git",
      selected_repository: "org/canvas.git",
      // Unparseable timestamp — must not throw; falls to 0 ms and sorts last.
      updated_at: "not-a-date",
    };
    const repoTrailingSlash: AppConversation = {
      ...base,
      id: "repo-slash",
      title: "repo-slash",
      // Same logical repo as `dotGit` would be without `.git`; with the
      // trailing-slash normalization both forms must collapse together
      // when they share the same path.
      selected_repository: "org/sdk/",
      updated_at: "2024-01-05T00:00:00.000Z",
    };
    const repoNoSlash: AppConversation = {
      ...base,
      id: "repo-noslash",
      title: "repo-noslash",
      selected_repository: "org/sdk",
      updated_at: "2024-01-06T00:00:00.000Z",
    };
    const blankRepo: AppConversation = {
      ...base,
      id: "repo-blank",
      title: "repo-blank",
      selected_repository: "  ",
      updated_at: "2024-01-04T00:00:00.000Z",
    };
    const rootRepo: AppConversation = {
      ...base,
      id: "repo-root",
      title: "repo-root",
      selected_repository: "/",
      updated_at: "2024-01-03T00:00:00.000Z",
    };
    const cloudGroups = groupConversations(
      [dotGit, repoTrailingSlash, repoNoSlash, blankRepo, rootRepo],
      "cloud",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
    );
    expect(
      cloudGroups.map((g) => ({
        id: g.id,
        label: g.label,
        ids: g.conversations.map((c) => c.id),
      })),
    ).toEqual([
      // `org/sdk` and `org/sdk/` collapse to one group.
      {
        id: "repo:org/sdk",
        label: "sdk",
        ids: ["repo-noslash", "repo-slash"],
      },
      // Whitespace and "/" both bucket into the empty-repo fallback,
      // sorted by updated_at desc within the group.
      {
        id: "__none_repo",
        label: "No repository",
        ids: ["repo-blank", "repo-root"],
      },
      {
        id: "repo:org/canvas.git",
        label: "canvas",
        ids: ["repo-git"],
      },
    ]);
  });

  it("limits grouped folder previews to five conversations with an expand path", () => {
    const conversations = Array.from({ length: 6 }, (_, index) => ({
      ...base,
      id: `c-${index}`,
      title: `Conversation ${index}`,
      updated_at: `2024-01-0${index + 1}T00:00:00.000Z`,
    }));

    const truncated = getGroupConversationPreview(conversations, {
      expanded: false,
    });
    expect(truncated.visibleConversations.map((c) => c.id)).toEqual([
      "c-0",
      "c-1",
      "c-2",
      "c-3",
      "c-4",
    ]);
    expect(truncated.isPreviewTruncated).toBe(true);
    expect(truncated.isShowingAll).toBe(false);

    const expanded = getGroupConversationPreview(conversations, {
      expanded: true,
    });
    expect(expanded.visibleConversations).toHaveLength(6);
    expect(expanded.isPreviewTruncated).toBe(true);
    expect(expanded.isShowingAll).toBe(true);

    const withActiveBeyondPreview = getGroupConversationPreview(conversations, {
      expanded: false,
      activeConversationId: "c-5",
    });
    expect(
      withActiveBeyondPreview.visibleConversations.map((c) => c.id),
    ).toEqual(["c-0", "c-1", "c-2", "c-3", "c-5"]);
    expect(GROUP_CONVERSATIONS_PREVIEW_LIMIT).toBe(5);
  });

  it("freezes discovery preview ids per folder and force-includes the active conversation", () => {
    // Later pages may still contain rows for already-visible folders; those
    // stay out of the collapsed discovery set so global Load more does not
    // mutate an exposed folder's preview. The active conversation is still
    // force-included even when it lands on a non-discovery page.
    const items = [
      {
        ...base,
        id: "none-1",
        title: "None 1",
        selected_workspace: null,
      },
      {
        ...base,
        id: "none-2",
        title: "None 2",
        selected_workspace: null,
      },
      {
        ...base,
        id: "alpha-1",
        title: "Alpha 1",
        selected_workspace: "/workspace/alpha",
      },
    ] as AppConversation[];
    const pageByConversationId = new Map([
      ["none-1", 0],
      ["none-2", 1],
      ["alpha-1", 1],
    ]);

    expect([
      ...getGroupDiscoveryConversationIds(items, pageByConversationId, "local"),
    ]).toEqual(["none-1", "alpha-1"]);

    expect([
      ...getGroupDiscoveryConversationIds(
        items,
        pageByConversationId,
        "local",
        {
          forceIncludeConversationId: "none-2",
        },
      ),
    ]).toEqual(["none-1", "alpha-1", "none-2"]);

    const grouped = groupConversations(items, "local", "updated", {
      emptyWorkspace: "No workspace",
      emptyRepository: "No repository",
    });
    const noneGroup = grouped.find((group) => group.id === "__none_workspace");
    expect(noneGroup?.conversations.map((c) => c.id)).toEqual([
      "none-1",
      "none-2",
    ]);

    const discoveryIds = getGroupDiscoveryConversationIds(
      items,
      pageByConversationId,
      "local",
    );
    const collapsed = getGroupConversationPreview(noneGroup!.conversations, {
      expanded: false,
      discoveryConversationIds: discoveryIds,
    });
    expect(collapsed.visibleConversations.map((c) => c.id)).toEqual(["none-1"]);
    expect(collapsed.isPreviewTruncated).toBe(true);

    const expanded = getGroupConversationPreview(noneGroup!.conversations, {
      expanded: true,
      discoveryConversationIds: discoveryIds,
    });
    expect(expanded.visibleConversations.map((c) => c.id)).toEqual([
      "none-1",
      "none-2",
    ]);
  });

  it("resolvePinnedConversations preserves pin order and drops missing ids", () => {
    const conversations = [
      { ...base, id: "a", title: "A" },
      { ...base, id: "b", title: "B" },
      { ...base, id: "c", title: "C" },
    ] as AppConversation[];

    expect(
      resolvePinnedConversations(["c", "missing", "a"], conversations).map(
        (conversation) => conversation.id,
      ),
    ).toEqual(["c", "a"]);
  });

  it("groups local conversations by selected_workspace, collapsing per-conversation worktree paths", () => {
    // Two worktree-mode conversations launched against the same workspace must
    // end up in a single group keyed off the user-selected workspace, not split
    // by the runtime worktree dir.
    const sameWsA: AppConversation = {
      ...base,
      id: "1",
      title: "one",
      selected_workspace: "/workspace/agent-server-gui",
      workspace: { working_dir: "/workspace/agent-server-gui/wt-abc" },
      updated_at: "2024-01-02T00:00:00.000Z",
    };
    const sameWsB: AppConversation = {
      ...base,
      id: "2",
      title: "two",
      selected_workspace: "/workspace/agent-server-gui",
      workspace: { working_dir: "/workspace/agent-server-gui/wt-def" },
      updated_at: "2024-01-04T00:00:00.000Z",
    };
    // Different workspace — its own group.
    const otherWs: AppConversation = {
      ...base,
      id: "3",
      title: "three",
      selected_workspace: "/workspace/other",
      workspace: { working_dir: "/workspace/other/wt-xyz" },
      updated_at: "2024-01-03T00:00:00.000Z",
    };
    // No user-selected workspace — must bucket under "No workspace"
    // even though working_dir is set (to a per-conversation default).
    const none: AppConversation = {
      ...base,
      id: "4",
      title: "four",
      selected_workspace: null,
      workspace: { working_dir: "/workspace/project/agent-canvas/wt-noop" },
      updated_at: "2024-01-01T00:00:00.000Z",
    };

    const groups = groupConversations(
      [sameWsA, sameWsB, otherWs, none],
      "local",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
    );

    expect(
      groups.map((g) => ({
        id: g.id,
        label: g.label,
        ids: g.conversations.map((c) => c.id),
        launch: g.launch,
      })),
    ).toEqual([
      {
        id: "ws:/workspace/agent-server-gui",
        label: "agent-server-gui",
        ids: ["2", "1"],
        launch: { workingDir: "/workspace/agent-server-gui" },
      },
      {
        id: "ws:/workspace/other",
        label: "other",
        ids: ["3"],
        launch: { workingDir: "/workspace/other" },
      },
      {
        id: "__none_workspace",
        label: "No workspace",
        ids: ["4"],
        launch: {},
      },
    ]);
  });

  it("groups cloud conversations by repository string", () => {
    const r1: AppConversation = {
      ...base,
      id: "1",
      title: "one",
      selected_repository: "org/agent-canvas",
      updated_at: "2024-01-02T00:00:00.000Z",
    };
    const r2: AppConversation = {
      ...base,
      id: "2",
      title: "two",
      selected_repository: "org/sdk",
      updated_at: "2024-01-03T00:00:00.000Z",
    };

    const groups = groupConversations([r1, r2], "cloud", "updated", {
      emptyWorkspace: "No workspace",
      emptyRepository: "No repository",
    });

    expect(groups.map((g) => g.label)).toEqual(["sdk", "agent-canvas"]);
    expect(groups[0].launch).toEqual({
      repository: {
        name: "org/sdk",
        gitProvider: "github",
      },
    });
    expect(groups[1].launch).toEqual({
      repository: {
        name: "org/agent-canvas",
        gitProvider: "github",
      },
    });
  });

  it("applies a persisted folder order and moves folders via drag-and-drop", () => {
    const groups = [
      { id: "ws:/workspace/alpha", label: "alpha" },
      { id: "ws:/workspace/beta", label: "beta" },
      { id: "ws:/workspace/gamma", label: "gamma" },
    ];

    expect(
      applyGroupFolderOrder(groups, [
        "ws:/workspace/gamma",
        "ws:/workspace/alpha",
      ]).map((group) => group.id),
    ).toEqual([
      "ws:/workspace/gamma",
      "ws:/workspace/alpha",
      "ws:/workspace/beta",
    ]);

    expect(
      moveGroupFolderOrder(
        ["ws:/workspace/gamma", "ws:/workspace/alpha"],
        groups.map((group) => group.id),
        "ws:/workspace/alpha",
        "ws:/workspace/beta",
      ),
    ).toEqual([
      "ws:/workspace/gamma",
      "ws:/workspace/beta",
      "ws:/workspace/alpha",
    ]);
  });

  it("keeps the saved order of other grouping views when reordering folders", () => {
    expect(
      moveGroupFolderOrder(
        ["ws:/b", "ws:/a", "tag:x", "tag:y"],
        ["tag:x", "tag:y", "tag:z"],
        "tag:z",
        "tag:x",
        "before",
      ),
    ).toEqual(["ws:/b", "ws:/a", "tag:z", "tag:x", "tag:y"]);
  });

  it("recognizes automation-born conversations via automation tags or the cloud trigger", () => {
    // Bundles the recognition facets: any automation tag key marks the
    // conversation (local backend, where `trigger` is always null), the
    // cloud backend's `trigger: "automation"` marks it even without tags,
    // and unrelated tags / null triggers do not.
    const taggedByName: AppConversation = {
      ...base,
      id: "tagged-name",
      title: "tagged-name",
      tags: { automationname: "Nightly Audit" },
    };
    const taggedByRunId: AppConversation = {
      ...base,
      id: "tagged-run",
      title: "tagged-run",
      tags: { automationrunid: "run-1" },
    };
    const cloudTriggered: AppConversation = {
      ...base,
      id: "cloud",
      title: "cloud",
      trigger: "automation",
    };
    const manual: AppConversation = {
      ...base,
      id: "manual",
      title: "manual",
      tags: { origin: "slack" },
    };
    expect(
      [taggedByName, taggedByRunId, cloudTriggered, manual].map(
        isAutomationConversation,
      ),
    ).toEqual([true, true, true, false]);
  });

  it("collects unique sorted automation-name facets with the unnamed bucket last", () => {
    const conversations: AppConversation[] = [
      {
        ...base,
        id: "b1",
        title: "b1",
        tags: { automationname: "PR Review Bot" },
      },
      {
        ...base,
        id: "unnamed",
        title: "unnamed",
        tags: { automationrunid: "run-1" },
      },
      {
        ...base,
        id: "a1",
        title: "a1",
        tags: { automationname: "Nightly Audit" },
      },
      {
        ...base,
        id: "a2",
        title: "a2",
        tags: { automationname: "Nightly Audit" },
      },
      { ...base, id: "manual", title: "manual" },
    ];
    expect(collectAutomationNameFacets(conversations)).toEqual([
      "Nightly Audit",
      "PR Review Bot",
      UNNAMED_AUTOMATION_FACET,
    ]);
  });

  const automationFilterFixtures: AppConversation[] = [
    { ...base, id: "manual", title: "manual" },
    {
      ...base,
      id: "audit",
      title: "audit",
      tags: { automationname: "Nightly Audit" },
    },
    {
      ...base,
      id: "unnamed",
      title: "unnamed",
      tags: { automationrunid: "run-1" },
    },
  ];
  const automationFilterFacets = ["Nightly Audit", UNNAMED_AUTOMATION_FACET];

  it("hides automation runs under the hide-automations filter mode", () => {
    expect(
      applyAutomationConversationFilter(
        automationFilterFixtures,
        "hide-automations",
        [],
        automationFilterFacets,
      ).map((c) => c.id),
    ).toEqual(["manual"]);
  });

  it("keeps only automation runs under only-automations, narrowed by the selected name facets", () => {
    expect(
      applyAutomationConversationFilter(
        automationFilterFixtures,
        "only-automations",
        [],
        automationFilterFacets,
      ).map((c) => c.id),
    ).toEqual(["audit", "unnamed"]);

    expect(
      applyAutomationConversationFilter(
        automationFilterFixtures,
        "only-automations",
        [UNNAMED_AUTOMATION_FACET],
        automationFilterFacets,
      ).map((c) => c.id),
    ).toEqual(["unnamed"]);
  });

  it("degrades a stale name selection to all automation runs instead of an empty list", () => {
    // Selected names persist across backends/renames; when none intersect
    // the currently available facets the narrowing must self-heal.
    expect(
      applyAutomationConversationFilter(
        automationFilterFixtures,
        "only-automations",
        ["Renamed Automation"],
        automationFilterFacets,
      ).map((c) => c.id),
    ).toEqual(["audit", "unnamed"]);
  });

  it("pre-seeds workspace groups from knownWorkspaces even when no conversations are loaded for them", () => {
    const knownWorkspaces = [
      { id: "/workspace/alpha", name: "alpha", path: "/workspace/alpha" },
      { id: "/workspace/beta", name: "beta", path: "/workspace/beta" },
    ];
    const groups = groupConversations(
      [],
      "local",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
      knownWorkspaces,
    );
    expect(groups.map((g) => ({ id: g.id, label: g.label }))).toEqual([
      { id: "ws:/workspace/alpha", label: "alpha" },
      { id: "ws:/workspace/beta", label: "beta" },
    ]);
    expect(groups.every((g) => g.conversations.length === 0)).toBe(true);
  });

  it("merges known workspaces with conversations from paginated pages into one unified group list", () => {
    const knownWorkspaces = [
      { id: "/workspace/alpha", name: "alpha", path: "/workspace/alpha" },
    ];
    const pageTwoConversation: AppConversation = {
      ...base,
      id: "deep",
      title: "deep",
      selected_workspace: "/workspace/beta",
      updated_at: "2024-01-05T00:00:00.000Z",
    };
    const groups = groupConversations(
      [pageTwoConversation],
      "local",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
      knownWorkspaces,
    );
    const ids = groups.map((g) => g.id);
    expect(ids).toContain("ws:/workspace/alpha");
    expect(ids).toContain("ws:/workspace/beta");
    const alpha = groups.find((g) => g.id === "ws:/workspace/alpha");
    expect(alpha?.conversations).toHaveLength(0);
    const beta = groups.find((g) => g.id === "ws:/workspace/beta");
    expect(beta?.conversations.map((c) => c.id)).toEqual(["deep"]);
  });

  it("uses the known workspace name for a group whose path is in knownWorkspaces", () => {
    const knownWorkspaces = [
      {
        id: "/workspace/my-project",
        name: "My Project",
        path: "/workspace/my-project",
      },
    ];
    const convo: AppConversation = {
      ...base,
      id: "c1",
      title: "c1",
      selected_workspace: "/workspace/my-project",
      updated_at: "2024-01-02T00:00:00.000Z",
    };
    const groups = groupConversations(
      [convo],
      "local",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
      knownWorkspaces,
    );
    const group = groups.find((g) => g.id === "ws:/workspace/my-project");
    expect(group?.label).toBe("My Project");
  });

  it("ignores knownWorkspaces for cloud backend grouping", () => {
    const knownWorkspaces = [
      { id: "/workspace/alpha", name: "alpha", path: "/workspace/alpha" },
    ];
    const groups = groupConversations(
      [],
      "cloud",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
      knownWorkspaces,
    );
    expect(groups).toHaveLength(0);
  });

  it("collects distinct user-facing key=value tag facets, sorted A–Z, excluding reserved keys", () => {
    const conversations: AppConversation[] = [
      {
        ...base,
        id: "t1",
        title: "t1",
        tags: {
          origin: "slack",
          owner: "alice",
          // Reserved/internal keys must not surface as facets — including
          // the automation provenance family, which the automation filter
          // owns exclusively.
          acpserver: "claude-code",
          title: "internal title stamp",
          automationname: "Nightly Audit",
          automationtrigger: "cron",
          automationsetup: "draft",
        },
      },
      {
        ...base,
        id: "t2",
        title: "t2",
        // Duplicate facet (origin=slack again) collapses into one entry.
        tags: { origin: "slack", project: "fracture" },
      },
      // No user tags at all: contributes nothing (no unnamed bucket).
      { ...base, id: "t3", title: "t3" },
      { ...base, id: "t4", title: "t4", tags: null },
    ];
    expect(collectTagFacets(conversations, true)).toEqual([
      "automationsetup=draft",
      "origin=slack",
      "owner=alice",
      "project=fracture",
    ]);
  });

  it("formats bare-tag facets (empty value) and setup facets readably", () => {
    const t = (key: I18nKey) =>
      key === I18nKey.AUTOMATIONS$DETAIL$DRAFT ? "Draft" : "Automation setup";
    expect(formatTagFacetLabel("work=")).toBe("work");
    expect(formatTagFacetLabel("project=fracture")).toBe("project=fracture");
    expect(formatTagFacetLabel("automationsetup=draft", t)).toBe(
      "Automation setup: Draft",
    );
  });

  it("names a project facet like its card chip while Projects is on", () => {
    const projects = {
      enabled: true,
      names: new Map([["415ad1a5206d487c9181d611ecf361e3", "QA D3 Tag"]]),
    };
    const t = (key: I18nKey) => key;

    // Ids match in either form; unknown or still-loading ids stay raw.
    expect(
      formatTagFacetLabel(
        "project=415ad1a5-206d-487c-9181-d611ecf361e3",
        t,
        projects,
      ),
    ).toBe("Project: QA D3 Tag");
    expect(formatTagFacetLabel("project=feedface", t, projects)).toBe(
      "Project: feedface",
    );
    expect(
      formatTagFacetLabel("project=415ad1a5206d487c9181d611ecf361e3", t, {
        ...projects,
        enabled: false,
      }),
    ).toBe("project=415ad1a5206d487c9181d611ecf361e3");
  });

  it("drops Projects board facets while Projects is off", () => {
    const conversations: AppConversation[] = [
      {
        ...base,
        id: "member",
        title: "member",
        tags: { project: "p1", resolved: "auto", team: "docs" },
      },
      // `resolved` outside a project is an ordinary user tag.
      { ...base, id: "loose", title: "loose", tags: { resolved: "yes" } },
    ];

    expect(collectTagFacets(conversations, false)).toEqual([
      "resolved=yes",
      "team=docs",
    ]);
    expect(collectTagFacets(conversations, true)).toEqual([
      "project=p1",
      "resolved=auto",
      "resolved=yes",
      "team=docs",
    ]);
  });

  const tagFilterFixtures: AppConversation[] = [
    { ...base, id: "untagged", title: "untagged" },
    {
      ...base,
      id: "slack",
      title: "slack",
      tags: { origin: "slack" },
    },
    {
      ...base,
      id: "alice",
      title: "alice",
      tags: { owner: "alice" },
    },
    {
      ...base,
      id: "both",
      title: "both",
      tags: { origin: "slack", owner: "alice" },
    },
  ];
  const tagFilterFacets = ["origin=slack", "owner=alice"];

  it("applies the tag filter with union semantics: any selected facet matches", () => {
    expect(
      applyTagConversationFilter(
        tagFilterFixtures,
        ["origin=slack", "owner=alice"],
        tagFilterFacets,
      ).map((c) => c.id),
    ).toEqual(["slack", "alice", "both"]);

    expect(
      applyTagConversationFilter(
        tagFilterFixtures,
        ["origin=slack"],
        tagFilterFacets,
      ).map((c) => c.id),
    ).toEqual(["slack", "both"]);
  });

  it("leaves the list unfiltered for empty or stale tag selections", () => {
    // An empty selection is "no tag filter", and a selection that no longer
    // intersects the available facets (tags edited away, selections persisted
    // from another backend) self-heals the same way instead of yielding an
    // unfillable empty list — mirroring the automation filter.
    expect(
      applyTagConversationFilter(tagFilterFixtures, [], tagFilterFacets).map(
        (c) => c.id,
      ),
    ).toEqual(["untagged", "slack", "alice", "both"]);

    expect(
      applyTagConversationFilter(
        tagFilterFixtures,
        ["origin=irc"],
        tagFilterFacets,
      ).map((c) => c.id),
    ).toEqual(["untagged", "slack", "alice", "both"]);
  });

  it("recovers a legacy local_repo conversation by matching working_dir to a known workspace (#17386)", () => {
    // No selected_workspace (localStorage was cleared / another browser), but
    // the runtime working_dir equals a registered workspace folder.
    const legacy: AppConversation = {
      ...base,
      id: "legacy-local-repo",
      title: "legacy",
      selected_workspace: null,
      workspace: { working_dir: "/Users/jane/projects/openhands/" },
    };
    // A worktree conversation's working_dir is unique and matches nothing, so
    // it stays under "No workspace" until its server tag regroups it.
    const worktree: AppConversation = {
      ...base,
      id: "legacy-worktree",
      title: "worktree",
      selected_workspace: null,
      workspace: { working_dir: "/Users/jane/projects/openhands/wt-abc" },
    };

    const groups = groupConversations(
      [legacy, worktree],
      "local",
      "updated",
      { emptyWorkspace: "No workspace", emptyRepository: "No repository" },
      [
        {
          id: "ws1",
          name: "openhands",
          path: "/Users/jane/projects/openhands",
        },
      ],
    );

    const byId = new Map(groups.map((g) => [g.id, g]));
    expect(byId.get("ws:/Users/jane/projects/openhands")?.label).toBe(
      "openhands",
    );
    expect(
      byId
        .get("ws:/Users/jane/projects/openhands")
        ?.conversations.map((c) => c.id),
    ).toEqual(["legacy-local-repo"]);
    expect(
      byId.get("__none_workspace")?.conversations.map((c) => c.id),
    ).toEqual(["legacy-worktree"]);
  });
});

describe("partitionByCutoff", () => {
  const now = Date.parse("2026-08-25T12:00:00.000Z");

  it("puts conversations older than the cutoff in the older bucket", () => {
    const items = [
      { updated_at: "2026-08-25T11:30:00.000Z" },
      { updated_at: "2026-08-25T10:00:00.000Z" },
    ];

    const { recent, older } = partitionByCutoff(
      items,
      OLDER_CONVERSATION_CUTOFF_MS["1h"],
      now,
    );

    expect(recent.map((item) => item.updated_at)).toEqual([
      "2026-08-25T11:30:00.000Z",
    ]);
    expect(older.map((item) => item.updated_at)).toEqual([
      "2026-08-25T10:00:00.000Z",
    ]);
  });

  it("keeps a 2-hour-old conversation recent when the cutoff is 1 day", () => {
    const items = [{ updated_at: "2026-08-25T10:00:00.000Z" }];

    const { recent, older } = partitionByCutoff(
      items,
      OLDER_CONVERSATION_CUTOFF_MS["1d"],
      now,
    );

    expect(recent).toHaveLength(1);
    expect(older).toHaveLength(0);
  });

  it("leaves missing timestamps in recent so they are not hidden", () => {
    const { recent, older } = partitionByCutoff(
      [{ updated_at: "" }],
      OLDER_CONVERSATION_CUTOFF_MS["1h"],
      now,
    );

    expect(recent).toHaveLength(1);
    expect(older).toHaveLength(0);
  });

  it("accepts only the known cutoff ids", () => {
    expect(isOlderConversationCutoff("1h")).toBe(true);
    expect(isOlderConversationCutoff("1d")).toBe(true);
    expect(isOlderConversationCutoff("2h")).toBe(false);
  });
});

describe("grouping by tag", () => {
  const labels = {
    emptyTag: "No tag",
    formatTag: (facet: string) => facet,
  };
  const make = (
    id: string,
    tags: Record<string, string> | null,
    updated_at = "2024-01-02T00:00:00.000Z",
  ) =>
    ({
      ...base,
      id,
      title: id,
      updated_at,
      tags,
      workspace: { working_dir: "/workspace" },
    }) as unknown as AppConversation;

  it("lists a multi-tag conversation under each tag and untagged ones under No tag", () => {
    const items = [
      make("a", { team: "infra", env: "prod" }),
      make("b", { team: "infra" }),
      make("c", null),
      make("d", { pinned: "true" }),
      // The project a conversation was turned into is no tag folder.
      make("e", { turnedintoproject: "p1" }),
    ];

    const groups = groupConversationsByTag(items, "updated", labels, false);

    const idsByGroup = Object.fromEntries(
      groups.map((g) => [g.id, g.conversations.map((c) => c.id).sort()]),
    );
    expect(idsByGroup).toEqual({
      "tag:env=prod": ["a"],
      "tag:team=infra": ["a", "b"],
      __none_tag: ["c", "d", "e"],
    });
    expect(groups.find((g) => g.id === "__none_tag")?.label).toBe("No tag");
    expect(groups.every((g) => g.launch === null)).toBe(true);
  });

  it("orders folders by their most recently active conversation", () => {
    const groups = groupConversationsByTag(
      [
        make("old", { team: "a" }, "2024-01-01T00:00:00.000Z"),
        make("new", { team: "b" }, "2024-03-01T00:00:00.000Z"),
      ],
      "updated",
      labels,
      false,
    );

    expect(groups.map((g) => g.id)).toEqual(["tag:team=b", "tag:team=a"]);
  });

  it("uses the supplied formatter for folder labels", () => {
    const groups = groupConversationsByTag(
      [make("a", { team: "infra" })],
      "updated",
      { ...labels, formatTag: (facet) => `<${facet}>` },
      false,
    );

    expect(groups[0]?.label).toBe("<team=infra>");
  });

  it("names project folders with Projects on and drops them with it off", () => {
    const items = [
      make("member", { project: "p1", resolved: "auto", team: "docs" }),
      make("coordinator", { project: "p1" }),
    ];
    const projects = { enabled: true, names: new Map([["p1", "Atlas"]]) };

    const on = groupConversationsByTag(
      items,
      "updated",
      {
        ...labels,
        formatTag: (facet) => formatTagFacetLabel(facet, undefined, projects),
      },
      true,
    );
    const projectFolder = on.find((g) => g.id === "tag:project=p1");
    expect(projectFolder?.label).toBe("Project: Atlas");
    expect(projectFolder?.conversations.map((c) => c.id).sort()).toEqual([
      "coordinator",
      "member",
    ]);

    const off = groupConversationsByTag(items, "updated", labels, false);
    expect(
      Object.fromEntries(
        off.map((g) => [g.id, g.conversations.map((c) => c.id)]),
      ),
    ).toEqual({
      "tag:team=docs": ["member"],
      __none_tag: ["coordinator"],
    });
  });

  it("discovers each tag folder on the first page that contains it", () => {
    const items = [
      make("p0", { team: "a" }),
      make("p1-a", { team: "a" }),
      make("p1-both", { team: "a", env: "prod" }),
    ];
    const pages = new Map([
      ["p0", 0],
      ["p1-a", 1],
      ["p1-both", 1],
    ]);

    const ids = getGroupDiscoveryConversationIds(items, pages, "cloud", {
      groupBy: "tag",
    });

    expect([...ids].sort()).toEqual(["p0", "p1-both"]);
  });
});
