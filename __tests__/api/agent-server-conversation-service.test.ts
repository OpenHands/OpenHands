import { HttpError } from "@openhands/typescript-client";
import {
  ConversationClient,
  ConversationTagsNotAppliedError,
  FileClient,
  ProfilesClient,
  SettingsClient,
  VSCodeClient,
} from "@openhands/typescript-client/clients";
import { http, HttpResponse } from "msw";
import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { server } from "#/mocks/node";
import { WORKSPACE_TAG_KEY } from "#/api/agent-server-adapter";
import {
  __resetActiveStoreForTests,
  getActiveBackend,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import {
  getStoredConversationMetadata,
  setStoredConversationMetadata,
} from "#/api/conversation-metadata-store";
import type { Backend } from "#/api/backend-registry/types";
import { clearCachedAgentServerInfo } from "#/api/agent-server-compatibility";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { getOrganizationSuspension } from "#/api/cloud/organization-suspension-store";
import { AUTOMATION_SETUP_SYSTEM_SUFFIX } from "#/api/automation-form-client-tool";
import HooksService from "#/api/hooks-service";

const {
  mockHttpGet,
  mockHttpPost,
  mockHttpDelete,
  mockConversationClient,
  mockFileClient,
  mockSettingsClient,
  mockSwitchProfile,
  mockSwitchLLM,
  mockGetModelRouter,
  mockAddModelRouterRoute,
  mockSwitchModelRouter,
  mockSendEvent,
  mockGetConversation,
  mockSearchConversations,
  mockUpdateConversation,
  mockUpdateConversationTags,
  mockForkConversation,
  mockGetEvent,
  mockSwitchAcpModel,
  mockVSCodeGetUrl,
  mockVSCodeGetStatus,
  mockGetSettings,
  mockGetSettingsForConversation,
  mockGetProfile,
  mockActivateProfile,
  mockListProfiles,
  mockSaveProfile,
} = vi.hoisted(() => ({
  mockHttpGet: vi.fn(),
  mockHttpPost: vi.fn(),
  mockHttpDelete: vi.fn(),
  mockConversationClient: vi.fn(),
  mockFileClient: vi.fn(),
  mockSettingsClient: vi.fn(),
  mockSwitchProfile: vi.fn(),
  mockSwitchLLM: vi.fn(),
  mockGetModelRouter: vi.fn(),
  mockAddModelRouterRoute: vi.fn(),
  mockSwitchModelRouter: vi.fn(),
  mockSendEvent: vi.fn(),
  mockGetConversation: vi.fn(),
  mockSearchConversations: vi.fn(),
  mockUpdateConversation: vi.fn(),
  mockUpdateConversationTags: vi.fn(),
  mockForkConversation: vi.fn(),
  mockGetEvent: vi.fn(),
  mockSwitchAcpModel: vi.fn(),
  mockVSCodeGetUrl: vi.fn(),
  mockVSCodeGetStatus: vi.fn(),
  mockGetSettings: vi.fn(),
  mockGetSettingsForConversation: vi.fn(),
  mockGetProfile: vi.fn(),
  mockActivateProfile: vi.fn(),
  mockListProfiles: vi.fn(),
  mockSaveProfile: vi.fn(),
}));

vi.mock("@openhands/typescript-client/clients", async () => {
  const actual = await vi.importActual<
    typeof import("@openhands/typescript-client/clients")
  >("@openhands/typescript-client/clients");
  return {
    ...actual,
    ConversationClient: vi.fn(function ConversationClientMock() {
      return mockConversationClient();
    }),
    FileClient: vi.fn(function FileClientMock() {
      return mockFileClient();
    }),
    ProfilesClient: vi.fn(function ProfilesClientMock() {
      return {
        getProfile: mockGetProfile,
        activateProfile: mockActivateProfile,
        listProfiles: mockListProfiles,
        saveProfile: mockSaveProfile,
      };
    }),
    SettingsClient: vi.fn(function SettingsClientMock() {
      return mockSettingsClient();
    }),
    VSCodeClient: vi.fn(function VSCodeClientMock() {
      return { getUrl: mockVSCodeGetUrl, getStatus: mockVSCodeGetStatus };
    }),
  };
});

vi.mock("#/api/agent-server-config", () => ({
  DEFAULT_WORKING_DIR: "workspace/project",
  getAgentServerBaseUrl: vi.fn(() => "http://localhost:54928"),
  getAgentServerSessionApiKey: vi.fn(() => "test-api-key"),
  getAgentServerWorkingDir: vi.fn(() => "/workspace/project/agent-canvas"),
  buildConversationWorkingDir: vi.fn(
    (id: string) => `/state/workspaces/${id.replace(/-/g, "")}`,
  ),
  buildConversationWorkingDirForBackend: vi.fn(
    (id: string) => `/state/workspaces/${id.replace(/-/g, "")}`,
  ),
  getWorkspaceRootForBackend: vi.fn(() => "/workspace/project/agent-canvas"),
  getAgentServerHeaders: vi.fn(() => ({ "X-Session-API-Key": "test-api-key" })),
  shouldLoadPublicSkills: vi.fn(() => true),
  syncBakedSessionApiKey: vi.fn(),
  getLockedCloudHost: vi.fn(() => null),
  getLockedCloudAuthMode: vi.fn(() => "api-key"),
}));

vi.mock("#/api/settings-service/settings-service.api", () => ({
  default: {
    getSettings: mockGetSettings,
    getSettingsForConversation: mockGetSettingsForConversation,
  },
}));

const localBackend: Backend = {
  id: "self-hosted",
  name: "Self-hosted",
  host: "http://localhost:54928",
  apiKey: "test-api-key",
  kind: "local",
};

const cloudBackend: Backend = {
  id: "production",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-token",
  kind: "cloud",
};

const makeDirectConversation = (
  overrides: Record<string, unknown> = {},
): Record<string, unknown> => ({
  id: "conv-1",
  title: "Conversation title",
  created_at: "2026-07-01T12:00:00.000Z",
  updated_at: "2026-07-01T12:01:00.000Z",
  execution_status: "idle",
  metrics: null,
  workspace: { working_dir: "/workspace/project/agent-canvas" },
  ...overrides,
});

const message = {
  role: "user" as const,
  content: [{ type: "text" as const, text: "Please inspect the project" }],
};

// The cloud path talks to the backend through the typescript-client's
// `CloudClient`, which uses `fetch` (direct calls to the cloud host, or a
// POST to the local `/api/cloud-proxy` for runtime-scoped calls). We capture
// those requests with MSW instead of asserting on a transport mock, so the
// tests exercise the real request-construction code in `CloudClient`.
interface RecordedRequest {
  method: string;
  url: string;
  headers: Record<string, string>;
  body: unknown;
}

async function readJsonBody(request: Request): Promise<unknown> {
  const text = await request.text();
  if (!text) return undefined;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/**
 * Register MSW handlers for the given HTTP methods on the specified URL (any
 * URL by default) and record every intercepted request. Each handler responds
 * with `response` (JSON by default, or the raw value when it is a
 * `Blob`/`HttpResponse`). Returns the mutable
 * array of recorded requests so tests can assert on the real wire calls.
 */
function captureRequests(
  methods: Array<"get" | "post" | "patch" | "delete" | "put">,
  response: unknown = {},
  url = "*",
): RecordedRequest[] {
  const recorded: RecordedRequest[] = [];
  const handlers = methods.map((method) =>
    http[method](url, async ({ request }) => {
      recorded.push({
        method: request.method,
        url: request.url,
        headers: Object.fromEntries(request.headers.entries()),
        body: await readJsonBody(request),
      });
      if (response instanceof HttpResponse) return response;
      if (response instanceof Blob) return new HttpResponse(response);
      return HttpResponse.json(response as never);
    }),
  );
  server.use(...handlers);
  return recorded;
}

describe("AgentServerConversationService", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockHttpGet.mockReset();
    mockHttpPost.mockReset();
    mockHttpDelete.mockReset();
    mockGetProfile.mockReset();
    mockActivateProfile.mockReset();
    mockListProfiles.mockReset();
    mockSaveProfile.mockReset();
    mockSwitchProfile.mockReset();
    mockSwitchLLM.mockReset();
    mockGetModelRouter.mockReset();
    mockAddModelRouterRoute.mockReset();
    mockSwitchModelRouter.mockReset();
    mockSendEvent.mockReset();
    mockGetConversation.mockReset();
    mockSearchConversations.mockReset();
    mockUpdateConversation.mockReset();
    mockUpdateConversationTags.mockReset();
    mockForkConversation.mockReset();
    mockGetEvent.mockReset();
    mockSwitchAcpModel.mockReset();
    mockVSCodeGetUrl.mockReset();
    mockVSCodeGetStatus.mockReset();
    vi.mocked(ConversationClient).mockReset();
    vi.mocked(FileClient).mockClear();
    vi.mocked(ProfilesClient).mockClear();
    vi.mocked(SettingsClient).mockClear();
    vi.mocked(VSCodeClient).mockClear();

    mockConversationClient.mockReturnValue({
      createConversation: async (payload: unknown) => {
        const response = await mockHttpPost("/api/conversations", payload);
        return response.data;
      },
      getConversations: async (conversationIds: string[]) => {
        const response = await mockHttpGet("/api/conversations", {
          params: { ids: conversationIds },
        });
        return response.data;
      },
      deleteConversation: async (conversationId: string) => {
        const response = await mockHttpDelete(
          `/api/conversations/${conversationId}`,
        );
        return response.data;
      },
      searchConversations: mockSearchConversations,
      getConversation: mockGetConversation,
      sendEvent: mockSendEvent,
      updateConversation: mockUpdateConversation,
      updateConversationTags: mockUpdateConversationTags,
      forkConversation: mockForkConversation,
      getEvent: mockGetEvent,
      switchAcpModel: mockSwitchAcpModel,
      switchProfile: mockSwitchProfile,
      switchLLM: mockSwitchLLM,
      getModelRouter: mockGetModelRouter,
      addModelRouterRoute: mockAddModelRouterRoute,
      switchModelRouter: mockSwitchModelRouter,
    });
    mockFileClient.mockReturnValue({
      downloadTextFile: async (path: string) => {
        const response = await mockHttpGet("/api/file/download", {
          params: { path },
          responseType: "arrayBuffer",
        });
        return new TextDecoder().decode(response.data);
      },
      downloadTrajectory: async (conversationId: string) => {
        const response = await mockHttpGet(
          `/api/file/download-trajectory/${conversationId}`,
          { responseType: "blob" },
        );
        return response.data;
      },
      // @spec WUP-001 — createConversation resolves relative working dirs
      // via FileClient.getHome before sending the conversation-start payload.
      getHome: async () => ({ home: "/Users/agent" }),
    });
    mockSettingsClient.mockReturnValue({
      listSecrets: vi.fn().mockResolvedValue({ secrets: [] }),
    });
  });

  describe("remaining public conversation contracts", () => {
    beforeEach(() => {
      window.localStorage.clear();
      setRegisteredBackends([localBackend]);
      setActiveSelection({ backendId: localBackend.id });
    });

    it("replaces the complete tag map and returns refreshed tags", async () => {
      const tags = { owner: "alice", acpserver: "codex" };
      mockUpdateConversation.mockResolvedValue(undefined);
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ tags })],
      });
      const result =
        await AgentServerConversationService.updateConversationTags(
          "conv-1",
          tags,
        );
      expect(mockUpdateConversation).toHaveBeenCalledWith("conv-1", { tags });
      expect(result.tags).toEqual(tags);
    });

    it("rejects tag updates when the refreshed conversation is missing", async () => {
      mockUpdateConversation.mockResolvedValue(undefined);
      mockHttpGet.mockResolvedValue({ data: [] });
      await expect(
        AgentServerConversationService.updateConversationTags("gone", {}),
      ).rejects.toThrow("gone");
    });

    it("applies tag flags locally as a full replacement map merged with current tags", async () => {
      const refreshedTags = {
        origin: "slack",
        acpserver: "codex",
        archived: "true",
      };
      mockUpdateConversation.mockResolvedValue(undefined);
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ tags: refreshedTags })],
      });
      const result =
        await AgentServerConversationService.updateConversationTagFlags(
          "conv-1",
          { origin: "slack", acpserver: "codex", pinned: "true" },
          { archived: true, pinned: false },
        );
      // Local PATCH is replace-all: the writer merges the flag changes into
      // the current map, preserving unrelated and reserved keys.
      expect(mockUpdateConversation).toHaveBeenCalledWith("conv-1", {
        tags: refreshedTags,
      });
      expect(result.tags).toEqual(refreshedTags);
    });

    it("applies tag flags on Cloud as a merge patch without touching other keys", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const updated = makeDirectConversation({
        tags: { origin: "slack", pinned: "true" },
      });
      const requests = captureRequests(["patch"], updated);
      await expect(
        AgentServerConversationService.updateConversationTagFlags(
          "conv-1",
          { origin: "slack", pinned: "true", archived: "true" },
          { pinned: false, archived: true },
        ),
      ).resolves.toEqual(updated);
      // Cloud PATCH merges server-side: disabled flags delete via null and
      // unmentioned keys (origin, server-managed keys) are never sent.
      expect(requests).toEqual([
        expect.objectContaining({
          method: "PATCH",
          url: `${cloudBackend.host}/api/v1/app-conversations/conv-1`,
          body: { tags: { pinned: null, archived: "true" } },
        }),
      ]);
      expect(mockUpdateConversation).not.toHaveBeenCalled();
    });

    it("replaces a local tag map with the complete new map", async () => {
      const nextTags = { owner: "alice", automationdraftid: "draft-1" };
      mockUpdateConversation.mockResolvedValue(undefined);
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ tags: nextTags })],
      });

      const result =
        await AgentServerConversationService.replaceConversationTags(
          "conv-1",
          { owner: "alice", automationeditid: "auto-1" },
          nextTags,
        );

      expect(mockUpdateConversation).toHaveBeenCalledWith("conv-1", {
        tags: nextTags,
      });
      expect(result.tags).toEqual(nextTags);
    });

    it("replaces a Cloud tag map by patching only the keys that change", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const updated = makeDirectConversation({
        tags: { agentprofileid: "profile-1", automationdraftid: "draft-1" },
      });
      const requests = captureRequests(["patch"], updated);

      await expect(
        AgentServerConversationService.replaceConversationTags(
          "conv-1",
          { agentprofileid: "profile-1", automationeditid: "auto-1" },
          { agentprofileid: "profile-1", automationdraftid: "draft-1" },
        ),
      ).resolves.toEqual(updated);

      // A dropped key is deleted with null. The unchanged agentprofileid is a
      // server-managed key the app server would reject, so it is not sent.
      expect(requests).toEqual([
        expect.objectContaining({
          method: "PATCH",
          url: `${cloudBackend.host}/api/v1/app-conversations/conv-1`,
          body: {
            tags: { automationdraftid: "draft-1", automationeditid: null },
          },
        }),
      ]);
      expect(mockUpdateConversation).not.toHaveBeenCalled();
    });

    it("saves local tag edits as a patch through one client bound to the saved backend", async () => {
      const otherLocal: Backend = {
        ...localBackend,
        id: "other-local",
        host: "http://localhost:60000",
      };
      setRegisteredBackends([localBackend, otherLocal]);
      setActiveSelection({ backendId: localBackend.id });
      const scope = getActiveBackend();
      const savedTags = { acpserver: "codex", team: "core", priority: "high" };
      mockUpdateConversationTags.mockImplementationOnce(async () => {
        // The user selects another backend while the save is running.
        setActiveSelection({ backendId: otherLocal.id });
        return makeDirectConversation({ tags: savedTags });
      });

      const result =
        await AgentServerConversationService.saveConversationTagEdits(
          "conv-1",
          { team: "web", owner: "alice", acpserver: "codex" },
          // The editor's merged map: `team` edited, `owner` removed and
          // `priority` added.
          { acpserver: "codex", team: "core", priority: "high" },
          scope,
        );

      // Only the edited keys are sent; the SDK merges them into the freshest
      // stored tags, keeping reserved keys and tags written by others.
      expect(mockUpdateConversationTags).toHaveBeenCalledWith("conv-1", {
        team: "core",
        priority: "high",
        owner: null,
      });
      expect(result.tags).toEqual(savedTags);
      expect(mockUpdateConversation).not.toHaveBeenCalled();
      expect(vi.mocked(ConversationClient)).toHaveBeenCalledTimes(1);
      expect(vi.mocked(ConversationClient)).toHaveBeenCalledWith(
        expect.objectContaining({ host: localBackend.host }),
      );
    });

    it("reports a local tag save the server did not apply as not saved", async () => {
      setRegisteredBackends([localBackend]);
      setActiveSelection({ backendId: localBackend.id });
      const notApplied = new ConversationTagsNotAppliedError(["team"], {});
      mockUpdateConversationTags.mockRejectedValueOnce(notApplied);

      const save = AgentServerConversationService.saveConversationTagEdits(
        "conv-1",
        { team: "web" },
        { team: "core" },
        getActiveBackend(),
      );

      await expect(save).rejects.toThrow();
      await expect(save).rejects.not.toBe(notApplied);
    });

    it("saves Cloud tag edits as a patch of the edited keys to the saved scope", async () => {
      const otherCloud: Backend = {
        ...cloudBackend,
        id: "staging",
        host: "https://staging.all-hands.dev",
      };
      setRegisteredBackends([cloudBackend, otherCloud]);
      // The user has since switched elsewhere; the save keeps its own scope.
      setActiveSelection({ backendId: otherCloud.id, orgId: "org-b" });
      const updated = makeDirectConversation({
        tags: { team: "core", priority: "high", other: "concurrent" },
      });
      const requests = captureRequests(["patch"], updated);

      await expect(
        AgentServerConversationService.saveConversationTagEdits(
          "conv/1",
          {
            team: "web",
            owner: "alice",
            acpserver: "codex",
            agentprofileid: "profile-1",
            project: "p1",
            turn: "user",
          },
          // The editor's merged map: `team` edited, `owner` removed,
          // `priority` added, reserved keys kept, server-owned keys dropped.
          {
            team: "core",
            priority: "high",
            acpserver: "codex",
            agentprofileid: "profile-1",
          },
          { backend: cloudBackend, orgId: "org-a" },
        ),
      ).resolves.toMatchObject({ tags: updated.tags });

      // Reserved, provenance and server-owned keys are never sent, so the app
      // server keeps them and any tag written concurrently by someone else.
      expect(requests).toEqual([
        expect.objectContaining({
          method: "PATCH",
          url: `${cloudBackend.host}/api/v1/app-conversations/conv%2F1`,
          body: { tags: { team: "core", priority: "high", owner: null } },
        }),
      ]);
      expect(requests[0].headers["x-org-id"]).toBe("org-a");
      expect(requests[0].headers.authorization).toBe(
        `Bearer ${cloudBackend.apiKey}`,
      );
      expect(mockUpdateConversation).not.toHaveBeenCalled();
    });

    describe("Cloud tag save acknowledgement", () => {
      const scope = { backend: cloudBackend, orgId: "org-a" };
      const recordCloud = (
        patchResponse: unknown,
        storedConversation: unknown,
      ): RecordedRequest[] => {
        const recorded: RecordedRequest[] = [];
        const record = async (request: Request) => {
          recorded.push({
            method: request.method,
            url: request.url,
            headers: Object.fromEntries(request.headers.entries()),
            body: await readJsonBody(request),
          });
        };
        server.use(
          http.patch("*", async ({ request }) => {
            await record(request);
            return HttpResponse.json(patchResponse as never);
          }),
          http.get("*", async ({ request }) => {
            await record(request);
            return HttpResponse.json([storedConversation] as never);
          }),
        );
        return recorded;
      };

      beforeEach(() => {
        setRegisteredBackends([cloudBackend]);
        setActiveSelection({ backendId: cloudBackend.id, orgId: "org-a" });
      });

      it.each([
        {
          change: "an edit",
          openedWith: { team: "web", owner: "alice" },
          sent: { team: "core", owner: null },
        },
        {
          change: "a deletion only",
          openedWith: { team: "core", owner: "alice" },
          sent: { owner: null },
        },
      ])(
        "checks an answer without a tag map to $change against a read in the same scope",
        async ({ openedWith, sent }) => {
          const stored = makeDirectConversation({
            tags: { team: "core", other: "kept" },
          });
          const requests = recordCloud(makeDirectConversation(), stored);

          await expect(
            AgentServerConversationService.saveConversationTagEdits(
              "conv-1",
              openedWith,
              { team: "core" },
              scope,
            ),
          ).resolves.toMatchObject({ tags: { team: "core", other: "kept" } });

          expect(requests.map(({ method }) => method)).toEqual([
            "PATCH",
            "GET",
          ]);
          expect(requests[0].body).toEqual({ tags: sent });
          expect(requests[1].url).toBe(
            `${cloudBackend.host}/api/v1/app-conversations?ids=conv-1`,
          );
          expect(requests[1].headers["x-org-id"]).toBe("org-a");
        },
      );

      it("sends a removed tag named like a built-in property as a deletion", async () => {
        const requests = recordCloud(
          makeDirectConversation({ tags: { team: "web" } }),
          null,
        );

        await expect(
          AgentServerConversationService.saveConversationTagEdits(
            "conv-1",
            { constructor: "x", team: "web" },
            { team: "web" },
            scope,
          ),
        ).resolves.toMatchObject({ tags: { team: "web" } });
        expect(requests.map(({ body }) => body)).toEqual([
          { tags: { constructor: null } },
        ]);
      });

      it("rejects an acknowledged save whose tags do not show the edits", async () => {
        recordCloud(
          makeDirectConversation({ tags: { team: "web", owner: "alice" } }),
          null,
        );

        await expect(
          AgentServerConversationService.saveConversationTagEdits(
            "conv-1",
            { team: "web", owner: "alice" },
            { team: "core" },
            scope,
          ),
        ).rejects.toThrow();
      });

      it("accepts a null tag map as the result of deleting the last tags", async () => {
        const requests = recordCloud(
          makeDirectConversation({ tags: null }),
          null,
        );

        await expect(
          AgentServerConversationService.saveConversationTagEdits(
            "conv-1",
            { owner: "alice", acpserver: "codex" },
            { acpserver: "codex" },
            scope,
          ),
        ).resolves.toMatchObject({ tags: null });
        expect(requests.map(({ method }) => method)).toEqual(["PATCH"]);
      });

      it("sends no write for an unchanged editor and answers from a read", async () => {
        const stored = makeDirectConversation({ tags: { team: "web" } });
        const requests = recordCloud(makeDirectConversation(), stored);

        await expect(
          AgentServerConversationService.saveConversationTagEdits(
            "conv-1",
            { team: "web", acpserver: "codex" },
            { team: "web", acpserver: "codex" },
            scope,
          ),
        ).resolves.toMatchObject({ tags: { team: "web" } });
        expect(requests.map(({ method }) => method)).toEqual(["GET"]);
      });
    });

    it("preserves disabled editor capability and explicit runtime credentials", async () => {
      const status = { enabled: false, running: false };
      mockVSCodeGetStatus.mockResolvedValue(status);
      await expect(
        AgentServerConversationService.getVSCodeStatus(
          "https://runtime.example.test/api/conversations/conv-1",
          "session-key",
        ),
      ).resolves.toEqual(status);
      expect(VSCodeClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "https://runtime.example.test",
          apiKey: "session-key",
        }),
      );
    });

    it("reads the editor token from the runtime with the session key", async () => {
      mockVSCodeGetUrl.mockResolvedValue(
        "http://localhost:60001/?tkn=editor-token&folder=workspace",
      );

      await expect(
        AgentServerConversationService.getVSCodeEditorToken(
          "https://runtime.example.test/api/conversations/conv-1",
          "session-key",
        ),
      ).resolves.toBe("editor-token");
      expect(VSCodeClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "https://runtime.example.test",
          apiKey: "session-key",
        }),
      );
    });

    it("renames Cloud conversations through the Cloud resource", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const renamed = makeDirectConversation({ title: "Cloud title" });
      const requests = captureRequests(["patch"], renamed);
      await expect(
        AgentServerConversationService.updateConversationTitle(
          "conv-1",
          "Cloud title",
        ),
      ).resolves.toEqual(renamed);
      expect(requests).toEqual([
        expect.objectContaining({
          method: "PATCH",
          url: `${cloudBackend.host}/api/v1/app-conversations/conv-1`,
          body: { title: "Cloud title" },
        }),
      ]);
      expect(mockUpdateConversation).not.toHaveBeenCalled();
    });

    it.each([
      { agent_profile_id: 42, revision: 1 },
      { agent_profile_id: "profile", revision: "one" },
    ])(
      "rejects malformed launched profile metadata: %j",
      async (launched_agent_profile) => {
        mockHttpGet.mockResolvedValue({
          data: [makeDirectConversation({ launched_agent_profile })],
        });
        const [result] =
          await AgentServerConversationService.batchGetAppConversations([
            "conv-1",
          ]);
        expect(result?.launched_agent_profile).toBeNull();
      },
    );

    it("does not create or discover local planners on Cloud", async () => {
      setStoredConversationMetadata("parent", {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        local_planning_conversation_id: "stale-local-planner",
      });
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      await expect(
        AgentServerConversationService.createLocalPlanningConversation(
          "parent",
        ),
      ).rejects.toThrow("require a local backend");
      await expect(
        AgentServerConversationService.getLocalPlanningConversationIds(
          "parent",
        ),
      ).resolves.toEqual([]);
      expect(mockHttpPost).not.toHaveBeenCalled();
      expect(mockHttpGet).not.toHaveBeenCalled();
    });

    it("filters malformed entries out of server-provided child IDs", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({
            sub_conversation_ids: ["planner", 17, null, {}],
          }),
        ],
      });
      const [result] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-1",
        ]);
      expect(result?.sub_conversation_ids).toEqual(["planner"]);
    });

    it.each([false, true])(
      "returns no planner without server children or a stored hint, parent exists=%s",
      async (parentExists) => {
        if (parentExists)
          setStoredConversationMetadata("parent", {
            selected_repository: null,
            selected_branch: null,
            git_provider: null,
          });
        mockHttpGet.mockResolvedValue({
          data: parentExists
            ? [
                makeDirectConversation({
                  id: "parent",
                  sub_conversation_ids: [],
                }),
              ]
            : [],
        });
        await expect(
          AgentServerConversationService.getLocalPlanningConversationIds(
            "parent",
          ),
        ).resolves.toEqual([]);
        expect(mockHttpGet).toHaveBeenCalledExactlyOnceWith(
          "/api/conversations",
          { params: { ids: ["parent"] } },
        );
      },
    );

    it.each([false, true])(
      "uses stored planner metadata when server children are unavailable, fails=%s",
      async (fails) => {
        setStoredConversationMetadata("parent", {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          local_planning_conversation_id: "stored-planner",
        });
        if (fails) mockHttpGet.mockRejectedValue(new Error("old server"));
        else
          mockHttpGet.mockResolvedValue({
            data: [
              makeDirectConversation({
                id: "parent",
                sub_conversation_ids: [],
              }),
            ],
          });
        const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
        try {
          await expect(
            AgentServerConversationService.getLocalPlanningConversationIds(
              "parent",
            ),
          ).resolves.toEqual(["stored-planner"]);
        } finally {
          warn.mockRestore();
        }
      },
    );
  });

  describe("readConversationFile", () => {
    it("downloads the plan from the conversation's own working_dir when no filePath is provided", async () => {
      const encodedPlan = new TextEncoder().encode("# PLAN content").buffer;
      mockHttpGet.mockImplementation((url: string) => {
        if (url === "/api/conversations") {
          return Promise.resolve({
            data: [
              {
                id: "conv-123",
                created_at: "2024-01-01",
                updated_at: "2024-01-01",
                workspace: {
                  working_dir: "/workspace/project/agent-canvas/conv-123",
                },
              },
            ],
          });
        }
        return Promise.resolve({ data: encodedPlan });
      });

      const content =
        await AgentServerConversationService.readConversationFile("conv-123");

      expect(content).toBe("# PLAN content");
      expect(ConversationClient).toHaveBeenCalledWith({
        host: "http://localhost:54928",
        apiKey: "test-api-key",
        workingDir: "/workspace/project/agent-canvas",
      });
      expect(FileClient).toHaveBeenCalledWith({
        conversationId: "conv-123",
        host: "http://localhost:54928",
        apiKey: "test-api-key",
        workingDir: "/workspace/project/agent-canvas/conv-123",
      });
      expect(mockHttpGet).toHaveBeenCalledWith(
        "/api/file/download",
        expect.objectContaining({
          params: {
            path: "/workspace/project/agent-canvas/conv-123/.agents_tmp/PLAN.md",
          },
          responseType: "arrayBuffer",
        }),
      );
    });

    it("rejects explicit file paths outside the conversation workspace", async () => {
      mockHttpGet.mockImplementation((url: string) => {
        if (url === "/api/conversations") {
          return Promise.resolve({
            data: [
              {
                id: "conv-123",
                created_at: "2024-01-01",
                updated_at: "2024-01-01",
                workspace: {
                  working_dir: "/workspace/project/agent-canvas/conv-123",
                },
              },
            ],
          });
        }
        return Promise.resolve({ data: new ArrayBuffer(0) });
      });

      await expect(
        AgentServerConversationService.readConversationFile(
          "conv-123",
          "/workspace/project/agent-canvas/other/PLAN.md",
        ),
      ).rejects.toThrow(
        "Conversation file path must stay inside the workspace",
      );
      expect(mockHttpGet).not.toHaveBeenCalledWith(
        "/api/file/download",
        expect.anything(),
      );
    });
  });
  it("downloads the plan when the conversation workspace uses a Windows path", async () => {
    const encodedPlan = new TextEncoder().encode("# Windows PLAN").buffer;

    mockHttpGet.mockImplementation((url: string) => {
      if (url === "/api/conversations") {
        return Promise.resolve({
          data: [
            {
              id: "conv-windows",
              created_at: "2024-01-01",
              updated_at: "2024-01-01",
              workspace: {
                working_dir: "C:\\Users\\DELL\\workspaces\\conv-windows",
              },
            },
          ],
        });
      }

      return Promise.resolve({ data: encodedPlan });
    });

    const content =
      await AgentServerConversationService.readConversationFile("conv-windows");

    expect(content).toBe("# Windows PLAN");
    expect(mockHttpGet).toHaveBeenCalledWith(
      "/api/file/download",
      expect.objectContaining({
        params: {
          path: "C:/Users/DELL/workspaces/conv-windows/.agents_tmp/PLAN.md",
        },
        responseType: "arrayBuffer",
      }),
    );
  });
  describe("createConversation", () => {
    // #16885 — A named agent profile's pinned LLM (llm_profile_ref) must reach
    // the agent-server as `title_llm_profile` when no explicit preference is
    // set, so the title uses the same model as the running agent. These cover
    // the conversation-creation integration criterion at the service boundary
    // (the POST /api/conversations payload), not just the resolver.
    it("sends the agent profile's pinned LLM as title_llm_profile when no explicit preference is set", async () => {
      mockGetSettings.mockResolvedValue({
        title_llm_profile: null,
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockListProfiles.mockResolvedValue({
        profiles: [
          {
            name: "fast",
            model: "anthropic/claude-haiku",
            base_url: null,
            api_key_set: true,
          },
          {
            name: "powerful",
            model: "anthropic/claude-sonnet",
            base_url: null,
            api_key_set: true,
          },
        ],
        active_profile: "fast",
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        agentLlmProfileRef: "powerful",
      });

      expect(mockHttpPost).toHaveBeenCalledWith(
        "/api/conversations",
        expect.objectContaining({ title_llm_profile: "powerful" }),
      );
    });

    it("keeps an explicit title_llm_profile preference over the agent profile's pinned LLM", async () => {
      mockGetSettings.mockResolvedValue({
        title_llm_profile: "Titles",
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockListProfiles.mockResolvedValue({
        profiles: [
          {
            name: "Titles",
            model: "anthropic/claude-haiku-3-5",
            base_url: null,
            api_key_set: true,
          },
          {
            name: "powerful",
            model: "anthropic/claude-sonnet",
            base_url: null,
            api_key_set: true,
          },
        ],
        active_profile: "powerful",
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        agentLlmProfileRef: "powerful",
      });

      expect(mockHttpPost).toHaveBeenCalledWith(
        "/api/conversations",
        expect.objectContaining({ title_llm_profile: "Titles" }),
      );
    });

    it("falls back to the active profile when the agent profile's pinned LLM is no longer available", async () => {
      mockGetSettings.mockResolvedValue({
        title_llm_profile: null,
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockListProfiles.mockResolvedValue({
        profiles: [
          {
            name: "fast",
            model: "anthropic/claude-haiku",
            base_url: null,
            api_key_set: true,
          },
        ],
        active_profile: "fast",
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      // "powerful" was deleted since the profile was saved, so the resolver
      // must degrade to the account-wide active profile instead of sending an
      // unresolvable name.
      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        agentLlmProfileRef: "powerful",
      });

      expect(mockHttpPost).toHaveBeenCalledWith(
        "/api/conversations",
        expect.objectContaining({ title_llm_profile: "fast" }),
      );
    });

    it("generates a unique conversation_id and isolated working_dir per call", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
      });
      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
      });

      // The first conversation on a cold agent-server can exceed the client's
      // default timeout, so createConversation constructs its ConversationClient
      // with the extended CREATE_CONVERSATION_TIMEOUT_MS (5 minutes).
      expect(ConversationClient).toHaveBeenCalledWith({
        host: "http://localhost:54928",
        apiKey: "test-api-key",
        workingDir: "/workspace/project/agent-canvas",
        timeout: 300000,
      });
      expect(mockHttpPost).toHaveBeenCalledTimes(2);
      const [firstCall, secondCall] = mockHttpPost.mock.calls;
      const firstPayload = firstCall[1] as {
        conversation_id: string;
        workspace: { working_dir: string };
        worktree: boolean;
      };
      const secondPayload = secondCall[1] as {
        conversation_id: string;
        workspace: { working_dir: string };
        worktree: boolean;
      };

      expect(firstPayload.conversation_id).toBeTruthy();
      expect(secondPayload.conversation_id).toBeTruthy();
      expect(firstPayload.conversation_id).not.toBe(
        secondPayload.conversation_id,
      );
      const firstHex = firstPayload.conversation_id.replace(/-/g, "");
      const secondHex = secondPayload.conversation_id.replace(/-/g, "");
      expect(firstPayload.workspace.working_dir).toBe(
        `/state/workspaces/${firstHex}`,
      );
      expect(secondPayload.workspace.working_dir).toBe(
        `/state/workspaces/${secondHex}`,
      );
      expect(firstPayload.worktree).toBe(true);
      expect(secondPayload.worktree).toBe(true);
    });

    // @spec WUP-001 — When the default working_dir is relative, the
    // conversation-start payload must be anchored against the agent-server
    // home dir so the worktree and later file uploads agree on a writable
    // absolute path.
    it("resolves relative default working dirs against /api/file/home", async () => {
      const { buildConversationWorkingDirForBackend: mockedBuilder } =
        await import("#/api/agent-server-config");
      vi.mocked(mockedBuilder).mockImplementationOnce(
        (id: string) => `workspace/project/${id.replace(/-/g, "")}`,
      );
      const { clearAgentServerHomeDirCache } =
        await import("#/api/agent-server-home");
      clearAgentServerHomeDirCache();

      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      const payload = payloadCall[1] as {
        conversation_id: string;
        workspace: { working_dir: string };
      };
      const hex = payload.conversation_id.replace(/-/g, "");
      expect(payload.workspace.working_dir).toBe(
        `/Users/agent/workspace/project/${hex}`,
      );
    });

    // @spec WUP-001 — User-supplied workspace overrides are already absolute
    // (they come from `search_subdirs`), so they must pass through verbatim.
    it("leaves an absolute workingDirOverride untouched", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        workingDirOverride: "/Users/jane/projects/foo",
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      const payload = payloadCall[1] as {
        workspace: { working_dir: string };
        worktree: boolean;
      };
      expect(payload.workspace.working_dir).toBe("/Users/jane/projects/foo");
      expect(payload.worktree).toBe(false);
    });

    it("stamps the selected workspace and repository as server-valid conversation tags (#17386, #15598)", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        workingDirOverride: "/Users/jane/projects/foo/",
        metadata: {
          selected_repository: "OpenHands/OpenHands",
          selected_branch: "main",
          git_provider: "github",
        },
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      const payload = payloadCall[1] as { tags?: Record<string, string> };
      // Normalized path, under a key the agent-server's `^[a-z0-9]+$`
      // validator accepts (an underscored key would 422 the create).
      expect(payload.tags).toMatchObject({
        [WORKSPACE_TAG_KEY]: "/Users/jane/projects/foo",
        repository: "OpenHands/OpenHands",
        selectedbranch: "main",
        gitprovider: "github",
      });
      for (const key of Object.keys(payload.tags ?? {})) {
        expect(key).toMatch(/^[a-z0-9]+$/);
      }
    });

    it("leaves out tag values longer than the agent-server accepts", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        workingDirOverride: `/${"d".repeat(256)}`,
        metadata: {
          selected_repository: `o/${"r".repeat(254)}`,
          selected_branch: "b".repeat(257),
          git_provider: "github",
        },
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      const payload = payloadCall[1] as { tags: Record<string, string> };
      expect(payload.tags.repository).toHaveLength(256);
      expect(payload.tags).not.toHaveProperty("selectedbranch");
      expect(payload.tags).not.toHaveProperty(WORKSPACE_TAG_KEY);
      expect(payload.tags.gitprovider).toBe("github");
    });

    it("sends no workspace tag when no workspace was selected (#17386)", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      const payload = payloadCall[1] as { tags?: Record<string, string> };
      expect(payload.tags?.[WORKSPACE_TAG_KEY]).toBeUndefined();
    });

    it("honors an explicit new-worktree mode for a selected workspace", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        workingDirOverride: "/Users/jane/projects/foo",
        workspaceMode: "new_worktree",
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      const payload = payloadCall[1] as {
        workspace: { working_dir: string };
        worktree: boolean;
      };
      expect(payload.workspace.working_dir).toBe("/Users/jane/projects/foo");
      expect(payload.worktree).toBe(true);
    });

    it("asks for the docker runtime in docker-container mode", async () => {
      const loadWorkspaceHooks = vi.spyOn(HooksService, "loadWorkspaceHooks");
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        workingDirOverride: "/Users/jane/projects/foo",
        workspaceMode: "docker_container",
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      const payload = payloadCall[1] as {
        workspace: { working_dir: string };
        worktree: boolean;
        conversation_runtime?: string;
      };
      expect(payload.workspace.working_dir).toBe("/Users/jane/projects/foo");
      expect(payload.worktree).toBe(false);
      expect(payload.conversation_runtime).toBe("docker");
      // The container cannot see host paths, so no host hooks are loaded.
      expect(loadWorkspaceHooks).not.toHaveBeenCalled();
    });

    it("records a docker conversation started without a workspace", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "docker-no-workspace",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      const created = await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        workspaceMode: "docker_container",
      });

      // Hooks and restarts read it to keep the conversation in its container.
      expect(getStoredConversationMetadata(created.id)?.workspace_mode).toBe(
        "docker_container",
      );
    });

    it("asks a server offering both runtimes for the local one in a host mode", async () => {
      server.use(
        http.get("*/server_info", () =>
          HttpResponse.json({
            version: "1.54.0",
            conversation_runtime: "docker",
            available_conversation_runtimes: ["local", "docker"],
          }),
        ),
      );
      clearCachedAgentServerInfo();
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: {
          id: "ignored-server-id",
          created_at: "2024-01-01",
          updated_at: "2024-01-01",
        },
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        workingDirOverride: "/Users/jane/projects/foo",
        workspaceMode: "local_repo",
      });

      const [payloadCall] = mockHttpPost.mock.calls;
      expect(payloadCall[1]).toMatchObject({ conversation_runtime: "local" });
    });

    it("does not retry a rejected Home launch without the requested effort", async () => {
      mockHttpPost.mockRejectedValueOnce(
        new HttpError(422, "Unprocessable Entity"),
      );

      await expect(
        AgentServerConversationService.createConversation({
          agentProfileId: "profile-1",
          agentProfileKind: "openhands",
          selectedReasoningEffort: "medium",
        }),
      ).rejects.toMatchObject({ status: 422 });

      expect(mockHttpPost).toHaveBeenCalledExactlyOnceWith(
        "/api/conversations",
        expect.objectContaining({
          agent_launch_additions: { selected_reasoning_effort: "medium" },
        }),
      );
    });
  });

  describe("downloadConversation local branch", () => {
    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("hits the local /api/file/download-trajectory endpoint with responseType blob when active backend is local", async () => {
      const zipBlob = new Blob(["zip-bytes"], { type: "application/zip" });
      mockHttpGet.mockResolvedValue({ data: zipBlob });

      const result =
        await AgentServerConversationService.downloadConversation("conv-abc");

      expect(mockHttpGet).toHaveBeenCalledWith(
        "/api/file/download-trajectory/conv-abc",
        expect.objectContaining({ responseType: "blob" }),
      );
      expect(result).toBe(zipBlob);
    });
  });

  describe("deleteConversation local branch", () => {
    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("keeps planning lookup and deletion on the original backend during a switch", async () => {
      const original: Backend = {
        id: "delete-origin",
        kind: "local",
        name: "Original",
        host: "http://original.test",
        apiKey: "original-key",
      };
      const next: Backend = {
        ...original,
        id: "delete-next",
        host: "http://next.test",
        apiKey: "next-key",
      };
      setRegisteredBackends([original, next]);
      setActiveSelection({ backendId: original.id });
      let resolveParent!: (value: unknown) => void;
      mockHttpGet.mockReturnValueOnce(
        new Promise((resolve) => {
          resolveParent = resolve;
        }),
      );
      mockHttpGet.mockResolvedValueOnce({
        data: [
          makeDirectConversation({
            id: "planner",
            tags: { plannerparent: "parent" },
          }),
        ],
      });
      mockHttpDelete.mockResolvedValue({ data: undefined });
      const deletion =
        AgentServerConversationService.deleteConversation("parent");
      setActiveSelection({ backendId: next.id });
      resolveParent({
        data: [
          makeDirectConversation({
            id: "parent",
            sub_conversation_ids: ["planner"],
          }),
        ],
      });
      await deletion;
      expect(mockHttpDelete.mock.calls.map((call) => call[0])).toEqual([
        "/api/conversations/planner",
        "/api/conversations/parent",
      ]);
      expect(
        vi
          .mocked(ConversationClient)
          .mock.calls.map(([options]) => options?.host),
      ).toEqual(expect.arrayContaining([original.host]));
      expect(
        vi
          .mocked(ConversationClient)
          .mock.calls.every(([options]) => options?.host === original.host),
      ).toBe(true);
    });

    it("uses the captured Cloud organization and records suspension there after selection changes", async () => {
      setRegisteredBackends([cloudBackend, localBackend]);
      setActiveSelection({ backendId: cloudBackend.id, orgId: "delete-org" });
      const scope =
        AgentServerConversationService.createConversationDeletionScope();
      setActiveSelection({ backendId: cloudBackend.id, orgId: "other-org" });
      const requests = captureRequests(
        ["delete"],
        HttpResponse.json(
          { detail: "Organization is suspended" },
          { status: 403 },
        ),
      );
      await expect(
        AgentServerConversationService.deleteConversation(
          "cloud-parent",
          scope,
        ),
      ).rejects.toThrow();
      expect(requests[0].url).toBe(
        `${cloudBackend.host}/api/v1/app-conversations/cloud-parent`,
      );
      expect(requests[0].headers["x-org-id"]).toBe("delete-org");
      expect(getOrganizationSuspension(cloudBackend.id, "delete-org")).toBe(
        "organization",
      );
      expect(
        getOrganizationSuspension(cloudBackend.id, "other-org"),
      ).toBeNull();
      setActiveSelection({ backendId: localBackend.id });
      server.use(
        http.delete(
          `${cloudBackend.host}/api/v1/app-conversations/cloud-parent`,
          () => new HttpResponse(null, { status: 204 }),
        ),
      );
      await AgentServerConversationService.deleteConversation(
        "cloud-parent",
        scope,
      );
      expect(mockHttpDelete).not.toHaveBeenCalled();
    });

    it("hits the local /api/conversations/{id} endpoint when active backend is local", async () => {
      mockHttpDelete.mockResolvedValue({ data: undefined });

      await AgentServerConversationService.deleteConversation("conv-abc");

      expect(mockHttpDelete).toHaveBeenCalledWith(
        "/api/conversations/conv-abc",
      );
    });
  });

  describe("conversation update fallbacks", () => {
    it("throws a useful error when repository update cannot reload the conversation", async () => {
      mockHttpGet.mockResolvedValue({ data: [] });

      await expect(
        AgentServerConversationService.updateConversationRepository(
          "missing-conv",
          "OpenHands/agent-canvas",
        ),
      ).rejects.toThrow("Conversation missing-conv was not found");
    });

    it("throws a useful error when title update cannot reload the conversation", async () => {
      mockHttpGet.mockResolvedValue({ data: [] });

      await expect(
        AgentServerConversationService.updateConversationTitle(
          "missing-conv",
          "New title",
        ),
      ).rejects.toThrow("Conversation missing-conv was not found");
    });

    it("normalizes conversation list items with missing timestamps", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-no-timestamps",
            title: "Conversation without timestamps",
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-no-timestamps",
        ]);

      expect(conversation).toMatchObject({
        id: "conv-no-timestamps",
        created_at: "1970-01-01T00:00:00.000Z",
        updated_at: "1970-01-01T00:00:00.000Z",
      });
    });

    it("throws a user-friendly error for unusable conversation list responses", async () => {
      mockHttpGet.mockResolvedValue({ data: [{ title: "missing id" }] });

      await expect(
        AgentServerConversationService.batchGetAppConversations(["missing-id"]),
      ).rejects.toThrow(
        "Unable to load conversations because the selected agent server returned",
      );
    });

    it("reports ids the agent-server does not have as not found instead of malformed", async () => {
      mockHttpGet.mockResolvedValue({
        data: [null, { id: "conv-present", title: "Present" }],
      });

      const conversations =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-gone",
          "conv-present",
        ]);

      expect(conversations[0]).toBeNull();
      expect(conversations[1]).toMatchObject({ id: "conv-present" });
    });

    it("preserves sandbox_status from batchGetAppConversations response", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-paused",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            sandbox_status: "PAUSED",
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-paused",
        ]);

      expect(conversation?.sandbox_status).toBe("PAUSED");
    });

    it("preserves sandbox_status from searchConversations response", async () => {
      const searchSpy = vi.fn().mockResolvedValue({
        items: [
          {
            id: "conv-paused-search",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            sandbox_status: "PAUSED",
          },
        ],
        next_page_id: null,
      });
      // Only searchConversations is called by the service method under test,
      // so we don't need to reproduce the full client mock object.
      mockConversationClient.mockReturnValue({
        searchConversations: searchSpy,
      });

      const result =
        await AgentServerConversationService.searchConversations(10);

      expect(result.items[0]?.sandbox_status).toBe("PAUSED");
    });

    it("passes sandbox_status null through when field is absent", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-no-status",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-no-status",
        ]);

      expect(conversation?.sandbox_status).toBeNull();
    });

    it("archives a local conversation whose runtime cannot resume", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "legacy-local-conversation",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            runtime_info: {
              runtime_status: "missing",
              can_resume: false,
              runtime_error: null,
            },
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "legacy-local-conversation",
        ]);

      expect(conversation?.sandbox_status).toBe("MISSING");
    });

    it("sanitizes malformed optional conversation fields", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-malformed-fields",
            title: "Conversation with malformed fields",
            metrics: {
              accumulated_cost: "1.23",
              max_budget_per_task: 10,
              accumulated_token_usage: {
                prompt_tokens: "123",
                completion_tokens: 4,
              },
            },
            agent: "not an agent object",
            workspace: "not a workspace object",
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-malformed-fields",
        ]);

      expect(conversation?.metrics).toEqual({
        accumulated_cost: null,
        max_budget_per_task: 10,
        accumulated_token_usage: {
          prompt_tokens: 0,
          completion_tokens: 4,
          cache_read_tokens: 0,
          cache_write_tokens: 0,
          context_window: 0,
          per_turn_token: 0,
        },
      });
      expect(conversation?.llm_model).toBeTruthy();
      expect(conversation?.workspace?.working_dir).toBe(
        "/workspace/project/agent-canvas",
      );
    });

    it("preserves the new ACP model fields through the wire normalizer", async () => {
      // Direct adapter tests pass DirectConversationInfo objects in-process
      // and so can't catch the case where the wire-format normalizer
      // (``normalizeAgent`` + ``requireDirectConversationInfo``) drops the
      // newly-added ACP fields. Exercises the full HTTP -> AppConversation
      // path so the chip's model resolution actually has the inputs it
      // needs on a real local-backend fetch.
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-acp-model-wire",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            agent: {
              kind: "ACPAgent",
              acp_model: "claude-opus-4-7",
              llm: { model: "acp-managed" },
            },
            current_model_id: "claude-opus-4-7",
            current_model_name: "Claude Opus 4.7",
            tags: { acpserver: "claude-code" },
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-acp-model-wire",
        ]);

      // ``current_model_name`` wins the precedence chain in the adapter.
      expect(conversation?.agent_kind).toBe("acp");
      expect(conversation?.llm_model).toBe("Claude Opus 4.7");
    });

    it("carries the models an ACP session reported", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-acp-live-models",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            agent: { kind: "ACPAgent", acp_server: "codex" },
            current_model_id: "gpt-6-astra",
            available_models: [
              { model_id: "gpt-6-astra", name: "GPT-6 Astra" },
              { model_id: "gpt-5.6-sol", name: null, description: "fast" },
              { name: "no id" },
            ],
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-acp-live-models",
        ]);

      expect(conversation?.acp_available_models).toEqual([
        { id: "gpt-6-astra", label: "GPT-6 Astra" },
        { id: "gpt-5.6-sol", label: "gpt-5.6-sol" },
      ]);
    });

    it("sources acp_server from the agent when the acpserver tag is absent", async () => {
      // Profile launches don't stamp the ``acpserver`` tag client-side, so the
      // provider identity must survive from ``agent.acp_server`` (SDK #3692)
      // through ``normalizeAgent``. Without it the chip degrades to a generic
      // "ACP" and the in-conversation model picker shows no options (#1571).
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-acp-server-from-agent",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            agent: {
              kind: "ACPAgent",
              acp_server: "claude-code",
              acp_model: "claude-sonnet-4-5",
              llm: { model: "acp-managed" },
            },
            // No ``acpserver`` tag — mirrors an agent_profile_id launch.
            tags: {},
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-acp-server-from-agent",
        ]);

      expect(conversation?.agent_kind).toBe("acp");
      expect(conversation?.acp_server).toBe("claude-code");
    });

    it("falls back to acp_model when SDK runtime fields are absent on the wire", async () => {
      // Older agent-servers don't populate ``current_model_*``. The
      // adapter must still surface a model on the chip — falling through
      // to ``agent.acp_model`` (the Canvas-configured value).
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-acp-fallback",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            agent: {
              kind: "ACPAgent",
              acp_model: "claude-sonnet-4-6",
              llm: { model: "acp-managed" },
            },
            tags: { acpserver: "claude-code" },
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-acp-fallback",
        ]);

      expect(conversation?.llm_model).toBe("claude-sonnet-4-6");
    });

    it("extracts the acpserver tag from the wire payload for the sidebar chip", async () => {
      // The agent-server stamps ``tags.acpserver`` at conversation create
      // time (see ``buildStartConversationRequest``); the read path
      // must surface it so the conversation card can render the human
      // ACP-agent badge ("Claude Code" / "Codex" / "Gemini CLI").
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-acp",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            agent: { kind: "ACPAgent", llm: { model: "acp-managed" } },
            tags: { acpserver: "claude-code" },
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-acp",
        ]);

      expect(conversation?.agent_kind).toBe("acp");
      expect(conversation?.acp_server).toBe("claude-code");
    });

    it("drops non-string tag values while preserving the well-typed ones", async () => {
      // The wire field is server-validated to ``Record[str, str]`` but a
      // misbehaving server (or a future schema drift) shouldn't crash the
      // parser — we drop non-string values and keep the rest so the
      // sidebar still gets whatever good keys made it through.
      mockHttpGet.mockResolvedValue({
        data: [
          {
            id: "conv-malformed-tags",
            created_at: "2024-01-01",
            updated_at: "2024-01-01",
            agent: { kind: "ACPAgent", llm: { model: "acp-managed" } },
            tags: {
              acpserver: "codex",
              numeric: 42,
              nested: { inner: "x" },
              listy: ["a", "b"],
              nully: null,
            },
          },
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-malformed-tags",
        ]);

      expect(conversation?.tags).toEqual({ acpserver: "codex" });
      expect(conversation?.acp_server).toBe("codex");
    });
  });

  describe("switchReasoningEffort", () => {
    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it.each(["local", "cloud"] as const)(
      "sends switches and explicit resets to the %s SDK runtime",
      async (kind) => {
        const backend = kind === "cloud" ? cloudBackend : localBackend;
        setRegisteredBackends([backend]);
        setActiveSelection({ backendId: backend.id });
        const runtime = {
          conversationUrl: "https://sandbox.example.test",
          sessionApiKey: "sandbox-key",
        };
        const origin =
          kind === "cloud" ? runtime.conversationUrl : backend.host;
        const requests: unknown[] = [];
        server.use(
          http.post(
            `${origin}/api/conversations/conv-1/switch_reasoning_effort`,
            async ({ request }) => {
              requests.push({
                body: await request.json(),
                key: request.headers.get("X-Session-API-Key"),
              });
              return HttpResponse.json({ success: true });
            },
          ),
        );
        const sdk = await vi.importActual<
          typeof import("@openhands/typescript-client/clients")
        >("@openhands/typescript-client/clients");
        vi.mocked(ConversationClient).mockImplementation(function (options) {
          return new sdk.ConversationClient(options);
        });

        await AgentServerConversationService.switchReasoningEffort(
          "conv-1",
          "low",
          runtime,
        );
        await AgentServerConversationService.switchReasoningEffort(
          "conv-1",
          null,
          runtime,
        );

        const key = kind === "cloud" ? runtime.sessionApiKey : backend.apiKey;
        expect(requests).toEqual([
          { body: { effort: "low" }, key },
          { body: { effort: null }, key },
        ]);
        expect(mockGetProfile).not.toHaveBeenCalled();
        expect(mockSwitchLLM).not.toHaveBeenCalled();
      },
    );
  });

  describe("switchProfile", () => {
    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
      mockGetModelRouter.mockResolvedValue({ enabled: true, routes: [] });
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("adds a local conversation profile as a model-router route and pins it", async () => {
      mockAddModelRouterRoute.mockResolvedValue({
        enabled: true,
        routes: [{ name: "haiku" }],
      });
      mockSwitchModelRouter.mockResolvedValue({ enabled: true });

      await AgentServerConversationService.switchProfile("conv-1", "haiku");

      expect(mockGetModelRouter).toHaveBeenCalledWith("conv-1");
      expect(mockAddModelRouterRoute).toHaveBeenCalledWith(
        "conv-1",
        "haiku",
        "haiku",
      );
      expect(mockSwitchModelRouter).toHaveBeenCalledWith("conv-1", "haiku");
      expect(mockGetProfile).not.toHaveBeenCalled();
      expect(mockSwitchLLM).not.toHaveBeenCalled();
      expect(mockActivateProfile).not.toHaveBeenCalled();
      expect(mockSwitchProfile).not.toHaveBeenCalled();
    });

    it("reuses an existing model-router route when switching to the same profile again", async () => {
      mockGetModelRouter.mockResolvedValue({
        enabled: true,
        routes: [{ name: "haiku" }],
      });
      mockSwitchModelRouter.mockResolvedValue({ enabled: true });

      await AgentServerConversationService.switchProfile("conv-1", "haiku");

      expect(mockAddModelRouterRoute).not.toHaveBeenCalled();
      expect(mockSwitchModelRouter).toHaveBeenCalledWith("conv-1", "haiku");
      expect(mockGetProfile).not.toHaveBeenCalled();
      expect(mockSwitchLLM).not.toHaveBeenCalled();
    });

    it("activates the profile globally when called without a conversationId", async () => {
      mockActivateProfile.mockResolvedValue({
        name: "haiku",
        message: "ok",
        llm_applied: true,
      });

      await AgentServerConversationService.switchProfile(null, "haiku");

      expect(mockActivateProfile).toHaveBeenCalledWith("haiku");
      // Home-page path: don't touch any conversation's LLM.
      expect(mockGetProfile).not.toHaveBeenCalled();
      expect(mockSwitchProfile).not.toHaveBeenCalled();
      expect(mockSwitchLLM).not.toHaveBeenCalled();
    });

    it("switches a cloud conversation through its runtime model-router", async () => {
      const cloudBackend: Backend = {
        id: "prod",
        name: "Production",
        host: "https://app.all-hands.dev",
        apiKey: "bearer-token",
        kind: "cloud",
      };
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(["post"], { success: true });
      mockAddModelRouterRoute.mockResolvedValue({
        enabled: true,
        routes: [{ name: "haiku" }],
      });
      mockSwitchModelRouter.mockResolvedValue({ enabled: true });

      await AgentServerConversationService.switchProfile("conv-1", "haiku", {
        conversationUrl: "https://runtime.example/api/conversations/conv-1",
        sessionApiKey: "runtime-key",
      });

      expect(requests).toHaveLength(0);
      expect(ConversationClient).toHaveBeenLastCalledWith({
        conversationId: "conv-1",
        host: "https://runtime.example",
        apiKey: "runtime-key",
        workingDir: "/workspace/project/agent-canvas",
      });
      expect(mockGetModelRouter).toHaveBeenCalledWith("conv-1");
      expect(mockAddModelRouterRoute).toHaveBeenCalledWith(
        "conv-1",
        "haiku",
        "haiku",
      );
      expect(mockSwitchModelRouter).toHaveBeenCalledWith("conv-1", "haiku");
      expect(mockGetProfile).not.toHaveBeenCalled();
      expect(mockSwitchLLM).not.toHaveBeenCalled();
      expect(mockSwitchProfile).not.toHaveBeenCalled();
    });
  });

  describe("cloud branches", () => {
    const cloudBackend: Backend = {
      id: "prod",
      name: "Production",
      host: "https://app.all-hands.dev",
      apiKey: "bearer-token",
      kind: "cloud",
    };

    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("forwards parent_conversation_id, agent_type, and sandbox_id to the cloud createConversation payload", async () => {
      const requests = captureRequests(["post"], {
        id: "task-1",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      });

      await AgentServerConversationService.createConversation({
        metadata: null,
        parentConversationId: "parent-conv-1",
        agentType: "plan",
        sandboxId: "sandbox-9",
      });

      expect(requests).toHaveLength(1);
      const [request] = requests;
      expect(request.method).toBe("POST");
      expect(request.url).toBe(`${cloudBackend.host}/api/v1/app-conversations`);
      expect(request.headers.authorization).toBe("Bearer bearer-token");
      expect(request.body).toMatchObject({
        trigger: "gui",
        parent_conversation_id: "parent-conv-1",
        agent_type: "plan",
        sandbox_id: "sandbox-9",
      });
    });

    it("names the source conversation and its workspace choice on the cloud start request", async () => {
      // Arrange
      const requests = captureRequests(["post"], {
        id: "task-1",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      });

      // Act
      await AgentServerConversationService.createConversation({
        metadata: null,
        sandboxId: "sandbox-9",
        sourceConversationId: "source-conv-1",
        sandboxWorkspace: "same",
      });

      // Assert
      expect(requests[0].body).toMatchObject({
        sandbox_id: "sandbox-9",
        source_conversation_id: "source-conv-1",
        sandbox_workspace: "same",
      });
    });

    it("sends launch-only selected_reasoning_effort on cloud OpenHands launches and omits it for ACP", async () => {
      const requests = captureRequests(["post"], {
        id: "task-1",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      });

      await AgentServerConversationService.createConversation({
        metadata: null,
        agentProfileId: "profile-oh",
        agentProfileKind: "openhands",
        llmProfile: "ops55",
        selectedReasoningEffort: "high",
      });
      await AgentServerConversationService.createConversation({
        metadata: null,
        agentProfileId: "profile-acp",
        agentProfileKind: "acp",
        selectedReasoningEffort: "high",
      });

      expect(requests).toHaveLength(2);
      expect(requests[0].body).toMatchObject({
        llm_profile: "ops55",
        agent_launch_additions: { selected_reasoning_effort: "high" },
      });
      expect(requests[1].body).not.toHaveProperty("agent_launch_additions");
    });

    describe("GitLab relay opt-in", () => {
      const gitlabMetadata = {
        selected_repository: "group/private",
        selected_branch: "main",
        git_provider: "gitlab" as const,
      };
      const startTask = {
        id: "task-relay",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      };

      it("omits the relay fields from the default cloud payload", async () => {
        const requests = captureRequests(["post"], startTask);

        await AgentServerConversationService.createConversation({
          initialUserMsg: "hi",
          metadata: gitlabMetadata,
        });

        expect(requests).toHaveLength(1);
        expect(requests[0].body).not.toHaveProperty("gitlab_broker");
        expect(requests[0].body).not.toHaveProperty("git_provider_id");
      });

      it("sends gitlab_broker and the relay's git_provider_id when opted in", async () => {
        const requests = captureRequests(["post"], startTask);

        await AgentServerConversationService.createConversation({
          initialUserMsg: "hi",
          metadata: gitlabMetadata,
          gitlabBroker: {
            project: "group/private",
            access: "read_write",
            gitProviderId: 7,
          },
        });

        expect(requests).toHaveLength(1);
        expect(requests[0].body).toMatchObject({
          selected_repository: "group/private",
          git_provider: "gitlab",
          gitlab_broker: { project: "group/private", access: "read_write" },
          git_provider_id: 7,
          trigger: "gui",
        });
      });

      it("keeps the picked connection when it matches the relay's", async () => {
        const requests = captureRequests(["post"], startTask);

        await AgentServerConversationService.createConversation({
          initialUserMsg: "hi",
          metadata: { ...gitlabMetadata, git_provider_id: 7 },
          gitlabBroker: {
            project: "group/private",
            access: "read",
            gitProviderId: 7,
          },
        });

        expect(requests).toHaveLength(1);
        expect(requests[0].body).toMatchObject({ git_provider_id: 7 });
        expect(
          (requests[0].body as { gitlab_broker?: unknown }).gitlab_broker,
        ).toEqual({ project: "group/private", access: "read" });
      });

      it("omits git_provider_id when neither the pick nor the relay has one", async () => {
        const requests = captureRequests(["post"], startTask);

        await AgentServerConversationService.createConversation({
          initialUserMsg: "hi",
          metadata: gitlabMetadata,
          gitlabBroker: {
            project: "group/private",
            access: "read",
            gitProviderId: null,
          },
        });

        expect(requests).toHaveLength(1);
        expect(
          (requests[0].body as { gitlab_broker?: unknown }).gitlab_broker,
        ).toEqual({ project: "group/private", access: "read" });
        expect(requests[0].body).not.toHaveProperty("git_provider_id");
      });

      it("refuses a relay selection for a different repository without sending", async () => {
        const requests = captureRequests(["post"], startTask);

        await expect(
          AgentServerConversationService.createConversation({
            initialUserMsg: "hi",
            metadata: gitlabMetadata,
            gitlabBroker: { project: "group/other", access: "read" },
          }),
        ).rejects.toThrow();
        expect(requests).toHaveLength(0);
      });

      it("refuses a relay whose connection differs from the picked one without sending", async () => {
        const requests = captureRequests(["post"], startTask);

        await expect(
          AgentServerConversationService.createConversation({
            initialUserMsg: "hi",
            metadata: { ...gitlabMetadata, git_provider_id: 9 },
            gitlabBroker: {
              project: "group/private",
              access: "read",
              gitProviderId: 7,
            },
          }),
        ).rejects.toThrow();
        expect(requests).toHaveLength(0);
      });
    });

    it("sends a picked LLM profile as llm_profile on the cloud start request", async () => {
      const requests = captureRequests(["post"], {
        id: "task-1",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      });

      await AgentServerConversationService.createConversation({
        metadata: null,
        llmProfile: "ops55",
      });

      expect(requests).toHaveLength(1);
      expect(requests[0].body).toMatchObject({ llm_profile: "ops55" });
    });

    it("forwards automation client tools and setup tag to cloud OpenHands conversations", async () => {
      const requests = captureRequests(["post"], {
        id: "task-automation",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      });

      await AgentServerConversationService.createConversation({
        initialUserMsg: "Create a daily report automation",
        automationSetup: true,
        automationSetupContext: "Selected automation: reviewer-123",
        automationSetupTags: {
          automationdraftid: "draft-1",
          automationmaterializeddraftid: "auto-1",
        },
        automationSetupCapabilities: {
          ready: true,
          triggerKinds: ["cron", "event"],
          eventSources: ["jira_dc"],
          eventTypes: [],
          eventTypesBySource: { jira_dc: ["jira:issue_updated"] },
          triggers: {},
          features: [],
        },
        agentProfileKind: "openhands",
      });

      expect(requests).toHaveLength(1);
      const [request] = requests;
      const body = request.body as {
        tags?: Record<string, string>;
        client_tools: Array<{ name: string; description: string }>;
        system_message_suffix?: string;
      };
      expect(body.tags).toEqual({
        automationsetup: "draft",
        automationdraftid: "draft-1",
        automationmaterializeddraftid: "auto-1",
      });
      // The agent is told to propose through the form, not the automation API.
      expect(body.system_message_suffix).toContain("automation_form_update");
      expect(body.system_message_suffix).toBe(
        `${AUTOMATION_SETUP_SYSTEM_SUFFIX}\n\nSelected automation: reviewer-123`,
      );
      expect(request.body).toMatchObject({
        initial_message: {
          content: [{ type: "text", text: "Create a daily report automation" }],
        },
      });
      expect(body.client_tools.map((tool) => tool.name)).toEqual([
        "canvas_ui_control",
        "launch_child_conversation",
        "automation_form_update",
      ]);
      // The form tool carries this deployment's event sources.
      expect(body.client_tools[2].description).toContain(
        "* jira_dc (Jira Data Center): event keys jira:issue_updated.",
      );
    });

    it("does not forward automation client tools to cloud ACP conversations", async () => {
      const requests = captureRequests(["post"], {
        id: "task-acp",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      });

      await AgentServerConversationService.createConversation({
        automationSetup: true,
        initialUserMsg: "Help with this automation",
        automationSetupContext: "Selected automation: reviewer-123",
        agentProfileKind: "acp",
      });

      expect(requests).toHaveLength(1);
      const [request] = requests;
      const body = request.body as {
        tags?: Record<string, string>;
        client_tools?: Array<{ name: string }>;
        system_message_suffix?: string;
      };
      expect(body.tags).toEqual({ automationsetup: "draft" });
      expect(body.client_tools).toBeUndefined();
      expect(body.system_message_suffix).toBeUndefined();
      expect(request.body).toMatchObject({
        initial_message: {
          content: [
            {
              type: "text",
              text: "Help with this automation\n\nSelected automation: reviewer-123",
            },
          ],
        },
      });
    });

    describe("git provider connection", () => {
      const startedTask = {
        id: "task-git",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      };

      it("names the connection the repository was picked from in the start request", async () => {
        const requests = captureRequests(["post"], startedTask);

        await AgentServerConversationService.createConversation({
          metadata: {
            selected_repository: "team/app",
            selected_branch: "main",
            git_provider: "gitlab",
            git_provider_id: 9,
          },
        });

        expect(requests[0].body).toMatchObject({
          selected_repository: "team/app",
          git_provider: "gitlab",
          git_provider_id: 9,
        });
      });

      it("leaves git_provider_id out of the start request when no connection was picked", async () => {
        const requests = captureRequests(["post"], startedTask);

        await AgentServerConversationService.createConversation({
          metadata: {
            selected_repository: "team/app",
            selected_branch: "main",
            git_provider: "gitlab",
            git_provider_id: null,
          },
        });

        expect(requests[0].body).not.toHaveProperty("git_provider_id");
      });

      it("saves the connection with a connected repository", async () => {
        const requests = captureRequests(
          ["patch", "get"],
          [{ id: "conv-cloud-1" }],
          `${cloudBackend.host}/api/v1/app-conversations*`,
        );

        await AgentServerConversationService.updateConversationRepository(
          "conv-cloud-1",
          "team/app",
          "main",
          "gitlab",
          9,
        );

        expect(
          requests.find((request) => request.method === "PATCH")?.body,
        ).toEqual({
          selected_repository: "team/app",
          selected_branch: "main",
          git_provider: "gitlab",
          git_provider_id: 9,
        });
      });

      it("keeps the connection on the stored selection and replaces it with the next repository", async () => {
        captureRequests(
          ["patch", "get"],
          [{ id: "conv-cloud-1" }],
          `${cloudBackend.host}/api/v1/app-conversations*`,
        );

        await AgentServerConversationService.updateConversationRepository(
          "conv-cloud-1",
          "team/app",
          "main",
          "gitlab",
          9,
        );
        expect(
          getStoredConversationMetadata("conv-cloud-1")?.git_provider_id,
        ).toBe(9);

        await AgentServerConversationService.updateConversationRepository(
          "conv-cloud-1",
          "OpenHands/agent-canvas",
          "main",
          "github",
        );
        expect(
          getStoredConversationMetadata("conv-cloud-1"),
        ).not.toHaveProperty("git_provider_id");
      });
    });

    it("leaves an ordinary cloud conversation's system message alone", async () => {
      const requests = captureRequests(["post"], {
        id: "task-chat",
        status: "WORKING",
        app_conversation_id: null,
        agent_server_url: null,
        request: {},
        created_at: "2024-01-01",
        updated_at: "2024-01-01",
      });

      await AgentServerConversationService.createConversation({
        initialUserMsg: "Create a daily report automation",
        agentProfileKind: "openhands",
      });

      expect(requests).toHaveLength(1);
      expect(requests[0].body).not.toHaveProperty("system_message_suffix");
      expect(requests[0].body).not.toHaveProperty("client_tools");
    });

    // Connect Repo on an existing cloud conversation must reach the server, so
    // other clients and server features see the repository.
    it("saves a connected repository on the cloud conversation", async () => {
      // Arrange
      const requests = captureRequests(
        ["patch", "get"],
        [{ id: "conv-cloud-1", selected_repository: "OpenHands/agent-canvas" }],
      );

      // Act
      await AgentServerConversationService.updateConversationRepository(
        "conv-cloud-1",
        "OpenHands/agent-canvas",
        "main",
        "github",
      );

      // Assert
      const patch = requests.find((request) => request.method === "PATCH");
      expect(patch?.url).toBe(
        `${cloudBackend.host}/api/v1/app-conversations/conv-cloud-1`,
      );
      expect(patch?.headers.authorization).toBe("Bearer bearer-token");
      expect(patch?.body).toEqual({
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
      });
    });

    // Older servers reject some repository names (e.g. Azure DevOps
    // org/project/repo). Connect Repo must still work for the user.
    it("keeps the connected repository when the cloud server rejects it", async () => {
      // Arrange
      captureRequests(
        ["patch"],
        HttpResponse.json({ detail: "invalid" }, { status: 500 }),
      );
      captureRequests(
        ["get"],
        [{ id: "conv-cloud-1" }],
        `${cloudBackend.host}/api/v1/app-conversations`,
      );
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

      try {
        // Act
        const conversation =
          await AgentServerConversationService.updateConversationRepository(
            "conv-cloud-1",
            "contoso/project/repo",
            "main",
            "azure_devops",
          );

        // Assert
        expect(warn).toHaveBeenCalled();
        expect(conversation).toMatchObject({
          selected_repository: "contoso/project/repo",
          selected_branch: "main",
          git_provider: "azure_devops",
        });
      } finally {
        warn.mockRestore();
      }
    });

    it("routes readConversationFile to the cloud file endpoint with the file_path query param", async () => {
      const requests = captureRequests(
        ["get"],
        "# PLAN content",
        `${cloudBackend.host}/api/v1/app-conversations/conv-cloud-1/file`,
      );

      const content =
        await AgentServerConversationService.readConversationFile(
          "conv-cloud-1",
        );

      expect(content).toBe("# PLAN content");
      expect(requests).toHaveLength(1);
      const [request] = requests;
      expect(request.method).toBe("GET");
      expect(request.headers.authorization).toBe("Bearer bearer-token");
      expect(request.url).toBe(
        `${cloudBackend.host}/api/v1/app-conversations/conv-cloud-1/file?file_path=%2Fworkspace%2Fproject%2F.agents_tmp%2FPLAN.md`,
      );
    });
  });

  describe("conversation transport and backend routing", () => {
    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
      setRegisteredBackends([localBackend]);
      setActiveSelection({ backendId: localBackend.id });
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("sends a local message to the selected runtime and returns the accepted message", async () => {
      mockSendEvent.mockResolvedValue(undefined);

      const result = await AgentServerConversationService.sendMessage(
        "conv-1",
        message,
        {
          conversationUrl: "http://runtime.internal:9000",
          sessionApiKey: "runtime-key",
        },
      );

      expect(mockSendEvent).toHaveBeenCalledWith("conv-1", message, {
        run: true,
      });
      expect(ConversationClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "http://runtime.internal:9000",
          apiKey: "runtime-key",
        }),
      );
      expect(result).toEqual(message);
    });

    it("sends a cloud message with runtime credentials supplied by the caller", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      mockSendEvent.mockResolvedValue(undefined);

      const result = await AgentServerConversationService.sendMessage(
        "conv-cloud",
        message,
        {
          conversationUrl:
            "http://runtime.example/api/conversations/conv-cloud",
          sessionApiKey: "session-key",
        },
      );

      // Runtime credentials supplied by the caller: no batch-get is issued,
      // and the message goes straight to the runtime via ConversationClient
      // (no /api/cloud-proxy envelope).
      expect(mockSendEvent).toHaveBeenCalledWith("conv-cloud", message, {
        run: true,
      });
      expect(ConversationClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "http://runtime.example",
          apiKey: "session-key",
        }),
      );
      expect(result).toEqual(message);
    });

    it("loads cloud LLM profiles from the conversation runtime", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      mockListProfiles.mockResolvedValue({
        active_profile: null,
        profiles: [{ name: "runtime-profile", model: "openhands/gpt-5.2" }],
      });

      await expect(
        AgentServerConversationService.listConversationLlmProfiles(
          "conv-cloud",
          {
            conversationUrl:
              "http://runtime.example/api/conversations/conv-cloud",
            sessionApiKey: "session-key",
          },
        ),
      ).resolves.toEqual({
        active_profile: null,
        profiles: [{ name: "runtime-profile", model: "openhands/gpt-5.2" }],
      });

      expect(ProfilesClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "http://runtime.example",
          apiKey: "session-key",
          conversationId: "conv-cloud",
        }),
      );
      expect(mockListProfiles).toHaveBeenCalled();
    });

    it("copies encrypted OpenHands-provider credentials from the runtime before saving a cloud LLM profile", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      mockListProfiles.mockResolvedValue({
        active_profile: "current-openhands",
        profiles: [
          {
            name: "current-openhands",
            model: "openhands/gpt-5.1",
            api_key_set: true,
          },
        ],
      });
      mockGetProfile.mockResolvedValue({
        name: "current-openhands",
        api_key_set: true,
        config: {
          model: "openhands/gpt-5.1",
          api_key: "gAAAAA-runtime-llm-key",
          base_url: "https://runtime-litellm.example",
        },
      });
      mockSaveProfile.mockResolvedValue({
        name: "custom-glm-52",
        message: "saved",
      });

      await expect(
        AgentServerConversationService.saveConversationLlmProfile(
          "conv-cloud",
          "custom-glm-52",
          {
            llm: { model: "openhands/glm-5.2", stream: true },
            include_secrets: true,
          },
          {
            conversationUrl:
              "http://runtime.example/api/conversations/conv-cloud",
            sessionApiKey: "session-key",
          },
        ),
      ).resolves.toEqual({ name: "custom-glm-52", message: "saved" });

      expect(mockGetProfile).toHaveBeenCalledWith("current-openhands", {
        exposeSecrets: "encrypted",
      });
      expect(mockSaveProfile).toHaveBeenCalledWith("custom-glm-52", {
        llm: {
          model: "openhands/glm-5.2",
          stream: true,
          api_key: "gAAAAA-runtime-llm-key",
          base_url: "https://runtime-litellm.example",
        },
        include_secrets: true,
      });
    });

    it("saves a cloud LLM profile through the conversation runtime", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const request = {
        llm: { model: "openhands/gpt-5.2", api_key: "runtime-secret" },
        include_secrets: true,
      };
      mockSaveProfile.mockResolvedValue({
        name: "custom-gpt-52",
        message: "saved",
      });

      await expect(
        AgentServerConversationService.saveConversationLlmProfile(
          "conv-cloud",
          "custom-gpt-52",
          request,
          {
            conversationUrl:
              "http://runtime.example/api/conversations/conv-cloud",
            sessionApiKey: "session-key",
          },
        ),
      ).resolves.toEqual({ name: "custom-gpt-52", message: "saved" });

      expect(ProfilesClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "http://runtime.example",
          apiKey: "session-key",
          conversationId: "conv-cloud",
        }),
      );
      expect(mockSaveProfile).toHaveBeenCalledWith("custom-gpt-52", request);
    });

    it("loads a cloud model router from the conversation runtime", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      mockGetModelRouter.mockResolvedValue({
        enabled: true,
        routes: [{ name: "runtime-route", model: "openhands/gpt-5.2" }],
      });

      await expect(
        AgentServerConversationService.getModelRouter("conv-cloud", {
          conversationUrl:
            "http://runtime.example/api/conversations/conv-cloud",
          sessionApiKey: "session-key",
        }),
      ).resolves.toEqual({
        enabled: true,
        routes: [{ name: "runtime-route", model: "openhands/gpt-5.2" }],
      });

      expect(ConversationClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "http://runtime.example",
          apiKey: "session-key",
          conversationId: "conv-cloud",
        }),
      );
      expect(mockGetModelRouter).toHaveBeenCalledWith("conv-cloud");
    });

    it("adds a cloud model router route through the conversation runtime", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      mockGetModelRouter.mockResolvedValue({ enabled: true, routes: [] });
      mockAddModelRouterRoute.mockResolvedValue({
        enabled: true,
        routes: [{ name: "custom-gpt-52", model: "openhands/gpt-5.2" }],
      });

      await expect(
        AgentServerConversationService.addModelRouterRoute(
          "conv-cloud",
          "custom-gpt-52",
          {
            conversationUrl:
              "http://runtime.example/api/conversations/conv-cloud",
            sessionApiKey: "session-key",
          },
        ),
      ).resolves.toEqual({
        enabled: true,
        routes: [{ name: "custom-gpt-52", model: "openhands/gpt-5.2" }],
      });

      expect(ConversationClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "http://runtime.example",
          apiKey: "session-key",
          conversationId: "conv-cloud",
        }),
      );
      expect(mockGetModelRouter).toHaveBeenCalledWith("conv-cloud");
      expect(mockAddModelRouterRoute).toHaveBeenCalledWith(
        "conv-cloud",
        "custom-gpt-52",
        "custom-gpt-52",
      );
    });

    it("loads missing cloud runtime credentials before sending a message", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests: RecordedRequest[] = [];
      mockSendEvent.mockResolvedValue(undefined);
      server.use(
        http.get(
          "https://app.all-hands.dev/api/v1/app-conversations",
          async ({ request }) => {
            requests.push({
              method: request.method,
              url: request.url,
              headers: Object.fromEntries(request.headers.entries()),
              body: await readJsonBody(request),
            });
            return HttpResponse.json([
              {
                id: "conv-cloud",
                conversation_url:
                  "  http://runtime.example/api/conversations/conv-cloud  ",
                session_api_key: "  fetched-key  ",
              },
            ]);
          },
        ),
      );

      await AgentServerConversationService.sendMessage("conv-cloud", message);

      // The batch-get still resolves runtime credentials from the App API...
      const batchGet = requests.find((req) => req.method === "GET");
      expect(batchGet?.url).toContain("ids=conv-cloud");
      // ...but the send now targets the runtime host directly with the
      // fetched session key (no /api/cloud-proxy POST).
      expect(ConversationClient).toHaveBeenCalledWith(
        expect.objectContaining({
          host: "http://runtime.example",
          apiKey: "fetched-key",
        }),
      );
      expect(mockSendEvent).toHaveBeenCalledWith("conv-cloud", message, {
        run: true,
      });
    });

    it("explains when a cloud sandbox has not published runtime credentials", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const proxyRequests = captureRequests(["post"], {});
      server.use(
        http.get("https://app.all-hands.dev/api/v1/app-conversations", () =>
          HttpResponse.json([]),
        ),
      );

      await expect(
        AgentServerConversationService.sendMessage("conv-cloud", message),
      ).rejects.toThrow("Conversation sandbox is still starting");
      expect(proxyRequests).toHaveLength(0);
    });

    it("returns no start task for a synchronously-created local conversation", async () => {
      await expect(
        AgentServerConversationService.getStartTask("local-task"),
      ).resolves.toBeNull();
    });

    it("loads a cloud conversation start task", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const task = {
        id: "task-1",
        created_by_user_id: null,
        status: "READY" as const,
        detail: null,
        app_conversation_id: "conv-cloud",
        agent_server_url: "http://runtime.example",
        request: {},
        created_at: "2026-07-01T12:00:00.000Z",
        updated_at: "2026-07-01T12:01:00.000Z",
      };
      const requests = captureRequests(
        ["get"],
        [task],
        `${cloudBackend.host}/api/v1/app-conversations/start-tasks`,
      );

      await expect(
        AgentServerConversationService.getStartTask("task-1"),
      ).resolves.toEqual(task);
      expect(requests).toHaveLength(1);
      expect(requests[0].url).toContain(
        "/api/v1/app-conversations/start-tasks?ids=task-1",
      );
    });

    it("requests a VS Code URL for the conversation workspace", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({
            workspace: { working_dir: "/workspace/repos/canvas" },
          }),
        ],
      });
      mockVSCodeGetUrl.mockResolvedValue("http://localhost:3000/vscode");

      const result = await AgentServerConversationService.getVSCodeUrl(
        "conv-1",
        "http://runtime.internal:9000",
        "runtime-key",
      );

      expect(mockVSCodeGetUrl).toHaveBeenCalledWith({
        baseUrl: window.location.origin,
        workspaceDir: "/workspace/repos/canvas",
      });
      expect(result).toEqual({
        vscode_url: "http://localhost:3000/vscode",
      });
    });

    it("uses the configured working directory when a conversation has no workspace", async () => {
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ workspace: null })],
      });

      await expect(
        AgentServerConversationService.resolveConversationWorkingDir("conv-1"),
      ).resolves.toBe("/workspace/project/agent-canvas");
    });

    it("uses the configured working directory when the conversation is absent", async () => {
      mockHttpGet.mockResolvedValue({ data: [] });

      await expect(
        AgentServerConversationService.resolveConversationWorkingDir(
          "missing-conv",
        ),
      ).resolves.toBe("/workspace/project/agent-canvas");
    });

    it("omits the browser origin when requesting a VS Code URL during SSR", async () => {
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ workspace: null })],
      });
      mockVSCodeGetUrl.mockResolvedValue("http://localhost:3000/vscode");
      const browserWindow = window;
      Object.defineProperty(globalThis, "window", {
        configurable: true,
        value: undefined,
      });

      try {
        await AgentServerConversationService.getVSCodeUrl("conv-1", undefined);
      } finally {
        Object.defineProperty(globalThis, "window", {
          configurable: true,
          value: browserWindow,
        });
      }

      expect(mockVSCodeGetUrl).toHaveBeenCalledWith({
        baseUrl: undefined,
        workspaceDir: "/workspace/project/agent-canvas",
      });
    });

    it("does not contact a backend for an empty conversation batch", async () => {
      await expect(
        AgentServerConversationService.batchGetAppConversations([]),
      ).resolves.toEqual([]);
      expect(ConversationClient).not.toHaveBeenCalled();
    });

    it("routes conversation batches to the cloud app endpoint", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const conversation = {
        id: "conv-cloud",
        title: "Cloud conversation",
      };
      const requests = captureRequests(
        ["get"],
        [conversation],
        `${cloudBackend.host}/api/v1/app-conversations`,
      );

      await expect(
        AgentServerConversationService.batchGetAppConversations(["conv-cloud"]),
      ).resolves.toEqual([conversation]);
      expect(requests).toHaveLength(1);
      expect(requests[0].url).toContain("ids=conv-cloud");
    });

    it("rejects public sharing on a local backend", async () => {
      await expect(
        AgentServerConversationService.updateConversationPublicFlag(
          "conv-1",
          true,
        ),
      ).rejects.toThrow("Public sharing requires a cloud backend");
    });
  });

  describe("conversation response validation and runtime state", () => {
    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
      setRegisteredBackends([localBackend]);
      setActiveSelection({ backendId: localBackend.id });
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("rejects a conversation batch that is not a list", async () => {
      mockHttpGet.mockResolvedValue({ data: { id: "conv-1" } });

      await expect(
        AgentServerConversationService.batchGetAppConversations(["conv-1"]),
      ).rejects.toThrow(
        "Unable to load conversations because the selected agent server returned",
      );
    });

    it("resolves an id the agent server does not know to null", async () => {
      // The batch endpoint answers `null` for each id it does not have.
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "conv-1" }), null],
      });

      const conversations =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-1",
          "missing-id",
        ]);

      expect(conversations).toHaveLength(2);
      expect(conversations[0]?.id).toBe("conv-1");
      expect(conversations[1]).toBeNull();
    });

    it.each([
      ["array item", []],
      ["numeric id", { id: 7 }],
      ["blank id", { id: "   " }],
    ])(
      "rejects a malformed conversation list item: %s",
      async (_label, item) => {
        mockHttpGet.mockResolvedValue({ data: [item] });

        await expect(
          AgentServerConversationService.batchGetAppConversations(["conv-1"]),
        ).rejects.toThrow(
          "Unable to load conversations because the selected agent server returned",
        );
      },
    );

    it("normalizes camel-case timestamps and malformed nested optional fields", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({
            id: "  conv-camel  ",
            created_at: undefined,
            updated_at: "   ",
            createdAt: "2026-06-30T10:00:00.000Z",
            updatedAt: "2026-06-30T11:00:00.000Z",
            execution_status: 42,
            metrics: {
              accumulated_cost: 1.5,
              max_budget_per_task: "unlimited",
              accumulated_token_usage: null,
            },
            agent: {
              kind: 7,
              acp_server: 7,
              acp_model: 7,
              llm: "not-an-object",
            },
            workspace: { working_dir: 7 },
            tags: "not-an-object",
            current_model_id: 7,
            current_model_name: 7,
          }),
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-camel",
        ]);

      expect(conversation).toMatchObject({
        id: "conv-camel",
        created_at: "2026-06-30T10:00:00.000Z",
        updated_at: "1970-01-01T00:00:00.000Z",
        execution_status: "idle",
        metrics: {
          accumulated_cost: 1.5,
          max_budget_per_task: null,
          accumulated_token_usage: null,
        },
      });
    });

    it("accepts a legacy list response from conversation search", async () => {
      mockSearchConversations.mockResolvedValue([
        makeDirectConversation({ id: "legacy-conv" }),
      ]);

      const result = await AgentServerConversationService.searchConversations();

      expect(mockSearchConversations).toHaveBeenCalledWith({
        limit: 20,
        page_id: undefined,
        sort_order: "UPDATED_AT_DESC",
      });
      expect(result.items[0]?.id).toBe("legacy-conv");
      expect(result.next_page_id).toBeNull();
    });

    it("preserves the parent conversation link from conversation search", async () => {
      mockSearchConversations.mockResolvedValue([
        makeDirectConversation({
          id: "child-conv",
          parent_conversation_id: "parent-conv",
        }),
      ]);

      const result = await AgentServerConversationService.searchConversations();

      expect(result.items[0]?.parent_conversation_id).toBe("parent-conv");
    });

    it("preserves a string cursor from a paginated conversation search", async () => {
      mockSearchConversations.mockResolvedValue({
        items: [makeDirectConversation({ id: "page-conv" })],
        next_page_id: "next-page",
      });

      const result = await AgentServerConversationService.searchConversations(
        5,
        "current-page",
      );

      expect(result.next_page_id).toBe("next-page");
      expect(mockSearchConversations).toHaveBeenCalledWith({
        limit: 5,
        page_id: "current-page",
        sort_order: "UPDATED_AT_DESC",
      });
    });

    it("reads a scoped local search page with only the captured backend's host and key", async () => {
      // The held backend has no key; the active one has one it must not lend.
      const held: Backend = {
        ...localBackend,
        id: "held-local",
        host: "http://localhost:60000",
        apiKey: "",
      };
      setRegisteredBackends([held, localBackend]);
      setActiveSelection({ backendId: localBackend.id });
      mockSearchConversations.mockResolvedValue({
        items: [],
        next_page_id: null,
      });

      await AgentServerConversationService.searchConversations(20, "p2", {
        backend: held,
        orgId: null,
      });

      const options = vi.mocked(ConversationClient).mock.calls.at(-1)?.[0];
      expect(options).toMatchObject({ host: held.host });
      expect(options).not.toHaveProperty("apiKey");
    });

    it.each(["org-a", null])(
      "reads a scoped Cloud search page from the captured backend and organization %s",
      async (orgId) => {
        const held: Backend = {
          ...cloudBackend,
          id: "held-cloud",
          host: "https://held.example.test",
          apiKey: "held-token",
        };
        setRegisteredBackends([held, localBackend]);
        setActiveSelection({ backendId: held.id, orgId: "org-b" });
        const requests = captureRequests(
          ["get"],
          { items: [], next_page_id: null },
          `${held.host}/api/v1/app-conversations/search`,
        );
        // The user has since switched to another backend.
        setActiveSelection({ backendId: localBackend.id });

        await AgentServerConversationService.searchConversations(20, "p2", {
          backend: held,
          orgId,
        });

        expect(requests).toEqual([
          expect.objectContaining({
            method: "GET",
            url: `${held.host}/api/v1/app-conversations/search?limit=20&page_id=p2&sort_order=UPDATED_AT_DESC`,
          }),
        ]);
        expect(requests[0].headers.authorization).toBe("Bearer held-token");
        expect(requests[0].headers["x-org-id"]).toBe(orgId ?? undefined);
      },
    );

    it("keeps healthy and identifiable broken rows when another row is malformed", async () => {
      mockSearchConversations.mockResolvedValue({
        items: [
          null,
          makeDirectConversation({ id: "healthy" }),
          { title: "No ID" },
        ],
        broken_items: [
          {
            id: "damaged",
            title: "Forked conversation",
            reason: "state",
            updated_at: "2099-01-01T00:00:00Z",
          },
        ],
        next_page_id: "next-page",
      });

      const page = await AgentServerConversationService.searchConversations();

      expect(page.items).toMatchObject([
        {
          id: "damaged",
          title: "Forked conversation",
          broken_reason: "state",
          conversation_url: null,
        },
        { id: "healthy" },
      ]);
      expect(page.next_page_id).toBe("next-page");
    });

    it("propagates a backend error during conversation search", async () => {
      const error = new Error("Unauthorized");
      mockSearchConversations.mockRejectedValue(error);

      await expect(
        AgentServerConversationService.searchConversations(),
      ).rejects.toBe(error);
    });

    it.each([
      ["primitive page", "invalid-page"],
      ["missing item list", { items: null, next_page_id: null }],
    ])(
      "rejects a malformed conversation search response: %s",
      async (_label, page) => {
        mockSearchConversations.mockResolvedValue(page);

        await expect(
          AgentServerConversationService.searchConversations(),
        ).rejects.toThrow(
          "Unable to load conversations because the selected agent server returned",
        );
      },
    );

    it("routes conversation search through the cloud backend", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(
        ["get"],
        { items: [], next_page_id: "cloud-next" },
        `${cloudBackend.host}/api/v1/app-conversations/search`,
      );

      const result = await AgentServerConversationService.searchConversations(
        7,
        "cloud-page",
      );

      expect(result).toEqual({ items: [], next_page_id: "cloud-next" });
      expect(requests).toHaveLength(1);
      expect(requests[0].url).toContain(
        "limit=7&page_id=cloud-page&sort_order=UPDATED_AT_DESC",
      );
    });

    it("uses safe defaults for a sparse runtime response", async () => {
      mockGetConversation.mockResolvedValue(
        makeDirectConversation({
          title: "   ",
          execution_status: null,
          metrics: {
            accumulated_cost: null,
            max_budget_per_task: null,
            accumulated_token_usage: null,
          },
          stats: null,
        }),
      );

      const result =
        await AgentServerConversationService.getRuntimeConversation(
          "conv-1",
          undefined,
        );

      expect(result).toMatchObject({
        id: "conv-1",
        title: "Conversation conv-",
        status: "idle",
        stats: { usage_to_metrics: {} },
        max_budget_per_run: null,
      });
    });

    it("preserves valid runtime status, title, metrics, and stats", async () => {
      const stats = { usage_to_metrics: { agent: { model_name: "gpt-5" } } };
      mockGetConversation.mockResolvedValue(
        makeDirectConversation({
          title: "Running conversation",
          execution_status: "running",
          max_budget_per_run: 5,
          metrics: {
            accumulated_cost: 2,
            max_budget_per_task: 10,
            accumulated_token_usage: {
              prompt_tokens: 5,
              completion_tokens: 4,
              cache_read_tokens: 3,
              cache_write_tokens: 2,
              context_window: 100,
              per_turn_token: 9,
            },
          },
          stats,
        }),
      );

      const result =
        await AgentServerConversationService.getRuntimeConversation(
          "conv-1",
          "http://runtime.internal:9000",
          "runtime-key",
        );

      expect(result).toMatchObject({
        title: "Running conversation",
        status: "running",
        max_budget_per_run: 5,
        metrics: {
          accumulated_cost: 2,
          max_budget_per_task: 10,
          accumulated_token_usage: {
            prompt_tokens: 5,
            completion_tokens: 4,
            cache_read_tokens: 3,
            cache_write_tokens: 2,
            context_window: 100,
            per_turn_token: 9,
          },
        },
        stats,
      });
    });

    it("maps an unknown runtime status to idle", async () => {
      mockGetConversation.mockResolvedValue(
        makeDirectConversation({ execution_status: "future-status" }),
      );

      const result =
        await AgentServerConversationService.getRuntimeConversation(
          "conv-1",
          undefined,
        );

      expect(result.status).toBe("idle");
    });

    it("loads runtime state directly from the conversation runtime when a runtime URL is known", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      // getRuntimeConversation reads the per-conversation runtime agent-server
      // directly at the supplied conversationUrl/sessionApiKey, so the
      // ConversationClient is constructed against those runtime coordinates
      // rather than routed through the cloud proxy.
      mockGetConversation.mockResolvedValue(
        makeDirectConversation({
          execution_status: "paused",
          max_budget_per_run: 3,
        }),
      );

      const result =
        await AgentServerConversationService.getRuntimeConversation(
          "conv-cloud",
          "http://runtime.example/api/conversations/conv-cloud",
          "session-key",
        );

      expect(result.status).toBe("paused");
      expect(result.max_budget_per_run).toBe(3);
      expect(mockGetConversation).toHaveBeenCalledWith("conv-cloud");
      expect(ConversationClient).toHaveBeenLastCalledWith({
        conversationId: "conv-cloud",
        host: "http://runtime.example",
        apiKey: "session-key",
        workingDir: "/workspace/project/agent-canvas",
      });
    });

    it("rejects a cloud runtime read when no runtime coordinates are available", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const proxyRequests = captureRequests(["post"], {});

      await expect(
        AgentServerConversationService.getRuntimeConversation(
          "conv-cloud",
          null,
        ),
      ).rejects.toThrow("No backend is configured");
      expect(mockGetConversation).not.toHaveBeenCalled();
      expect(proxyRequests).toHaveLength(0);
    });

    // @spec #17924 — The hooks dialog reads the conversation's workspace hooks.
    describe("getHooks", () => {
      // POST /api/hooks as the agent-server serializes it: every event key,
      // and every HookDefinition field with its default.
      const workspaceHookConfig = {
        pre_tool_use: [
          {
            matcher: "terminal",
            hooks: [
              {
                type: "command",
                name: null,
                command: "true",
                prompt: null,
                system_prompt: null,
                tools: [],
                timeout: 10,
                max_iterations: 3,
                async: false,
              },
            ],
          },
        ],
        post_tool_use: [],
        user_prompt_submit: [],
        session_start: [],
        session_end: [],
        stop: [],
      };

      function serveWorkspaceHooks(body: object, status = 200) {
        const projectDirs: unknown[] = [];
        server.use(
          http.post("*/api/hooks", async ({ request }) => {
            const { project_dir: projectDir } = (await request.json()) as {
              project_dir?: unknown;
            };
            projectDirs.push(projectDir);
            return HttpResponse.json(body, { status });
          }),
        );
        return projectDirs;
      }

      beforeEach(() => {
        clearCachedAgentServerInfo();
      });

      it("lists the hooks of the workspace the conversation was started in", async () => {
        setStoredConversationMetadata("conv-1", {
          selected_repository: null,
          selected_branch: null,
          git_provider: null,
          selected_workspace: "/home/user/qa-hooks-repo",
          workspace_mode: "new_worktree",
        });
        const projectDirs = serveWorkspaceHooks({
          hook_config: workspaceHookConfig,
        });

        await expect(
          AgentServerConversationService.getHooks("conv-1"),
        ).resolves.toEqual({
          hooks: [
            {
              event_type: "pre_tool_use",
              matchers: [
                {
                  matcher: "terminal",
                  hooks: [
                    {
                      type: "command",
                      command: "true",
                      timeout: 10,
                      async: false,
                    },
                  ],
                },
              ],
            },
          ],
        });
        // The workspace root, not the per-conversation worktree.
        expect(projectDirs).toEqual(["/home/user/qa-hooks-repo"]);
      });

      it("reads the backend workspace root for a conversation without an attached workspace", async () => {
        const projectDirs = serveWorkspaceHooks({ hook_config: null });

        await expect(
          AgentServerConversationService.getHooks("conv-1"),
        ).resolves.toEqual({ hooks: [] });
        expect(projectDirs).toEqual(["/workspace/project/agent-canvas"]);
      });

      it("rejects when the agent-server cannot load the workspace hooks", async () => {
        serveWorkspaceHooks({ detail: "Internal Server Error" }, 500);

        await expect(
          AgentServerConversationService.getHooks("conv-1"),
        ).rejects.toThrow();
      });

      it("resolves to no hooks without a request when there is no conversation id or local backend", async () => {
        const projectDirs = serveWorkspaceHooks({
          hook_config: workspaceHookConfig,
        });

        await expect(
          AgentServerConversationService.getHooks(""),
        ).resolves.toEqual({ hooks: [] });
        setRegisteredBackends([cloudBackend]);
        setActiveSelection({ backendId: cloudBackend.id });
        await expect(
          AgentServerConversationService.getHooks("conv-cloud"),
        ).resolves.toEqual({ hooks: [] });
        expect(projectDirs).toEqual([]);
      });
    });

    it("normalizes dot segments while keeping a requested file inside the workspace", async () => {
      const encoded = new TextEncoder().encode("plan").buffer;
      mockHttpGet.mockImplementation((url: string) =>
        Promise.resolve({
          data:
            url === "/api/conversations" ? [makeDirectConversation()] : encoded,
        }),
      );

      await expect(
        AgentServerConversationService.readConversationFile(
          "conv-1",
          "/workspace/project/agent-canvas/./notes/../PLAN.md",
        ),
      ).resolves.toBe("plan");
      expect(mockHttpGet).toHaveBeenLastCalledWith(
        "/api/file/download",
        expect.objectContaining({
          params: { path: "/workspace/project/agent-canvas/PLAN.md" },
        }),
      );
    });

    it.each([
      ["relative file path", "PLAN.md", "/workspace/project/agent-canvas"],
      ["root traversal", "/../secrets.txt", "/workspace/project/agent-canvas"],
      ["relative workspace", "/workspace/project/PLAN.md", "workspace/project"],
    ])(
      "rejects an unsafe path caused by a %s",
      async (_label, filePath, workingDir) => {
        mockHttpGet.mockResolvedValue({
          data: [
            makeDirectConversation({ workspace: { working_dir: workingDir } }),
          ],
        });

        await expect(
          AgentServerConversationService.readConversationFile(
            "conv-1",
            filePath,
          ),
        ).rejects.toThrow(
          "Conversation file path must stay inside the workspace",
        );
      },
    );
  });

  describe("conversation lifecycle updates and branching", () => {
    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
      setRegisteredBackends([localBackend]);
      setActiveSelection({ backendId: localBackend.id });
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("hydrates repository selections after updating a conversation", async () => {
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "conv-repo" })],
      });

      const first =
        await AgentServerConversationService.updateConversationRepository(
          "conv-repo",
          "OpenHands/agent-canvas",
          "main",
          "github",
        );
      const second =
        await AgentServerConversationService.updateConversationRepository(
          "conv-repo",
          "OpenHands/software-agent-sdk",
          undefined,
          undefined,
        );

      expect(first).toMatchObject({
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
      });
      expect(second).toMatchObject({
        selected_repository: "OpenHands/software-agent-sdk",
        selected_branch: null,
        git_provider: null,
      });
    });

    it("clears repository selections from a conversation", async () => {
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "conv-repo" })],
      });
      await AgentServerConversationService.updateConversationRepository(
        "conv-repo",
        "OpenHands/agent-canvas",
        "main",
        "github",
      );

      const result =
        await AgentServerConversationService.updateConversationRepository(
          "conv-repo",
          null,
        );

      expect(result).toMatchObject({
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
      });
    });

    it("returns the refreshed conversation after updating its title", async () => {
      mockUpdateConversation.mockResolvedValue(undefined);
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({ id: "conv-title", title: "New title" }),
        ],
      });

      const result =
        await AgentServerConversationService.updateConversationTitle(
          "conv-title",
          "New title",
        );

      expect(mockUpdateConversation).toHaveBeenCalledWith("conv-title", {
        title: "New title",
      });
      expect(result.title).toBe("New title");
    });

    it("persists a selected repository when creating a local conversation", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: makeDirectConversation({ id: "conv-created" }),
      });

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        initialUserMsg: "Inspect the repository",
        metadata: {
          selected_repository: "OpenHands/agent-canvas",
          selected_branch: "main",
          git_provider: "github",
        },
      });
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "conv-created" })],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-created",
        ]);
      expect(conversation).toMatchObject({
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
        selected_workspace: null,
      });
    });

    it("fails if the local backend disappears while a conversation is being created", async () => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockImplementation(async () => {
        setRegisteredBackends([]);
        return { data: makeDirectConversation({ id: "conv-created" }) };
      });

      await expect(
        AgentServerConversationService.createConversation({
          agentProfileId: "profile-1",
        }),
      ).rejects.toThrow("No backend is configured");
    });

    it("forwards all supported launch context when creating a cloud conversation", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(["post"], {
        id: "task-1",
        status: "WORKING",
        request: {},
      });
      const plugins = [
        {
          source: "github:OpenHands/example-plugin",
          ref: "v1",
          parameters: { city: "Tokyo", metric: false, days: 0 },
        },
      ];

      await AgentServerConversationService.createConversation({
        initialUserMsg: "Start here",
        conversationInstructions: "Cloud title",
        plugins,
        metadata: {
          selected_repository: "OpenHands/agent-canvas",
          selected_branch: "main",
          git_provider: "github",
        },
        parentConversationId: "parent-1",
        agentType: "plan",
        sandboxId: "sandbox-1",
        agentProfileId: "profile-1",
      });

      expect(requests).toHaveLength(1);
      expect(requests[0].body).toMatchObject({
        initial_message: {
          role: "user",
          content: [{ type: "text", text: "Start here" }],
        },
        title: "Cloud title",
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
        plugins,
        parent_conversation_id: "parent-1",
        agent_type: "plan",
        sandbox_id: "sandbox-1",
        agent_profile_id: "profile-1",
      });
    });

    it("uses null cloud launch context when optional values are omitted", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(["post"], {
        id: "task-1",
        status: "WORKING",
        request: {},
      });

      await AgentServerConversationService.createConversation();

      expect(requests).toHaveLength(1);
      expect(requests[0].body).toMatchObject({
        initial_message: null,
        parent_conversation_id: null,
        sandbox_id: null,
      });
    });

    it("downloads and deletes a conversation through the cloud backend", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests: RecordedRequest[] = [];
      server.use(
        http.get(
          "https://app.all-hands.dev/api/v1/app-conversations/:id/download",
          async ({ request }) => {
            requests.push({
              method: request.method,
              url: request.url,
              headers: Object.fromEntries(request.headers.entries()),
              body: await readJsonBody(request),
            });
            return new HttpResponse("archive");
          },
        ),
        http.delete(
          "https://app.all-hands.dev/api/v1/app-conversations/:id",
          async ({ request }) => {
            requests.push({
              method: request.method,
              url: request.url,
              headers: Object.fromEntries(request.headers.entries()),
              body: await readJsonBody(request),
            });
            return HttpResponse.json({ success: true });
          },
        ),
      );

      const archive =
        await AgentServerConversationService.downloadConversation("conv-cloud");
      expect(await archive.text()).toBe("archive");
      await expect(
        AgentServerConversationService.deleteConversation("conv-cloud"),
      ).resolves.toBeUndefined();

      expect(requests).toHaveLength(2);
      expect(requests[0].method).toBe("GET");
      expect(requests[0].url).toContain("/conv-cloud/download");
      expect(requests[1].method).toBe("DELETE");
      expect(requests[1].url).toContain("/conv-cloud");
    });

    it("updates public sharing through the cloud backend", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const updated = { id: "conv-cloud", public: true };
      const requests = captureRequests(["patch"], updated);

      await expect(
        AgentServerConversationService.updateConversationPublicFlag(
          "conv-cloud",
          true,
        ),
      ).resolves.toEqual(updated);
      expect(requests).toHaveLength(1);
      expect(requests[0].method).toBe("PATCH");
      expect(requests[0].url).toContain("/api/v1/app-conversations/conv-cloud");
      expect(requests[0].body).toEqual({ public: true });
    });

    it("forks at an event, keeps the supplied title, and carries repository metadata", async () => {
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "source-conv" })],
      });
      await AgentServerConversationService.updateConversationRepository(
        "source-conv",
        "OpenHands/agent-canvas",
        "main",
        "github",
      );
      const fork = makeDirectConversation({ id: "fork-conv" });
      mockForkConversation.mockResolvedValue(fork);

      await expect(
        AgentServerConversationService.forkConversation(
          "source-conv",
          "event-7",
          "Investigation branch",
        ),
      ).resolves.toEqual(fork);
      expect(mockForkConversation).toHaveBeenCalledWith("source-conv", {
        from_event_id: "event-7",
        title: "Investigation branch",
      });

      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "fork-conv" })],
      });
      const [forkConversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "fork-conv",
        ]);
      expect(forkConversation).toMatchObject({
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
      });
    });

    it("does not copy local_planning_conversation_id onto a fork or delete the source planner when the fork is deleted", async () => {
      // Arrange
      setStoredConversationMetadata("source-with-planner", {
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
        local_planning_conversation_id: "source-planner",
      });
      const fork = makeDirectConversation({ id: "fork-without-planner" });
      mockForkConversation.mockResolvedValue(fork);
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({
            id: "fork-without-planner",
            sub_conversation_ids: [],
          }),
        ],
      });
      mockHttpDelete.mockResolvedValue({ data: {} });

      // Act
      await AgentServerConversationService.forkConversation(
        "source-with-planner",
        "event-7",
      );
      await AgentServerConversationService.deleteConversation(
        "fork-without-planner",
      );

      // Assert
      expect(
        getStoredConversationMetadata("source-with-planner")
          ?.local_planning_conversation_id,
      ).toBe("source-planner");
      expect(mockHttpDelete).toHaveBeenCalledTimes(1);
      expect(mockHttpDelete).toHaveBeenCalledWith(
        "/api/conversations/fork-without-planner",
      );
    });

    it("ignores a stored local_planning_conversation_id hint owned by a different parent", async () => {
      // Arrange
      setStoredConversationMetadata("legacy-fork", {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        local_planning_conversation_id: "source-planner",
      });
      mockHttpGet.mockImplementation(
        (_url: string, opts?: { params?: { ids?: string[] } }) => {
          const ids = opts?.params?.ids ?? [];
          if (ids.includes("legacy-fork")) {
            return Promise.resolve({
              data: [
                makeDirectConversation({
                  id: "legacy-fork",
                  sub_conversation_ids: [],
                }),
              ],
            });
          }
          return Promise.resolve({
            data: [
              makeDirectConversation({
                id: "source-planner",
                tags: { plannerparent: "source-conv" },
              }),
            ],
          });
        },
      );

      // Act
      const planningIds =
        await AgentServerConversationService.getLocalPlanningConversationIds(
          "legacy-fork",
        );

      // Assert
      expect(planningIds).toEqual([]);
    });

    it("forks without optional title or source metadata", async () => {
      const fork = makeDirectConversation({ id: "fork-conv" });
      mockForkConversation.mockResolvedValue(fork);

      await AgentServerConversationService.forkConversation(
        "source-without-metadata",
        "event-root",
      );

      expect(mockForkConversation).toHaveBeenCalledWith(
        "source-without-metadata",
        { from_event_id: "event-root" },
      );
    });

    it("rejects conversation branching on the cloud backend", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });

      await expect(
        AgentServerConversationService.forkConversation(
          "conv-cloud",
          "event-1",
        ),
      ).rejects.toThrow("isn't supported on the cloud backend");
    });

    it("returns an event parent id and treats a root event as parentless", async () => {
      mockGetEvent
        .mockResolvedValueOnce({ parent_id: "parent-event" })
        .mockResolvedValueOnce({ parent_id: null });

      await expect(
        AgentServerConversationService.getEventParentId("conv-1", "event-2"),
      ).resolves.toBe("parent-event");
      await expect(
        AgentServerConversationService.getEventParentId("conv-1", "event-1"),
      ).resolves.toBeUndefined();
    });

    it("activates a cloud profile for the next conversation", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(["post"], {
        name: "haiku",
        message: "Activated",
        model: "haiku",
      });

      await AgentServerConversationService.switchProfile(null, "haiku");

      expect(requests).toHaveLength(1);
      expect(requests[0].method).toBe("POST");
      expect(requests[0].url).toContain(
        "/api/v1/settings/profiles/haiku/activate",
      );
    });

    it("switches an ACP model directly on a local conversation", async () => {
      mockSwitchAcpModel.mockResolvedValue(undefined);

      await AgentServerConversationService.switchAcpModel(
        "conv-1",
        "claude-sonnet-4-6",
      );

      expect(mockSwitchAcpModel).toHaveBeenCalledWith(
        "conv-1",
        "claude-sonnet-4-6",
      );
    });

    it("switches an ACP model through the cloud app endpoint", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(["post"], { success: true });

      await AgentServerConversationService.switchAcpModel(
        "conv-cloud",
        "claude-opus-4-7",
      );

      expect(requests).toHaveLength(1);
      expect(requests[0].method).toBe("POST");
      expect(requests[0].url).toContain(
        "/api/v1/app-conversations/conv-cloud/switch_acp_model",
      );
      expect(requests[0].body).toEqual({ model: "claude-opus-4-7" });
    });

    it("switches an ACP effort through the cloud app endpoint", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(["post"], { success: true });

      await AgentServerConversationService.switchAcpEffort(
        "conv-cloud",
        "high",
      );

      expect(requests).toHaveLength(1);
      expect(requests[0].url).toContain(
        "/api/v1/app-conversations/conv-cloud/switch_acp_effort",
      );
      expect(requests[0].body).toEqual({ effort: "high" });
    });
  });

  describe("mutation-strengthened conversation contracts", () => {
    const metadataStorageKey = "openhands-agent-server-conversation-metadata";
    const invalidResponseMessage =
      "Unable to load conversations because the selected agent server returned " +
      "data this UI does not understand. Check the backend URL/session key and " +
      "update the agent server if needed.";

    const arrangeLocalCreate = (conversationId: string) => {
      mockGetSettings.mockResolvedValue({
        agent_settings: { llm: { model: "gpt-4o" } },
        conversation_settings: {},
      });
      mockGetSettingsForConversation.mockResolvedValue({
        agentSettings: { llm: { model: "gpt-4o" } },
        conversationSettings: {},
        secretsEncrypted: true,
      });
      mockHttpPost.mockResolvedValue({
        data: makeDirectConversation({
          id: conversationId,
          created_at: "2026-07-02T10:00:00.000Z",
          updated_at: "2026-07-02T10:01:00.000Z",
        }),
      });
    };

    beforeEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
      setRegisteredBackends([localBackend]);
      setActiveSelection({ backendId: localBackend.id });
    });

    afterEach(() => {
      window.localStorage.clear();
      __resetActiveStoreForTests();
    });

    it("preserves snake-case timestamps and the OpenHands model from the wire response", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({
            created_at: "2026-06-01T09:00:00.000Z",
            updated_at: "2026-06-01T09:15:00.000Z",
            agent: {
              kind: "Agent",
              llm: { model: "openhands/custom-model" },
            },
          }),
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-1",
        ]);

      expect(conversation).toMatchObject({
        created_at: "2026-06-01T09:00:00.000Z",
        updated_at: "2026-06-01T09:15:00.000Z",
        llm_model: "openhands/custom-model",
      });
    });

    it("uses the camel-case updated timestamp when the snake-case field is absent", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({
            updated_at: undefined,
            updatedAt: "2026-06-01T09:30:00.000Z",
          }),
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-1",
        ]);

      expect(conversation?.updated_at).toBe("2026-06-01T09:30:00.000Z");
    });

    it("does not surface a malformed non-string ACP server tag", async () => {
      mockHttpGet.mockResolvedValue({
        data: [
          makeDirectConversation({
            agent: { kind: "ACPAgent", llm: { model: "acp-managed" } },
            tags: { acpserver: 42 },
          }),
        ],
      });

      const [conversation] =
        await AgentServerConversationService.batchGetAppConversations([
          "conv-1",
        ]);

      expect(conversation?.agent_kind).toBe("acp");
      expect(conversation?.acp_server).toBeNull();
    });

    it("returns the complete validation error for a null search response", async () => {
      mockSearchConversations.mockResolvedValue(null);

      await expect(
        AgentServerConversationService.searchConversations(),
      ).rejects.toEqual(new Error(invalidResponseMessage));
    });

    it("drops a non-string pagination cursor", async () => {
      mockSearchConversations.mockResolvedValue({
        items: [],
        next_page_id: 17,
      });

      await expect(
        AgentServerConversationService.searchConversations(),
      ).resolves.toEqual({ items: [], next_page_id: null });
    });

    it.each([
      "idle",
      "running",
      "paused",
      "waiting_for_confirmation",
      "finished",
      "error",
      "stuck",
    ] as const)("preserves the supported runtime status %s", async (status) => {
      mockGetConversation.mockResolvedValue(
        makeDirectConversation({ execution_status: status }),
      );

      const result =
        await AgentServerConversationService.getRuntimeConversation(
          "conv-1",
          undefined,
        );

      expect(result.status).toBe(status);
    });

    it("uses a fallback title and the supplied runtime coordinates for a local runtime read", async () => {
      mockGetConversation.mockResolvedValue(
        makeDirectConversation({ title: null }),
      );

      const result =
        await AgentServerConversationService.getRuntimeConversation(
          "conv-1",
          "http://runtime.internal:9000/api/conversations/conv-1",
          "runtime-key",
        );

      expect(result.title).toBe("Conversation conv-");
      expect(ConversationClient).toHaveBeenLastCalledWith({
        conversationId: "conv-1",
        host: "http://runtime.internal:9000",
        apiKey: "runtime-key",
        workingDir: "/workspace/project/agent-canvas",
      });
    });

    it("constructs the VS Code client with the supplied runtime coordinates", async () => {
      mockHttpGet.mockResolvedValue({ data: [makeDirectConversation()] });
      mockVSCodeGetUrl.mockResolvedValue("http://localhost:3000/vscode");

      await AgentServerConversationService.getVSCodeUrl(
        "conv-1",
        "http://runtime.internal:9000/api/conversations/conv-1",
        "runtime-key",
      );

      expect(VSCodeClient).toHaveBeenCalledWith({
        conversationId: "conv-1",
        host: "http://runtime.internal:9000",
        apiKey: "runtime-key",
        workingDir: "/workspace/project/agent-canvas",
      });
    });

    it.each([
      [
        "session key",
        {
          conversationUrl:
            "http://caller-runtime.example/api/conversations/conv-cloud",
          sessionApiKey: null,
        },
      ],
      [
        "conversation URL",
        { conversationUrl: null, sessionApiKey: "caller-key" },
      ],
    ] as const)(
      "refreshes cloud runtime credentials when only the %s is missing",
      async (_missingField, runtime) => {
        setRegisteredBackends([cloudBackend]);
        setActiveSelection({ backendId: cloudBackend.id });
        const requests: RecordedRequest[] = [];
        mockSendEvent.mockResolvedValue(undefined);
        server.use(
          http.get(
            "https://app.all-hands.dev/api/v1/app-conversations",
            async ({ request }) => {
              requests.push({
                method: request.method,
                url: request.url,
                headers: Object.fromEntries(request.headers.entries()),
                body: await readJsonBody(request),
              });
              return HttpResponse.json([
                {
                  id: "conv-cloud",
                  conversation_url:
                    "http://fetched-runtime.example/api/conversations/conv-cloud",
                  session_api_key: "fetched-key",
                },
              ]);
            },
          ),
        );

        await AgentServerConversationService.sendMessage(
          "conv-cloud",
          message,
          runtime,
        );

        // The missing credential is refreshed from the App API...
        const batchGets = requests.filter((req) => req.method === "GET");
        expect(batchGets).toHaveLength(1);
        // ...then the send targets the fetched runtime host directly with
        // the fetched session key (no /api/cloud-proxy envelope).
        expect(ConversationClient).toHaveBeenCalledWith(
          expect.objectContaining({
            host: "http://fetched-runtime.example",
            apiKey: "fetched-key",
          }),
        );
        expect(mockSendEvent).toHaveBeenCalledWith("conv-cloud", message, {
          run: true,
        });
      },
    );

    it.each([
      ["conversation URL", { session_api_key: "fetched-key" }],
      [
        "nonblank conversation URL",
        { conversation_url: "   ", session_api_key: "fetched-key" },
      ],
      [
        "session key",
        {
          conversation_url:
            "http://runtime.example/api/conversations/conv-cloud",
        },
      ],
    ])(
      "returns the startup error when the fetched cloud conversation lacks its %s",
      async (_missingField, cloudConversation) => {
        setRegisteredBackends([cloudBackend]);
        setActiveSelection({ backendId: cloudBackend.id });
        const proxyRequests = captureRequests(["post"], {});
        server.use(
          http.get("https://app.all-hands.dev/api/v1/app-conversations", () =>
            HttpResponse.json([{ id: "conv-cloud", ...cloudConversation }]),
          ),
        );

        await expect(
          AgentServerConversationService.sendMessage("conv-cloud", message),
        ).rejects.toThrow(
          "Conversation sandbox is still starting. Wait for it to finish, then try again.",
        );
        expect(proxyRequests).toHaveLength(0);
      },
    );

    it("authenticates a cloud runtime state read with its session key", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      // getRuntimeConversation reads the conversation runtime directly through
      // ConversationClient built from the supplied runtime coordinates, so the
      // session key travels as the client apiKey rather than via the proxy.
      mockGetConversation.mockResolvedValue(
        makeDirectConversation({ execution_status: "running" }),
      );

      const result =
        await AgentServerConversationService.getRuntimeConversation(
          "conv-cloud",
          "http://runtime.example/api/conversations/conv-cloud",
          "runtime-key",
        );

      expect(result.status).toBe("running");
      expect(mockGetConversation).toHaveBeenCalledWith("conv-cloud");
      expect(ConversationClient).toHaveBeenLastCalledWith({
        conversationId: "conv-cloud",
        host: "http://runtime.example",
        apiKey: "runtime-key",
        workingDir: "/workspace/project/agent-canvas",
      });
    });

    it("rejects traversal above root even when the remaining cloud path points into the workspace", async () => {
      setRegisteredBackends([cloudBackend]);
      setActiveSelection({ backendId: cloudBackend.id });
      const requests = captureRequests(
        ["get"],
        "",
        `${cloudBackend.host}/api/v1/app-conversations/conv-cloud/file`,
      );

      await expect(
        AgentServerConversationService.readConversationFile(
          "conv-cloud",
          "/../workspace/project/PLAN.md",
        ),
      ).rejects.toThrow(
        "Conversation file path must stay inside the workspace",
      );
      expect(requests).toHaveLength(0);
    });

    it("allows an explicit path equal to the local workspace root", async () => {
      const encoded = new TextEncoder().encode("workspace root").buffer;
      mockHttpGet.mockImplementation((url: string) =>
        Promise.resolve({
          data:
            url === "/api/conversations" ? [makeDirectConversation()] : encoded,
        }),
      );

      await expect(
        AgentServerConversationService.readConversationFile(
          "conv-1",
          "/workspace/project/agent-canvas",
        ),
      ).resolves.toBe("workspace root");
      expect(mockHttpGet).toHaveBeenLastCalledWith(
        "/api/file/download",
        expect.objectContaining({
          params: { path: "/workspace/project/agent-canvas" },
        }),
      );
    });

    it("returns the complete local start task and persists an attached workspace", async () => {
      arrangeLocalCreate("conv-created");
      const plugins = [
        { source: "github:OpenHands/example-plugin", ref: "v1" },
      ];

      const result = await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
        initialUserMsg: "Inspect the repository",
        plugins,
        workingDirOverride: "/Users/jane/projects/canvas",
      });

      expect(result).toEqual({
        id: "conv-created",
        created_by_user_id: null,
        status: "READY",
        detail: null,
        app_conversation_id: "conv-created",
        agent_server_url: "http://localhost:54928",
        request: {
          initial_message: {
            role: "user",
            content: [{ type: "text", text: "Inspect the repository" }],
            run: true,
          },
          plugins,
        },
        created_at: "2026-07-02T10:00:00.000Z",
        updated_at: "2026-07-02T10:01:00.000Z",
      });
      expect(getStoredConversationMetadata("conv-created")).toEqual({
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        selected_workspace: "/Users/jane/projects/canvas",
        workspace_mode: "local_repo",
      });
    });

    it("does not persist empty metadata for a conversation without a selected source", async () => {
      arrangeLocalCreate("conv-unselected");

      await AgentServerConversationService.createConversation({
        agentProfileId: "profile-1",
      });

      expect(getStoredConversationMetadata("conv-unselected")).toBeNull();
      expect(window.localStorage.getItem(metadataStorageKey)).toBeNull();
    });

    it("preserves attached-workspace metadata while selecting a repository", async () => {
      setStoredConversationMetadata("conv-repo", {
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        selected_workspace: "/Users/jane/projects/canvas",
        workspace_mode: "local_repo",
      });
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "conv-repo" })],
      });

      const result =
        await AgentServerConversationService.updateConversationRepository(
          "conv-repo",
          "OpenHands/agent-canvas",
          "main",
          "github",
        );

      expect(result.selected_workspace).toBe("/Users/jane/projects/canvas");
      expect(getStoredConversationMetadata("conv-repo")).toEqual({
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
        selected_workspace: "/Users/jane/projects/canvas",
        workspace_mode: "local_repo",
      });
    });

    it("removes all source metadata when the selected repository is cleared", async () => {
      setStoredConversationMetadata("conv-repo", {
        selected_repository: "OpenHands/agent-canvas",
        selected_branch: "main",
        git_provider: "github",
        selected_workspace: "/Users/jane/projects/canvas",
        workspace_mode: "local_repo",
      });
      mockHttpGet.mockResolvedValue({
        data: [makeDirectConversation({ id: "conv-repo" })],
      });

      const result =
        await AgentServerConversationService.updateConversationRepository(
          "conv-repo",
          null,
        );

      expect(result.selected_repository).toBeNull();
      expect(result.selected_workspace).toBeNull();
      expect(getStoredConversationMetadata("conv-repo")).toBeNull();
    });

    it("does not persist an empty metadata record when forking a conversation without source metadata", async () => {
      mockForkConversation.mockResolvedValue(
        makeDirectConversation({ id: "fork-without-metadata" }),
      );

      await AgentServerConversationService.forkConversation(
        "source-without-metadata",
        "event-root",
      );

      expect(getStoredConversationMetadata("fork-without-metadata")).toBeNull();
      expect(window.localStorage.getItem(metadataStorageKey)).toBeNull();
    });
  });
});
