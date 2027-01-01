import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { resumeCloudSandbox } from "#/api/cloud/conversation-service.api";
import type { Backend } from "#/api/backend-registry/types";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import {
  interruptConversation,
  pauseConversation,
} from "#/hooks/mutation/conversation-mutation-utils";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { getFetchCall, mockJsonResponse } from "./fetch-test-utils";

const cloudBackend: Backend = {
  id: "prod",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-token",
  kind: "cloud",
};

const buildConversation = (
  overrides: Partial<AppConversation> = {},
): AppConversation => ({
  id: "conv-abc",
  created_by_user_id: null,
  selected_repository: null,
  selected_branch: null,
  git_provider: null,
  title: "Test",
  trigger: null,
  pr_number: [],
  llm_model: null,
  metrics: null,
  created_at: "2026-04-16T00:00:00Z",
  updated_at: "2026-04-16T00:00:00Z",
  execution_status: ExecutionStatus.RUNNING,
  conversation_url: null,
  session_api_key: null,
  sandbox_id: "sandbox-xyz",
  sub_conversation_ids: [],
  ...overrides,
});

const originalFetch = global.fetch;
const fetchMock = vi.fn();

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id });
  fetchMock.mockReset();
  fetchMock.mockResolvedValue(mockJsonResponse({ success: true }));
  global.fetch = fetchMock as typeof fetch;
});

afterEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  fetchMock.mockReset();
  global.fetch = originalFetch;
  vi.restoreAllMocks();
});

describe("pauseConversation cloud branch", () => {
  it("POSTs directly to the cloud sandbox pause endpoint", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "batchGetAppConversations",
    ).mockResolvedValue([buildConversation({ sandbox_id: "sandbox-xyz" })]);

    await pauseConversation("conv-abc");

    expect(fetchMock).toHaveBeenCalledOnce();
    const [url, init] = getFetchCall(fetchMock);
    expect(url).toBe(`${cloudBackend.host}/api/v1/sandboxes/sandbox-xyz/pause`);
    expect(init).toMatchObject({
      method: "POST",
      headers: { Authorization: "Bearer bearer-token" },
    });
  });

  it("throws and does not call the cloud API when the cloud conversation has no sandbox_id", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "batchGetAppConversations",
    ).mockResolvedValue([buildConversation({ sandbox_id: null })]);

    await expect(pauseConversation("conv-abc")).rejects.toThrow(/sandbox_id/);
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("interruptConversation cloud branch", () => {
  it("interrupts the agent through the runtime and leaves the sandbox running", async () => {
    vi.spyOn(
      AgentServerConversationService,
      "batchGetAppConversations",
    ).mockResolvedValue([
      buildConversation({
        conversation_url:
          "https://runtime-abc.example.com/api/conversations/conv-abc",
        session_api_key: "sess-key",
      }),
    ]);

    await interruptConversation("conv-abc");

    expect(fetchMock).toHaveBeenCalledOnce();
    const [url, init] = getFetchCall(fetchMock);
    expect(url).toBe(
      "https://runtime-abc.example.com/api/conversations/conv-abc/interrupt",
    );
    expect(init).toMatchObject({ method: "POST" });
    expect(url).not.toContain("/sandboxes/");
  });
});

describe("cloud sandbox resume", () => {
  const pending = () =>
    mockJsonResponse({ detail: { code: "workspace_copy_pending" } }, 409);

  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("waits for the workspace copy before waking the same sandbox", async () => {
    fetchMock.mockResolvedValueOnce(pending()).mockResolvedValueOnce(pending());
    const result = resumeCloudSandbox("sandbox-xyz");

    await vi.advanceTimersByTimeAsync(3999);
    expect(fetchMock).toHaveBeenCalledOnce();
    await vi.advanceTimersByTimeAsync(4001);
    await result;

    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(getFetchCall(fetchMock, 2)).toEqual([
      `${cloudBackend.host}/api/v1/sandboxes/sandbox-xyz/resume`,
      expect.objectContaining({ method: "POST" }),
    ]);
  });

  it("propagates other conflicts without retrying", async () => {
    fetchMock.mockResolvedValueOnce(mockJsonResponse({ detail: "busy" }, 409));
    await expect(resumeCloudSandbox("sandbox-xyz")).rejects.toMatchObject({
      status: 409,
    });
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("cancels the next attempt when the caller leaves", async () => {
    fetchMock.mockResolvedValueOnce(pending());
    const result = resumeCloudSandbox("sandbox-xyz", () => false).catch(
      (error) => error,
    );

    await vi.advanceTimersByTimeAsync(4000);
    expect(await result).toMatchObject({ status: 409 });
    expect(fetchMock).toHaveBeenCalledOnce();
  });

  it("stops waiting when the organization changes", async () => {
    fetchMock.mockResolvedValueOnce(pending());
    const result = resumeCloudSandbox("sandbox-xyz").catch((error) => error);
    await vi.advanceTimersByTimeAsync(1);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "other" });
    await vi.advanceTimersByTimeAsync(4000);
    expect(await result).toBeInstanceOf(Error);
    expect(
      fetchMock.mock.calls.filter(([url]) => String(url).endsWith("/resume")),
    ).toHaveLength(1);
  });

  it("surfaces the conflict if the copy never completes", async () => {
    fetchMock.mockImplementation(async () => pending());
    const result = resumeCloudSandbox("sandbox-xyz").catch((error) => error);
    await vi.advanceTimersByTimeAsync(135_000);
    expect(await result).toMatchObject({ status: 409 });
    expect(fetchMock).toHaveBeenCalledTimes(33);
  });
});
