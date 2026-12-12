import { afterEach, describe, expect, it, vi } from "vitest";

import {
  InboxRequestError,
  InboxService,
} from "#/api/inbox-service/inbox-service.api";

vi.mock("#/api/agent-server-client-options", () => ({
  getAgentServerClientOptions: () => ({
    host: "http://agent.test",
    apiKey: "session-key",
  }),
}));

const fetchMock = vi.fn();

function answer(status: number, body?: unknown) {
  fetchMock.mockResolvedValueOnce(
    new Response(body === undefined ? null : JSON.stringify(body), { status }),
  );
}

describe("InboxService", () => {
  afterEach(() => {
    fetchMock.mockReset();
    vi.unstubAllGlobals();
  });

  it("asks for one group's page with the session key, filling missing counts", async () => {
    vi.stubGlobal("fetch", fetchMock);
    answer(200, {
      counts: { needs_you: 2 },
      group: "needs_you",
      items: [],
      next_page_id: "abc",
    });

    const page = await InboxService.getInbox({
      group: "needs_you",
      pageId: "p1",
      limit: 20,
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "http://agent.test/api/inbox?group=needs_you&page_id=p1&limit=20",
      { method: "GET", headers: { "X-Session-API-Key": "session-key" } },
    );
    expect(page.counts).toEqual({
      needs_you: 2,
      working: 0,
      idle: 0,
      resolved: 0,
    });
    expect(page.next_page_id).toBe("abc");
  });

  it("resolves and reopens by the conversation's hex id, and reports a refusal", async () => {
    vi.stubGlobal("fetch", fetchMock);
    answer(204);
    answer(204);
    answer(404, { detail: "The inbox is off" });

    await InboxService.resolveConversation(
      "0a1b2c3d-0000-4000-8000-000000000001",
    );
    await InboxService.reopenConversation("0a1b2c3d000040008000000000000001");

    expect(
      fetchMock.mock.calls.map(([url, init]) => [init.method, url]),
    ).toEqual([
      [
        "POST",
        "http://agent.test/api/inbox/0a1b2c3d000040008000000000000001/resolve",
      ],
      [
        "POST",
        "http://agent.test/api/inbox/0a1b2c3d000040008000000000000001/reopen",
      ],
    ]);
    await expect(InboxService.getInbox()).rejects.toEqual(
      new InboxRequestError(404),
    );
  });
});
