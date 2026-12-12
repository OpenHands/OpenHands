import { afterEach, describe, expect, it, vi } from "vitest";
import { AgentServerClient } from "@openhands/typescript-client/clients";

import { InboxService } from "#/api/inbox-service/inbox-service.api";

vi.mock("#/api/agent-server-client-options", () => ({
  getAgentServerClientOptions: () => ({
    host: "http://agent.test",
    apiKey: "session-key",
  }),
}));

describe("InboxService", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("asks for one group's page, filling missing counts", async () => {
    const get = vi.spyOn(AgentServerClient.prototype, "get").mockResolvedValue({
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

    expect(get).toHaveBeenCalledWith("/api/inbox", {
      params: { group: "needs_you", page_id: "p1", limit: 20 },
    });
    expect(page.counts).toEqual({
      needs_you: 2,
      working: 0,
      idle: 0,
      resolved: 0,
    });
    expect(page.next_page_id).toBe("abc");
  });

  it("resolves and reopens by the conversation's hex id", async () => {
    const post = vi
      .spyOn(AgentServerClient.prototype, "post")
      .mockResolvedValue(undefined);

    await InboxService.resolveConversation(
      "0a1b2c3d-0000-4000-8000-000000000001",
    );
    await InboxService.reopenConversation("0a1b2c3d000040008000000000000001");

    expect(post.mock.calls.map(([path]) => path)).toEqual([
      "/api/inbox/0a1b2c3d000040008000000000000001/resolve",
      "/api/inbox/0a1b2c3d000040008000000000000001/reopen",
    ]);
  });
});
