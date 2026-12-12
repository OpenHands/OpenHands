import { afterEach, describe, expect, it, vi } from "vitest";
import { AgentServerClient } from "@openhands/typescript-client/clients";

import { InboxService } from "#/api/inbox-service/inbox-service.api";
import type { Backend } from "#/api/backend-registry/types";

const backend = (id: string): Backend => ({
  id,
  name: id,
  host: `http://${id}.test`,
  apiKey: `${id}-key`,
  kind: "local",
});

// The user switched to `other` after `mine` was fixed for these requests.
vi.mock("#/api/backend-registry/active-store", () => ({
  getEffectiveLocalBackend: () => backend("other"),
}));

describe("InboxService", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("asks the backend it was given for one group's page, filling missing counts", async () => {
    const hosts: string[] = [];
    const get = vi
      .spyOn(AgentServerClient.prototype, "get")
      .mockImplementation(async function (this: AgentServerClient) {
        hosts.push(this.host);
        return {
          counts: { needs_you: 2 },
          group: "needs_you",
          items: [],
          next_page_id: "abc",
        };
      });

    const page = await InboxService.getInbox(backend("mine"), {
      group: "needs_you",
      pageId: "p1",
      limit: 20,
    });

    expect(hosts).toEqual(["http://mine.test"]);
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

  it("resolves and reopens by the conversation's hex id, on the backend it was given", async () => {
    const calls: string[] = [];
    vi.spyOn(AgentServerClient.prototype, "post").mockImplementation(
      async function (this: AgentServerClient, path: string) {
        calls.push(`${this.host}${path}`);
        return undefined;
      },
    );

    await InboxService.resolveConversation(
      backend("mine"),
      "0a1b2c3d-0000-4000-8000-000000000001",
    );
    await InboxService.reopenConversation(
      backend("mine"),
      "0a1b2c3d000040008000000000000001",
    );

    expect(calls).toEqual([
      "http://mine.test/api/inbox/0a1b2c3d000040008000000000000001/resolve",
      "http://mine.test/api/inbox/0a1b2c3d000040008000000000000001/reopen",
    ]);
  });
});
