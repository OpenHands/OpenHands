import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Backend } from "#/api/backend-registry/types";

const { CloudClientMock, requestMock, getActiveBackendMock } = vi.hoisted(
  () => ({
    requestMock: vi.fn(),
    CloudClientMock: vi.fn(function CloudClient(this: { request: unknown }) {
      this.request = requestMock;
    }),
    getActiveBackendMock: vi.fn(),
  }),
);

vi.mock("@openhands/typescript-client/clients", () => ({
  CloudClient: CloudClientMock,
}));

vi.mock("../agent-server-config", () => ({
  getAgentServerBaseUrl: () => null,
  getAgentServerHeaders: () => ({}),
}));

vi.mock("../backend-registry/active-store", () => ({
  getActiveBackend: getActiveBackendMock,
}));

import { callCloudProxy, callCloudProxyStream } from "./proxy";

const cloudBackend: Backend = {
  id: "locked-cloud",
  name: "OpenHands Cloud",
  host: "https://cloud.example.test",
  apiKey: "",
  kind: "cloud",
  authMode: "cookie",
};

describe("callCloudProxy", () => {
  beforeEach(() => {
    CloudClientMock.mockClear();
    requestMock.mockReset();
    requestMock.mockResolvedValue({ ok: true });
    getActiveBackendMock.mockReset();
    getActiveBackendMock.mockReturnValue({
      backend: cloudBackend,
      orgId: "org-1",
    });
  });

  it("forwards the active Cloud org as X-Org-Id", async () => {
    await callCloudProxy({
      backend: cloudBackend,
      method: "GET",
      path: "/api/v1/app-conversations?ids=conv-1",
      headers: { "X-Agent-Canvas-Client": "test" },
    });

    expect(requestMock).toHaveBeenCalledWith(
      expect.objectContaining({
        headers: expect.objectContaining({
          "X-Agent-Canvas-Client": "test",
          "X-Org-Id": "org-1",
        }),
      }),
    );
  });

  it("preserves an explicitly captured empty organization selection", async () => {
    await callCloudProxy({
      backend: cloudBackend,
      method: "GET",
      path: "/api/v1/server_info",
      orgId: null,
    });

    expect(CloudClientMock).toHaveBeenCalledWith(
      expect.objectContaining({ orgId: null }),
    );
  });

  it("does not send an org header for inactive cloud backends", async () => {
    const inactiveBackend = { ...cloudBackend, id: "other-cloud" };

    await callCloudProxy({
      backend: inactiveBackend,
      method: "GET",
      path: "/api/v1/app-conversations?ids=conv-1",
    });

    expect(requestMock).toHaveBeenCalledWith(
      expect.objectContaining({ headers: undefined }),
    );
  });

  it("streams direct Cloud responses with auth and org headers", async () => {
    const fetchMock = vi.fn().mockResolvedValue(
      new Response("event: card\ndata: {}\n\n", {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    const response = await callCloudProxyStream({
      backend: { ...cloudBackend, apiKey: "cloud-key" },
      method: "POST",
      path: "/api/automation/v1/factories/factory-1/pages/default/reads",
      body: { cards: [{ card_id: "merged-prs" }] },
      headers: { Accept: "text/event-stream" },
    });

    expect(response.headers.get("content-type")).toContain("text/event-stream");
    expect(fetchMock).toHaveBeenCalledWith(
      "https://cloud.example.test/api/automation/v1/factories/factory-1/pages/default/reads",
      expect.objectContaining({
        method: "POST",
        credentials: "include",
        headers: expect.objectContaining({
          Accept: "text/event-stream",
          Authorization: "Bearer cloud-key",
          "X-Org-Id": "org-1",
        }),
        body: JSON.stringify({ cards: [{ card_id: "merged-prs" }] }),
      }),
    );
  });
});
