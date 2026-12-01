import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import {
  getAllHandsAuditLog,
  sendAllHandsHeartbeat,
  sendAllHandsMessage,
} from "#/api/cloud/all-hands-service.api";
import {
  getFetchCall,
  getJsonBody,
  mockJsonResponse,
} from "./fetch-test-utils";

const cloudBackend: Backend = {
  id: "prod",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-token",
  kind: "cloud",
};
const BASE = `${cloudBackend.host}/api/all-hands/conversations/conv-abc`;

const originalFetch = global.fetch;
const fetchMock = vi.fn();

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id });
  fetchMock.mockReset();
  global.fetch = fetchMock as typeof fetch;
});

afterEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  global.fetch = originalFetch;
});

describe("All Hands Mode cloud service", () => {
  it("POSTs the heartbeat for the conversation and returns its state", async () => {
    // Arrange
    const state = { enabled: true, can_send: true, viewers: [], messages: [] };
    fetchMock.mockResolvedValue(mockJsonResponse(state));

    // Act
    const result = await sendAllHandsHeartbeat("conv-abc");

    // Assert
    const [url, init] = getFetchCall(fetchMock);
    expect(url).toBe(`${BASE}/heartbeat`);
    expect(init).toMatchObject({
      method: "POST",
      headers: { Authorization: "Bearer bearer-token" },
    });
    expect(result).toEqual(state);
  });

  it("POSTs a follow-up message as text", async () => {
    // Arrange
    fetchMock.mockResolvedValue(
      mockJsonResponse({ id: "message-1", status: "queued" }),
    );

    // Act
    const message = await sendAllHandsMessage("conv-abc", "Open a PR");

    // Assert
    const [url, init] = getFetchCall(fetchMock);
    expect(url).toBe(`${BASE}/messages`);
    expect(init.method).toBe("POST");
    expect(getJsonBody(init)).toEqual({ text: "Open a PR" });
    expect(message).toEqual({ id: "message-1", status: "queued" });
  });

  it("GETs the next page of the audit log", async () => {
    // Arrange
    fetchMock.mockResolvedValue(
      mockJsonResponse({ items: [], next_page_id: null }),
    );

    // Act
    await getAllHandsAuditLog("conv-abc", "100");

    // Assert
    const [url, init] = getFetchCall(fetchMock);
    expect(url).toBe(`${BASE}/audit?page_id=100`);
    expect(init.method).toBe("GET");
  });
});
