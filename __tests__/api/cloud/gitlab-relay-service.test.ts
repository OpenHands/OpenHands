import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { getCloudGitLabRelayAvailability } from "#/api/cloud/gitlab-relay-service.api";
import { getFetchCall, mockJsonResponse } from "./fetch-test-utils";

const cloudBackend: Backend = {
  id: "prod",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-token",
  kind: "cloud",
};

const originalFetch = global.fetch;
const fetchMock = vi.fn();

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id, orgId: "org-1" });
  fetchMock.mockReset();
  global.fetch = fetchMock as typeof fetch;
});

afterEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  fetchMock.mockReset();
  global.fetch = originalFetch;
});

describe("cloud GitLab relay availability", () => {
  it("GETs the availability route with the cloud bearer token and active org", async () => {
    fetchMock.mockResolvedValue(
      mockJsonResponse({ available: true, git_provider_id: 7 }),
    );

    const result = await getCloudGitLabRelayAvailability();

    const [url, init] = getFetchCall(fetchMock);
    expect(url).toBe(`${cloudBackend.host}/api/v1/gitlab-relay/availability`);
    expect(init).toMatchObject({
      method: "GET",
      headers: { Authorization: "Bearer bearer-token", "X-Org-Id": "org-1" },
    });
    expect(result).toEqual({ available: true, git_provider_id: 7 });
  });

  it("treats a malformed response as unavailable", async () => {
    fetchMock.mockResolvedValue(
      mockJsonResponse({ available: "yes", git_provider_id: "7" }),
    );

    await expect(getCloudGitLabRelayAvailability()).resolves.toEqual({
      available: false,
      git_provider_id: null,
    });
  });

  it("rejects when an older deployment lacks the route", async () => {
    fetchMock.mockResolvedValue(mockJsonResponse({ detail: "Not Found" }, 404));

    await expect(getCloudGitLabRelayAvailability()).rejects.toThrow();
  });
});
