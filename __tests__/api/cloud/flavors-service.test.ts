import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { listCloudFlavors } from "#/api/cloud/flavors-service.api";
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
  setActiveSelection({ backendId: cloudBackend.id });
  fetchMock.mockReset();
  global.fetch = fetchMock as typeof fetch;
});

afterEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  fetchMock.mockReset();
  global.fetch = originalFetch;
});

describe("listCloudFlavors", () => {
  it("returns the ids of the flavors the signed-in user may open", async () => {
    fetchMock.mockResolvedValue(
      mockJsonResponse({ items: [{ id: "code" }, { id: "finance" }] }),
    );

    const flavors = await listCloudFlavors();

    const [url, init] = getFetchCall(fetchMock);
    expect(new URL(url).pathname).toBe("/api/v1/flavors");
    expect(init.method).toBe("GET");
    expect(flavors).toEqual(["code", "finance"]);
  });
});
