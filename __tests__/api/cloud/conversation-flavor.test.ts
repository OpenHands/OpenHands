import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import {
  batchGetCloudConversations,
  createCloudAppConversation,
  searchCloudConversations,
} from "#/api/cloud/conversation-service.api";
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

const originalFetch = global.fetch;
const fetchMock = vi.fn();

function setMount(mount?: string) {
  const globals = window as unknown as Record<string, unknown>;
  if (mount) globals.__AGENT_CANVAS_MOUNT__ = mount;
  else delete globals.__AGENT_CANVAS_MOUNT__;
}

function conversation(id: string, flavor: string | null) {
  return { id, title: id, flavor };
}

beforeEach(() => {
  window.localStorage.clear();
  __resetActiveStoreForTests();
  setRegisteredBackends([cloudBackend]);
  setActiveSelection({ backendId: cloudBackend.id });
  fetchMock.mockReset();
  global.fetch = fetchMock as typeof fetch;
});

afterEach(() => {
  setMount();
  window.localStorage.clear();
  __resetActiveStoreForTests();
  fetchMock.mockReset();
  global.fetch = originalFetch;
});

describe("conversation list", () => {
  it("asks for the flavor's own conversations under a flavor's mount", async () => {
    setMount("/cyber");
    fetchMock.mockResolvedValue(
      mockJsonResponse({ items: [], next_page_id: null }),
    );

    await searchCloudConversations();

    const [url] = getFetchCall(fetchMock);
    expect(new URL(url).searchParams.get("flavor__eq")).toBe("cyber");
  });

  it.each([undefined, "/code"])(
    "sends today's request when the page is at %s",
    async (mount) => {
      setMount(mount);
      fetchMock.mockResolvedValue(
        mockJsonResponse({ items: [], next_page_id: null }),
      );

      await searchCloudConversations();

      const [url] = getFetchCall(fetchMock);
      expect(new URL(url).searchParams.has("flavor__eq")).toBe(false);
    },
  );
});

describe("starting a conversation", () => {
  const startTask = { id: "task-1", status: "WORKING" };

  it("starts it in the flavor of the mount", async () => {
    setMount("/finance");
    fetchMock.mockResolvedValue(mockJsonResponse(startTask));

    await createCloudAppConversation({ title: "Budget review" });

    const [, init] = getFetchCall(fetchMock);
    expect(getJsonBody(init).flavor).toBe("finance");
  });

  it("sends no flavor from the general app", async () => {
    fetchMock.mockResolvedValue(mockJsonResponse(startTask));

    await createCloudAppConversation({ title: "Fix the bug" });

    const [, init] = getFetchCall(fetchMock);
    expect(getJsonBody(init)).not.toHaveProperty("flavor");
  });
});

describe("opening a conversation by id", () => {
  it("does not open a flavored conversation in the general app", async () => {
    fetchMock.mockResolvedValue(
      mockJsonResponse([
        conversation("security-test", "cyber"),
        conversation("bug-fix", null),
      ]),
    );

    const [flavored, plain] = await batchGetCloudConversations([
      "security-test",
      "bug-fix",
    ]);

    expect(flavored).toBeNull();
    expect(plain?.id).toBe("bug-fix");
  });

  it("opens only the flavor's own conversations under its mount", async () => {
    setMount("/cyber");
    fetchMock.mockResolvedValue(
      mockJsonResponse([
        conversation("security-test", "cyber"),
        conversation("bug-fix", null),
        conversation("budget", "finance"),
      ]),
    );

    const [own, plain, other] = await batchGetCloudConversations([
      "security-test",
      "bug-fix",
      "budget",
    ]);

    expect(own?.id).toBe("security-test");
    expect(plain).toBeNull();
    expect(other).toBeNull();
  });
});
