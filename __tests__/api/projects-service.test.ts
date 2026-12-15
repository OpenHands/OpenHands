import { http, HttpResponse } from "msw";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import ProjectsService from "#/api/projects-service/projects-service.api";
import { server } from "#/mocks/node";

const HOST = "http://projects.test";
const backend: Backend = {
  id: "local",
  name: "Local",
  host: HOST,
  apiKey: "session-key",
  kind: "local",
};

beforeEach(() => {
  __resetActiveStoreForTests();
  setRegisteredBackends([backend]);
  setActiveSelection({ backendId: backend.id });
});

afterEach(() => {
  __resetActiveStoreForTests();
});

describe("ProjectsService", () => {
  it.each([
    [true, "resolve"],
    [false, "reopen"],
  ])(
    "posts to the member's %s route (resolved=%s)",
    async (resolved, route) => {
      const seen: string[] = [];
      server.use(
        http.post(
          `${HOST}/api/projects/:projectId/conversations/:conversationId/:action`,
          ({ request }) => {
            seen.push(
              `${new URL(request.url).pathname} ${request.headers.get("X-Session-API-Key")}`,
            );
            return new HttpResponse(null, { status: 204 });
          },
        ),
      );

      await ProjectsService.setConversationResolved("p1", "c1", resolved);

      expect(seen).toEqual([
        `/api/projects/p1/conversations/c1/${route} session-key`,
      ]);
    },
  );

  it("reads the project's usage with the session key", async () => {
    const usage = {
      project_id: "p1",
      total: { accumulated_cost: 0.5 },
      models: [],
      conversations: [],
    };
    let key: string | null = null;
    server.use(
      http.get(`${HOST}/api/projects/p1/usage`, ({ request }) => {
        key = request.headers.get("X-Session-API-Key");
        return HttpResponse.json(usage);
      }),
    );

    await expect(ProjectsService.getUsage("p1")).resolves.toEqual(usage);
    expect(key).toBe("session-key");
  });

  it("reads a server without the usage route as a 404", async () => {
    server.use(
      http.get(`${HOST}/api/projects/p1/usage`, () =>
        HttpResponse.json({ detail: "Not Found" }, { status: 404 }),
      ),
    );

    await expect(ProjectsService.getUsage("p1")).rejects.toMatchObject({
      status: 404,
    });
  });

  it("reads a memory file's content", async () => {
    server.use(
      http.get(`${HOST}/api/projects/p1/memory/MEMORY.md`, () =>
        HttpResponse.json({
          name: "MEMORY.md",
          size: 6,
          revision: "r1",
          updated_at: "2026-12-09T00:00:00Z",
          content: "# Notes",
        }),
      ),
    );

    await expect(ProjectsService.readMemory("p1", "MEMORY.md")).resolves.toBe(
      "# Notes",
    );
  });

  it("types a downloaded file from its name", async () => {
    server.use(
      http.get(
        `${HOST}/api/projects/p1/artifacts/chart.svg`,
        () =>
          new HttpResponse("<svg/>", {
            headers: { "Content-Type": "application/octet-stream" },
          }),
      ),
    );

    const blob = await ProjectsService.downloadArtifact("p1", "chart.svg");

    expect(blob.type).toBe("image/svg+xml");
  });
});
