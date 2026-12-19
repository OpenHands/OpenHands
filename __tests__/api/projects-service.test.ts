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
  it("reads summary counts in one authenticated request", async () => {
    const summary = {
      project_id: "p1",
      needs_you: 2,
      working: 1,
      last_active_at: "2026-12-09T00:00:00Z",
    };
    server.use(
      http.get(`${HOST}/api/projects/summaries`, ({ request }) => {
        expect(request.headers.get("X-Session-API-Key")).toBe("session-key");
        return HttpResponse.json({ summaries: [summary] });
      }),
    );

    await expect(ProjectsService.listSummaries()).resolves.toEqual([summary]);
  });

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
