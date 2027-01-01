import { http, HttpResponse } from "msw";
import { setupServer } from "msw/node";
import { describe, it, expect, beforeAll, afterAll, afterEach } from "vitest";
import capabilitiesFixture from "@openhands/extensions/testing/automations/capabilities.json";
import prReviewerFixture from "@openhands/extensions/testing/automations/github-pr-reviewer.json";
import repoMonitorFixture from "@openhands/extensions/testing/automations/github-repo-monitor.json";
import {
  AUTOMATION_HANDLERS,
  resetAutomationMockData,
} from "#/mocks/automation-handlers";
import {
  MOCK_AUTOMATIONS_RESPONSE,
  MOCK_METRICS_FACTORY_ID,
} from "#/mocks/automations.mock";

interface PreflightExchange {
  request: { method: string; path: string; body: unknown };
  response: { status: number; body: unknown };
}

interface FixtureBundle {
  automationId: string;
  scenarios: { id: string; preflight?: PreflightExchange }[];
}

/**
 * Every preflight exchange the published contract fixtures record. The mock
 * backend must reproduce each one, so the setup flow exercised against it is
 * exercised against the reference contract.
 */
const PREFLIGHT_EXCHANGES = (
  [prReviewerFixture, repoMonitorFixture] as FixtureBundle[]
).flatMap((bundle) =>
  bundle.scenarios.flatMap((scenario) =>
    scenario.preflight
      ? [
          {
            name: `${bundle.automationId}/${scenario.id}`,
            exchange: scenario.preflight,
          },
        ]
      : [],
  ),
);

const server = setupServer(...AUTOMATION_HANDLERS);

describe("Automation MSW Handlers", () => {
  beforeAll(() => server.listen({ onUnhandledFrame: "error" }));
  afterAll(() => server.close());
  afterEach(() => {
    server.resetHandlers();
    resetAutomationMockData();
  });

  describe("GET /api/automation/v1", () => {
    it("returns paginated automations list", async () => {
      const res = await fetch("/api/automation/v1?limit=10&offset=0");
      const data = await res.json();

      expect(res.status).toBe(200);
      expect(data.automations).toHaveLength(
        MOCK_AUTOMATIONS_RESPONSE.automations.length,
      );
      expect(data.total).toBe(MOCK_AUTOMATIONS_RESPONSE.total);
    });

    it("respects pagination parameters", async () => {
      const res = await fetch("/api/automation/v1?limit=2&offset=2");
      const data = await res.json();

      expect(res.status).toBe(200);
      expect(data.automations).toHaveLength(2);
      expect(data.automations[0].name).toBe("Docs Sync on Push");
    });
  });

  describe("GET /api/automation/v1/capabilities", () => {
    it("answers with the contract fixtures' supported deployment", async () => {
      // Act
      const res = await fetch("/api/automation/v1/capabilities");
      const data = await res.json();

      // Assert
      expect({ status: res.status, body: data }).toEqual({
        status: 200,
        body: {
          ...capabilitiesFixture.responses.supported.body,
          features: [
            ...(capabilitiesFixture.responses.supported.body.features ?? []),
            "automationDrafts",
            "repoUpdate",
            "factories",
            "factoryMetricCardReads",
            "factoryPageCardDisplay",
            "factoryPageCardOptions",
          ],
          // Newer than the pinned fixture as well: the providers whose
          // repositories a run clones.
          repoProviders: ["bitbucket", "github", "gitlab"],
          // And the built-in Data Center sources, with their own event keys.
          eventSources: ["bitbucket_data_center", "github", "jira_dc"],
          eventOptionsBySource: {
            github: expect.arrayContaining([
              expect.objectContaining({
                key: "pull_request.opened",
                kind: "event",
              }),
            ]),
            bitbucket_data_center: expect.arrayContaining([
              expect.objectContaining({ key: "pr:opened", kind: "event" }),
            ]),
            jira_dc: expect.arrayContaining([
              expect.objectContaining({
                key: "jira:issue_created",
                kind: "event",
              }),
            ]),
          },
          eventTypesBySource: {
            github: capabilitiesFixture.responses.supported.body.eventTypes,
            bitbucket_data_center: expect.arrayContaining([
              "pr:opened",
              "pr:from_ref_updated",
            ]),
            jira_dc: expect.arrayContaining([
              "jira:issue_created",
              "jira:issue_updated",
            ]),
          },
        },
      });
    });
  });

  describe("POST /api/automation/v1/factories/:id/pages/default/reads", () => {
    it("answers a day series for a card with group_by, a table for a table card and a scalar otherwise", async () => {
      // Act
      const res = await fetch(
        `/api/automation/v1/factories/${MOCK_METRICS_FACTORY_ID}/pages/default/reads`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            window: "7d",
            cards: [
              { card_id: "merged-prs" },
              { card_id: "merged-prs-over-time" },
              { card_id: "open-prs" },
            ],
          }),
        },
      );
      const { cards } = await res.json();

      // Assert
      expect(res.status).toBe(200);
      expect(cards[0].result).toMatchObject({ type: "scalar", value: 27 });
      const series = cards[1].result;
      expect(series).toMatchObject({ type: "time_series", group_by: "day" });
      expect(series.points).toHaveLength(8);
      expect(series.points.at(-1)).toMatchObject({
        value: 7,
        state: "partial",
      });
      expect(
        series.points
          .slice(0, -1)
          .every((point: { state: string }) => point.state === "complete"),
      ).toBe(true);
      expect(cards[2].result).toMatchObject({
        type: "table",
        headline: 5,
        total_rows: 5,
      });
      expect(cards[2].result.rows).toHaveLength(3);
    });
  });

  describe("hourly series reads", () => {
    it("answers an hour series ending in the open hour for a card grouped by hour", async () => {
      // Act
      const res = await fetch(
        `/api/automation/v1/factories/${MOCK_METRICS_FACTORY_ID}/pages/default/reads`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            window: "24h",
            cards: [{ card_id: "merged-prs-per-hour" }],
          }),
        },
      );
      const { cards } = await res.json();

      // Assert
      const series = cards[0].result;
      expect(series).toMatchObject({ type: "time_series", group_by: "hour" });
      const [first, second] = series.points.map(({ time }: { time: string }) =>
        Date.parse(time),
      );
      expect(second - first).toBe(3_600_000);
      expect(series.points.at(-1).state).toBe("partial");
    });
  });

  describe("POST /api/automation/v1/validate", () => {
    it.each(PREFLIGHT_EXCHANGES)(
      "reproduces the $name exchange from the contract fixtures",
      async ({ exchange }) => {
        // Act
        const res = await fetch(`/api/automation${exchange.request.path}`, {
          method: exchange.request.method,
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(exchange.request.body),
        });
        const data = await res.json();

        // Assert
        expect({ status: res.status, body: data }).toEqual({
          status: exchange.response.status,
          body: exchange.response.body,
        });
      },
    );

    it.each([
      {
        source: "github",
        on: [
          "pull_request.unlisted_action",
          "issue?.opened",
          "workflow_run.completed",
        ],
        errors: [],
      },
      { source: "jira_dc", on: "jira:issue_[cu]*", errors: [] },
      { source: "custom-webhook", on: "anything.custom", errors: [] },
      { source: "bitbucket_data_center", on: "pr:*", errors: [] },
      { source: "bitbucket_data_center", on: "pr:opened", errors: [] },
      { source: "jira_dc", on: "jira:issue_updated", errors: [] },
      { source: "jira_dc", on: [], errors: [] },
      {
        source: "jira_dc",
        on: ["jira:issue_updated", "pr:opened", "bogus.key"],
        errors: ["pr:opened", "bogus.key"].map((key) => ({
          field: "trigger.on",
          code: "event_type_not_delivered",
          message: `This deployment cannot parse '${key}' events from Jira Data Center.`,
        })),
      },
      {
        source: "jira_dc",
        on: "pr:opened",
        errors: [
          {
            field: "trigger.on",
            code: "event_type_not_delivered",
            message:
              "This deployment cannot parse 'pr:opened' events from Jira Data Center.",
          },
        ],
      },
    ])(
      "checks a $source trigger on $on against that source's event keys",
      async ({ source, on, errors }) => {
        const res = await fetch("/api/automation/v1/validate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            endpoint: "/v1/presets",
            draft: { trigger: { type: "event", source, on } },
          }),
        });

        expect(await res.json()).toEqual({
          valid: errors.length === 0,
          errors,
        });
      },
    );

    it("rejects an every-minute schedule below the deployment minimum", async () => {
      // Arrange
      const draft = {
        trigger: { type: "cron", schedule: "* * * * *", timezone: "UTC" },
      };

      // Act
      const res = await fetch("/api/automation/v1/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          automationId: "github-pr-reviewer",
          endpoint: "/v1/preset/prompt",
          draft,
        }),
      });
      const data = await res.json();

      // Assert
      expect(data).toEqual({
        valid: false,
        errors: [
          {
            field: "trigger.schedule",
            code: "interval_too_short",
            message: "Minimum interval for this deployment is 5 minutes.",
          },
        ],
      });
    });

    it("passes a schedule shape its cron reader does not model", async () => {
      // Arrange — "0 0 31 2 *" can never fire, but only the real service can
      // say so; the fixtures record that rejection at the create stage.
      const draft = {
        trigger: { type: "cron", schedule: "0 0 31 2 *", timezone: "UTC" },
      };

      // Act
      const res = await fetch("/api/automation/v1/validate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          automationId: "github-pr-reviewer",
          endpoint: "/v1/preset/prompt",
          draft,
        }),
      });
      const data = await res.json();

      // Assert
      expect(data).toEqual({ valid: true, errors: [] });
    });
  });

  describe("GET /api/automation/v1/:id", () => {
    it("returns a single automation by id", async () => {
      const id = MOCK_AUTOMATIONS_RESPONSE.automations[0].id;
      const res = await fetch(`/api/automation/v1/${id}`);
      const data = await res.json();

      expect(res.status).toBe(200);
      expect(data.id).toBe(id);
      expect(data.name).toBe("PR Triage Digest");
    });

    it("returns 404 for non-existent automation", async () => {
      const res = await fetch("/api/automation/v1/non-existent-id");

      expect(res.status).toBe(404);
    });
  });

  describe("PATCH /api/automation/v1/:id", () => {
    it("updates an automation", async () => {
      const id = MOCK_AUTOMATIONS_RESPONSE.automations[0].id;
      const res = await fetch(`/api/automation/v1/${id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: false }),
      });
      const data = await res.json();

      expect(res.status).toBe(200);
      expect(data.enabled).toBe(false);
    });

    it("returns 404 for non-existent automation", async () => {
      const res = await fetch("/api/automation/v1/non-existent-id", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: false }),
      });

      expect(res.status).toBe(404);
    });
  });

  describe("DELETE /api/automation/v1/:id", () => {
    it("deletes an automation", async () => {
      const id = MOCK_AUTOMATIONS_RESPONSE.automations[0].id;
      const res = await fetch(`/api/automation/v1/${id}`, {
        method: "DELETE",
      });

      expect(res.status).toBe(204);

      // Verify it's actually deleted
      const getRes = await fetch(`/api/automation/v1/${id}`);
      expect(getRes.status).toBe(404);
    });

    it("returns 404 for non-existent automation", async () => {
      const res = await fetch("/api/automation/v1/non-existent-id", {
        method: "DELETE",
      });

      expect(res.status).toBe(404);
    });
  });

  describe("POST /api/automation/v1/:id/dispatch", () => {
    it("creates a pending run for an existing automation", async () => {
      const id = MOCK_AUTOMATIONS_RESPONSE.automations[0].id;
      const res = await fetch(`/api/automation/v1/${id}/dispatch`, {
        method: "POST",
      });
      const data = await res.json();

      expect(res.status).toBe(201);
      expect(data.status).toBe("PENDING");
    });

    it("returns 404 for non-existent automation", async () => {
      const res = await fetch("/api/automation/v1/non-existent-id/dispatch", {
        method: "POST",
      });

      expect(res.status).toBe(404);
    });
  });

  describe("GET /api/automation/v1/:id/runs", () => {
    it("returns automation runs", async () => {
      const id = MOCK_AUTOMATIONS_RESPONSE.automations[0].id;
      const res = await fetch(`/api/automation/v1/${id}/runs?limit=5&offset=0`);
      const data = await res.json();

      expect(res.status).toBe(200);
      expect(data.runs).toBeInstanceOf(Array);
      expect(data.total).toBeGreaterThanOrEqual(0);
    });

    it("returns 404 for non-existent automation", async () => {
      const res = await fetch("/api/automation/v1/non-existent-id/runs");

      expect(res.status).toBe(404);
    });
  });
});
