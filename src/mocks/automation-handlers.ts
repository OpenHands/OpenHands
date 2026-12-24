import { networkDelay } from "./network-delay";
import { http, HttpResponse } from "msw";
import capabilitiesFixture from "@openhands/extensions/testing/automations/capabilities.json";
import type {
  AutomationDraftApiResponse,
  AutomationDraftListResponse,
  DeploymentCapabilities,
  DraftValidationError,
  SetupRequestBody,
  ValidateDraftResponse,
} from "#/manifests/types";
import type {
  Automation,
  AutomationRepository,
  AutomationsResponse,
  AutomationRun,
  AutomationRunsResponse,
  Factory,
  FactoryCardOptions,
  FactoryCardOptionsEntry,
  FactoryPage,
} from "#/types/automation";
import { AutomationRunStatus } from "#/types/automation";
import {
  MOCK_AUTOMATIONS_RESPONSE,
  MOCK_FACTORIES,
  MOCK_MERGED_PRS_PER_DAY,
  MOCK_OPEN_PRS_ROWS,
} from "./automations.mock";
import { MOCK_AUTOMATION_RUNS } from "./automation-runs.mock";
import { randomUUID } from "#/utils/random-uuid";

// The built-in Data Center sources (OpenHands/automation 1.27.0) are newer
// than the fixture too; these are the event keys the service's catalog lists
// for them, so the mock deployment looks like an Enterprise instance with
// Jira and Bitbucket Data Center.
const DATA_CENTER_EVENT_TYPES: Record<string, string[]> = {
  bitbucket_data_center: [
    "pr:comment:added",
    "pr:comment:deleted",
    "pr:comment:edited",
    "pr:declined",
    "pr:deleted",
    "pr:from_ref_updated",
    "pr:merged",
    "pr:modified",
    "pr:opened",
    "pr:reviewer:approved",
    "pr:reviewer:needs_work",
    "pr:reviewer:unapproved",
    "repo:comment:added",
    "repo:comment:deleted",
    "repo:comment:edited",
    "repo:refs_changed",
  ],
  jira_dc: [
    "comment_created",
    "comment_deleted",
    "comment_updated",
    "jira:issue_created",
    "jira:issue_deleted",
    "jira:issue_updated",
  ],
};

// The "supported" deployment from the published contract fixtures. Discovery
// and preflight answer with it, so the setup flow runs against the same
// reference data the extensions contract is verified against.
const CAPABILITIES: DeploymentCapabilities = {
  ...capabilitiesFixture.responses.supported.body,
  // The drafts feature (OpenHands/automation PR #417) ships after the pinned
  // extensions package, so the fixture does not advertise it yet. Augment it
  // here so the persisted-draft form flow is exercised in mock mode.
  features: [
    ...(capabilitiesFixture.responses.supported.body.features ?? []),
    "automationDrafts",
    // Changing a preset's repositories with PATCH is newer than the fixture too.
    "repoUpdate",
    "factories",
    "factoryMetricCardReads",
    // The page saves card titles and footers (OpenHands/automation PR #952).
    "factoryPageCardDisplay",
    // Each placement's options are saved apart from the layout (OpenHands/automation PR #954).
    "factoryPageCardOptions",
  ],
  repoProviders: ["bitbucket", "github", "gitlab"],
  eventSources: [
    ...capabilitiesFixture.responses.supported.body.eventSources,
    ...Object.keys(DATA_CENTER_EVENT_TYPES),
  ].sort(),
  eventOptionsBySource: {
    github: [
      {
        key: "issue_comment.created",
        label: "Issue or pull request comment added",
        group: "Comments",
        kind: "event",
      },
      {
        key: "issues.opened",
        label: "Issue opened",
        group: "Issues",
        kind: "event",
      },
      {
        key: "pull_request.opened",
        label: "Pull request opened",
        group: "Pull requests",
        kind: "event",
      },
      {
        key: "pull_request.synchronize",
        label: "Pull request commits updated",
        group: "Pull requests",
        kind: "event",
      },
      {
        key: "pull_request.*",
        label: "Pull requests — all actions",
        group: "Pull requests",
        kind: "pattern",
      },
    ],
    bitbucket_data_center: [
      {
        key: "pr:opened",
        label: "Pull request opened",
        group: "Pull requests",
        kind: "event",
      },
      {
        key: "pr:comment:added",
        label: "Pull request comment added",
        group: "Comments",
        kind: "event",
      },
    ],
    jira_dc: [
      {
        key: "comment_created",
        label: "Issue comment added",
        group: "Comments",
        kind: "event",
      },
      {
        key: "jira:issue_created",
        label: "Issue created",
        group: "Issues",
        kind: "event",
      },
    ],
  },
  eventTypesBySource: {
    github: capabilitiesFixture.responses.supported.body.eventTypes,
    ...DATA_CENTER_EVENT_TYPES,
  },
};

interface DraftTrigger {
  type?: string;
  schedule?: string;
  on?: string | string[];
  source?: string;
}

// The schedules the mock can read: "* * * * *" and "*/N * * * *". Anything
// else is assumed to satisfy the deployment minimum — this stands in for the
// service's cron parser rather than reimplementing it.
const STEP_SCHEDULE_PATTERN = /^(?:\*|\*\/(\d+)) \* \* \* \*$/;

function cronIntervalSeconds(schedule: string): number | null {
  const match = STEP_SCHEDULE_PATTERN.exec(schedule.trim());
  if (!match) return null;
  return (match[1] ? Number(match[1]) : 1) * 60;
}

// Preflight checks the service's parseable types, not the UI suggestions.
// GitHub's catalog in Automation 1.37.0 contains base types without actions.
const PARSEABLE_EVENT_TYPES_BY_SOURCE: Readonly<
  Record<string, readonly string[]>
> = {
  github: [
    "check_run",
    "check_suite",
    "issue_comment",
    "issues",
    "pull_request_review",
    "pull_request",
    "push",
    "release",
    "status",
    "workflow_run",
  ],
  ...DATA_CENTER_EVENT_TYPES,
};

function eventPatternMatches(pattern: string, eventType: string): boolean {
  const tokens = pattern.match(/\*+|\?|\[!?\]?[^\]]*\]|[\s\S]/g) ?? [];
  const expression = tokens
    .map((token) => {
      if (token.startsWith("*")) return ".*";
      if (token === "?") return ".";
      if (token.length > 1 && token.startsWith("[")) {
        const negated = token.startsWith("[!");
        const members = token.slice(negated ? 2 : 1, -1);
        return `[${negated ? "^" : ""}${members.replace(/[\\[\]^]/g, "\\$&")}]`;
      }
      return token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    })
    .join("");
  try {
    return new RegExp(`^${expression}$`).test(eventType);
  } catch {
    return false;
  }
}

// The deployment checks the contract fixtures record: a cron schedule below
// triggers.cron.minIntervalSeconds, and event keys the service cannot parse.
// Errors address the draft by dotted path, exactly as the fixtures do.
function validateDraftTrigger(
  trigger: DraftTrigger | undefined,
): DraftValidationError[] {
  if (!trigger) return [];

  const cron = CAPABILITIES.triggers.cron;
  if (trigger.type === "cron" && trigger.schedule && cron) {
    const interval = cronIntervalSeconds(trigger.schedule);
    if (interval !== null && interval < cron.minIntervalSeconds) {
      return [
        {
          field: "trigger.schedule",
          code: "interval_too_short",
          message: `Minimum interval for this deployment is ${cron.minIntervalSeconds / 60} minutes.`,
        },
      ];
    }
  }

  const source = trigger.source ?? "github";
  const parseable = Object.hasOwn(PARSEABLE_EVENT_TYPES_BY_SOURCE, source)
    ? PARSEABLE_EVENT_TYPES_BY_SOURCE[source]
    : undefined;
  if (trigger.type !== "event" || !trigger.on || !parseable) return [];

  const keys = Array.isArray(trigger.on) ? trigger.on : [trigger.on];
  const sourceLabel =
    source === "github"
      ? "GitHub"
      : source === "jira_dc"
        ? "Jira Data Center"
        : "Bitbucket Data Center";
  return keys
    .filter((key) => {
      const pattern = source === "github" ? key.split(".", 1)[0] : key;
      return !parseable.some((type) => eventPatternMatches(pattern, type));
    })
    .map((key) => ({
      field: "trigger.on",
      code: "event_type_not_delivered",
      message: `This deployment cannot parse '${key}' events from ${sourceLabel}.`,
    }));
}

// Mutable copy for CRUD operations within the mock session
const automations = new Map<string, Automation>(
  MOCK_AUTOMATIONS_RESPONSE.automations.map((a) => [a.id, { ...a }]),
);

const withAutomationCount = (factory: Factory): Factory => ({
  ...factory,
  automation_count: Array.from(automations.values()).filter(
    (a) => a.factory_id === factory.id,
  ).length,
});

// Server-backed automation drafts (OpenHands/automation PR #417). Held in
// memory for the mock session; the service treats the draft row as the source
// of truth while editing and materializes it on dispatch.
interface MockDraft {
  id: string;
  endpoint: string;
  name: string | null;
  draft_body: Record<string, unknown>;
  validation_errors: DraftValidationError[] | null;
  dispatchable: boolean;
  source_automation_id: string | null;
  materialized_automation_id: string | null;
  last_test_run_id: string | null;
  created_at: string;
  updated_at: string;
}

const drafts = new Map<string, MockDraft>();

const HOUR_MS = 60 * 60 * 1000;
const DAY_MS = 24 * HOUR_MS;
const BUCKET_MS = { day: DAY_MS, hour: HOUR_MS } as const;

/**
 * The service's answer for one installed card (`POST .../pages/default/reads`).
 * Cards with `default_view.group_by` of `day` or `hour` answer a series ending in the open bucket.
 */
function mockFactoryCardRead(factory: Factory, cardId: string, asOf: Date) {
  const card = factory.metric_cards?.find(({ id }) => id === cardId);
  const asOfIso = asOf.toISOString();
  const until = asOf.getTime();
  if (!card) {
    return {
      card_id: cardId,
      as_of: asOfIso,
      result: null,
      error: { code: "card_not_found", message: `No card ${cardId}` },
    };
  }
  if (card.type === "table") {
    return {
      card_id: cardId,
      as_of: asOfIso,
      result: {
        type: "table",
        rows: MOCK_OPEN_PRS_ROWS,
        total_rows: 5,
        snapshot_at: asOfIso,
        headline: 5,
      },
      error: null,
    };
  }
  const groupBy = card.default_view?.group_by;
  if (groupBy === "day" || groupBy === "hour") {
    const step = BUCKET_MS[groupBy];
    const open = until - (until % step);
    const first = open - (MOCK_MERGED_PRS_PER_DAY.length - 1) * step;
    return {
      card_id: cardId,
      as_of: asOfIso,
      result: {
        type: "time_series",
        group_by: groupBy,
        window: {
          label: groupBy === "hour" ? "24h" : "7d",
          since: new Date(first).toISOString(),
          until: asOfIso,
        },
        points: MOCK_MERGED_PRS_PER_DAY.map((value, index) => ({
          time: new Date(first + index * step).toISOString(),
          value,
          count: value > 0 ? 1 : 0,
          state:
            index === MOCK_MERGED_PRS_PER_DAY.length - 1
              ? "partial"
              : "complete",
        })),
      },
      error: null,
    };
  }
  const value =
    card.query?.key === "merged_prs"
      ? MOCK_MERGED_PRS_PER_DAY.reduce((a, b) => a + b, 0)
      : 12;
  return {
    card_id: cardId,
    as_of: asOfIso,
    result: {
      type: "scalar",
      value,
      count: 6,
      window: {
        label: "7d",
        since: new Date(until - 7 * DAY_MS).toISOString(),
        until: asOfIso,
      },
    },
    error: null,
  };
}

/** Saved factory pages by factory id. A factory without one has the default layout. */
const factoryPages = new Map<string, FactoryPage>();
const factoryPageOf = (factoryId: string): FactoryPage =>
  factoryPages.get(factoryId) ?? {
    id: "default",
    name: "Default",
    cards: null,
    version: 0,
  };

/** Saved card options by factory id, then placement id. */
const factoryCardOptions = new Map<
  string,
  Map<string, FactoryCardOptionsEntry>
>();

/** Placement id to card id on the saved layout, or null for the default layout. */
function placementsOnPage(factoryId: string): Map<string, string> | null {
  const { cards } = factoryPageOf(factoryId);
  return cards
    ? new Map(
        cards.map(({ card_id: cardId, placement_id: placementId }) => [
          placementId ?? cardId,
          cardId,
        ]),
      )
    : null;
}

/** Like the service: a saved layout drops the options of the placements it no longer has. */
function sweepCardOptions(factoryId: string) {
  const placed = placementsOnPage(factoryId);
  const saved = factoryCardOptions.get(factoryId);
  saved?.forEach((entry, placementId) => {
    const cardId = placed ? placed.get(placementId) : placementId;
    if (cardId !== entry.card_id) saved.delete(placementId);
  });
}

function toDraftResponse(draft: MockDraft): AutomationDraftApiResponse {
  return {
    id: draft.id,
    endpoint: draft.endpoint as AutomationDraftApiResponse["endpoint"],
    name: draft.name,
    draft: draft.draft_body as SetupRequestBody,
    validationErrors: draft.validation_errors,
    dispatchable: draft.dispatchable,
    sourceAutomationId: draft.source_automation_id,
    materializedAutomationId: draft.materialized_automation_id,
    lastTestRunId: draft.last_test_run_id,
    createdAt: draft.created_at,
    updatedAt: draft.updated_at,
  };
}

function validateMockDraft(
  endpoint: string,
  body: Record<string, unknown>,
): DraftValidationError[] {
  const errors: DraftValidationError[] = [];
  const name = body.name;
  if (typeof name !== "string" || !name.trim()) {
    errors.push({
      field: "name",
      code: "value_error",
      message: "A name is required.",
    });
  }
  // Preset drafts need a prompt; the raw endpoint needs a tarball_path instead.
  if (endpoint !== "/v1") {
    const prompt = body.prompt;
    if (typeof prompt !== "string" || !prompt.trim()) {
      errors.push({
        field: "prompt",
        code: "value_error",
        message: "A prompt is required.",
      });
    }
  }
  const trigger = body.trigger as DraftTrigger | undefined;
  errors.push(...validateDraftTrigger(trigger));
  return errors;
}

export const resetAutomationMockData = () => {
  automations.clear();
  MOCK_AUTOMATIONS_RESPONSE.automations.forEach((a) => {
    automations.set(a.id, { ...a });
  });
  drafts.clear();
};

export const AUTOMATION_HANDLERS = [
  // GET /api/automation/health — Health check
  http.get("*/api/automation/health", async () => {
    await networkDelay(100);
    return HttpResponse.json({ status: "ok" });
  }),

  // GET /api/automation/v1 — List automations
  http.get("*/api/automation/v1", async ({ request }) => {
    await networkDelay(300);

    const url = new URL(request.url);
    const limit = Number(url.searchParams.get("limit") ?? "50");
    const offset = Number(url.searchParams.get("offset") ?? "0");

    const tag = url.searchParams.get("tag");
    const factoryId = url.searchParams.get("factory_id");
    const all = Array.from(automations.values()).filter(
      (automation) =>
        (!tag || automation.tags?.includes(tag)) &&
        (!factoryId || automation.factory_id === factoryId),
    );
    const page = all.slice(offset, offset + limit);

    const response: AutomationsResponse = {
      automations: page,
      total: all.length,
    };

    return HttpResponse.json(response);
  }),

  // Registered before /v1/:id so "factories" is not read as an automation id.
  http.get("*/api/automation/v1/factories", () =>
    HttpResponse.json({
      factories: MOCK_FACTORIES.map(withAutomationCount),
      total: MOCK_FACTORIES.length,
    }),
  ),

  http.get("*/api/automation/v1/factories/:id", ({ params }) => {
    const found = MOCK_FACTORIES.find((f) => f.id === params.id);
    return found
      ? HttpResponse.json(withAutomationCount(found))
      : HttpResponse.json({ detail: "Factory not found" }, { status: 404 });
  }),

  // GET /api/automation/v1/factories/:id/pages/default — The saved layout
  http.get("*/api/automation/v1/factories/:id/pages/default", ({ params }) =>
    HttpResponse.json(factoryPageOf(String(params.id))),
  ),

  // PUT /api/automation/v1/factories/:id/pages/default — Save the layout.
  // No version check: nobody else can save in this tab's memory.
  http.put(
    "*/api/automation/v1/factories/:id/pages/default",
    async ({ params, request }) => {
      const factoryId = String(params.id);
      const { cards } = (await request.json()) as Pick<FactoryPage, "cards">;
      const current = factoryPageOf(factoryId);
      const saved = { ...current, cards, version: current.version + 1 };
      factoryPages.set(factoryId, saved);
      sweepCardOptions(factoryId);
      return HttpResponse.json(saved);
    },
  ),

  // GET .../pages/default/card-options — Each placement's saved options.
  http.get(
    "*/api/automation/v1/factories/:id/pages/default/card-options",
    ({ params }) =>
      HttpResponse.json({
        options: [
          ...(factoryCardOptions.get(String(params.id))?.values() ?? []),
        ],
      }),
  ),

  // PATCH .../card-options/:placementId — Set (a value) or clear (null) options.
  http.patch(
    "*/api/automation/v1/factories/:id/pages/default/card-options/:placementId",
    async ({ params, request }) => {
      const factoryId = String(params.id);
      const placementId = String(params.placementId);
      const placed = placementsOnPage(factoryId);
      const cardId = placed ? placed.get(placementId) : placementId;
      if (!cardId) {
        return HttpResponse.json(
          { detail: "That placement is not on the page" },
          { status: 404 },
        );
      }
      const { options } = (await request.json()) as {
        options: FactoryCardOptions;
      };
      const saved = factoryCardOptions.get(factoryId) ?? new Map();
      const merged = Object.fromEntries(
        Object.entries({
          ...saved.get(placementId)?.options,
          ...options,
        }).filter(([, value]) => value !== null && value !== undefined),
      );
      const entry = {
        placement_id: placementId,
        card_id: cardId,
        options: merged,
      };
      if (Object.keys(merged).length > 0) saved.set(placementId, entry);
      else saved.delete(placementId);
      factoryCardOptions.set(factoryId, saved);
      return HttpResponse.json(entry);
    },
  ),

  // DELETE .../card-options/:placementId — Back to the card's declaration.
  http.delete(
    "*/api/automation/v1/factories/:id/pages/default/card-options/:placementId",
    ({ params }) => {
      factoryCardOptions
        .get(String(params.id))
        ?.delete(String(params.placementId));
      return new HttpResponse(null, { status: 204 });
    },
  ),

  // POST /api/automation/v1/factories/:id/pages/default/reads — Card values,
  // as JSON or as a stream of `card` events that stays open.
  http.post(
    "*/api/automation/v1/factories/:id/pages/default/reads",
    async ({ params, request }) => {
      const factory = MOCK_FACTORIES.find(({ id }) => id === params.id);
      if (!factory) {
        return HttpResponse.json(
          { detail: "Factory not found" },
          { status: 404 },
        );
      }
      const body = (await request.json()) as {
        cards: { card_id: string; placement_id?: string }[];
      };
      const asOf = new Date();
      const cards = body.cards.map(({ card_id: cardId, placement_id }) => ({
        placement_id: placement_id ?? cardId,
        ...mockFactoryCardRead(factory, cardId, asOf),
      }));
      if (!request.headers.get("accept")?.includes("text/event-stream")) {
        return HttpResponse.json({ cards });
      }
      const encoder = new TextEncoder();
      const stream = new ReadableStream({
        start(controller) {
          for (const card of cards) {
            controller.enqueue(
              encoder.encode(`event: card\ndata: ${JSON.stringify(card)}\n\n`),
            );
          }
        },
      });
      return new HttpResponse(stream, {
        headers: { "Content-Type": "text/event-stream" },
      });
    },
  ),

  // GET /api/automation/v1/tags — The org's tags with counts. Registered
  // before /v1/:id so "tags" is not read as an automation id.
  http.get("*/api/automation/v1/tags", async () => {
    await networkDelay(100);
    const counts = new Map<string, number>();
    automations.forEach((automation) =>
      automation.tags?.forEach((tag) =>
        counts.set(tag, (counts.get(tag) ?? 0) + 1),
      ),
    );
    return HttpResponse.json({
      tags: Array.from(counts, ([tag, count]) => ({ tag, count })),
    });
  }),

  // GET /api/automation/v1/capabilities — What this deployment supports
  http.get("*/api/automation/v1/capabilities", async () => {
    await networkDelay(200);
    return HttpResponse.json(CAPABILITIES);
  }),

  // POST /api/automation/v1/validate — Preflight a draft without creating it
  http.post("*/api/automation/v1/validate", async ({ request }) => {
    await networkDelay(200);

    const body = (await request.clone().json()) as {
      automationId?: string;
      endpoint?: string;
      draft?: { trigger?: DraftTrigger };
    };

    const errors = validateDraftTrigger(body.draft?.trigger);
    const response: ValidateDraftResponse = {
      valid: errors.length === 0,
      errors,
    };

    return HttpResponse.json(response);
  }),

  // POST /api/automation/v1/uploads — Upload custom automation tarball
  http.post("*/api/automation/v1/uploads", async ({ request }) => {
    await networkDelay(200);
    const url = new URL(request.url);
    const name = url.searchParams.get("name") || "automation";
    return HttpResponse.json({
      tarball_path: `oh-internal://uploads/${encodeURIComponent(name)}-${randomUUID()}.tar.gz`,
    });
  }),

  // POST /api/automation/v1 — Create an automation from uploaded tarball
  http.post("*/api/automation/v1", async ({ request }) => {
    await networkDelay(200);

    const body = (await request.clone().json()) as {
      name: string;
      model?: string;
      trigger: Automation["trigger"];
      timeout?: number;
      tarball_path?: string;
      entrypoint?: string;
      setup_script_path?: string;
    };
    const now = new Date().toISOString();
    const automation: Automation = {
      id: randomUUID(),
      name: body.name,
      prompt: null,
      model: body.model ?? null,
      trigger: body.trigger,
      enabled: true,
      created_at: now,
      updated_at: now,
      last_triggered_at: null,
      ...(typeof body.timeout === "number" && { timeout: body.timeout }),
      ...(typeof body.trigger.timezone === "string" && {
        timezone: body.trigger.timezone,
      }),
    };

    automations.set(automation.id, automation);
    return HttpResponse.json(automation, { status: 201 });
  }),

  // --- Server-backed automation drafts (OpenHands/automation PR #417) ---

  // POST /api/automation/v1/drafts — Create a persisted draft
  http.post("*/api/automation/v1/drafts", async ({ request }) => {
    await networkDelay(200);
    const body = (await request.clone().json()) as {
      endpoint?: string;
      draft?: Record<string, unknown>;
      name?: string;
      source_automation_id?: string;
    };
    const endpoint = body.endpoint ?? "/v1/preset/prompt";
    const draftBody = body.draft ?? {};
    const now = new Date().toISOString();
    const errors = validateMockDraft(endpoint, draftBody);
    const draft: MockDraft = {
      id: randomUUID(),
      endpoint,
      name: typeof body.name === "string" && body.name ? body.name : null,
      draft_body: draftBody,
      validation_errors: errors.length > 0 ? errors : null,
      dispatchable: errors.length === 0,
      source_automation_id: body.source_automation_id ?? null,
      materialized_automation_id: null,
      last_test_run_id: null,
      created_at: now,
      updated_at: now,
    };
    drafts.set(draft.id, draft);
    return HttpResponse.json(draft, { status: 201 });
  }),

  // GET /api/automation/v1/drafts — List persisted drafts
  http.get("*/api/automation/v1/drafts", async ({ request }) => {
    await networkDelay(200);
    const url = new URL(request.url);
    const limit = Number(url.searchParams.get("limit") ?? "50");
    const offset = Number(url.searchParams.get("offset") ?? "0");
    const all = Array.from(drafts.values()).sort((a, b) =>
      b.updated_at.localeCompare(a.updated_at),
    );
    const page = all.slice(offset, offset + limit);
    const response: AutomationDraftListResponse = {
      drafts: page.map(toDraftResponse),
      total: all.length,
    };
    return HttpResponse.json(response);
  }),

  // GET /api/automation/v1/drafts/{id} — Get a draft
  http.get("*/api/automation/v1/drafts/:id", async ({ params }) => {
    await networkDelay(200);
    const draft = drafts.get(params.id as string);
    if (!draft) {
      return HttpResponse.json(
        { detail: "Automation draft not found" },
        { status: 404 },
      );
    }
    return HttpResponse.json(draft);
  }),

  // PATCH /api/automation/v1/drafts/{id} — Update a draft
  http.patch("*/api/automation/v1/drafts/:id", async ({ params, request }) => {
    await networkDelay(200);
    const draft = drafts.get(params.id as string);
    if (!draft) {
      return HttpResponse.json(
        { detail: "Automation draft not found" },
        { status: 404 },
      );
    }
    const body = (await request.clone().json()) as {
      endpoint?: string;
      draft?: Record<string, unknown>;
      name?: string;
    };
    if (body.endpoint !== undefined) draft.endpoint = body.endpoint;
    if (body.draft !== undefined) draft.draft_body = body.draft;
    if (body.name !== undefined) draft.name = body.name ? body.name : null;
    const errors = validateMockDraft(draft.endpoint, draft.draft_body);
    draft.validation_errors = errors.length > 0 ? errors : null;
    draft.dispatchable = errors.length === 0;
    draft.updated_at = new Date().toISOString();
    return HttpResponse.json(draft);
  }),

  // DELETE /api/automation/v1/drafts/{id} — Delete a draft
  http.delete("*/api/automation/v1/drafts/:id", async ({ params }) => {
    await networkDelay(200);
    const existed = drafts.delete(params.id as string);
    if (!existed) {
      return HttpResponse.json(
        { detail: "Automation draft not found" },
        { status: 404 },
      );
    }
    return new HttpResponse(null, { status: 204 });
  }),

  // POST /api/automation/v1/drafts/{id}/dispatch — Test-dispatch a draft
  http.post("*/api/automation/v1/drafts/:id/dispatch", async ({ params }) => {
    await networkDelay(200);
    const draft = drafts.get(params.id as string);
    if (!draft) {
      return HttpResponse.json(
        { detail: "Automation draft not found" },
        { status: 404 },
      );
    }
    const errors = validateMockDraft(draft.endpoint, draft.draft_body);
    if (errors.length > 0) {
      draft.validation_errors = errors;
      draft.dispatchable = false;
      return HttpResponse.json(
        { detail: { message: "Draft is not dispatchable", errors } },
        { status: 422 },
      );
    }
    draft.validation_errors = null;
    draft.dispatchable = true;
    draft.updated_at = new Date().toISOString();
    const run: AutomationRun = {
      id: randomUUID(),
      status: AutomationRunStatus.PENDING,
      conversation_id: randomUUID(),
      bash_command_id: null,
      error_detail: null,
      started_at: new Date().toISOString(),
      completed_at: null,
    };
    draft.last_test_run_id = run.id;
    return HttpResponse.json(run, { status: 201 });
  }),

  // POST /api/automation/v1/preset/:kind — Create a prompt/plugin automation
  http.post("*/api/automation/v1/preset/:kind", async ({ params, request }) => {
    await networkDelay(200);

    const body = (await request.clone().json()) as {
      name: string;
      prompt: string;
      model?: string;
      trigger: Automation["trigger"];
      repos?: AutomationRepository[];
      plugins?: { source: string }[];
      timeout?: number;
    };
    const now = new Date().toISOString();
    // Like the service: repositories live only in preset metadata, which the
    // client lifts onto `repositories` when it reads the automation.
    const automation: Automation = {
      id: randomUUID(),
      name: body.name,
      prompt: body.prompt,
      model: body.model ?? null,
      trigger: body.trigger,
      enabled: true,
      created_at: now,
      updated_at: now,
      last_triggered_at: null,
      preset_metadata: {
        preset_type: params.kind,
        prompt: body.prompt,
        ...(body.repos?.length && { repos: body.repos }),
      },
      ...(body.plugins && {
        plugins: body.plugins.map((plugin) => plugin.source),
      }),
      ...(typeof body.timeout === "number" && { timeout: body.timeout }),
      ...(typeof body.trigger.timezone === "string" && {
        timezone: body.trigger.timezone,
      }),
    };

    if (params.kind !== "prompt" && params.kind !== "plugin") {
      return HttpResponse.json(
        { detail: "Unknown preset kind" },
        { status: 404 },
      );
    }

    automations.set(automation.id, automation);
    return HttpResponse.json(automation, { status: 201 });
  }),

  // GET /api/automation/v1/:id/runs — List automation runs
  http.get("*/api/automation/v1/:id/runs", async ({ params, request }) => {
    await networkDelay(200);

    const id = params.id as string;
    if (!automations.has(id)) {
      return HttpResponse.json(
        { detail: "Automation not found" },
        { status: 404 },
      );
    }

    const url = new URL(request.url);
    const limit = Number(url.searchParams.get("limit") ?? "50");
    const offset = Number(url.searchParams.get("offset") ?? "0");
    const allRuns = MOCK_AUTOMATION_RUNS[id] ?? [];
    const page = allRuns.slice(offset, offset + limit);
    const statusCounts: AutomationRunsResponse["status_counts"] = {};
    for (const run of allRuns) {
      statusCounts[run.status] = (statusCounts[run.status] ?? 0) + 1;
    }

    const response: AutomationRunsResponse = {
      runs: page,
      total: allRuns.length,
      status_counts: statusCounts,
    };

    return HttpResponse.json(response);
  }),

  // GET /api/automation/v1/:id — Get automation detail
  http.get("*/api/automation/v1/:id", async ({ params }) => {
    await networkDelay(200);

    const automation = automations.get(params.id as string);
    if (!automation) {
      return HttpResponse.json(
        { detail: "Automation not found" },
        { status: 404 },
      );
    }

    return HttpResponse.json(automation);
  }),

  // PATCH /api/automation/v1/:id — Update automation (toggle enabled)
  http.patch("*/api/automation/v1/:id", async ({ params, request }) => {
    await networkDelay(200);

    const id = params.id as string;
    // Clone the request before reading the body to avoid "Body has already been read" errors
    // when MSW internally consumes the body during handler resolution.
    const { repos, ...body } = (await request.clone().json()) as Partial<
      Automation & { repos: AutomationRepository[] | null }
    >;
    const automation = automations.get(id);
    if (!automation) {
      return HttpResponse.json(
        { detail: "Automation not found" },
        { status: 404 },
      );
    }

    // Repositories replace the preset's whole list, as the service applies them.
    let presetMetadata = automation.preset_metadata;
    if (repos !== undefined) {
      const { repos: _previous, ...rest } = presetMetadata ?? {};
      presetMetadata = { ...rest, ...(repos?.length && { repos }) };
    }
    const updated: Automation = {
      ...automation,
      ...body,
      preset_metadata: presetMetadata,
      updated_at: new Date().toISOString(),
    };
    automations.set(id, updated);

    return HttpResponse.json(updated);
  }),

  // POST /api/automation/v1/:id/dispatch — Manually trigger a run
  http.post("*/api/automation/v1/:id/dispatch", async ({ params }) => {
    await networkDelay(200);

    const id = params.id as string;
    const automation = automations.get(id);
    if (!automation) {
      return HttpResponse.json(
        { detail: "Automation not found" },
        { status: 404 },
      );
    }

    const run: AutomationRun = {
      id: randomUUID(),
      status: AutomationRunStatus.PENDING,
      conversation_id: null,
      bash_command_id: null,
      error_detail: null,
      // A freshly dispatched run has not reported a phase yet — the 1.9.0+
      // service sends `current_phase: null`.
      current_phase: null,
      started_at: new Date().toISOString(),
      completed_at: null,
    };

    return HttpResponse.json(run, { status: 201 });
  }),

  // DELETE /api/automation/v1/:id — Delete automation
  http.delete("*/api/automation/v1/:id", async ({ params }) => {
    await networkDelay(200);

    const id = params.id as string;
    if (!automations.has(id)) {
      return HttpResponse.json(
        { detail: "Automation not found" },
        { status: 404 },
      );
    }

    automations.delete(id);
    return new HttpResponse(null, { status: 204 });
  }),
];
