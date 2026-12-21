import { describe, expect, it } from "vitest";
import {
  applyDashboardView,
  computeOverviewTile,
  deriveAutomationHealth,
  formatCompactDuration,
  matchesAutomationSearch,
  summarizeAutomationRuns,
  type AutomationHealth,
  type AutomationRunSummary,
  type RunSummaryState,
} from "#/manifests/automation-insights";
import {
  AutomationRunStatus,
  type Automation,
  type AutomationRun,
} from "#/types/automation";

function createAutomation(overrides: Partial<Automation> = {}): Automation {
  return {
    id: "widget-1",
    name: "Widget monitor",
    trigger: { type: "cron", schedule: "0 9 * * *" },
    enabled: true,
    prompt: "Watch the widgets",
    repository: "acme/widgets",
    model: "widget-profile",
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

function createRun(overrides: Partial<AutomationRun> = {}): AutomationRun {
  return {
    id: "run-1",
    status: AutomationRunStatus.COMPLETED,
    conversation_id: null,
    bash_command_id: null,
    error_detail: null,
    started_at: "2026-01-02T00:00:00Z",
    completed_at: "2026-01-02T00:01:00Z",
    ...overrides,
  };
}

function settled(summary: Partial<AutomationRunSummary>): RunSummaryState {
  return {
    summary: {
      total: 0,
      completedTotal: null,
      failedTotal: null,
      pendingTotal: null,
      latestRun: null,
      recentRuns: [],
      recentSuccessRate: null,
      averageDurationMs: null,
      ...summary,
    },
    isLoading: false,
    isError: false,
  };
}

describe("deriveAutomationHealth", () => {
  it.each<[string, Automation, RunSummaryState | undefined, AutomationHealth]>([
    [
      "disabled wins over a failed latest run",
      createAutomation({ enabled: false }),
      settled({ latestRun: createRun({ status: AutomationRunStatus.FAILED }) }),
      "disabled",
    ],
    [
      "an unsettled summary claims nothing",
      createAutomation(),
      { summary: null, isLoading: true, isError: false },
      "unknown",
    ],
    [
      "a summary that failed to load claims nothing",
      createAutomation(),
      { summary: null, isLoading: false, isError: true },
      "unknown",
    ],
    [
      "no runs yet means never-run",
      createAutomation(),
      settled({ latestRun: null }),
      "never-run",
    ],
    [
      "a failed latest run means failing",
      createAutomation(),
      settled({ latestRun: createRun({ status: AutomationRunStatus.FAILED }) }),
      "failing",
    ],
    [
      "a pending latest run means running",
      createAutomation(),
      settled({
        latestRun: createRun({ status: AutomationRunStatus.PENDING }),
      }),
      "running",
    ],
    [
      "a completed latest run means healthy",
      createAutomation(),
      settled({ latestRun: createRun() }),
      "healthy",
    ],
    [
      "a completed but blocked latest task means failing",
      createAutomation(),
      settled({
        latestRun: createRun({
          run_metadata: {
            finish_tool_response: {
              status: "blocked",
              outcome_summary: "Missing HubSpot credentials.",
            },
          },
        }),
      }),
      "failing",
    ],
    [
      "a completed latest task with custom metadata is healthy",
      createAutomation(),
      settled({
        latestRun: createRun({
          run_metadata: {
            finish_tool_response: { crm_contacts_checked: 12 },
          },
        }),
      }),
      "healthy",
    ],
    [
      // Statuses the backend added after the dashboard's reference design:
      // neither a success nor a failure, so not "failing".
      "a cancelled latest run does not read as failing",
      createAutomation(),
      settled({
        latestRun: createRun({ status: AutomationRunStatus.CANCELLED }),
      }),
      "unknown",
    ],
  ])("%s", (_case, automation, state, expected) => {
    expect(deriveAutomationHealth(automation, state)).toBe(expected);
  });
});

describe("formatCompactDuration", () => {
  it.each<[number | null, string]>([
    [null, "—"],
    [12_000, "12s"],
    [120_000, "2m"],
    [5_400_000, "1.5h"],
  ])("renders %s as %s", (ms, expected) => {
    expect(formatCompactDuration(ms)).toBe(expected);
  });
});

describe("summarizeAutomationRuns", () => {
  it("summarizes the sample and keeps the lifetime total", () => {
    // Arrange — newest first, mixing terminal and non-terminal statuses.
    const runs = [
      createRun({
        id: "run-latest",
        status: AutomationRunStatus.FAILED,
        started_at: "2026-01-05T00:00:00Z",
        completed_at: "2026-01-05T00:00:30Z",
      }),
      createRun({ status: AutomationRunStatus.CANCELLED, completed_at: null }),
      createRun({ status: AutomationRunStatus.SKIPPED, completed_at: null }),
      createRun({ status: AutomationRunStatus.RUNNING, completed_at: null }),
      createRun({
        id: "blocked-task",
        started_at: "2026-01-02T00:00:00Z",
        completed_at: "2026-01-02T00:01:00Z",
        run_metadata: {
          finish_tool_response: {
            status: "blocked",
            outcome_summary: "Missing HubSpot credentials.",
          },
        },
      }),
      createRun({
        started_at: "2026-01-01T00:00:00Z",
        completed_at: "2026-01-01T00:01:30Z",
      }),
    ];

    // Act
    const summary = summarizeAutomationRuns({ runs, total: 40 });

    // Assert — success rate counts task-successful terminal runs only;
    // total is the response's lifetime count, not the sample's length. With
    // no status_counts and more history than the sample, the completed count
    // is unknowable rather than guessed.
    expect(summary).toEqual({
      total: 40,
      completedTotal: null,
      failedTotal: null,
      pendingTotal: null,
      latestRun: runs[0],
      recentRuns: runs,
      recentSuccessRate: 1 / 3,
      averageDurationMs: (30_000 + 60_000 + 90_000) / 3,
    });
  });

  it("reports no rate and no duration without terminal runs", () => {
    // Arrange
    const runs = [
      createRun({ status: AutomationRunStatus.RUNNING, completed_at: null }),
    ];

    // Act
    const summary = summarizeAutomationRuns({ runs, total: 1 });

    // Assert
    expect({
      rate: summary.recentSuccessRate,
      duration: summary.averageDurationMs,
    }).toEqual({ rate: null, duration: null });
  });

  it("takes the lifetime completed and failed counts from status_counts", () => {
    // Arrange — the service's counts outrank anything the sample suggests.
    const runs = [createRun({ status: AutomationRunStatus.FAILED })];

    // Act
    const summary = summarizeAutomationRuns({
      runs,
      total: 80,
      status_counts: { COMPLETED: 70, FAILED: 10 },
    });

    // Assert
    expect(summary.completedTotal).toBe(70);
    expect(summary.failedTotal).toBe(10);
  });

  it("treats a missing COMPLETED key as zero when status_counts is present", () => {
    // Arrange — the field is sparse, so its presence makes absence mean zero.
    const runs = [createRun({ status: AutomationRunStatus.FAILED })];

    // Act
    const summary = summarizeAutomationRuns({
      runs,
      total: 1,
      status_counts: { FAILED: 1 },
    });

    // Assert
    expect(summary.completedTotal).toBe(0);
  });

  it("takes the lifetime pending count from status_counts", () => {
    // Arrange — three runs queued behind one running, per the service.
    const runs = [
      createRun({ status: AutomationRunStatus.RUNNING, completed_at: null }),
    ];

    // Act
    const summary = summarizeAutomationRuns({
      runs,
      total: 84,
      status_counts: { COMPLETED: 70, FAILED: 10, RUNNING: 1, PENDING: 3 },
    });

    // Assert
    expect(summary.pendingTotal).toBe(3);
  });

  it("treats a missing PENDING key as zero when status_counts is present", () => {
    const runs = [createRun({ status: AutomationRunStatus.FAILED })];

    const summary = summarizeAutomationRuns({
      runs,
      total: 1,
      status_counts: { FAILED: 1 },
    });

    expect(summary.pendingTotal).toBe(0);
  });

  it("counts pending runs in the sample when it holds the whole history", () => {
    // Arrange — no status_counts, and total says these three runs are all
    // there ever were, so the queued count is known exactly.
    const runs = [
      createRun({ status: AutomationRunStatus.PENDING, completed_at: null }),
      createRun({ status: AutomationRunStatus.PENDING, completed_at: null }),
      createRun(),
    ];

    // Act
    const summary = summarizeAutomationRuns({ runs, total: 3 });

    // Assert
    expect(summary.pendingTotal).toBe(2);
  });

  it("leaves the pending count unknown when the sample is partial", () => {
    // Arrange — a queued run is in the sample, but older history is not, so
    // the lifetime queued count cannot be derived from the sample.
    const runs = [
      createRun({ status: AutomationRunStatus.PENDING, completed_at: null }),
    ];

    // Act
    const summary = summarizeAutomationRuns({ runs, total: 40 });

    // Assert
    expect(summary.pendingTotal).toBeNull();
  });

  it("counts the sample exactly when it holds the whole history", () => {
    // Arrange — an older service reports no status_counts, but total says the
    // two sampled runs are all there ever were.
    const runs = [
      createRun(),
      createRun({ status: AutomationRunStatus.FAILED }),
    ];

    // Act
    const summary = summarizeAutomationRuns({ runs, total: 2 });

    // Assert
    expect(summary.completedTotal).toBe(1);
    expect(summary.failedTotal).toBe(1);
  });
});

describe("matchesAutomationSearch", () => {
  it.each<[string, string]>([
    ["name", "widget MONITOR"],
    ["prompt", "watch the"],
    ["repository", "acme/"],
    ["model", "widget-profile"],
  ])("matches on %s, case-insensitively", (_field, query) => {
    expect(matchesAutomationSearch(createAutomation(), query)).toBe(true);
  });

  it("rejects an automation matching no field", () => {
    expect(matchesAutomationSearch(createAutomation(), "gadget")).toBe(false);
  });

  it("matches the repositories the service returns", () => {
    const automation = createAutomation({
      repository: undefined,
      repositories: [{ url: "fabrikam/Fabrikam Fiber/fabrikam-web" }],
    });

    expect(matchesAutomationSearch(automation, "fabrikam-web")).toBe(true);
  });
});

describe("applyDashboardView", () => {
  const failing = createAutomation({ id: "failing", name: "B failing" });
  const healthy = createAutomation({ id: "healthy", name: "A healthy" });
  const evented = createAutomation({
    id: "evented",
    name: "C evented",
    trigger: { type: "event", source: "github" },
  });
  const all = [failing, healthy, evented];
  const byId = new Map<string, RunSummaryState>([
    [
      "failing",
      settled({
        total: 9,
        latestRun: createRun({
          status: AutomationRunStatus.FAILED,
          started_at: "2026-01-03T00:00:00Z",
        }),
      }),
    ],
    [
      "healthy",
      settled({
        total: 2,
        latestRun: createRun({ started_at: "2026-01-05T00:00:00Z" }),
      }),
    ],
    ["evented", settled({ total: 5, latestRun: null })],
  ]);
  const neutral = {
    search: "",
    status: "all",
    trigger: "all",
    createdBy: "all",
    currentUserId: null,
    tag: null,
    sort: "name",
  } as const;

  it("keeps only latest-run failures under the failing status", () => {
    // Act
    const visible = applyDashboardView(
      all,
      { ...neutral, status: "failing" },
      byId,
    );

    // Assert
    expect(visible.map((a) => a.id)).toEqual(["failing"]);
  });

  it("treats every non-event trigger as a schedule", () => {
    // Act
    const scheduled = applyDashboardView(
      all,
      { ...neutral, trigger: "schedule" },
      byId,
    );
    const events = applyDashboardView(
      all,
      { ...neutral, trigger: "event" },
      byId,
    );

    // Assert
    expect({
      scheduled: scheduled.map((a) => a.id),
      events: events.map((a) => a.id),
    }).toEqual({ scheduled: ["healthy", "failing"], events: ["evented"] });
  });

  it("splits automations by who runs them, counting a missing identity as another person's", () => {
    // Arrange
    const mine = createAutomation({
      id: "mine",
      name: "A mine",
      user_id: "me",
    });
    const theirs = createAutomation({
      id: "theirs",
      name: "B theirs",
      user_id: "teammate",
    });
    const unowned = createAutomation({ id: "unowned", name: "C unowned" });
    const serviceRun = createAutomation({
      id: "service-run",
      name: "D service",
      user_id: "svc-1",
      run_as_kind: "service",
    });
    const automations = [serviceRun, unowned, theirs, mine];

    // Act
    const view = (createdBy: "all" | "me" | "others" | "service") =>
      applyDashboardView(
        automations,
        { ...neutral, createdBy, currentUserId: "me" },
        byId,
      ).map((a) => a.id);

    // Assert — me and others are people only; service is every
    // service-account-run automation.
    expect({
      all: view("all"),
      me: view("me"),
      others: view("others"),
      service: view("service"),
    }).toEqual({
      all: ["mine", "theirs", "unowned", "service-run"],
      me: ["mine"],
      others: ["theirs", "unowned"],
      service: ["service-run"],
    });
  });

  it("leaves the creator filter inert while the caller's identity is unknown", () => {
    // Arrange
    const mine = createAutomation({
      id: "mine",
      name: "A mine",
      user_id: "me",
    });
    const automations = [mine];

    // Act
    const askingForMe = applyDashboardView(
      automations,
      { ...neutral, createdBy: "me", currentUserId: null },
      byId,
    );
    const askingForOthers = applyDashboardView(
      automations,
      { ...neutral, createdBy: "others", currentUserId: null },
      byId,
    );

    // Assert — no identity means neither bucket can claim anything, so it
    // behaves exactly like "all".
    expect({
      me: askingForMe.map((a) => a.id),
      others: askingForOthers.map((a) => a.id),
    }).toEqual({ me: ["mine"], others: ["mine"] });
  });

  it("keeps only automations carrying the selected tag", () => {
    // Arrange — one tagged automation, one with other tags, and one from an
    // automation service that sends no tags at all.
    const tagged = createAutomation({
      id: "tagged",
      tags: ["software-factory", "ci"],
    });
    const otherTags = createAutomation({ id: "other", tags: ["ci"] });
    const untagged = createAutomation({ id: "untagged" });

    // Act
    const visible = applyDashboardView(
      [tagged, otherTags, untagged],
      { ...neutral, tag: "software-factory" },
      byId,
    );

    // Assert
    expect(visible.map((a) => a.id)).toEqual(["tagged"]);
  });

  it("orders by lifetime run count under the runs sort", () => {
    // Act
    const visible = applyDashboardView(all, { ...neutral, sort: "runs" }, byId);

    // Assert
    expect(visible.map((a) => a.id)).toEqual(["failing", "evented", "healthy"]);
  });

  it("orders by newest activity under the last-run sort, falling back to last_triggered_at", () => {
    // Arrange — no summary for the third automation, only its own timestamp.
    const triggered = createAutomation({
      id: "triggered",
      name: "D triggered",
      last_triggered_at: "2026-01-04T00:00:00Z",
    });

    // Act
    const visible = applyDashboardView(
      [failing, healthy, triggered],
      { ...neutral, sort: "last-run" },
      byId,
    );

    // Assert
    expect(visible.map((a) => a.id)).toEqual([
      "healthy",
      "triggered",
      "failing",
    ]);
  });
});

describe("computeOverviewTile", () => {
  const enabled = createAutomation({ id: "on" });
  const disabled = createAutomation({ id: "off", enabled: false });
  const byId = new Map<string, RunSummaryState>([
    [
      "on",
      settled({
        total: 7,
        latestRun: createRun({ status: AutomationRunStatus.FAILED }),
        averageDurationMs: 30_000,
      }),
    ],
    [
      "off",
      settled({
        total: 3,
        latestRun: createRun({ status: AutomationRunStatus.FAILED }),
        averageDurationMs: 90_000,
      }),
    ],
  ]);

  it("counts automations and exposes the active count to tile copy", () => {
    // Act
    const value = computeOverviewTile("automations", [enabled, disabled], byId);

    // Assert
    expect(value).toEqual({
      display: "2",
      isZero: false,
      placeholderValues: { active: 1 },
    });
  });

  it("counts only failing automations for needs-attention, flagging zero", () => {
    // Act — the disabled automation's failed history must not count.
    const attention = computeOverviewTile(
      "needs-attention",
      [enabled, disabled],
      byId,
    );
    const calm = computeOverviewTile("needs-attention", [disabled], byId);

    // Assert
    expect({
      display: attention.display,
      calmIsZero: calm.isZero,
    }).toEqual({ display: "1", calmIsZero: true });
  });

  it("sums lifetime runs across loaded summaries", () => {
    // Act
    const value = computeOverviewTile("total-runs", [enabled, disabled], byId);

    // Assert
    expect(value.display).toBe("10");
  });

  it("withholds the run total until a summary has loaded", () => {
    // Act
    const value = computeOverviewTile("total-runs", [enabled], new Map());

    // Assert
    expect(value.display).toBe("—");
  });

  it("averages per-automation durations into a compact figure", () => {
    // Act
    const value = computeOverviewTile(
      "average-duration",
      [enabled, disabled],
      byId,
    );

    // Assert — mean of 30s and 90s.
    expect(value.display).toBe("1m");
  });
});
