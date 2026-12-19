import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import React from "react";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import AutomationService from "#/api/automation-service/automation-service.api";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import ProfilesService from "#/api/profiles-service/profiles-service.api";
import SettingsService from "#/api/settings-service/settings-service.api";
import { DEFAULT_SETTINGS } from "#/services/settings";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { PinnedAutomationsDashboard } from "#/components/features/home/featured-automations/pinned-automations-dashboard";
import { RunningAutomationsList } from "#/components/features/home/featured-automations/running-automations-list";
import { NavigationProvider } from "#/context/navigation-context";
import { AUTOMATION_STACK_SECTION_BOTTOM_CLASS } from "#/utils/automation-stack-section";
import {
  AutomationRunStatus,
  type Automation,
  type AutomationRun,
} from "#/types/automation";
import { displayErrorToast } from "#/utils/custom-toast-handlers";

const homeMocks = vi.hoisted(() => ({
  createConversationMutate: vi.fn(),
  navigate: vi.fn(),
}));

vi.mock("#/hooks/mutation/use-create-conversation", () => ({
  useCreateConversation: () => ({
    mutate: homeMocks.createConversationMutate,
  }),
}));

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options?: { name?: string; count?: number }) => {
      if (options?.name) return `${key}:${options.name}`;
      if (options?.count != null) return `${key}:${options.count}`;
      return key;
    },
    i18n: { language: "en" },
  }),
}));

vi.mock("#/api/automation-service/automation-service.api", () => ({
  default: {
    checkHealth: vi.fn(),
    getAutomations: vi.fn(),
    getAutomationRuns: vi.fn(),
    dispatchAutomation: vi.fn(),
    toggleAutomation: vi.fn(),
    cancelAutomationRun: vi.fn(),
  },
}));

vi.mock("#/api/profiles-service/profiles-service.api", () => ({
  default: {
    listProfiles: vi.fn(),
  },
}));

vi.mock("#/api/settings-service/settings-service.api");

vi.mock("#/utils/custom-toast-handlers", () => ({
  displaySuccessToast: vi.fn(),
  displayErrorToast: vi.fn(),
}));

// Mock permission hooks so home automation components don't need a real
// ActiveBackendProvider or /me endpoint.
vi.mock("#/hooks/use-automation-permissions", () => ({
  useAutomationPermissions: () => ({
    canView: true,
    canManage: true,
    isLoading: false,
  }),
  useIsAutomationOwner: () => true,
}));

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({
    default: { batchGetAppConversations: vi.fn() },
  }),
);

function makeAutomation(overrides: Partial<Automation> = {}): Automation {
  return {
    id: "auto-1",
    name: "Daily digest",
    prompt: "Summarize yesterday's PRs",
    trigger: {
      type: "cron",
      schedule: "0 9 * * *",
      schedule_human: "Daily at 09:00",
    },
    enabled: true,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    ...overrides,
  };
}

function makeRun(overrides: Partial<AutomationRun> = {}): AutomationRun {
  return {
    id: "run-1",
    status: AutomationRunStatus.COMPLETED,
    conversation_id: "conv-1",
    bash_command_id: "cmd-1",
    error_detail: null,
    started_at: "2026-08-01T10:00:00Z",
    completed_at: "2026-08-01T10:05:00Z",
    ...overrides,
  };
}

function makeConversation(id: string, title: string | null): AppConversation {
  return {
    id,
    created_by_user_id: null,
    selected_repository: null,
    selected_branch: null,
    git_provider: null,
    title,
    trigger: null,
    pr_number: [],
    llm_model: null,
    metrics: null,
    created_at: "2026-01-01T00:00:00Z",
    updated_at: "2026-01-01T00:00:00Z",
    execution_status: null,
    sandbox_status: null,
    conversation_url: "https://sandbox.example.com/api",
    session_api_key: null,
    sandbox_id: null,
    sub_conversation_ids: [],
  };
}

function renderHomeAutomations(ui: React.ReactElement) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <NavigationProvider
        value={{
          currentPath: "/",
          conversationId: null,
          isNavigating: false,
          navigate: homeMocks.navigate,
        }}
      >
        {ui}
      </NavigationProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  vi.clearAllMocks();
  window.localStorage.clear();
  let serverPins: string[] | undefined;
  vi.mocked(SettingsService.getSettings).mockImplementation(async () => ({
    ...DEFAULT_SETTINGS,
    home_pinned_automations: serverPins,
  }));
  vi.mocked(SettingsService.saveSettings).mockImplementation(async (update) => {
    serverPins = update.home_pinned_automations;
    return true;
  });
  vi.mocked(AutomationService.checkHealth).mockResolvedValue({ status: "ok" });
  vi.mocked(AutomationService.getAutomations).mockResolvedValue({
    automations: [makeAutomation()],
    total: 1,
  });
  vi.mocked(AutomationService.getAutomationRuns).mockResolvedValue({
    runs: [makeRun()],
    total: 1,
  });
  vi.mocked(AutomationService.dispatchAutomation).mockResolvedValue(makeRun());
  vi.mocked(AutomationService.toggleAutomation).mockResolvedValue(
    makeAutomation({ enabled: false }),
  );
  vi.mocked(
    AgentServerConversationService.batchGetAppConversations,
  ).mockResolvedValue([]);
  vi.mocked(ProfilesService.listProfiles).mockResolvedValue({
    profiles: [],
    active_profile: null,
  });
});

describe("home automations composer layout", () => {
  it("lists rows with accessible health labels and a manage control", async () => {
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [
        makeAutomation({ id: "auto-1", name: "Daily digest" }),
        makeAutomation({ id: "auto-2", name: "PR review" }),
        makeAutomation({
          id: "auto-3",
          name: "Disabled sweep",
          enabled: false,
        }),
      ],
      total: 3,
    });
    vi.mocked(AutomationService.getAutomationRuns).mockImplementation(
      async (id: string) => {
        if (id === "auto-2") {
          return {
            runs: [
              makeRun({
                id: "run-2",
                status: AutomationRunStatus.FAILED,
                error_detail: "boom",
              }),
            ],
            total: 1,
          };
        }
        return { runs: [makeRun()], total: 1 };
      },
    );

    renderHomeAutomations(<RunningAutomationsList />);

    expect(
      await screen.findByRole("link", {
        name: /Daily digest\s*AUTOMATIONS\$DETAIL\$SUCCESSFUL/,
      }),
    ).toBeInTheDocument();
    expect(
      await screen.findByRole("link", {
        name: /PR review\s*AUTOMATIONS\$DETAIL\$FAILED/,
      }),
    ).toBeInTheDocument();
    expect(screen.queryByText("Disabled sweep")).not.toBeInTheDocument();
    expect(screen.getByTestId("home-automations-manage")).toHaveAttribute(
      "href",
      "/automations",
    );
  });

  it("renders nothing when the automation service is unavailable", async () => {
    vi.mocked(AutomationService.checkHealth).mockResolvedValue({
      status: "error",
      message: "unreachable",
    });

    renderHomeAutomations(<RunningAutomationsList />);

    await waitFor(() =>
      expect(AutomationService.checkHealth).toHaveBeenCalledTimes(1),
    );
    expect(
      screen.queryByTestId("running-automations-list"),
    ).not.toBeInTheDocument();
    expect(AutomationService.getAutomations).not.toHaveBeenCalled();
  });

  it("keeps the pane visible with an add prompt when there are no enabled automations", async () => {
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [makeAutomation({ enabled: false })],
      total: 1,
    });

    renderHomeAutomations(<RunningAutomationsList />);

    await waitFor(() =>
      expect(AutomationService.getAutomations).toHaveBeenCalledTimes(1),
    );
    // The pane stays visible to nudge users toward adding automations.
    expect(
      await screen.findByTestId("running-automations-list"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("running-automations-empty-hint"),
    ).toBeInTheDocument();
    expect(screen.getByTestId("home-automations-manage")).toHaveAttribute(
      "href",
      "/automations",
    );
  });

  it("lists enabled automations with live run status and automation links", async () => {
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [
        makeAutomation({ id: "auto-1", name: "Daily digest" }),
        makeAutomation({
          id: "auto-2",
          name: "PR review",
          trigger: {
            type: "event",
            source: "github",
            on: "pull_request.opened",
          },
        }),
      ],
      total: 2,
    });
    vi.mocked(AutomationService.getAutomationRuns).mockImplementation(
      async (id: string) => {
        if (id === "auto-2") {
          return {
            runs: [
              makeRun({
                id: "run-2",
                status: AutomationRunStatus.PENDING,
                conversation_id: null,
                started_at: "1970-01-01T00:00:00Z",
                completed_at: null,
              }),
            ],
            total: 1,
          };
        }
        return { runs: [makeRun()], total: 1 };
      },
    );

    renderHomeAutomations(<RunningAutomationsList />);

    expect(
      await screen.findByTestId("running-automations-list"),
    ).toBeInTheDocument();

    expect(screen.getByRole("link", { name: /Daily digest/ })).toHaveAttribute(
      "href",
      "/automations/auto-1",
    );
    expect(screen.getByRole("link", { name: /PR review/ })).toHaveAttribute(
      "href",
      "/automations/auto-2",
    );
    // "0 9 * * *" is worded by the shared schedule formatter.
    expect(
      screen.getByText("AUTOMATIONS$SCHEDULE$DAILY_AT", { exact: false }),
    ).toBeInTheDocument();
  });

  it("previews 10 rows, expands with View more, then offers View All at 20", async () => {
    const automations = Array.from({ length: 20 }, (_, index) =>
      makeAutomation({
        id: `auto-${index + 1}`,
        name: `Automation ${index + 1}`,
      }),
    );
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations,
      total: 20,
    });
    vi.mocked(AutomationService.getAutomationRuns).mockResolvedValue({
      runs: [makeRun()],
      total: 1,
    });
    const user = userEvent.setup();

    renderHomeAutomations(<RunningAutomationsList />);

    expect(
      await screen.findByTestId("running-automations-list"),
    ).toBeInTheDocument();
    expect(screen.getByText("Automation 1")).toBeInTheDocument();
    expect(screen.getByText("Automation 10")).toBeInTheDocument();
    expect(screen.queryByText("Automation 11")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("home-automations-view-more"));

    expect(screen.getByText("Automation 11")).toBeInTheDocument();
    expect(screen.getByText("Automation 20")).toBeInTheDocument();
    expect(
      screen.queryByTestId("home-automations-view-more"),
    ).not.toBeInTheDocument();
    expect(screen.getByTestId("home-automations-view-all")).toHaveAttribute(
      "href",
      "/automations",
    );
  });

  it("pins from the row menu into a rich dashboard card with conversation title and failure detail", async () => {
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [
        makeAutomation({ id: "auto-1", name: "Daily digest" }),
        makeAutomation({ id: "auto-2", name: "PR review" }),
      ],
      total: 2,
    });
    vi.mocked(AutomationService.getAutomationRuns).mockImplementation(
      async (id: string) => {
        if (id === "auto-2") {
          return {
            runs: [
              makeRun({
                id: "run-2",
                status: AutomationRunStatus.FAILED,
                conversation_id: null,
                error_detail: "sandbox timeout",
              }),
            ],
            total: 1,
          };
        }
        return { runs: [makeRun()], total: 1 };
      },
    );
    vi.mocked(
      AgentServerConversationService.batchGetAppConversations,
    ).mockResolvedValue([
      makeConversation("conv-1", "Reviewed the release PR"),
    ]);
    const user = userEvent.setup();

    renderHomeAutomations(
      <>
        <PinnedAutomationsDashboard />
        <RunningAutomationsList />
      </>,
    );

    expect(
      await screen.findByTestId("running-automations-list"),
    ).toBeInTheDocument();

    await user.click(screen.getByTestId("running-automation-menu-auto-1"));
    expect(
      screen.getByTestId("running-automation-run-auto-1"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("running-automation-view-auto-1"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("running-automation-edit-auto-1"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("running-automation-turn-off-auto-1"),
    ).toBeInTheDocument();
    await user.click(screen.getByTestId("running-automation-pin-auto-1"));

    const dashboard = await screen.findByTestId("pinned-automations-dashboard");
    expect(dashboard).toHaveClass(AUTOMATION_STACK_SECTION_BOTTOM_CLASS);
    const pinnedCard = within(dashboard).getByTestId(
      "pinned-automation-card-auto-1",
    );
    expect(pinnedCard.className).toContain("extension-module-card-interactive");
    expect(pinnedCard.className).toContain("bg-base-secondary");
    expect(pinnedCard.className).not.toContain("border-border");
    expect(pinnedCard).toBeInTheDocument();
    expect(
      within(dashboard).getByTestId("pinned-automation-pills-auto-1-wrap"),
    ).toBeInTheDocument();
    expect(
      within(dashboard).getByText("AUTOMATIONS$SCHEDULE$DAILY_AT"),
    ).toBeInTheDocument();
    expect(
      within(pinnedCard).getByTestId("automation-run-stats"),
    ).toBeInTheDocument();
    expect(
      await within(dashboard).findByRole("link", {
        name: "Reviewed the release PR",
      }),
    ).toHaveAttribute("href", "/conversations/conv-1");

    await user.click(screen.getByTestId("running-automation-menu-auto-2"));
    await user.click(screen.getByTestId("running-automation-pin-auto-2"));
    expect(
      await within(dashboard).findByText("sandbox timeout"),
    ).toBeInTheDocument();
    expect(
      within(dashboard).getByText("AUTOMATIONS$DETAIL$NO_CONVERSATION"),
    ).toBeInTheDocument();

    expect(SettingsService.saveSettings).toHaveBeenLastCalledWith({
      home_pinned_automations: ["auto-1", "auto-2"],
    });

    expect(
      screen.queryByTestId("pinned-automation-run-now-auto-1"),
    ).not.toBeInTheDocument();

    await user.click(screen.getByTestId("pinned-automation-menu-auto-1"));
    expect(
      screen.getByTestId("pinned-automation-run-auto-1"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("pinned-automation-view-auto-1"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("pinned-automation-edit-auto-1"),
    ).toBeInTheDocument();
    expect(
      screen.getByTestId("pinned-automation-turn-off-auto-1"),
    ).toBeInTheDocument();

    await user.click(screen.getByTestId("pinned-automation-run-auto-1"));
    await waitFor(() => {
      expect(AutomationService.dispatchAutomation).toHaveBeenCalledWith(
        "auto-1",
      );
    });

    await user.click(screen.getByTestId("pinned-automation-menu-auto-1"));
    await user.click(screen.getByTestId("unpin-automation-auto-1"));
    expect(
      screen.queryByTestId("pinned-automation-card-auto-1"),
    ).not.toBeInTheDocument();
  });

  it("keeps a run's task summary beside its conversation title on the pinned card", async () => {
    // Arrange — a run that both produced a conversation and reported a
    // summary, which is the normal prompt-automation case.
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [makeAutomation({ id: "auto-1", name: "Daily digest" })],
      total: 1,
    });
    vi.mocked(AutomationService.getAutomationRuns).mockResolvedValue({
      runs: [
        makeRun({
          id: "run-1",
          status: AutomationRunStatus.FAILED,
          conversation_id: "conv-1",
          error_detail: "QA blocked on purpose",
        }),
      ],
      total: 1,
    });
    vi.mocked(
      AgentServerConversationService.batchGetAppConversations,
    ).mockResolvedValue([
      makeConversation("conv-1", "Reviewed the release PR"),
    ]);

    // Act
    const user = userEvent.setup();
    renderHomeAutomations(
      <>
        <PinnedAutomationsDashboard />
        <RunningAutomationsList />
      </>,
    );
    await screen.findByTestId("running-automations-list");
    await user.click(screen.getByTestId("running-automation-menu-auto-1"));
    await user.click(screen.getByTestId("running-automation-pin-auto-1"));

    const dashboard = await screen.findByTestId("pinned-automations-dashboard");
    const summary = await within(dashboard).findByText("QA blocked on purpose");

    // Assert — the summary holds real width next to the conversation link
    // (non-zero basis) and is capped so the link stays visible and clickable.
    expect(summary).toHaveClass("basis-12", "grow", "max-w-3/5");
    expect(summary).not.toHaveClass("flex-1");
    expect(
      within(dashboard).getByRole("link", { name: "Reviewed the release PR" }),
    ).toBeVisible();
  });

  it("lets a conversation-less run's summary use the whole status strip", async () => {
    // Arrange — a terminal run without a conversation renders no link, so
    // nothing needs to be reserved and the summary must not be capped.
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations: [makeAutomation({ id: "auto-1", name: "Daily digest" })],
      total: 1,
    });
    vi.mocked(AutomationService.getAutomationRuns).mockResolvedValue({
      runs: [
        makeRun({
          id: "run-1",
          status: AutomationRunStatus.FAILED,
          conversation_id: null,
          error_detail: "QA blocked on purpose",
        }),
      ],
      total: 1,
    });

    // Act
    const user = userEvent.setup();
    renderHomeAutomations(
      <>
        <PinnedAutomationsDashboard />
        <RunningAutomationsList />
      </>,
    );
    await screen.findByTestId("running-automations-list");
    await user.click(screen.getByTestId("running-automation-menu-auto-1"));
    await user.click(screen.getByTestId("running-automation-pin-auto-1"));

    const dashboard = await screen.findByTestId("pinned-automations-dashboard");
    const summary = await within(dashboard).findByText("QA blocked on purpose");

    // Assert — unchanged from before the fix on the width-bound axis.
    expect(summary).toHaveClass("basis-12", "grow");
    expect(summary).not.toHaveClass("max-w-3/5");
  });

  it("shows the pinned card's active-run phase using only the shared latest-run fetch, no extra request (home surface)", async () => {
    // Arrange: a single automation with a RUNNING run that has a phase.
    // `getAutomationRuns` is the one query both the row and the pinned
    // dashboard card read (shared cache key + params) — if showing the
    // phase required a second fetch, the call count below would exceed 1.
    vi.mocked(AutomationService.getAutomationRuns).mockResolvedValue({
      runs: [
        makeRun({
          status: AutomationRunStatus.RUNNING,
          completed_at: null,
          current_phase: "Agent is working on the task",
        }),
      ],
      total: 1,
    });
    const user = userEvent.setup();

    // Act
    renderHomeAutomations(
      <>
        <PinnedAutomationsDashboard />
        <RunningAutomationsList />
      </>,
    );
    await screen.findByTestId("running-automations-list");
    await user.click(screen.getByTestId("running-automation-menu-auto-1"));
    await user.click(screen.getByTestId("running-automation-pin-auto-1"));

    // Assert: the pinned card shows the phase ...
    const dashboard = await screen.findByTestId("pinned-automations-dashboard");
    expect(
      await within(dashboard).findByText("Agent is working on the task"),
    ).toBeInTheDocument();
    // ... and only one runs request was ever made for this automation.
    expect(AutomationService.getAutomationRuns).toHaveBeenCalledTimes(1);
  });

  it("keeps a pinned automation on the dashboard when more than 20 newer automations are enabled", async () => {
    // Arrange: 21 enabled automations, newest first; the pin is the 21st,
    // outside the 20 the recent-activity list fetches runs for.
    const automations = Array.from({ length: 21 }, (_, index) =>
      makeAutomation({
        id: `auto-${index + 1}`,
        name: `Automation ${index + 1}`,
      }),
    );
    vi.mocked(AutomationService.getAutomations).mockResolvedValue({
      automations,
      total: automations.length,
    });
    vi.mocked(SettingsService.getSettings).mockResolvedValue({
      ...DEFAULT_SETTINGS,
      home_pinned_automations: ["auto-21"],
    });

    // Act
    renderHomeAutomations(<PinnedAutomationsDashboard />);

    // Assert: the card renders with its run state.
    const dashboard = await screen.findByTestId("pinned-automations-dashboard");
    const pinnedCard = within(dashboard).getByTestId(
      "pinned-automation-card-auto-21",
    );
    expect(
      await within(pinnedCard).findByTestId("automation-run-stats"),
    ).toBeInTheDocument();
    expect(AutomationService.getAutomationRuns).toHaveBeenCalledWith(
      "auto-21",
      expect.anything(),
      expect.anything(),
    );
  });

  it("shows an error toast when turning an automation off fails", async () => {
    vi.mocked(AutomationService.toggleAutomation).mockRejectedValue(
      new Error("backend unavailable"),
    );
    const user = userEvent.setup();

    renderHomeAutomations(<RunningAutomationsList />);

    await screen.findByTestId("running-automations-list");
    await user.click(screen.getByTestId("running-automation-menu-auto-1"));
    await user.click(screen.getByTestId("running-automation-turn-off-auto-1"));
    await user.click(screen.getByTestId("turn-off-automation-confirm"));

    await waitFor(() => {
      expect(AutomationService.toggleAutomation).toHaveBeenCalledWith(
        "auto-1",
        false,
      );
    });
    await waitFor(() => {
      expect(displayErrorToast).toHaveBeenCalled();
    });
  });
});

describe("home automations on a cloud backend", () => {
  const cloudBackend: Backend = {
    id: "cloud-1",
    name: "Production",
    host: "https://app.all-hands.dev",
    apiKey: "bearer-key",
    kind: "cloud",
  };

  afterEach(() => {
    __resetActiveStoreForTests();
  });

  it("opens the setup page from a row menu", async () => {
    // Arrange — make a cloud backend active before mounting.
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id });
    const user = userEvent.setup();
    renderHomeAutomations(
      <ActiveBackendProvider>
        <RunningAutomationsList />
      </ActiveBackendProvider>,
    );
    await screen.findByTestId("running-automations-list");

    // Act — pick Edit from the row menu.
    await user.click(screen.getByTestId("running-automation-menu-auto-1"));
    await user.click(screen.getByTestId("running-automation-edit-auto-1"));

    // Assert — Edit opens the setup form for this row rather than the modal.
    expect(homeMocks.createConversationMutate).not.toHaveBeenCalled();
    expect(homeMocks.navigate).toHaveBeenCalledWith(
      "/automations/setup?automationId=auto-1",
    );
    expect(
      screen.queryByTestId("edit-automation-name"),
    ).not.toBeInTheDocument();
  });
});
