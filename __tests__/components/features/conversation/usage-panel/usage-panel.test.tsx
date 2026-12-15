import { screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "test-utils";
import { HttpError } from "@openhands/typescript-client";
import { UsagePanel } from "#/components/features/conversation/usage-panel/usage-panel";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import type {
  RuntimeConversationInfo,
  RuntimeMetrics,
} from "#/api/conversation-service/agent-server-conversation-service.types";
import LLMBalanceService from "#/api/llm-balance-service";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { I18nKey } from "#/i18n/declaration";
import useMetricsStore from "#/stores/metrics-store";
import { buildUsageBreakdown } from "#/utils/conversation-metrics";
import ProjectsService, {
  type Project,
  type ProjectSpend,
  type ProjectUsage,
} from "#/api/projects-service/projects-service.api";

const useActiveConversationMock = vi.fn();
const projectsFlag = vi.hoisted(() => ({ on: false }));

vi.mock("#/hooks/query/use-experimental-features", () => ({
  useIsExperimentalFeatureEnabled: (key: string) =>
    key === "projects" && projectsFlag.on,
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => useActiveConversationMock(),
}));

const CONVERSATION_ID = "conv-usage";

const llmMetrics = (
  modelName: string,
  cost: number,
  promptTokens: number,
  completionTokens: number,
): RuntimeMetrics => ({
  model_name: modelName,
  accumulated_cost: cost,
  max_budget_per_task: null,
  accumulated_token_usage: {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    cache_read_tokens: 0,
    cache_write_tokens: 0,
    context_window: 200_000,
    per_turn_token: promptTokens,
  },
  costs: [],
  response_latencies: [],
  token_usages: [],
});

const runtimeInfo = (
  usageToMetrics: Record<string, RuntimeMetrics>,
): RuntimeConversationInfo => ({
  id: CONVERSATION_ID,
  title: "Usage",
  created_at: "2026-11-13T00:00:00Z",
  updated_at: "2026-11-13T00:00:00Z",
  status: ExecutionStatus.IDLE,
  available_models: [],
  metrics: null,
  max_budget_per_run: null,
  stats: { usage_to_metrics: usageToMetrics },
});

function renderPanel(
  usageToMetrics: Record<string, RuntimeMetrics>,
  agentKind = "openhands",
  tags: Record<string, string> = {},
) {
  useActiveConversationMock.mockReturnValue({
    data: {
      id: CONVERSATION_ID,
      tags,
      conversation_url: `http://localhost:8000/api/conversations/${CONVERSATION_ID}`,
      session_api_key: "key",
      agent_kind: agentKind,
    },
  });
  vi.spyOn(
    AgentServerConversationService,
    "getRuntimeConversation",
  ).mockResolvedValue(runtimeInfo(usageToMetrics));
  return renderWithProviders(<UsagePanel />);
}

describe("UsagePanel cost transparency", () => {
  beforeEach(() => {
    useMetricsStore.getState().resetMetrics();
    vi.spyOn(LLMBalanceService, "getBalance").mockRejectedValue(
      new Error("no balance"),
    );
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("labels a priced total as an estimate and attributes it per model", async () => {
    renderPanel({
      agent: llmMetrics("anthropic/claude-sonnet-4-5", 1.25, 10_000, 500),
      condenser: llmMetrics("openai/gpt-5-mini", 0.05, 2_000, 100),
    });

    expect(await screen.findByTestId("total-cost-value")).toHaveTextContent(
      "$1.3000",
    );
    expect(screen.getByTestId("cost-estimate-note")).toHaveTextContent(
      I18nKey.CONVERSATION$COST_ESTIMATE_NOTE,
    );
    const breakdown = screen.getByTestId("usage-model-breakdown");
    const rows = within(breakdown).getAllByText(/^(anthropic|openai)\//);
    expect(rows.map((row) => row.textContent)).toEqual([
      "anthropic/claude-sonnet-4-5",
      "openai/gpt-5-mini",
    ]);
    expect(within(breakdown).getByText("$1.2500")).toBeInTheDocument();
    expect(within(breakdown).getByText("$0.0500")).toBeInTheDocument();
  });

  it("says pricing is missing instead of showing $0.0000 for unpriced tokens", async () => {
    renderPanel({
      agent: llmMetrics("openai/acme-internal-coder", 0, 1_250_000, 4_200),
      condenser: llmMetrics("openai/acme-internal-coder", 0, 0, 0),
    });

    expect(await screen.findByTestId("total-cost-value")).toHaveTextContent(
      "—",
    );
    expect(screen.queryByText("$0.0000")).not.toBeInTheDocument();
    expect(screen.getByTestId("cost-unpriced-note")).toHaveTextContent(
      I18nKey.CONVERSATION$NO_COST_DATA,
    );
    expect(screen.queryByTestId("cost-estimate-note")).not.toBeInTheDocument();
    const breakdown = screen.getByTestId("usage-model-breakdown");
    expect(
      within(breakdown).getAllByText("openai/acme-internal-coder"),
    ).toHaveLength(1);
  });

  it("flags an unpriced model that the priced total leaves out", async () => {
    renderPanel({
      agent: llmMetrics("anthropic/claude-sonnet-4-5", 1.25, 10_000, 500),
      "profile:coder": llmMetrics(
        "openai/acme-internal-coder",
        0,
        1_250_000,
        4_200,
      ),
    });

    expect(await screen.findByTestId("total-cost-value")).toHaveTextContent(
      "$1.2500",
    );
    expect(screen.getByTestId("cost-unpriced-note")).toBeInTheDocument();
    expect(screen.getByTestId("cost-estimate-note")).toBeInTheDocument();
  });

  it("keeps the ACP plan-usage note instead of the generic estimate note", async () => {
    renderPanel({ agent: llmMetrics("claude-code", 0.4, 1_000, 50) }, "acp");

    expect(await screen.findByTestId("total-cost-value")).toHaveTextContent(
      "$0.4000",
    );
    expect(
      screen.getByText(I18nKey.CONVERSATION$PLAN_USAGE_NOTE),
    ).toBeInTheDocument();
    expect(screen.queryByTestId("cost-estimate-note")).not.toBeInTheDocument();
  });

  it("shows the breakdown from live stats the same way as the REST snapshot", async () => {
    const live = {
      agent: llmMetrics("anthropic/claude-sonnet-4-5", 2, 20_000, 800),
      condenser: llmMetrics("openai/gpt-5-mini", 0.5, 4_000, 200),
    };
    renderPanel({});
    useMetricsStore.getState().setMetrics(
      {
        cost: 2.5,
        max_budget_per_task: null,
        usage: {
          prompt_tokens: 24_000,
          completion_tokens: 1_000,
          cache_read_tokens: 0,
          cache_write_tokens: 0,
          context_window: 200_000,
          per_turn_token: 20_000,
        },
        usage_breakdown: buildUsageBreakdown(live),
      },
      CONVERSATION_ID,
    );

    await waitFor(() =>
      expect(screen.getByTestId("total-cost-value")).toHaveTextContent(
        "$2.5000",
      ),
    );
    const breakdown = screen.getByTestId("usage-model-breakdown");
    expect(within(breakdown).getByText("$2.0000")).toBeInTheDocument();
    expect(within(breakdown).getByText("$0.5000")).toBeInTheDocument();
  });
});

const PROJECT_ID = "a1b2c3";
const WORKER_ID = "0f0f0f";

const snapshot = (
  cost: number,
  input: number,
  output: number,
  currency = "USD",
): ProjectSpend => ({
  model_name: "deepseek/deepseek-flash",
  cost,
  currency,
  cost_by_currency: cost > 0 ? { [currency]: cost } : {},
  priced: !(cost === 0 && input + output > 0),
  accumulated_token_usage: {
    prompt_tokens: input,
    completion_tokens: output,
    cache_read_tokens: 0,
    cache_write_tokens: 0,
  },
});

const projectUsage: ProjectUsage = {
  project_id: PROJECT_ID,
  total: snapshot(0.33, 30_000, 3_000),
  complete: false,
  models: [snapshot(0.33, 30_000, 3_000)],
  conversations: [
    {
      conversation_id: CONVERSATION_ID,
      title: "Coordinator title",
      coordinator: true,
      usage: snapshot(0.03, 3_000, 300),
    },
    {
      conversation_id: WORKER_ID,
      title: "Write the docs",
      coordinator: false,
      usage: snapshot(0.3, 27_000, 2_700),
    },
    {
      conversation_id: "0e0e0e",
      title: "Broken",
      coordinator: false,
      usage: null,
    },
  ],
};

describe("UsagePanel in a project", () => {
  beforeEach(() => {
    projectsFlag.on = true;
    useMetricsStore.getState().resetMetrics();
    vi.spyOn(LLMBalanceService, "getBalance").mockRejectedValue(
      new Error("no balance"),
    );
    vi.spyOn(ProjectsService, "getUsage").mockResolvedValue(projectUsage);
    vi.spyOn(ProjectsService, "listConversations").mockResolvedValue({
      project_id: PROJECT_ID,
      coordinator: null,
      conversations: [
        {
          conversation_id: WORKER_ID,
          attention: "resolved",
        } as never,
      ],
    });
  });

  afterEach(() => {
    projectsFlag.on = false;
    vi.restoreAllMocks();
  });

  const ledBy = (coordinator: string) =>
    vi.spyOn(ProjectsService, "getProject").mockResolvedValue({
      id: PROJECT_ID,
      coordinator_conversation_id: coordinator,
    } as Project);

  it("shows the coordinator the whole project's spend, a row per conversation", async () => {
    ledBy(CONVERSATION_ID);
    renderPanel(
      { agent: llmMetrics("deepseek/deepseek-flash", 0.03, 3_000, 300) },
      "openhands",
      { project: PROJECT_ID },
    );

    // One member couldn't be read, so the total is a lower bound.
    expect(await screen.findByTestId("project-usage-total")).toHaveTextContent(
      I18nKey.PROJECT_USAGE$AT_LEAST,
    );
    const rows = await screen.findAllByTestId("project-usage-conversation");
    expect(rows.map((row) => row.getAttribute("href"))).toEqual([
      "/conversations/convusage",
      `/conversations/${WORKER_ID}`,
      "/conversations/0e0e0e",
    ]);
    expect(rows[0]).toHaveTextContent(I18nKey.PROJECTS$COORDINATOR);
    await waitFor(() =>
      expect(rows[1]).toHaveTextContent(I18nKey.PROJECT_USAGE$RESOLVED),
    );
    expect(rows[2]).toHaveTextContent(I18nKey.PROJECT_USAGE$UNREADABLE);
    expect(screen.getByTestId("project-usage-incomplete")).toBeInTheDocument();
    // The coordinator's own usage stays below, named as its own.
    expect(
      screen.getByText(I18nKey.PROJECT_USAGE$THIS_CONVERSATION),
    ).toBeInTheDocument();
  });

  it("keeps a worker's Usage tab to its own conversation", async () => {
    ledBy(WORKER_ID);
    renderPanel(
      { agent: llmMetrics("deepseek/deepseek-flash", 0.3, 27_000, 2_700) },
      "openhands",
      { project: PROJECT_ID },
    );

    expect(await screen.findByTestId("total-cost-value")).toHaveTextContent(
      "$0.3000",
    );
    expect(screen.queryByTestId("project-usage")).not.toBeInTheDocument();
    expect(ProjectsService.getUsage).not.toHaveBeenCalled();
  });

  it("leaves the project out with Projects turned off", async () => {
    projectsFlag.on = false;
    ledBy(CONVERSATION_ID);
    renderPanel(
      { agent: llmMetrics("deepseek/deepseek-flash", 0.03, 3_000, 300) },
      "openhands",
      { project: PROJECT_ID },
    );

    expect(await screen.findByTestId("total-cost-value")).toBeInTheDocument();
    expect(screen.queryByTestId("project-usage")).not.toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.CONVERSATION$TOKEN_USAGE),
    ).toBeInTheDocument();
  });

  const coordinatorTab = () => {
    ledBy(CONVERSATION_ID);
    renderPanel(
      { agent: llmMetrics("deepseek/deepseek-flash", 0.03, 3_000, 300) },
      "openhands",
      { project: PROJECT_ID },
    );
  };

  it("shows the measured total when every conversation was read", async () => {
    vi.mocked(ProjectsService.getUsage).mockResolvedValue({
      ...projectUsage,
      complete: true,
      conversations: projectUsage.conversations.slice(0, 2),
    });
    coordinatorTab();

    expect(await screen.findByTestId("project-usage-total")).toHaveTextContent(
      "$0.3300",
    );
    expect(
      screen.queryByTestId("project-usage-incomplete"),
    ).not.toBeInTheDocument();
  });

  it("says the total is unknown when no conversation could be read", async () => {
    vi.mocked(ProjectsService.getUsage).mockResolvedValue({
      ...projectUsage,
      total: { ...snapshot(0, 0, 0), model_name: null },
      models: [],
      complete: false,
      conversations: [{ ...projectUsage.conversations[2] }],
    });
    coordinatorTab();

    expect(await screen.findByTestId("project-usage-total")).toHaveTextContent(
      "—",
    );
    expect(screen.queryByText("$0.0000")).not.toBeInTheDocument();
  });

  it("does not claim a zero total while a conversation is unreadable", async () => {
    vi.mocked(ProjectsService.getUsage).mockResolvedValue({
      ...projectUsage,
      total: snapshot(0, 0, 0),
      models: [],
      complete: false,
      conversations: [
        { ...projectUsage.conversations[0], usage: snapshot(0, 0, 0) },
        { ...projectUsage.conversations[2] },
      ],
    });
    coordinatorTab();

    expect(await screen.findByTestId("project-usage-total")).toHaveTextContent(
      "—",
    );
  });

  it("shows each currency of a conversation charged in two", async () => {
    const mixed: ProjectSpend = {
      ...snapshot(5, 1_000, 100),
      cost: null,
      currency: null,
      cost_by_currency: { EUR: 2, XCR: 3 },
    };
    vi.mocked(ProjectsService.getUsage).mockResolvedValue({
      ...projectUsage,
      total: mixed,
      complete: true,
      models: [mixed],
      conversations: [{ ...projectUsage.conversations[1], usage: mixed }],
    });
    coordinatorTab();

    const row = await screen.findByTestId("project-usage-conversation");
    expect(row).toHaveTextContent("2.0000 EUR + 3.0000 XCR");
    expect(row).not.toHaveTextContent(/\$\d/);
  });

  it("marks a total that leaves out an unpriced model", async () => {
    vi.mocked(ProjectsService.getUsage).mockResolvedValue({
      ...projectUsage,
      total: { ...snapshot(0.33, 80_000, 8_000), priced: false },
      complete: true,
      models: [
        snapshot(0.33, 30_000, 3_000),
        { ...snapshot(0, 50_000, 5_000), model_name: "openai/acme-coder" },
      ],
    });
    coordinatorTab();

    expect(await screen.findByTestId("project-usage-total")).toHaveTextContent(
      I18nKey.PROJECT_USAGE$AT_LEAST,
    );
    expect(screen.getByTestId("project-usage-unpriced")).toBeInTheDocument();
  });

  it("never adds up costs in different currencies", async () => {
    const euros = snapshot(2, 20_000, 2_000, "EUR");
    const dollars = snapshot(1, 10_000, 1_000);
    vi.mocked(ProjectsService.getUsage).mockResolvedValue({
      ...projectUsage,
      total: {
        ...snapshot(3, 30_000, 3_000),
        cost: null,
        currency: null,
        cost_by_currency: { EUR: 2, USD: 1 },
      },
      complete: true,
      models: [
        { ...euros, model_name: "acp/claude-code" },
        { ...dollars, model_name: "deepseek/deepseek-flash" },
      ],
      conversations: [
        { ...projectUsage.conversations[0], usage: dollars },
        { ...projectUsage.conversations[1], usage: euros },
      ],
    });
    coordinatorTab();

    expect(await screen.findByTestId("project-usage-total")).toHaveTextContent(
      "2.0000 EUR + $1.0000",
    );
    const rows = screen.getAllByTestId("project-usage-conversation");
    expect(rows[1]).toHaveTextContent("2.0000 EUR");
    expect(screen.getByText("acp/claude-code")).toBeInTheDocument();
    // The worker's row and the model's line.
    expect(screen.getAllByText("2.0000 EUR")).toHaveLength(2);
  });

  it("keeps the coordinator's own usage, quietly, on a server without the route", async () => {
    vi.mocked(ProjectsService.getUsage).mockRejectedValue(
      new HttpError(404, "Not Found", {}, "Not Found"),
    );
    coordinatorTab();

    expect(await screen.findByTestId("total-cost-value")).toHaveTextContent(
      "$0.0300",
    );
    await waitFor(() =>
      expect(ProjectsService.getUsage).toHaveBeenCalledTimes(1),
    );
    expect(screen.queryByTestId("project-usage")).not.toBeInTheDocument();
    expect(screen.queryByTestId("project-usage-error")).not.toBeInTheDocument();
  });

  it("says so when the project's usage fails to load", async () => {
    vi.mocked(ProjectsService.getUsage).mockRejectedValue(
      new HttpError(500, "Server Error", {}, "boom"),
    );
    coordinatorTab();

    expect(
      await screen.findByTestId("project-usage-error", {}, { timeout: 5_000 }),
    ).toBeInTheDocument();
  });
});
