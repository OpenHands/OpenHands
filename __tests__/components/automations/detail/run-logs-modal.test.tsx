import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { I18nKey } from "#/i18n/declaration";
import { RunLogsModal } from "#/components/features/automations/detail/run-logs-modal";
import { buildAgentCanvasPath } from "#/utils/base-path";
import { AutomationRunStatus, type AutomationRun } from "#/types/automation";

const { useBashCommandLogsMock } = vi.hoisted(() => ({
  useBashCommandLogsMock: vi.fn(),
}));

vi.mock("#/hooks/query/use-bash-command-logs", () => ({
  useBashCommandLogs: useBashCommandLogsMock,
}));

// The debug button owns its own query/navigation stack; stub it so these tests
// only verify whether the modal chooses to render it.
vi.mock(
  "#/components/features/automations/detail/debug-automation-button",
  () => ({
    DebugAutomationButton: ({ run }: { run: AutomationRun }) => (
      <div data-testid="debug-automation-button-stub" data-run-id={run.id} />
    ),
  }),
);

function makeHookResult(
  overrides: Partial<ReturnType<typeof baseResult>> = {},
) {
  return { ...baseResult(), ...overrides };
}

function baseResult() {
  return {
    data: undefined as unknown,
    error: null as Error | null,
    isFetching: false,
    isPending: false,
    isResolvingConversation: false,
    sandboxIssue: null as
      null | "missing" | "paused" | "starting" | "errored" | "unreachable",
    conversationMissing: false,
    isTruncated: false,
    isRunActive: false,
  };
}

beforeEach(() => {
  useBashCommandLogsMock.mockReset();
});

afterEach(() => {
  vi.clearAllMocks();
});

describe("RunLogsModal", () => {
  it("renders nothing when closed", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());
    const { container } = render(
      <RunLogsModal
        isOpen={false}
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("scrolls long log content inside the dialog", async () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({
        data: [
          {
            id: "o1",
            kind: "BashOutput",
            timestamp: "2026-01-01T10:00:00Z",
            command_id: "cmd-1",
            order: 0,
            stdout: "line\n".repeat(80),
            stderr: null,
          },
        ],
      }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );

    const body = screen.getByTestId("run-logs-body");
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const properties: Record<string, string> = {};
    parse(compiler.build([...body.classList])).walkDecls((declaration) => {
      if (!["max-height", "overflow-y"].includes(declaration.prop)) return;
      const rule = declaration.parent;
      if (rule?.type === "rule" && body.matches(rule.selector))
        properties[declaration.prop] = declaration.value;
    });
    expect(properties).toMatchObject({
      "max-height": "80vh",
      "overflow-y": "auto",
    });
    expect(
      screen.getByTestId("run-logs-output-stdout").parentElement,
    ).not.toHaveClass("overflow-auto");
  });

  it("uses the 'Logs' title (not 'Run logs')", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );
    // The heading uses the LOGS_TITLE key — in the test environment
    // the resolved value IS "Logs" because translation.json's "en"
    // entry is "Logs". (The key itself is rendered if the runtime
    // can't resolve it; we want the human label.)
    expect(
      screen.getByRole("heading", {
        name: I18nKey.AUTOMATIONS$DETAIL$LOGS_TITLE,
      }),
    ).toBeInTheDocument();
  });

  it("shows two tabs (Output, Error) with Output active by default", () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({
        data: [
          {
            id: "o1",
            kind: "BashOutput",
            timestamp: "2026-01-01T10:00:00Z",
            command_id: "cmd-1",
            order: 0,
            stdout: "hello",
            stderr: null,
          },
        ],
      }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );

    const tabs = screen.getAllByRole("tab");
    expect(tabs).toHaveLength(2);
    expect(tabs[0]).toHaveAttribute("aria-selected", "true");
    expect(tabs[1]).toHaveAttribute("aria-selected", "false");
  });

  it("concatenates stdout across multiple BashOutput events for the Output tab", () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({
        data: [
          {
            id: "o2",
            kind: "BashOutput",
            timestamp: "2026-01-01T10:00:00.200Z",
            command_id: "cmd-1",
            order: 1,
            stdout: "world\n",
            stderr: null,
          },
          {
            id: "o1",
            kind: "BashOutput",
            timestamp: "2026-01-01T10:00:00.100Z",
            command_id: "cmd-1",
            order: 0,
            stdout: "hello ",
            stderr: null,
          },
        ],
      }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );
    // Outputs must be sorted by (timestamp, order), so the
    // chronological concatenation is "hello world\n" — proves the
    // sort is happening regardless of input order.
    expect(screen.getByTestId("run-logs-output-stdout")).toHaveTextContent(
      "hello world",
    );
  });

  it("concatenates stderr when the Error tab is selected", () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({
        data: [
          {
            id: "o1",
            kind: "BashOutput",
            timestamp: "2026-01-01T10:00:00.100Z",
            command_id: "cmd-1",
            order: 0,
            stdout: "ok\n",
            stderr: "err-1\n",
          },
          {
            id: "o2",
            kind: "BashOutput",
            timestamp: "2026-01-01T10:00:00.200Z",
            command_id: "cmd-1",
            order: 1,
            stdout: null,
            stderr: "err-2\n",
          },
        ],
      }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );

    const errorTab = screen.getAllByRole("tab")[1];
    fireEvent.click(errorTab);

    expect(errorTab).toHaveAttribute("aria-selected", "true");
    expect(screen.getByTestId("run-logs-output-stderr")).toHaveTextContent(
      "err-1 err-2",
    );
  });

  it("shows the loading message while the query is fetching", () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({ isFetching: true, data: undefined }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$LOGS_LOADING),
    ).toBeInTheDocument();
  });

  it.each([
    ["missing", I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_MISSING],
    ["paused", I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_PAUSED],
    ["starting", I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_STARTING],
    ["errored", I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_ERROR],
    ["unreachable", I18nKey.AUTOMATIONS$DETAIL$LOGS_SANDBOX_UNREACHABLE],
  ] as const)(
    "renders the matching message for sandboxIssue=%s instead of the log output",
    (issue, key) => {
      useBashCommandLogsMock.mockReturnValue(
        makeHookResult({
          sandboxIssue: issue,
          // Even if outputs are somehow present in the cache, the
          // sandbox-issue branch should still render — the issue
          // takes precedence.
          data: [
            {
              id: "o1",
              kind: "BashOutput",
              timestamp: "2026-01-01T10:00:00Z",
              command_id: "cmd-1",
              order: 0,
              stdout: "stale",
              stderr: null,
            },
          ],
        }),
      );
      render(
        <RunLogsModal
          isOpen
          conversationId="conv-1"
          bashCommandId="cmd-1"
          onClose={() => {}}
        />,
      );

      expect(
        screen.getByTestId(`run-logs-sandbox-issue-${issue}`),
      ).toHaveTextContent(key);
      // The stdout tab should not be rendered when a sandbox issue
      // is set — we don't want stale "Output" content competing with
      // the empty-state message.
      expect(
        screen.queryByTestId("run-logs-output-stdout"),
      ).not.toBeInTheDocument();
    },
  );

  it("invokes onClose when Escape is pressed", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());
    const onClose = vi.fn();
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={onClose}
      />,
    );
    fireEvent.keyDown(window, { key: "Escape" });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("renders active pending status when isRunActive is true and output is empty", () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({
        data: [],
        isRunActive: true,
      }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );
    expect(screen.getByTestId("run-logs-pending-status")).toBeInTheDocument();
  });

  it("renders completed empty status when isRunActive is false and output is empty", () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({
        data: [],
        isRunActive: false,
      }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );
    expect(screen.getByTestId("run-logs-empty-status")).toBeInTheDocument();
  });

  it("renders truncation warning banner when isTruncated is true", () => {
    useBashCommandLogsMock.mockReturnValue(
      makeHookResult({
        data: [
          {
            id: "o1",
            kind: "BashOutput",
            timestamp: "2026-01-01T10:00:00Z",
            command_id: "cmd-1",
            order: 0,
            stdout: "line\n",
            stderr: null,
          },
        ],
        isTruncated: true,
      }),
    );
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
      />,
    );
    expect(
      screen.getByTestId("run-logs-truncated-warning"),
    ).toBeInTheDocument();
  });

  it("renders conversation events link when noBashCommand is true and conversationId is present", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-123"
        bashCommandId={null}
        onClose={() => {}}
      />,
    );
    const link = screen.getByRole("link");
    expect(link).toHaveAttribute(
      "href",
      buildAgentCanvasPath("/conversations/conv-123"),
    );
    expect(link).toHaveTextContent(
      I18nKey.AUTOMATIONS$DETAIL$LOGS_VIEW_CONVERSATION_CTA,
    );
  });

  it("prefixes conversation events link with base path when mounted under a subpath", () => {
    (window as unknown as Record<string, unknown>).__AGENT_CANVAS_BASE_PATH__ =
      "/canvas";
    useBashCommandLogsMock.mockReturnValue(makeHookResult());
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-123"
        bashCommandId={null}
        onClose={() => {}}
      />,
    );
    const link = screen.getByRole("link");
    expect(link).toHaveAttribute("href", "/canvas/conversations/conv-123");
    delete (window as unknown as Record<string, unknown>)
      .__AGENT_CANVAS_BASE_PATH__;
  });
});

describe("RunLogsModal — run inspection summary", () => {
  const makeRun = (overrides: Partial<AutomationRun> = {}): AutomationRun => ({
    id: "run-1",
    status: AutomationRunStatus.COMPLETED,
    conversation_id: "conv-1",
    bash_command_id: "cmd-1",
    error_detail: null,
    started_at: "2026-01-01T10:00:00Z",
    completed_at: "2026-01-01T10:02:00Z",
    ...overrides,
  });

  it("labels run, task, and system details for a completed blocked task", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());

    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
        run={makeRun({
          error_detail: "Environment variable HUBSPOT_API_KEY is missing.",
          status_detail: {
            phase: "callback",
            kind: "execution_error",
            detail: "Environment variable HUBSPOT_API_KEY is missing.",
            source: "environment",
          },
          run_metadata: {
            finish_tool_response: {
              status: "blocked",
              outcome_summary:
                "Attempted HubSpot CRM contact search but HUBSPOT_API_KEY was unavailable.",
            },
          },
        })}
      />,
    );

    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$RUN_LABEL),
    ).toBeInTheDocument();
    expect(screen.getByText("COMPLETED")).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$TASK_LABEL),
    ).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$BLOCKED),
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        "Attempted HubSpot CRM contact search but HUBSPOT_API_KEY was unavailable.",
      ),
    ).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$SYSTEM_LABEL),
    ).toBeInTheDocument();
    expect(
      screen.getAllByText(/Environment variable HUBSPOT_API_KEY is missing/),
    ).toHaveLength(2);
    expect(screen.getByText(/callback · execution_error/)).toBeInTheDocument();
  });

  it("keeps infrastructure failures in the system section when no task outcome exists", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());

    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
        run={makeRun({
          status: AutomationRunStatus.FAILED,
          error_detail: "Sandbox timed out.",
        })}
      />,
    );

    expect(screen.getByText("FAILED")).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$NO_TASK_OUTCOME),
    ).toBeInTheDocument();
    expect(screen.getByText(/Sandbox timed out/)).toBeInTheDocument();
  });

  it("shows a failed run's agent summary separately from its system error", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());

    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
        run={makeRun({
          status: AutomationRunStatus.FAILED,
          error_detail: "Sandbox timed out.",
          run_metadata: {
            finish_tool_response: {
              outcome_summary: "The report was generated before the timeout.",
            },
          },
        })}
      />,
    );

    expect(
      screen.getByText("The report was generated before the timeout."),
    ).toBeInTheDocument();
    expect(screen.getByText(/Sandbox timed out/)).toBeInTheDocument();
  });

  it("shows a successful task with readable custom metadata when no status was reported", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());

    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
        run={makeRun({
          run_metadata: {
            finish_tool_response: {
              crm_contacts_checked: 12,
              matches: ["Acme", "Globex"],
              next_action: "Ask user to pick a contact.",
            },
          },
        })}
      />,
    );

    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$SUCCESSFUL),
    ).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$CUSTOM_TASK_METADATA),
    ).toBeInTheDocument();
    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$TASK_METADATA),
    ).toBeInTheDocument();
    const metadata = screen.getByTestId("automation-task-metadata");
    expect(metadata).toHaveTextContent('"crm_contacts_checked": 12');
    expect(metadata).toHaveTextContent(
      '"next_action": "Ask user to pick a contact."',
    );
  });

  it("shows an outcome summary for a successful task with no reported status", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());

    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
        run={makeRun({
          run_metadata: {
            finish_tool_response: {
              outcome_summary: "Created and published the weekly report.",
            },
          },
        })}
      />,
    );

    expect(
      screen.getByText(I18nKey.AUTOMATIONS$DETAIL$SUCCESSFUL),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Created and published the weekly report."),
    ).toBeInTheDocument();
  });
});

describe("RunLogsModal — Debug with OpenHands button", () => {
  const makeRun = (status: AutomationRunStatus): AutomationRun => ({
    id: "run-1",
    status,
    conversation_id: "conv-1",
    bash_command_id: "cmd-1",
    error_detail: status === AutomationRunStatus.FAILED ? "boom" : null,
    started_at: "2026-01-01T10:00:00Z",
    completed_at: "2026-01-01T10:02:00Z",
  });

  it("renders the debug button for a failed run", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
        run={makeRun(AutomationRunStatus.FAILED)}
      />,
    );
    expect(
      screen.getByTestId("debug-automation-button-stub"),
    ).toBeInTheDocument();
  });

  it("does not render the debug button for a successful run", () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult());
    render(
      <RunLogsModal
        isOpen
        conversationId="conv-1"
        bashCommandId="cmd-1"
        onClose={() => {}}
        run={makeRun(AutomationRunStatus.COMPLETED)}
      />,
    );
    expect(
      screen.queryByTestId("debug-automation-button-stub"),
    ).not.toBeInTheDocument();
  });
});

describe("Run log tab CSS variable contract", () => {
  it("keeps the active tab border on the existing host variable after switching streams", async () => {
    useBashCommandLogsMock.mockReturnValue(makeHookResult({ data: [] }));
    render(
      <RunLogsModal
        conversationId="qa-conversation"
        bashCommandId="qa-command"
        isOpen
        onClose={() => {}}
      />,
    );
    const output = screen.getByRole("tab", {
      name: I18nKey.AUTOMATIONS$DETAIL$LOGS_TAB_OUTPUT,
    });
    const error = screen.getByRole("tab", {
      name: I18nKey.AUTOMATIONS$DETAIL$LOGS_TAB_ERROR,
    });
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const borderColor = (element: HTMLElement) => {
      let value: string | undefined;
      const selectors = new Set(
        [...element.classList].map(
          (candidate) => `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`,
        ),
      );
      parse(compiler.build([...element.classList])).walkDecls(
        "border-color",
        (decl) => {
          if (
            decl.parent?.type === "rule" &&
            selectors.has(decl.parent.selector)
          )
            value = decl.value;
        },
      );
      return value;
    };
    expect(borderColor(output)).toBe("var(--oh-primary)");
    fireEvent.click(error);
    expect(borderColor(error)).toBe("var(--oh-primary)");
    expect(output.getAttribute("aria-selected")).not.toBe("true");
  });
});
