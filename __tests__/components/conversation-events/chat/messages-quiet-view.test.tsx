import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, screen } from "@testing-library/react";
import { Messages } from "#/components/conversation-events/chat/messages";
import { writeQuietView } from "#/components/conversation-events/chat/quiet-view-setting";
import { AgentState } from "#/types/agent-state";
import {
  ActionEvent,
  MessageEvent,
  ObservationEvent,
  OpenHandsEvent,
  SecurityRisk,
} from "#/types/agent-server/core";
import { ExecuteBashAction } from "#/types/agent-server/core/base/action";
import { ExecuteBashObservation } from "#/types/agent-server/core/base/observation";
import { createUserMessageEvent, renderWithProviders } from "test-utils";

vi.mock("#/hooks/query/use-config", () => ({
  useConfig: () => ({ data: {} }),
}));

vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({
    data: { id: "conversation-1", conversation_url: "", session_api_key: null },
  }),
}));

const agent = vi.hoisted(() => ({ state: "awaiting_user_input" }));

vi.mock("#/hooks/use-agent-state", () => ({
  useAgentState: () => ({ curAgentState: agent.state }),
  usePlanningAgentState: () => ({ isPlanningAgentRunning: false }),
}));

const at = (minute: number) =>
  new Date(Date.UTC(2026, 11, 14, 12, minute)).toISOString();

const userMessage = (id: string, minute: number): MessageEvent => ({
  ...createUserMessageEvent(id),
  timestamp: at(minute),
});

const agentMessage = (
  id: string,
  text: string,
  minute: number,
): MessageEvent => ({
  id,
  timestamp: at(minute),
  source: "agent",
  llm_message: {
    role: "assistant",
    content: [{ type: "text", text }],
    reasoning_content: `Reasoning before ${id}`,
  },
  activated_skills: [],
  extended_content: [],
});

const step = (
  id: string,
  command: string,
  minute: number,
): [
  ActionEvent<ExecuteBashAction>,
  ObservationEvent<ExecuteBashObservation>,
] => {
  const action: ActionEvent<ExecuteBashAction> = {
    id,
    timestamp: at(minute),
    source: "agent",
    thought: [],
    thinking_blocks: [],
    action: {
      kind: "ExecuteBashAction",
      command,
      is_input: false,
      timeout: null,
      reset: false,
    },
    tool_name: "execute_bash",
    tool_call_id: `call_${id}`,
    tool_call: {
      id: `call_${id}`,
      type: "function",
      function: { name: "execute_bash", arguments: "{}" },
    },
    llm_response_id: `response_${id}`,
    security_risk: SecurityRisk.LOW,
  };
  return [
    action,
    {
      id: `obs_${id}`,
      timestamp: at(minute),
      source: "environment",
      tool_name: "execute_bash",
      tool_call_id: `call_${id}`,
      action_id: id,
      observation: {
        kind: "ExecuteBashObservation",
        content: [{ type: "text", text: `output of ${command}` }],
        command,
        exit_code: 0,
        error: false,
        timeout: false,
        metadata: {} as never,
      },
    },
  ];
};

// One finished turn: the question, two steps and a progress note, the answer.
const [a1, o1] = step("a1", "ls", 1);
const [a2, o2] = step("a2", "pwd", 9);
const finishedTurn = {
  ui: [
    userMessage("u1", 0),
    o1,
    agentMessage("m1", "Looking around first.", 5),
    o2,
    agentMessage("m2", "Here is the answer.", 14),
  ],
  all: [] as OpenHandsEvent[],
};
finishedTurn.all = [
  userMessage("u1", 0),
  a1,
  o1,
  agentMessage("m1", "Looking around first.", 5),
  a2,
  o2,
  agentMessage("m2", "Here is the answer.", 14),
];

const renderChat = (ui: OpenHandsEvent[], all: OpenHandsEvent[]) =>
  renderWithProviders(<Messages messages={ui} allEvents={all} />);

const stepsShown = () => screen.queryAllByTestId("event-group").length > 0;

describe("Messages: quiet view", () => {
  beforeEach(() => {
    agent.state = AgentState.AWAITING_USER_INPUT;
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it("shows every step while the setting is off", () => {
    renderChat(finishedTurn.ui, finishedTurn.all);

    expect(stepsShown()).toBe(true);
    expect(document.body.textContent).toContain("Looking around first.");
  });

  it("shows only the question and the answer of a finished turn", () => {
    writeQuietView(true);
    renderChat(finishedTurn.ui, finishedTurn.all);

    expect(stepsShown()).toBe(false);
    expect(document.body.textContent).not.toContain("Looking around first.");
    expect(document.body.textContent).toContain("User message");
    expect(document.body.textContent).toContain("Here is the answer.");
    expect(document.body.textContent).not.toContain("THINKING$TITLE");
  });

  it("shows the steps while the agent works, then hides them", () => {
    writeQuietView(true);
    agent.state = AgentState.RUNNING;
    const { rerender } = renderChat(
      finishedTurn.ui.slice(0, 4),
      finishedTurn.all.slice(0, 6),
    );

    expect(stepsShown()).toBe(true);
    expect(document.body.textContent).toContain("Looking around first.");

    agent.state = AgentState.AWAITING_USER_INPUT;
    rerender(
      <Messages messages={finishedTurn.ui} allEvents={finishedTurn.all} />,
    );

    expect(stepsShown()).toBe(false);
  });

  it("keeps the whole turn while a step waits for approval after a progress note", () => {
    agent.state = AgentState.AWAITING_USER_CONFIRMATION;
    // The second step is still an action: the user has not approved it yet.
    const ui = [...finishedTurn.ui.slice(0, 3), a2];
    const all = finishedTurn.all.slice(0, 5);
    const full = renderChat(ui, all);
    const fullText = document.body.textContent;
    full.unmount();

    writeQuietView(true);
    renderChat(ui, all);

    expect(fullText).toContain("Looking around first.");
    expect(document.body.textContent).toBe(fullText);
  });

  it("keeps the whole turn while waiting for approval of a step that has no chat row", () => {
    agent.state = AgentState.AWAITING_USER_CONFIRMATION;
    // A planning-file edit waiting for approval is shown outside the chat, so
    // the progress note is the last chat row.
    const ui = finishedTurn.ui.slice(0, 3);
    const all = finishedTurn.all.slice(0, 4);
    const full = renderChat(ui, all);
    const fullText = document.body.textContent;
    full.unmount();

    writeQuietView(true);
    renderChat(ui, all);

    expect(screen.getAllByTestId("event-group").length).toBeGreaterThan(0);
    expect(document.body.textContent).toBe(fullText);
  });

  it("follows the setting when it changes", () => {
    renderChat(finishedTurn.ui, finishedTurn.all);
    expect(stepsShown()).toBe(true);

    act(() => writeQuietView(true));

    expect(stepsShown()).toBe(false);
  });
});
