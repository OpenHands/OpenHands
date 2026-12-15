import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { I18nKey } from "#/i18n/declaration";
import { AgentState } from "#/types/agent-state";
import { ChatSendControl } from "#/components/features/chat/chat-send-control";
import { QueuedMessages } from "#/components/features/chat/queued-messages";
import { useQueuedMessagesStore } from "#/stores/queued-messages-store";
import {
  submitWithDelivery,
  useMessageDeliveryStore,
} from "#/stores/message-delivery-store";
import { useConversationStore } from "#/stores/conversation-store";
import { queueFromStateUpdate } from "#/utils/queued-messages-update";
import type {
  ConversationStateUpdateEvent,
  QueuedMessage,
} from "#/types/agent-server/core/events/conversation-state-event";

const state = vi.hoisted(() => ({
  queueOn: true,
  agentState: "running" as string,
  agentKind: "openhands" as string,
  removeQueuedMessage: vi.fn(async () => {}),
  sendQueuedMessageNow: vi.fn(async () => {}),
}));

vi.mock("#/hooks/query/use-experimental-features", () => ({
  useIsExperimentalFeatureEnabled: (key: string) =>
    key === "message_queue" && state.queueOn,
}));
vi.mock("#/hooks/use-agent-state", () => ({
  useAgentState: () => ({ curAgentState: state.agentState }),
}));
vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => ({
    data: { id: "conv-1", agent_kind: state.agentKind },
  }),
}));
vi.mock("#/hooks/mutation/conversation-mutation-utils", () => ({
  removeQueuedMessage: state.removeQueuedMessage,
  sendQueuedMessageNow: state.sendQueuedMessageNow,
}));

const CONV = "conv-1";
const queued = (id: string, text: string): QueuedMessage => ({
  id,
  message: { role: "user", content: [{ type: "text", text }] },
  sender: null,
  queued_at: "2026-12-15T15:00:00Z",
});

beforeEach(() => {
  state.queueOn = true;
  state.agentState = AgentState.RUNNING;
  state.agentKind = "openhands";
  state.removeQueuedMessage.mockClear();
  state.sendQueuedMessageNow.mockClear();
  useQueuedMessagesStore.setState({ byConversation: {} });
  useConversationStore.setState({ conversationMode: "code" });
});

describe("queueFromStateUpdate", () => {
  const update = (key: string, value: unknown) =>
    ({
      kind: "ConversationStateUpdateEvent",
      source: "environment",
      key,
      value,
    }) as unknown as ConversationStateUpdateEvent;

  it("reads the queued_messages update and the full state snapshot", () => {
    const queue = [queued("q1", "later")];
    expect(queueFromStateUpdate(update("queued_messages", queue))).toEqual(
      queue,
    );
    expect(
      queueFromStateUpdate(
        update("full_state", {
          execution_status: "running",
          queued_messages: queue,
        }),
      ),
    ).toEqual(queue);
  });

  it("says nothing for other updates or an older server's snapshot", () => {
    expect(
      queueFromStateUpdate(update("execution_status", "running")),
    ).toBeUndefined();
    expect(
      queueFromStateUpdate(
        update("full_state", { execution_status: "running" }),
      ),
    ).toBeUndefined();
  });
});

describe("submitWithDelivery", () => {
  it("sets the delivery only while submitting", () => {
    const seen: Array<string | null> = [];
    submitWithDelivery("queue", () =>
      seen.push(useMessageDeliveryStore.getState().next),
    );
    expect(seen).toEqual(["queue"]);
    expect(useMessageDeliveryStore.getState().next).toBeNull();
  });
});

describe("<ChatSendControl />", () => {
  const renderControl = (handleSubmit = vi.fn()) => {
    render(
      <ChatSendControl
        buttonClassName=""
        handleSubmit={handleSubmit}
        disabled={false}
      />,
    );
    return handleSubmit;
  };

  it("is a plain Send button with the switch off", () => {
    state.queueOn = false;
    renderControl();
    expect(screen.getByTestId("submit-button")).toBeInTheDocument();
    expect(screen.queryByTestId("send-options-button")).toBeNull();
  });

  it("is a plain Send button while the agent is not working", () => {
    state.agentState = AgentState.AWAITING_USER_INPUT;
    renderControl();
    expect(screen.queryByTestId("send-options-button")).toBeNull();
  });

  it("queues or interrupts from the menu while the agent works", async () => {
    const user = userEvent.setup();
    const deliveries: Array<string | null> = [];
    const handleSubmit = renderControl(
      vi.fn(() => deliveries.push(useMessageDeliveryStore.getState().next)),
    );

    await user.click(screen.getByTestId("send-options-button"));
    await user.click(screen.getByTestId("send-when-finished"));
    expect(screen.queryByTestId("send-options-menu")).toBeNull();

    await user.click(screen.getByTestId("send-options-button"));
    await user.click(screen.getByTestId("stop-and-send"));

    await user.click(screen.getByTestId("submit-button"));

    expect(handleSubmit).toHaveBeenCalledTimes(3);
    expect(deliveries).toEqual(["queue", "interrupt", null]);
  });

  it("offers only the queue for an ACP agent, whose Send already interrupts", async () => {
    state.agentKind = "acp";
    const user = userEvent.setup();
    renderControl();
    expect(screen.getByTestId("submit-button")).toHaveAttribute(
      "aria-label",
      I18nKey.CHAT_INTERFACE$ACP_SEND_INTERRUPTS,
    );
    await user.click(screen.getByTestId("send-options-button"));
    expect(screen.getByTestId("send-when-finished")).toBeInTheDocument();
    expect(screen.queryByTestId("stop-and-send")).toBeNull();
  });
});

describe("<QueuedMessages />", () => {
  it("renders nothing with an empty queue", () => {
    render(<QueuedMessages conversationId={CONV} />);
    expect(screen.queryByTestId("queued-messages")).toBeNull();
  });

  it("lists queued messages oldest first and says when they go out", () => {
    useQueuedMessagesStore
      .getState()
      .setQueue(CONV, [queued("q1", "first"), queued("q2", "second")]);
    render(<QueuedMessages conversationId={CONV} />);
    const rows = screen.getAllByTestId("queued-message");
    expect(rows.map((row) => row.textContent)).toEqual(["first", "second"]);
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_TITLE,
    );
  });

  it("explains held messages when the agent stopped before finishing", () => {
    state.agentState = AgentState.PAUSED;
    useQueuedMessagesStore.getState().setQueue(CONV, [queued("q1", "first")]);
    render(<QueuedMessages conversationId={CONV} />);
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_HELD,
    );
  });

  it("removes, sends now, and edits a queued message", async () => {
    const user = userEvent.setup();
    useQueuedMessagesStore
      .getState()
      .setQueue(CONV, [queued("q1", "first"), queued("q2", "second")]);
    render(<QueuedMessages conversationId={CONV} />);

    const [first, second] = screen.getAllByTestId("queued-message");
    await user.click(
      first.querySelector('[data-testid="queued-message-remove"]')!,
    );
    expect(state.removeQueuedMessage).toHaveBeenCalledWith(CONV, "q1");

    await user.click(
      second.querySelector('[data-testid="queued-message-send-now"]')!,
    );
    expect(state.sendQueuedMessageNow).toHaveBeenCalledWith(CONV, "q2");

    await user.click(
      second.querySelector('[data-testid="queued-message-edit"]')!,
    );
    expect(state.removeQueuedMessage).toHaveBeenCalledWith(CONV, "q2");
    expect(useConversationStore.getState().messageToSend?.text).toBe("second");
  });
});
