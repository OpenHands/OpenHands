import { createRef } from "react";
import { convertImageToBase64 } from "#/utils/convert-image-to-base-64";
import { act, render, screen } from "@testing-library/react";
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
  useConversationStore.setState(useConversationStore.getInitialState());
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

function renderQueue() {
  const inputRef = createRef<HTMLDivElement>();
  render(
    <>
      <div contentEditable role="textbox" ref={inputRef} />
      <QueuedMessages conversationId={CONV} inputRef={inputRef} />
    </>,
  );
  return screen.getByRole("textbox");
}

describe("<QueuedMessages />", () => {
  it("renders nothing with an empty queue", () => {
    renderQueue();
    expect(screen.queryByTestId("queued-messages")).toBeNull();
  });

  it("lists queued messages oldest first and says when they go out", () => {
    useQueuedMessagesStore
      .getState()
      .setQueue(CONV, [queued("q1", "first"), queued("q2", "second")]);
    renderQueue();
    const rows = screen.getAllByTestId("queued-message");
    expect(rows.map((row) => row.textContent)).toEqual(["first", "second"]);
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_TITLE,
    );
  });

  it("explains held messages when the agent stopped before finishing", () => {
    state.agentState = AgentState.PAUSED;
    useQueuedMessagesStore.getState().setQueue(CONV, [queued("q1", "first")]);
    renderQueue();
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_HELD,
    );
  });

  it("removes, sends now, and edits a queued message", async () => {
    const user = userEvent.setup();
    useQueuedMessagesStore
      .getState()
      .setQueue(CONV, [queued("q1", "first"), queued("q2", "second")]);
    renderQueue();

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
    expect(screen.getByRole("textbox").textContent).toBe("second");
  });
  it.each(["text", "file", "image", "upload", "text with attachment"])(
    "keeps a separate %s draft and the queued item intact",
    async (kind) => {
      const user = userEvent.setup();
      const item = queued("q1", "queued text");
      useQueuedMessagesStore.getState().setQueue(CONV, [item]);
      const file = new File(["local draft"], "draft.txt", {
        type: "text/plain",
      });
      const image = new File(["fixture"], "draft.png", { type: "image/png" });
      const files =
        kind.includes("attachment") || kind === "file" ? [file] : [];
      const images = kind === "image" ? [image] : [];
      const loadingImages = kind === "upload" ? ["pending.png"] : [];
      useConversationStore.setState({ files, images, loadingImages });
      const composer = renderQueue();
      const text = kind.startsWith("text") ? "independent draft" : "";
      if (text) await user.type(composer, text);
      await user.click(screen.getByTestId("queued-message-edit"));
      expect(composer.textContent).toBe(text);
      expect(useConversationStore.getState()).toMatchObject({
        files,
        images,
        loadingImages,
      });
      expect(state.removeQueuedMessage).not.toHaveBeenCalled();
      expect(screen.getByTestId("queued-message")).toHaveTextContent(
        "queued text",
      );
    },
  );

  it("restores exact text, uploaded file paths and embedded image bytes", async () => {
    const user = userEvent.setup();
    const text = "  review this\n\nFiles uploaded: /workspace/report.txt  ";
    const item = queued("q1", text);
    // The server serializes empty thinking blocks even for ordinary user input.
    item.message.thinking_blocks = [];
    item.message.tool_calls = null;
    const urls = ["data:image/png;base64,AQID", "data:image/jpeg;base64,BAYI"];
    item.message.content.push({ type: "image", image_urls: urls });
    useQueuedMessagesStore.getState().setQueue(CONV, [item]);
    const composer = renderQueue();
    await user.click(screen.getByTestId("queued-message-edit"));
    expect(composer.textContent).toBe(text);
    expect(composer).toHaveFocus();
    expect(
      await Promise.all(
        useConversationStore.getState().images.map(convertImageToBase64),
      ),
    ).toEqual(urls);
    expect(state.removeQueuedMessage).toHaveBeenCalledWith(CONV, "q1");
  });

  it.each([
    { type: "image", image_urls: ["https://example.invalid/image.png"] },
    { type: "image", image_urls: ["data:image/png;base64,!"] },
    { type: "audio" },
  ])(
    "keeps the whole item queued if any part cannot be restored",
    async (part) => {
      const user = userEvent.setup();
      const item = queued("q1", "keep everything");
      item.message.content.push(
        { type: "image", image_urls: ["data:image/png;base64,AQID"] },
        part,
      );
      useQueuedMessagesStore.getState().setQueue(CONV, [item]);
      const composer = renderQueue();
      await user.click(screen.getByTestId("queued-message-edit"));
      expect(composer.textContent).toBe("");
      expect(useConversationStore.getState().images).toHaveLength(0);
      expect(state.removeQueuedMessage).not.toHaveBeenCalled();
    },
  );

  it("does not overwrite newer typing when removal finishes", async () => {
    const user = userEvent.setup();
    let finish!: () => void;
    state.removeQueuedMessage.mockImplementationOnce(
      () =>
        new Promise<void>((resolve) => {
          finish = resolve;
        }),
    );
    useQueuedMessagesStore
      .getState()
      .setQueue(CONV, [queued("q1", "queued text")]);
    const composer = renderQueue();
    await user.click(screen.getByTestId("queued-message-edit"));
    expect(composer.textContent).toBe("queued text");
    await user.clear(composer);
    await user.type(composer, "new draft");
    await act(async () => finish());
    expect(composer.textContent).toBe("new draft");
  });
});
