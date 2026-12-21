import { createRef } from "react";
import { convertImageToBase64 } from "#/utils/convert-image-to-base-64";
import { act, render, renderHook, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { I18nKey } from "#/i18n/declaration";
import { AgentState } from "#/types/agent-state";
import { ChatSendControl } from "#/components/features/chat/chat-send-control";
import { QueuedMessages } from "#/components/features/chat/queued-messages";
import { useSendQueuedMessages } from "#/hooks/chat/use-send-queued-messages";
import {
  submitQueued,
  useMessageDeliveryStore,
} from "#/stores/message-delivery-store";
import { useConversationStore } from "#/stores/conversation-store";
import { useConversationStateStore } from "#/stores/conversation-state-store";
import { useEventStore, type OHEvent } from "#/stores/use-event-store";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { hasOpenQuestion } from "#/utils/decision-closures";
import {
  addQueuedDraft,
  takeQueuedDraft,
  type QueuedDraft,
} from "#/utils/queued-drafts";
import { getConversationState } from "#/utils/conversation-local-storage";

const state = vi.hoisted(() => ({
  queueOn: true,
  agentState: "running" as string,
  agentKind: "openhands" as string,
  historyReady: true,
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
vi.mock("#/contexts/conversation-websocket-context", () => ({
  useConversationWebSocket: () => ({ isHistoryReady: state.historyReady }),
}));

const CONV = "conv-1";
const draft = (
  text: string,
  extra: Partial<Omit<QueuedDraft, "id">> = {},
): Omit<QueuedDraft, "id"> => ({
  text,
  prompt: text,
  imageUrls: [],
  fileUrls: [],
  ...extra,
});
const queuedTexts = () =>
  (getConversationState(CONV).queuedMessages ?? []).map((q) => q.text);

beforeEach(() => {
  localStorage.clear();
  state.queueOn = true;
  state.agentState = AgentState.RUNNING;
  state.agentKind = "openhands";
  state.historyReady = true;
  useConversationStore.setState(useConversationStore.getInitialState());
  useConversationStateStore.setState({ executionStatusByConversation: {} });
  useEventStore.setState({ events: [] });
});

describe("queued drafts in local storage", () => {
  it("keeps them in order and takes the oldest or a named one", () => {
    addQueuedDraft(CONV, draft("first"));
    const second = addQueuedDraft(CONV, draft("second"));
    addQueuedDraft(CONV, draft("third"));

    expect(takeQueuedDraft(CONV, second.id)?.text).toBe("second");
    expect(takeQueuedDraft(CONV)?.text).toBe("first");
    expect(queuedTexts()).toEqual(["third"]);
    expect(takeQueuedDraft(CONV, second.id)).toBeUndefined();
  });

  it("drops stored entries that are not queued messages", () => {
    localStorage.setItem(
      `conversation-state-${CONV}`,
      JSON.stringify({
        queuedMessages: [
          { id: "q1", ...draft("kept") },
          { id: "q2", text: "no prompt" },
          "junk",
        ],
      }),
    );
    expect(queuedTexts()).toEqual(["kept"]);
  });
});

describe("submitQueued", () => {
  it("marks only the submit it wraps", () => {
    const seen: boolean[] = [];
    submitQueued(() => seen.push(useMessageDeliveryStore.getState().queueNext));
    expect(seen).toEqual([true]);
    expect(useMessageDeliveryStore.getState().queueNext).toBe(false);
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

  it("offers Send when it finishes while the agent works", async () => {
    const user = userEvent.setup();
    const queued: boolean[] = [];
    const handleSubmit = renderControl(
      vi.fn(() => queued.push(useMessageDeliveryStore.getState().queueNext)),
    );

    await user.click(screen.getByTestId("send-options-button"));
    expect(screen.queryByTestId("stop-and-send")).toBeNull();
    await user.click(screen.getByTestId("send-when-finished"));
    expect(screen.queryByTestId("send-options-menu")).toBeNull();
    await user.click(screen.getByTestId("submit-button"));

    expect(handleSubmit).toHaveBeenCalledTimes(2);
    expect(queued).toEqual([true, false]);
  });

  it("says that Send interrupts an ACP agent", () => {
    state.agentKind = "acp";
    renderControl();
    expect(screen.getByTestId("submit-button")).toHaveAttribute(
      "aria-label",
      I18nKey.CHAT_INTERFACE$ACP_SEND_INTERRUPTS,
    );
  });
});

function renderQueue(onSendNow = vi.fn(async () => {})) {
  const inputRef = createRef<HTMLDivElement>();
  render(
    <>
      <div contentEditable role="textbox" ref={inputRef} />
      <QueuedMessages
        conversationId={CONV}
        inputRef={inputRef}
        onSendNow={onSendNow}
      />
    </>,
  );
  return { composer: screen.getByRole("textbox"), onSendNow };
}

describe("<QueuedMessages />", () => {
  it("renders nothing with an empty queue", () => {
    renderQueue();
    expect(screen.queryByTestId("queued-messages")).toBeNull();
  });

  it("lists queued messages oldest first and says when they go out", () => {
    addQueuedDraft(CONV, draft("first"));
    addQueuedDraft(CONV, draft("second"));
    renderQueue();
    const rows = screen.getAllByTestId("queued-message");
    expect(rows.map((row) => row.textContent)).toEqual(["first", "second"]);
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_TITLE,
    );
  });

  it("explains held messages when the agent stopped before finishing", () => {
    state.agentState = AgentState.PAUSED;
    addQueuedDraft(CONV, draft("first"));
    renderQueue();
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_HELD,
    );
  });

  it("removes, sends now, and edits a queued message", async () => {
    const user = userEvent.setup();
    addQueuedDraft(CONV, draft("first"));
    const second = addQueuedDraft(CONV, draft("second"));
    addQueuedDraft(CONV, draft("third"));
    const { composer, onSendNow } = renderQueue();

    const rows = () => screen.getAllByTestId("queued-message");
    await user.click(
      rows()[0].querySelector('[data-testid="queued-message-remove"]')!,
    );
    expect(queuedTexts()).toEqual(["second", "third"]);

    await user.click(
      rows()[0].querySelector('[data-testid="queued-message-send-now"]')!,
    );
    expect(onSendNow).toHaveBeenCalledWith(second);
    expect(queuedTexts()).toEqual(["third"]);

    await user.click(screen.getByTestId("queued-message-edit"));
    expect(composer.textContent).toBe("third");
    expect(composer).toHaveFocus();
    expect(queuedTexts()).toEqual([]);
  });

  it("restores exact text and embedded image bytes", async () => {
    const user = userEvent.setup();
    const urls = ["data:image/png;base64,AQID", "data:image/jpeg;base64,BAYI"];
    addQueuedDraft(CONV, draft("  look at these  ", { imageUrls: urls }));
    const { composer } = renderQueue();
    await user.click(screen.getByTestId("queued-message-edit"));
    expect(composer.textContent).toBe("  look at these  ");
    expect(
      await Promise.all(
        useConversationStore.getState().images.map(convertImageToBase64),
      ),
    ).toEqual(urls);
  });

  it.each([
    { fileUrls: ["/workspace/report.txt"] },
    { imageUrls: ["https://example.invalid/image.png"] },
    { imageUrls: ["data:image/png;base64,!"] },
  ])("keeps a message queued if Edit cannot restore it (%o)", async (extra) => {
    const user = userEvent.setup();
    addQueuedDraft(CONV, draft("keep everything", extra));
    const { composer } = renderQueue();
    await user.click(screen.getByTestId("queued-message-edit"));
    expect(composer.textContent).toBe("");
    expect(useConversationStore.getState().images).toHaveLength(0);
    expect(queuedTexts()).toEqual(["keep everything"]);
  });

  it.each(["text", "file", "image", "upload"])(
    "keeps a separate %s draft and the queued item intact",
    async (kind) => {
      const user = userEvent.setup();
      addQueuedDraft(CONV, draft("queued text"));
      const file = new File(["local draft"], "draft.txt", {
        type: "text/plain",
      });
      const image = new File(["fixture"], "draft.png", { type: "image/png" });
      const files = kind === "file" ? [file] : [];
      const images = kind === "image" ? [image] : [];
      const loadingImages = kind === "upload" ? ["pending.png"] : [];
      useConversationStore.setState({ files, images, loadingImages });
      const { composer } = renderQueue();
      const text = kind === "text" ? "independent draft" : "";
      if (text) await user.type(composer, text);
      await user.click(screen.getByTestId("queued-message-edit"));
      expect(composer.textContent).toBe(text);
      expect(useConversationStore.getState()).toMatchObject({
        files,
        images,
        loadingImages,
      });
      expect(queuedTexts()).toEqual(["queued text"]);
    },
  );
});

describe("hasOpenQuestion", () => {
  const question = (isError = false) =>
    ({
      id: "obs",
      kind: "ObservationEvent",
      source: "environment",
      action_id: "act",
      observation: { kind: "AskUserObservation", is_error: isError },
    }) as unknown as OHEvent;
  const userMessage = {
    id: "msg",
    kind: "MessageEvent",
    source: "user",
    llm_message: { role: "user", content: [{ type: "text", text: "hi" }] },
  } as unknown as OHEvent;

  it("is open until the user's own message follows the question", () => {
    expect(hasOpenQuestion([userMessage, question()])).toBe(true);
    expect(hasOpenQuestion([question(), userMessage])).toBe(false);
    expect(hasOpenQuestion([userMessage, question(true)])).toBe(false);
    expect(hasOpenQuestion([])).toBe(false);
  });
});

describe("useSendQueuedMessages", () => {
  const setStatus = (status: ExecutionStatus) =>
    act(() =>
      useConversationStateStore.setState({
        executionStatusByConversation: { [CONV]: status },
      }),
    );
  const mount = () => {
    const deliver = vi.fn(async (_queued: QueuedDraft) => {});
    renderHook(() => useSendQueuedMessages(CONV, deliver));
    const sent = () => deliver.mock.calls.map(([q]) => q.text);
    return { sent };
  };

  it("sends one queued message per finished turn, oldest first", () => {
    addQueuedDraft(CONV, draft("first"));
    addQueuedDraft(CONV, draft("second"));
    setStatus(ExecutionStatus.RUNNING);
    const { sent } = mount();
    expect(sent()).toEqual([]);

    setStatus(ExecutionStatus.FINISHED);
    expect(sent()).toEqual(["first"]);
    expect(queuedTexts()).toEqual(["second"]);

    // Still the old turn's status: the next waits for the run it starts.
    act(() => addQueuedDraft(CONV, draft("third")));
    expect(sent()).toEqual(["first"]);

    setStatus(ExecutionStatus.RUNNING);
    setStatus(ExecutionStatus.FINISHED);
    expect(sent()).toEqual(["first", "second"]);
  });

  it.each([
    ExecutionStatus.PAUSED,
    ExecutionStatus.ERROR,
    ExecutionStatus.WAITING_FOR_CONFIRMATION,
    ExecutionStatus.STUCK,
  ])("holds the queue while the agent is %s", (status) => {
    addQueuedDraft(CONV, draft("later"));
    setStatus(status);
    const { sent } = mount();
    expect(sent()).toEqual([]);
    expect(queuedTexts()).toEqual(["later"]);
  });

  it("holds the queue while a question to the user is open", () => {
    useEventStore.setState({
      events: [
        {
          id: "obs",
          kind: "ObservationEvent",
          source: "environment",
          action_id: "act",
          observation: { kind: "AskUserObservation", is_error: false },
        } as unknown as OHEvent,
      ],
    });
    addQueuedDraft(CONV, draft("later"));
    setStatus(ExecutionStatus.FINISHED);
    const { sent } = mount();
    expect(sent()).toEqual([]);
  });

  it("holds the queue until the history has loaded and in plan mode", () => {
    addQueuedDraft(CONV, draft("later"));
    setStatus(ExecutionStatus.FINISHED);
    state.historyReady = false;
    expect(mount().sent()).toEqual([]);

    state.historyReady = true;
    useConversationStore.setState({ conversationMode: "plan" });
    expect(mount().sent()).toEqual([]);
    expect(queuedTexts()).toEqual(["later"]);
  });
});
