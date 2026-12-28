import { createRef } from "react";
import { convertImageToBase64 } from "#/utils/convert-image-to-base-64";
import { act, render, renderHook, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { I18nKey } from "#/i18n/declaration";
import { AgentState } from "#/types/agent-state";
import { ChatSendControl } from "#/components/features/chat/chat-send-control";
import { QueuedMessages } from "#/components/features/chat/queued-messages";
import {
  useSendQueuedMessages,
  type DeliverQueuedDraft,
} from "#/hooks/chat/use-send-queued-messages";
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
  CLAIM_SETTLE_MS,
  claimExclusively,
  claimQueuedDraft,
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
  it("keeps them in order and takes a named waiting one", () => {
    addQueuedDraft(CONV, draft("first"));
    const second = addQueuedDraft(CONV, draft("second"))!;
    addQueuedDraft(CONV, draft("third"));

    expect(takeQueuedDraft(CONV, second.id)?.text).toBe("second");
    expect(queuedTexts()).toEqual(["first", "third"]);
    expect(takeQueuedDraft(CONV, second.id)).toBeUndefined();
  });

  it("claims the oldest only when nothing is being sent and it has not failed", () => {
    const first = addQueuedDraft(CONV, draft("first"))!;
    addQueuedDraft(CONV, draft("second"));

    const claimed = claimQueuedDraft(CONV, "evt-9");
    expect(claimed).toMatchObject({
      id: first.id,
      sending: { after: "evt-9" },
    });
    expect(claimQueuedDraft(CONV, null)).toBeUndefined();
    // A message being sent cannot be taken out from under its sender.
    expect(takeQueuedDraft(CONV, first.id)).toBeUndefined();
    expect(queuedTexts()).toEqual(["first", "second"]);
  });

  it("gives up a claim another tab overwrote while it settled", async () => {
    addQueuedDraft(CONV, draft("first"));
    const claim = claimExclusively(CONV, () => claimQueuedDraft(CONV, null));
    // Another tab, without Web Locks, wrote its own claim at the same moment.
    const [entry] = getConversationState(CONV).queuedMessages!;
    localStorage.setItem(
      `conversation-state-${CONV}`,
      JSON.stringify({
        queuedMessages: [
          {
            ...entry,
            sending: { at: Date.now(), after: null, by: "other-tab" },
          },
        ],
      }),
    );
    expect(await claim).toBeUndefined();
  });

  it("reports a queued message the browser refused to store", () => {
    const setItem = vi
      .spyOn(Storage.prototype, "setItem")
      .mockImplementation(() => {
        throw new DOMException("full", "QuotaExceededError");
      });
    expect(addQueuedDraft(CONV, draft("too big"))).toBeUndefined();
    setItem.mockRestore();
    expect(queuedTexts()).toEqual([]);
  });

  it("drops stored entries that are not queued messages", () => {
    localStorage.setItem(
      `conversation-state-${CONV}`,
      JSON.stringify({
        queuedMessages: [
          { id: "q1", ...draft("kept") },
          { id: "q2", text: "no prompt" },
          { id: "q3", ...draft("bad mark"), sending: { at: "soon" } },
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

const settleClaim = () =>
  act(async () => {
    await new Promise((resolve) => {
      setTimeout(resolve, CLAIM_SETTLE_MS + 20);
    });
  });

function renderQueue(
  onSendNow = vi.fn<DeliverQueuedDraft>(async () => ({ ok: true })),
) {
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
    const second = addQueuedDraft(CONV, draft("second"))!;
    addQueuedDraft(CONV, draft("third"));
    const { composer, onSendNow } = renderQueue();

    const rows = () => screen.getAllByTestId("queued-message");
    const button = (row: number, id: string) =>
      rows()[row].querySelector(`[data-testid="queued-message-${id}"]`)!;
    await user.click(button(0, "remove"));
    expect(queuedTexts()).toEqual(["second", "third"]);

    await user.click(button(0, "send-now"));
    await settleClaim();
    expect(onSendNow).toHaveBeenCalledWith(
      expect.objectContaining({ id: second.id, text: "second" }),
    );
    // It stays, marked as sending, until the conversation shows it arrived.
    expect(rows()[0]).toHaveAttribute("data-sending", "true");
    expect(button(0, "remove")).toBeDisabled();
    expect(button(0, "edit")).toBeDisabled();

    await user.click(button(1, "edit"));
    expect(composer.textContent).toBe("third");
    expect(composer).toHaveFocus();
    expect(queuedTexts()).toEqual(["second"]);
  });

  it("keeps a message whose send failed and says why", async () => {
    const user = userEvent.setup();
    addQueuedDraft(CONV, draft("first"));
    renderQueue(
      vi.fn<DeliverQueuedDraft>(async () => ({ ok: false, error: "offline" })),
    );
    await user.click(screen.getByTestId("queued-message-send-now"));
    await settleClaim();
    expect(queuedTexts()).toEqual(["first"]);
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_FAILED,
    );
    expect(screen.getByTestId("queued-message-send-now")).toBeEnabled();
  });

  it("offers Send now and Remove for a send it could not confirm", async () => {
    const user = userEvent.setup();
    localStorage.setItem(
      `conversation-state-${CONV}`,
      JSON.stringify({
        queuedMessages: [
          {
            id: "q1",
            ...draft("first"),
            sending: { at: 1, after: null, by: "closed-tab", lost: true },
          },
        ],
      }),
    );
    const { onSendNow } = renderQueue();
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_UNCONFIRMED,
    );
    expect(screen.getByTestId("queued-message")).not.toHaveAttribute(
      "data-sending",
    );
    await user.click(screen.getByTestId("queued-message-send-now"));
    await settleClaim();
    expect(onSendNow).toHaveBeenCalledWith(
      expect.objectContaining({ id: "q1" }),
    );
  });

  it("still lists queued messages with the switch off, and says they wait", () => {
    state.queueOn = false;
    addQueuedDraft(CONV, draft("first"));
    renderQueue();
    expect(screen.getByTestId("queued-messages-status")).toHaveTextContent(
      I18nKey.CHAT_INTERFACE$QUEUED_SWITCH_OFF,
    );
    expect(screen.getByTestId("queued-message-remove")).toBeEnabled();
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

const question = (id = "obs", isError = false) =>
  ({
    id,
    kind: "ObservationEvent",
    source: "environment",
    action_id: "act",
    observation: { kind: "AskUserObservation", is_error: isError },
  }) as unknown as OHEvent;
const userMessage = (
  text: string,
  id = `msg-${text}`,
  extra: Record<string, unknown> = {},
) =>
  ({
    id,
    kind: "MessageEvent",
    source: "user",
    llm_message: { role: "user", content: [{ type: "text", text }] },
    ...extra,
  }) as unknown as OHEvent;
const agentMessage = (id: string) =>
  ({
    id,
    kind: "MessageEvent",
    source: "agent",
    llm_message: { role: "assistant", content: [{ type: "text", text: "ok" }] },
  }) as unknown as OHEvent;

describe("hasOpenQuestion", () => {
  it("is open until the user's own message follows the question", () => {
    expect(hasOpenQuestion([userMessage("hi"), question()])).toBe(true);
    expect(hasOpenQuestion([question(), userMessage("hi")])).toBe(false);
    expect(hasOpenQuestion([userMessage("hi"), question("e", true)])).toBe(
      false,
    );
    expect(hasOpenQuestion([])).toBe(false);
  });

  it("stays open after a relayed message or an undelivered answer", () => {
    const relayed = userMessage("from the coordinator", "relay", {
      sender: "coordinator-1",
    });
    const answer = {
      id: "answer",
      kind: "AskUserAnswerEvent",
      source: "user",
      observation_id: "obs",
    } as unknown as OHEvent;
    expect(hasOpenQuestion([question(), relayed])).toBe(true);
    expect(hasOpenQuestion([question(), answer])).toBe(true);
  });
});

describe("useSendQueuedMessages", () => {
  const setStatus = (status: ExecutionStatus) =>
    act(() =>
      useConversationStateStore.setState({
        executionStatusByConversation: { [CONV]: status },
      }),
    );
  const setEvents = (events: OHEvent[]) =>
    act(() => useEventStore.setState({ events }));
  // Lets a claim settle (CLAIM_SETTLE_MS) and the send that follows run.
  const flush = settleClaim;
  const mount = (
    deliver = vi.fn<DeliverQueuedDraft>(async () => ({ ok: true })),
  ) => {
    renderHook(() => useSendQueuedMessages(CONV, deliver));
    const sent = () => deliver.mock.calls.map(([q]) => q.text);
    return { sent, deliver };
  };

  it("sends one queued message per turn, oldest first", async () => {
    addQueuedDraft(CONV, draft("first"));
    addQueuedDraft(CONV, draft("second"));
    setStatus(ExecutionStatus.RUNNING);
    const { sent } = mount();
    await flush();
    expect(sent()).toEqual([]);

    setStatus(ExecutionStatus.FINISHED);
    await flush();
    expect(sent()).toEqual(["first"]);

    // Sent but not arrived yet: it stays queued and blocks the next one.
    act(() => {
      addQueuedDraft(CONV, draft("third"));
    });
    await flush();
    expect(sent()).toEqual(["first"]);
    expect(queuedTexts()).toEqual(["first", "second", "third"]);

    // Arrived and taken up by the agent (the socket reports the run before
    // the agent's events): it leaves the queue.
    setEvents([userMessage("first")]);
    await flush();
    expect(queuedTexts()).toEqual(["first", "second", "third"]);
    setStatus(ExecutionStatus.RUNNING);
    setEvents([userMessage("first"), agentMessage("a1")]);
    await flush();
    expect(queuedTexts()).toEqual(["second", "third"]);
    expect(sent()).toEqual(["first"]);

    setStatus(ExecutionStatus.FINISHED);
    await flush();
    expect(sent()).toEqual(["first", "second"]);
  });

  it("sends each message once with two tabs open", async () => {
    addQueuedDraft(CONV, draft("first"));
    addQueuedDraft(CONV, draft("second"));
    setStatus(ExecutionStatus.FINISHED);
    const one = mount();
    const two = mount();
    await flush();
    expect([...one.sent(), ...two.sent()]).toEqual(["first"]);
  });

  it("holds, never re-sends, a message whose arrival was not confirmed in time", async () => {
    const stale = Date.now() - 31_000;
    localStorage.setItem(
      `conversation-state-${CONV}`,
      JSON.stringify({
        queuedMessages: [
          {
            id: "q1",
            ...draft("first"),
            sending: { at: stale, after: "a0", by: "closed-tab" },
          },
          { id: "q2", ...draft("second") },
        ],
      }),
    );
    useEventStore.setState({ events: [agentMessage("a0")] });
    setStatus(ExecutionStatus.FINISHED);
    const { sent } = mount();
    await flush();
    expect(sent()).toEqual([]);
    expect(
      getConversationState(CONV).queuedMessages?.[0].sending,
    ).toMatchObject({ lost: true });

    // The late original arrives after all: it settles, and the next one goes.
    setEvents([agentMessage("a0"), userMessage("first"), agentMessage("a1")]);
    await flush();
    await flush();
    expect(queuedTexts()).toEqual(["second"]);
    expect(sent()).toEqual(["second"]);
  });

  it("does not send again a message that arrived before a reload", async () => {
    localStorage.setItem(
      `conversation-state-${CONV}`,
      JSON.stringify({
        queuedMessages: [
          {
            id: "q1",
            ...draft("first"),
            sending: { at: Date.now() - 31_000, after: "a0" },
          },
          { id: "q2", ...draft("second") },
        ],
      }),
    );
    useEventStore.setState({
      events: [agentMessage("a0"), userMessage("first"), agentMessage("a1")],
    });
    setStatus(ExecutionStatus.FINISHED);
    const { sent } = mount();
    await flush();
    await flush();
    expect(sent()).toEqual(["second"]);
  });

  it("keeps a message whose send failed until Send now", async () => {
    addQueuedDraft(CONV, draft("first"));
    setStatus(ExecutionStatus.FINISHED);
    const { sent } = mount(
      vi.fn<DeliverQueuedDraft>(async () => ({ ok: false, error: "offline" })),
    );
    await flush();
    await flush();
    expect(sent()).toEqual(["first"]);
    expect(getConversationState(CONV).queuedMessages?.[0]).toMatchObject({
      text: "first",
      failed: "offline",
    });
    setStatus(ExecutionStatus.RUNNING);
    setStatus(ExecutionStatus.FINISHED);
    await flush();
    expect(sent()).toEqual(["first"]);
  });

  it.each([
    ExecutionStatus.PAUSED,
    ExecutionStatus.ERROR,
    ExecutionStatus.WAITING_FOR_CONFIRMATION,
    ExecutionStatus.STUCK,
  ])("holds the queue while the agent is %s", async (status) => {
    addQueuedDraft(CONV, draft("later"));
    setStatus(status);
    const { sent } = mount();
    await flush();
    expect(sent()).toEqual([]);
    expect(queuedTexts()).toEqual(["later"]);
  });

  it("holds the queue while the switch is off", async () => {
    state.queueOn = false;
    addQueuedDraft(CONV, draft("later"));
    setStatus(ExecutionStatus.FINISHED);
    const { sent } = mount();
    await flush();
    expect(sent()).toEqual([]);
  });

  it("holds the queue while a question to the user is open", async () => {
    useEventStore.setState({ events: [question()] });
    addQueuedDraft(CONV, draft("later"));
    setStatus(ExecutionStatus.FINISHED);
    const { sent } = mount();
    await flush();
    expect(sent()).toEqual([]);
  });

  it("holds the queue until the history has loaded and in plan mode", async () => {
    addQueuedDraft(CONV, draft("later"));
    setStatus(ExecutionStatus.FINISHED);
    state.historyReady = false;
    const first = mount();
    await flush();
    expect(first.sent()).toEqual([]);

    state.historyReady = true;
    useConversationStore.setState({ conversationMode: "plan" });
    const second = mount();
    await flush();
    expect(second.sent()).toEqual([]);
    expect(queuedTexts()).toEqual(["later"]);
  });
});
