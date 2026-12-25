import { beforeEach, afterEach, expect, it, vi } from "vitest";
import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import { ConversationClient } from "@openhands/typescript-client/clients";
import {
  HttpError,
  type UserInputAnswer,
  type UserInputAnswerEvent,
} from "@openhands/typescript-client";
import { Messages } from "#/components/conversation-events/chat/messages";
import { shouldRenderEvent } from "#/components/conversation-events/chat/event-content-helpers/should-render-event";
import { useEventStore } from "#/stores/use-event-store";
import { ASK_USER_ANSWER_PREFIX } from "#/utils/decision-closures";
import { experimentalFeaturesService } from "#/api/experimental-features-service/experimental-features-service.api";
import {
  SecurityRisk,
  type ActionEvent,
  type ObservationEvent,
  type MessageEvent,
} from "#/types/agent-server/core";
import type { AskUserAction } from "#/types/agent-server/core/base/action";
import type { AskUserObservation } from "#/types/agent-server/core/base/observation";

const question: ActionEvent<AskUserAction> = {
  id: "question-1",
  timestamp: "2026-11-15T12:00:00Z",
  source: "agent",
  thought: [],
  thinking_blocks: [],
  tool_name: "ask_user",
  tool_call_id: "call-1",
  tool_call: {
    id: "call-1",
    type: "function",
    function: { name: "ask_user", arguments: "{}" },
  },
  llm_response_id: "response-1",
  security_risk: SecurityRisk.UNKNOWN,
  action: {
    kind: "AskUserAction",
    question: "Choose where to store the data?",
    options: [
      { label: "SQLite", consequence: "Keep data on this device." },
      { label: "PostgreSQL", consequence: "Share data across servers." },
    ],
    recommended: 1,
  },
};
const result: ObservationEvent<AskUserObservation> = {
  id: "result-1",
  timestamp: "2026-11-15T12:00:01Z",
  source: "environment",
  tool_name: "ask_user",
  tool_call_id: "call-1",
  action_id: question.id,
  observation: {
    kind: "AskUserObservation",
    content: [{ type: "text", text: "The question is shown." }],
    is_error: false,
  },
};
const reply = (sender?: string): MessageEvent => ({
  id: "reply-1",
  timestamp: "2026-11-15T12:00:03Z",
  source: "user",
  sender,
  llm_message: {
    role: "user",
    content: [{ type: "text", text: "Use a file instead" }],
  },
  activated_skills: [],
  extended_content: [],
});
const delivery = (id: string, label: string): MessageEvent => ({
  ...reply(),
  id,
  llm_message: {
    role: "user",
    content: [
      {
        type: "text",
        text: `[Answer to your question: "${question.action.question}"]\n${label}`,
      },
    ],
  },
});
const answered = (
  id: string,
  timestamp: string,
  answer: UserInputAnswer,
): UserInputAnswerEvent => ({
  id,
  timestamp,
  kind: "UserInputAnswerEvent",
  source: "user",
  request_id: question.id,
  answer,
});
const picked = (choice: string, words?: string): UserInputAnswer => ({
  action: "accept",
  content: words ? { choice, words } : { choice },
});
function Transcript({ readOnly = false }: { readOnly?: boolean }) {
  const events = useEventStore((s) => s.events);
  const messages = useEventStore((s) => s.uiEvents);
  return (
    <Messages
      messages={messages.filter(shouldRenderEvent)}
      allEvents={events}
      readOnly={readOnly}
    />
  );
}
beforeEach(() => {
  useEventStore.getState().clearEventsForConversation("test-conversation-id");
  useEventStore.getState().addEvents([question, result]);
  vi.spyOn(
    experimentalFeaturesService,
    "listExperimentalFeatures",
  ).mockResolvedValue([
    {
      key: "ask_user",
      label: "Decision cards",
      description: "",
      enabled: true,
    },
  ]);
});
afterEach(() => vi.restoreAllMocks());

it("hydrates a card answered on an older server (AskUserAnswerEvent) without repeating the machine answer", async () => {
  const machineText =
    '[Answer to your question: "Choose where to store the data?"]\nPostgreSQL\nUse the EU region';
  useEventStore.getState().addEvents([
    {
      id: "answer-1",
      timestamp: "2026-11-15T12:00:02Z",
      kind: "AskUserAnswerEvent",
      source: "user",
      ask_id: question.id,
      option_index: 1,
      option_label: "PostgreSQL",
      text: "Use the EU region",
    },
    {
      ...reply(),
      llm_message: {
        role: "user",
        content: [{ type: "text", text: machineText }],
      },
    } satisfies MessageEvent,
    {
      ...reply(),
      id: "ordinary-chat",
      llm_message: {
        role: "user",
        content: [{ type: "text", text: "Keep the backups too." }],
      },
    } satisfies MessageEvent,
  ]);
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  expect(within(card).getByText("Use the EU region")).toBeVisible();
  expect(
    within(card).getByRole("img", { name: "ASK_USER$ANSWERED" }).parentElement,
  ).toHaveTextContent("PostgreSQL");
  expect(within(card).getByRole("status")).toHaveTextContent(
    "ASK_USER$ANSWERED",
  );
  expect(
    screen.queryByText(/\[Answer to your question:/),
  ).not.toBeInTheDocument();
  expect(screen.getByText("Keep the backups too.")).toBeVisible();
});

it("keeps an undelivered answer retryable after hydration and settles on the delivered retry", async () => {
  useEventStore
    .getState()
    .addEvent(
      answered(
        "orphan-answer",
        "2026-11-15T12:00:02Z",
        picked("SQLite", "Lost before delivery"),
      ),
    );
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  await waitFor(() =>
    expect(
      within(card).getByRole("button", { name: /PostgreSQL/ }),
    ).toBeEnabled(),
  );
  act(() => {
    useEventStore.getState().addEvents([
      answered(
        "delivered-answer",
        "2026-11-15T12:00:03Z",
        picked("PostgreSQL", "Now delivered"),
      ),
      {
        ...delivery("delivery-1", "PostgreSQL"),
        timestamp: "2026-11-15T12:00:04Z",
      },
    ]);
  });
  expect(await within(card).findByText("Now delivered")).toBeVisible();
  expect(
    within(card).getByRole("img", { name: "ASK_USER$ANSWERED" }).parentElement,
  ).toHaveTextContent("PostgreSQL");
  expect(
    within(card).queryByText("Lost before delivery"),
  ).not.toBeInTheDocument();
});

it("does not offer to resend an answer already saved when run capacity is full", async () => {
  vi.spyOn(ConversationClient.prototype, "answerUserInput").mockRejectedValue(
    new HttpError(429, "Too Many Requests"),
  );
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  await userEvent.click(
    await within(card).findByRole("button", { name: /SQLite/ }),
  );
  expect(await within(card).findByRole("alert")).toHaveTextContent(
    "ASK_USER$SAVED_NOT_RUNNING",
  );
  expect(within(card).queryByRole("button")).not.toBeInTheDocument();
  act(() => useEventStore.getState().addEvent(reply()));
  expect(within(card).getByRole("alert")).toHaveTextContent(
    "ASK_USER$SAVED_NOT_RUNNING",
  );
});

it.each<AskUserAction["kind"]>([
  "AskUserAction",
  "AskUserForConversationAction",
])(
  "renders %s outside collapsed activity and submits an answer once",
  async (kind) => {
    useEventStore.getState().clearEventsForConversation("test-conversation-id");
    useEventStore.getState().addEvents([
      {
        ...question,
        action: {
          ...question.action,
          kind,
          ...(kind === "AskUserForConversationAction"
            ? { for_conversation: "worker-conversation-id" }
            : {}),
        },
      },
      result,
    ]);
    let finish!: (
      value: Awaited<ReturnType<ConversationClient["answerUserInput"]>>,
    ) => void;
    const answer = vi
      .spyOn(ConversationClient.prototype, "answerUserInput")
      .mockImplementation(
        () =>
          new Promise((resolve) => {
            finish = resolve;
          }),
      );
    renderWithProviders(<Transcript />);
    const card = await screen.findByRole("region", {
      name: question.action.question,
    });
    const user = userEvent.setup();
    const option = await within(card).findByRole("button", {
      name: /PostgreSQL/,
    });
    await user.type(within(card).getByRole("textbox"), "Use the EU region");
    await user.dblClick(option);
    expect(answer).toHaveBeenCalledOnce();
    expect(answer).toHaveBeenCalledWith(
      "test-conversation-id",
      question.id,
      picked("PostgreSQL", "Use the EU region"),
    );
    expect(option).toBeDisabled();
    await act(async () =>
      finish(
        answered(
          "answer-1",
          "2026-11-15T12:00:02Z",
          picked("PostgreSQL", "Use the EU region"),
        ),
      ),
    );
    expect(await within(card).findByText("ASK_USER$ANSWERED")).toBeVisible();
    expect(within(card).queryByRole("button")).not.toBeInTheDocument();
  },
);

it("allows words alone, preserves them after a failed request, and permits retry", async () => {
  const answer = vi
    .spyOn(ConversationClient.prototype, "answerUserInput")
    .mockRejectedValue(new Error("offline"));
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  const user = userEvent.setup();
  const send = await within(card).findByRole("button", {
    name: "ASK_USER$SEND",
  });
  expect(send).toBeDisabled();
  await user.type(within(card).getByRole("textbox"), "Neither, use JSON");
  await user.click(send);
  expect(await within(card).findByRole("alert")).toHaveTextContent(
    "ASK_USER$SEND_FAILED",
  );
  expect(within(card).getByRole("textbox")).toHaveValue("Neither, use JSON");
  expect(answer).toHaveBeenCalledWith("test-conversation-id", question.id, {
    action: "accept",
    content: { words: "Neither, use JSON" },
  });
  expect(send).toBeEnabled();
  act(() => useEventStore.getState().addEvent(reply()));
  expect(
    await within(card).findByText("ASK_USER$ANSWERED_IN_CHAT"),
  ).toBeVisible();
  expect(within(card).queryByRole("alert")).not.toBeInTheDocument();
});

it("ignores relayed messages but settles on the person's chat reply, including history hydration", async () => {
  useEventStore.getState().addEvent(reply("another-conversation"));
  const { unmount } = renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  await waitFor(() =>
    expect(within(card).getByRole("button", { name: /SQLite/ })).toBeEnabled(),
  );
  act(() =>
    useEventStore.getState().addEvent({ ...reply(), id: "person-reply" }),
  );
  expect(
    await within(card).findByText("ASK_USER$ANSWERED_IN_CHAT"),
  ).toBeVisible();
  expect(within(card).queryByRole("button")).not.toBeInTheDocument();
  unmount();
  renderWithProviders(<Transcript />);
  expect(await screen.findByText("ASK_USER$ANSWERED_IN_CHAT")).toBeVisible();
});

it("keeps existing decisions readable with the feature off", async () => {
  vi.mocked(
    experimentalFeaturesService.listExperimentalFeatures,
  ).mockResolvedValue([]);
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  expect(await within(card).findByText("ASK_USER$DISABLED")).toBeVisible();
  expect(within(card).getByText("Share data across servers.")).toBeVisible();
  expect(within(card).getByText("Keep data on this device.")).toBeVisible();
  expect(
    within(card).getByText("ASK_USER$RECOMMENDED").parentElement,
  ).toHaveTextContent("PostgreSQL");
  expect(within(card).queryByRole("button")).not.toBeInTheDocument();
});

it("keeps the first closure for each decision and ignores planner replies in the main conversation", async () => {
  useEventStore.getState().addEvents([
    {
      ...question,
      id: "question-2",
      tool_call_id: "call-2",
      tool_call: { ...question.tool_call, id: "call-2" },
      action: { ...question.action, question: "Choose the backup location?" },
    },
    {
      ...result,
      id: "result-2",
      action_id: "question-2",
      tool_call_id: "call-2",
    },
    { ...reply(), isFromPlanningAgent: true },
  ]);
  renderWithProviders(<Transcript />);
  const earlierCard = await screen.findByRole("region", {
    name: question.action.question,
  });
  const currentCard = await screen.findByRole("region", {
    name: "Choose the backup location?",
  });
  expect(within(earlierCard).getByText("ASK_USER$SUPERSEDED")).toBeVisible();
  await waitFor(() =>
    expect(
      within(currentCard).getByRole("button", { name: /SQLite/ }),
    ).toBeEnabled(),
  );
  act(() =>
    useEventStore.getState().addEvent({ ...reply(), id: "main-reply" }),
  );
  expect(
    await within(currentCard).findByText("ASK_USER$ANSWERED_IN_CHAT"),
  ).toBeVisible();
  expect(within(earlierCard).getByText("ASK_USER$SUPERSEDED")).toBeVisible();
});

it("never sends a planner answer to the main conversation with the feature enabled", async () => {
  const answer = vi.spyOn(ConversationClient.prototype, "answerUserInput");
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  await waitFor(() =>
    expect(within(card).getByRole("button", { name: /SQLite/ })).toBeEnabled(),
  );
  act(() => {
    useEventStore.getState().clearEventsForConversation("test-conversation-id");
    useEventStore.getState().addEvents([
      { ...question, isFromPlanningAgent: true },
      { ...result, isFromPlanningAgent: true },
    ]);
  });
  const plannerCard = await screen.findByRole("region", {
    name: question.action.question,
  });
  expect(within(plannerCard).getByText("ASK_USER$PLANNER")).toBeVisible();
  expect(within(plannerCard).queryByRole("button")).not.toBeInTheDocument();
  expect(answer).not.toHaveBeenCalled();
});

it("preserves the agent's narration and reasoning after the question result replaces its action", async () => {
  useEventStore.getState().clearEventsForConversation("test-conversation-id");
  useEventStore.getState().addEvents([
    {
      ...question,
      thought: [{ type: "text", text: "The storage choice affects sharing." }],
      reasoning_content: "Consider whether several servers need access.",
    } satisfies ActionEvent<AskUserAction>,
    result,
  ]);
  renderWithProviders(<Transcript />);
  expect(
    await screen.findByText("The storage choice affects sharing."),
  ).toBeVisible();
  await userEvent.click(screen.getByRole("button", { expanded: false }));
  expect(
    await screen.findByText("Consider whether several servers need access."),
  ).toBeVisible();
  expect(
    screen.getByRole("region", { name: question.action.question }),
  ).toBeVisible();
});

it("reads an ordinary reply after an undelivered answer as an answer in the chat", async () => {
  useEventStore
    .getState()
    .addEvents([
      answered(
        "orphan-answer",
        "2026-11-15T12:00:02Z",
        picked("SQLite", "Lost before delivery"),
      ),
      reply(),
    ]);
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  expect(
    await within(card).findByText("ASK_USER$ANSWERED_IN_CHAT"),
  ).toBeVisible();
  expect(
    within(card).queryByRole("img", { name: "ASK_USER$ANSWERED" }),
  ).not.toBeInTheDocument();
  expect(
    within(card).queryByText("Lost before delivery"),
  ).not.toBeInTheDocument();
  expect(screen.getByText("Use a file instead")).toBeVisible();
});

it("takes no answer in a read-only view", async () => {
  const answer = vi.spyOn(ConversationClient.prototype, "answerUserInput");
  renderWithProviders(<Transcript readOnly />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  expect(await within(card).findByText("ASK_USER$WAITING")).toBeVisible();
  expect(within(card).queryByRole("button")).not.toBeInTheDocument();
  expect(within(card).queryByRole("textbox")).not.toBeInTheDocument();
  expect(answer).not.toHaveBeenCalled();
});

it("shows the agent's reaction on the hidden answer message on the card", async () => {
  useEventStore.getState().addEvents([
    answered("answer-1", "2026-11-15T12:00:02Z", picked("PostgreSQL")),
    delivery("delivery-1", "PostgreSQL"),
    {
      id: "reaction-1",
      timestamp: "2026-11-15T12:00:05Z",
      kind: "ReactionEvent",
      source: "agent",
      target_event_id: "delivery-1",
      emoji: "eyes",
      removed: false,
    },
  ]);
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  expect(await within(card).findByText("👀")).toBeVisible();
  expect(
    screen.queryByText(/\[Answer to your question:/),
  ).not.toBeInTheDocument();
});

it("hides the answer message by the SDK's ANSWER_HEADER_PREFIX", () => {
  // Must match ANSWER_HEADER_PREFIX in openhands/sdk/event/user_input.py.
  expect(ASK_USER_ANSWER_PREFIX).toBe("[Answer to your question");
  expect(shouldRenderEvent(delivery("delivery-1", "SQLite"))).toBe(false);
  expect(shouldRenderEvent(reply())).toBe(true);
});

it("hydrates a card answered with the input request schema", async () => {
  useEventStore
    .getState()
    .addEvents([
      answered(
        "answer-1",
        "2026-11-15T12:00:02Z",
        picked("PostgreSQL", "Use the EU region"),
      ),
      delivery("delivery-1", "PostgreSQL"),
    ]);
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  expect(await within(card).findByText("Use the EU region")).toBeVisible();
  expect(
    within(card).getByRole("img", { name: "ASK_USER$ANSWERED" }).parentElement,
  ).toHaveTextContent("PostgreSQL");
});

it("skips the question: declines, and shows it as skipped", async () => {
  let finish!: (value: UserInputAnswerEvent) => void;
  const answer = vi
    .spyOn(ConversationClient.prototype, "answerUserInput")
    .mockImplementation(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );
  renderWithProviders(<Transcript />);
  const card = await screen.findByRole("region", {
    name: question.action.question,
  });
  const user = userEvent.setup();
  await user.type(
    await within(card).findByRole("textbox"),
    "not sent with a skip",
  );
  await user.click(within(card).getByTestId("decision-card-skip"));
  expect(answer).toHaveBeenCalledOnce();
  expect(answer).toHaveBeenCalledWith("test-conversation-id", question.id, {
    action: "decline",
  });
  await act(async () =>
    finish(answered("answer-1", "2026-11-15T12:00:02Z", { action: "decline" })),
  );
  expect(await within(card).findByText("ASK_USER$SKIPPED")).toBeVisible();
  expect(within(card).queryByRole("button")).not.toBeInTheDocument();
  act(() =>
    useEventStore
      .getState()
      .addEvent(delivery("delivery-1", "The user skipped this question")),
  );
  expect(within(card).getByRole("status")).toHaveTextContent(
    "ASK_USER$SKIPPED",
  );
  expect(
    within(card).queryByRole("img", { name: "ASK_USER$ANSWERED" }),
  ).not.toBeInTheDocument();
});

it("submits a literal skip option and its note as a choice", async () => {
  useEventStore.getState().clearEventsForConversation("test-conversation-id");
  useEventStore.getState().addEvents([
    {
      ...question,
      action: {
        ...question.action,
        options: [
          { label: "skip", consequence: "Keep existing records" },
          { label: "overwrite", consequence: "Replace existing records" },
        ],
      },
    },
    result,
  ]);
  const answer = vi
    .spyOn(ConversationClient.prototype, "answerUserInput")
    .mockResolvedValue(
      answered("answer-1", "2026-11-15T12:00:02Z", picked("skip", "Keep both")),
    );
  renderWithProviders(<Transcript />);
  const user = userEvent.setup();
  await user.type(await screen.findByRole("textbox"), "Keep both");
  await user.click(
    screen.getByRole("button", { name: /Keep existing records/ }),
  );
  expect(answer).toHaveBeenCalledWith(
    "test-conversation-id",
    question.id,
    picked("skip", "Keep both"),
  );
  expect(await screen.findByText("ASK_USER$ANSWERED")).toBeVisible();
});

it("shows a delivered cancellation as closed without an answer", async () => {
  useEventStore
    .getState()
    .addEvents([
      answered("cancel", "2026-11-15T12:00:02Z", { action: "cancel" }),
      delivery("delivery-1", "The user closed the question without answering."),
    ]);
  renderWithProviders(<Transcript />);
  const card = await screen.findByTestId("decision-card");
  expect(within(card).getByRole("status")).toHaveTextContent(
    "ASK_USER$CANCELLED",
  );
  expect(within(card).queryByRole("button")).not.toBeInTheDocument();
});
