import { describe, expect, it } from "vitest";
import { getActionEventTitleDescriptor } from "#/components/conversation-events/chat/event-content-helpers/get-action-event-title";
import type { ActionEvent } from "#/types/agent-server/core";
import type { AskUserAction } from "#/types/agent-server/core/base/action";
import { SecurityRisk } from "#/types/agent-server/core/base/common";

const makeAskUserActionEvent = (
  kind: AskUserAction["kind"],
  summary?: string,
): ActionEvent<AskUserAction> => {
  const toolName =
    kind === "AskUserForConversationAction"
      ? "ask_user_for_conversation"
      : "ask_user";
  return {
    id: "action-ask-user",
    timestamp: "2026-12-29T00:00:00.000Z",
    source: "agent",
    thought: [],
    thinking_blocks: [],
    tool_name: toolName,
    tool_call_id: "tool-ask-user",
    tool_call: {
      id: "tool-ask-user",
      type: "function",
      function: { name: toolName, arguments: "{}" },
    },
    llm_response_id: "response-1",
    security_risk: SecurityRisk.LOW,
    ...(summary === undefined ? {} : { summary }),
    action: {
      kind,
      question: "Which database should we use?",
      options: [{ label: "PostgreSQL" }, { label: "SQLite" }],
    },
  };
};

describe("getActionEventTitleDescriptor", () => {
  it("returns the localized ask_user title for AskUserAction", () => {
    expect(
      getActionEventTitleDescriptor(makeAskUserActionEvent("AskUserAction")),
    ).toEqual({
      kind: "translation",
      key: "ACTION_MESSAGE$ASK_USER",
      values: {},
    });
  });

  it("returns the localized ask_user title for AskUserForConversationAction", () => {
    expect(
      getActionEventTitleDescriptor(
        makeAskUserActionEvent("AskUserForConversationAction"),
      ),
    ).toEqual({
      kind: "translation",
      key: "ACTION_MESSAGE$ASK_USER",
      values: {},
    });
  });

  it("prefers an explicit event summary when present", () => {
    expect(
      getActionEventTitleDescriptor(
        makeAskUserActionEvent("AskUserAction", "Choose database"),
      ),
    ).toEqual({
      kind: "text",
      text: "Choose database",
    });
  });
});
