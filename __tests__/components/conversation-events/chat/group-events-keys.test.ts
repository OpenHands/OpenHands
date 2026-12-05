import { describe, expect, it } from "vitest";
import { createOtherActionEvent, createUserMessageEvent } from "test-utils";
import {
  getGroupKey,
  renderedItemKey,
  groupEvents,
  type RenderedItem,
} from "#/components/conversation-events/chat/group-events";

const groupItem = (
  overrides: Partial<Extract<RenderedItem, { kind: "group" }>>,
): Extract<RenderedItem, { kind: "group" }> => ({
  kind: "group",
  events: [],
  startIndex: 0,
  ...overrides,
});

describe("rendered item keys", () => {
  it("keeps an action's thought row and its group apart", () => {
    // Arrange — an action that reasoned produces a hoisted thought row and a
    // group holding the step. Both derive from the same action id.
    const action = {
      ...createOtherActionEvent("action-1"),
      reasoning_content: "Planning the command.",
    };

    // Act
    const keys = groupEvents([action], 1).map(renderedItemKey);

    // Assert — equal keys would make React reuse one row's DOM for the other,
    // which is what left stale, unclickable Thinking rows behind.
    expect(keys.length).toBeGreaterThan(1);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it("keys a reasoning-only group by its reasoning id, not its position", () => {
    // Arrange — a group carrying reasoning without its own event, as paging in
    // older history produces.
    const reasoningOnly = groupItem({
      startIndex: 2,
      reasoning: [{ id: "action-reasoned", text: "Thinking.", index: 2 }],
    });

    // Act
    const key = getGroupKey(reasoningOnly);

    // Assert — a positional key would rename the group when older events are
    // prepended, remounting it and dropping the state the user had opened.
    expect(key).toBe("action-reasoned");
  });

  it("gives every row a distinct key when several actions reason across a user turn", () => {
    // Arrange — the shape from the report: repeated reasoning tool calls, then
    // a new user message.
    const events = [
      { ...createOtherActionEvent("a1"), reasoning_content: "One." },
      { ...createOtherActionEvent("a2"), reasoning_content: "Two." },
      { ...createOtherActionEvent("a3"), reasoning_content: "Three." },
      createUserMessageEvent("next"),
    ];

    // Act
    const keys = groupEvents(events, 1).map(renderedItemKey);

    // Assert
    expect(new Set(keys).size).toBe(keys.length);
  });

  it("falls back to the start index when a group carries no event or reasoning", () => {
    // Arrange
    const empty = groupItem({ startIndex: 7 });

    // Act / Assert
    expect(getGroupKey(empty)).toBe("group-7");
  });
});
