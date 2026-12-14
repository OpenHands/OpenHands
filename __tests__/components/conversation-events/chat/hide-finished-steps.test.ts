import { describe, expect, it } from "vitest";
import { hideFinishedSteps } from "#/components/conversation-events/chat/hide-finished-steps";
import type { RenderedItem } from "#/components/conversation-events/chat/group-events";
import { OpenHandsEvent } from "#/types/agent-server/core";
import { createUserMessageEvent } from "test-utils";

const single = (event: OpenHandsEvent): RenderedItem => ({
  kind: "single",
  event,
  index: 0,
});

const user = (id: string) => single(createUserMessageEvent(id));

const reply = (id: string) =>
  single({
    id,
    timestamp: "",
    source: "agent",
    llm_message: { role: "assistant", content: [{ type: "text", text: id }] },
    activated_skills: [],
    extended_content: [],
  } as OpenHandsEvent);

const steps = (id: string): RenderedItem => ({
  kind: "group",
  events: [{ id, timestamp: "", source: "agent" } as OpenHandsEvent],
  startIndex: 0,
});

const error = (id: string) =>
  single({
    id,
    timestamp: "",
    source: "agent",
    tool_name: "terminal",
    tool_call_id: `call_${id}`,
    error: "boom",
  } as OpenHandsEvent);

const askCard = (id: string) =>
  single({
    id,
    timestamp: "",
    source: "environment",
    action_id: `ask_${id}`,
    observation: { kind: "AskUserObservation" },
  } as OpenHandsEvent);

describe("hideFinishedSteps", () => {
  it("keeps each finished turn's question and answer, including notes between turns", () => {
    const items = [
      user("u1"),
      steps("s1"),
      reply("note"),
      steps("s2"),
      reply("r1"),
      user("u2"),
      steps("s3"),
      reply("r2"),
    ];

    expect(hideFinishedSteps(items, { lastTurnOpen: false })).toEqual([
      items[0],
      items[4],
      items[5],
      items[7],
    ]);
  });

  it.each([
    ["stopped on an error", error("e1")],
    ["waits for approval of a step", steps("pending")],
  ])("leaves a turn that goes on past a progress note whole: %s", (_, last) => {
    const items = [user("u1"), steps("s1"), reply("note"), last];

    expect(hideFinishedSteps(items, { lastTurnOpen: false })).toEqual(items);
  });

  it("keeps question cards and rows the caller keeps", () => {
    const kept = steps("kept");
    const items = [user("u1"), steps("s1"), askCard("q1"), kept, reply("r1")];

    expect(
      hideFinishedSteps(items, {
        lastTurnOpen: false,
        keep: (i) => i === kept,
      }),
    ).toEqual([items[0], items[2], kept, items[4]]);
  });
});
