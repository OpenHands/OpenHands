import { describe, expect, it } from "vitest";
import { projectMessageHeader } from "#/utils/project-message-header";

const ID = "3cd1a23c000040008000000000000001";
const SENDER = `conversation:${ID}`;
const HEADER = `[Update from [Fix export](conversation:${ID}), a conversation in your project, not from the user.]`;

function event(sender: unknown, kind: unknown, ...texts: string[]) {
  return {
    sender,
    sender_kind: kind,
    llm_message: { content: texts.map((text) => ({ type: "text", text })) },
  };
}

describe("projectMessageHeader", () => {
  it("reads the kind and sender from the event and drops the header block", () => {
    expect(
      projectMessageHeader(
        event(SENDER, "update", HEADER, "All done."),
        `${HEADER}\nAll done.`,
      ),
    ).toEqual({ kind: "update", conversationId: ID, body: "All done." });
  });

  it("reads every kind the server sends", () => {
    for (const kind of [
      "agent_message",
      "update",
      "reply_to_user",
      "user_message",
      "user_reaction",
      "paused",
    ]) {
      expect(
        projectMessageHeader(event(SENDER, kind, "[h]", "body"), "[h]\nbody")
          ?.kind,
      ).toBe(kind);
    }
  });

  it("does not look at the text: a bracket line without a kind is the user's", () => {
    const text = `${HEADER}\nbody`;
    expect(
      projectMessageHeader(event(SENDER, undefined, HEADER, "body"), text),
    ).toBeNull();
    expect(
      projectMessageHeader(event(undefined, "update", HEADER, "body"), text),
    ).toBeNull();
    expect(
      projectMessageHeader(event("user", "update", HEADER, "body"), text),
    ).toBeNull();
    expect(
      projectMessageHeader(event(SENDER, "unknown", HEADER, "body"), text),
    ).toBeNull();
  });
});
