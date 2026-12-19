/**
 * A message one conversation sends another opens with a header line the
 * Agent Server writes for the agent. The server marks such a message with
 * `sender: "conversation:<hex>"` and `sender_kind`; the header is then the
 * message's first text block. The user sees a compact line instead.
 */
export type ProjectHeaderKind =
  | "agent_message"
  | "update"
  | "reply_to_user"
  | "user_message"
  | "user_reaction"
  | "paused";

const KINDS: ReadonlySet<string> = new Set<ProjectHeaderKind>([
  "agent_message",
  "update",
  "reply_to_user",
  "user_message",
  "user_reaction",
  "paused",
]);

const CONVERSATION_SENDER = /^conversation:([0-9a-f]{32})$/i;

export interface ProjectMessageHeader {
  kind: ProjectHeaderKind;
  /** The sending conversation's id, in plain hex. */
  conversationId: string;
  /** The message without the header block. */
  body: string;
}

interface SenderFields {
  sender?: unknown;
  sender_kind?: unknown;
  llm_message?: { content?: unknown };
}

function firstText(content: unknown): string | null {
  if (!Array.isArray(content)) return null;
  const first = content.find(
    (block): block is { type: "text"; text: string } =>
      block?.type === "text" && typeof block.text === "string",
  );
  return first ? first.text : null;
}

/**
 * The header of a message another conversation sent, or null for anything
 * else. `text` is the message as shown: its text blocks joined by newlines.
 */
export function projectMessageHeader(
  event: SenderFields,
  text: string,
): ProjectMessageHeader | null {
  const { sender, sender_kind: kind } = event;
  if (typeof kind !== "string" || !KINDS.has(kind)) return null;
  const match = typeof sender === "string" && CONVERSATION_SENDER.exec(sender);
  if (!match) return null;
  const header = firstText(event.llm_message?.content);
  const body =
    header !== null && text.startsWith(header)
      ? text.slice(header.length).replace(/^\n/, "")
      : text;
  return {
    kind: kind as ProjectHeaderKind,
    conversationId: match[1].toLowerCase(),
    body,
  };
}
