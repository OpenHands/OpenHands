/**
 * InboxService talks to the agent-server's inbox (`/api/inbox`): every
 * conversation, grouped by what it needs from the user. The server keeps
 * the attention of every conversation while the `inbox` experimental
 * feature is on, and answers 404 while it is off, or when it has no inbox.
 *
 * The typed `InboxClient` that mirrors these routes is in the SDK's
 * TypeScript client (OpenHands/software-agent-sdk#7497) but not in a released
 * package yet. Until one is, this file calls the routes with fetch (listed in
 * no-direct-agent-server-calls.test.ts), and the types below are the
 * client's, copied.
 * TODO: use `InboxClient` and its types after an SDK release with them.
 */
import type { ProjectAttention } from "@openhands/typescript-client/clients";

import { getAgentServerClientOptions } from "../agent-server-client-options";

/** The inbox's groups, most pressing first. */
export const INBOX_GROUPS = [
  "needs_you",
  "working",
  "idle",
  "resolved",
] as const;

export type InboxGroup = (typeof INBOX_GROUPS)[number];

export type InboxCounts = Record<InboxGroup, number>;

/**
 * What a conversation needs from the user. `asking` sits under Needs you: its
 * last turn ended on a question for the user.
 */
export type ConversationAttention = ProjectAttention;

export interface InboxConversation {
  conversation_id: string;
  title: string | null;
  execution_status: string;
  attention: ConversationAttention;
  /** While `attention` is `asking`: the question, in one line. */
  ask: string | null;
  /** Who resolved it: the user, or its agent or the judge (`auto`). */
  resolved: "user" | "auto" | null;
  /** While `resolved` is `auto`: why, in one line. */
  resolve_note: string | null;
  project_id: string | null;
  parent_conversation_id: string | null;
  tags: Record<string, string>;
  created_at: string;
  updated_at: string;
}

export interface InboxPage {
  counts: InboxCounts;
  group: InboxGroup | null;
  /** Newest-updated first. */
  items: InboxConversation[];
  next_page_id: string | null;
}

/** A refused inbox call; `status` is 404 while the inbox is off. */
export class InboxRequestError extends Error {
  constructor(readonly status: number) {
    super(`Inbox request failed (${status})`);
    this.name = "InboxRequestError";
  }
}

async function request(
  method: "GET" | "POST",
  path: string,
  params: Record<string, string | number> = {},
): Promise<Response> {
  const { host, apiKey } = getAgentServerClientOptions();
  const query = new URLSearchParams(
    Object.entries(params).map(([key, value]) => [key, String(value)]),
  ).toString();
  const response = await fetch(`${host}${path}${query ? `?${query}` : ""}`, {
    method,
    headers: apiKey ? { "X-Session-API-Key": apiKey } : {},
  });
  if (!response.ok) throw new InboxRequestError(response.status);
  return response;
}

const conversationPath = (conversationId: string, action: string) =>
  `/api/inbox/${encodeURIComponent(conversationId.replaceAll("-", ""))}/${action}`;

export const InboxService = {
  /**
   * How many conversations each group holds, and one page of `group` when
   * one is named. Without a group only the counts come back.
   */
  async getInbox({
    group,
    pageId,
    limit,
  }: {
    group?: InboxGroup;
    pageId?: string | null;
    limit?: number;
  } = {}): Promise<InboxPage> {
    const params: Record<string, string | number> = {};
    if (group) params.group = group;
    if (pageId) params.page_id = pageId;
    if (limit) params.limit = limit;
    const response = await request("GET", "/api/inbox", params);
    const page = (await response.json()) as Partial<InboxPage>;
    return {
      counts: {
        needs_you: 0,
        working: 0,
        idle: 0,
        resolved: 0,
        ...page.counts,
      },
      group: page.group ?? null,
      items: page.items ?? [],
      next_page_id: page.next_page_id ?? null,
    };
  },

  /** Resolve a conversation for the user: it moves to Resolved. */
  async resolveConversation(conversationId: string): Promise<void> {
    await request("POST", conversationPath(conversationId, "resolve"));
  },

  /** Reopen a resolved conversation: it goes back to where it stands. */
  async reopenConversation(conversationId: string): Promise<void> {
    await request("POST", conversationPath(conversationId, "reopen"));
  },
};
