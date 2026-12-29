import type { SharedConversation } from "@openhands/typescript-client";
import type { OpenHandsEvent } from "#/types/agent-server/core";
import { getActiveBackend } from "../backend-registry/active-store";
import type { Backend } from "../backend-registry/types";
import { callCloudProxy } from "./proxy";

export interface SharedEventPage {
  items: OpenHandsEvent[];
  next_page_id: string | null;
}

/** A row of the org listing, which also returns the conversation's tags. */
export interface ListedSharedConversation extends SharedConversation {
  tags?: Record<string, string> | null;
}

export interface SharedConversationPage {
  items: ListedSharedConversation[];
  next_page_id: string | null;
}

function getActiveCloudBackend(): Backend {
  const active = getActiveBackend().backend;
  if (active.kind !== "cloud") {
    throw new Error("Shared conversation calls require a cloud backend.");
  }
  return active;
}

/**
 * Fetch a conversation shared with the caller from the cloud backend via
 * `GET /api/shared-conversations?ids=<id>`. The endpoint serves public
 * conversations shared from a personal workspace to anyone, and public or
 * automation conversations of a team org to authenticated members of that
 * org; it returns `null` for anything else.
 */
export async function getCloudSharedConversation(
  conversationId: string,
): Promise<SharedConversation | null> {
  const backend = getActiveCloudBackend();
  const params = new URLSearchParams({ ids: conversationId });
  const data = await callCloudProxy<(SharedConversation | null)[]>({
    backend,
    method: "GET",
    path: `/api/shared-conversations?${params.toString()}`,
  });
  return data?.[0] ?? null;
}

/**
 * Page through the conversations shared with the active org via
 * `GET /api/shared-conversations/search`, most recently updated first. The
 * endpoint only lists the conversations of a team org that their owners
 * shared with it, and only to authenticated members of that org.
 */
export async function searchCloudSharedConversations(options: {
  limit?: number;
  pageId?: string;
}): Promise<SharedConversationPage> {
  const backend = getActiveCloudBackend();
  const params = new URLSearchParams({ limit: String(options.limit ?? 20) });
  if (options.pageId) params.set("page_id", options.pageId);
  const data = await callCloudProxy<SharedConversationPage>({
    backend,
    method: "GET",
    path: `/api/shared-conversations/search?${params.toString()}`,
  });
  return {
    items: data?.items ?? [],
    next_page_id: data?.next_page_id ?? null,
  };
}

/**
 * Page through the events of a shared conversation on the cloud backend via
 * `GET /api/shared-events/search`.
 */
export async function searchCloudSharedEvents(options: {
  conversationId: string;
  limit?: number;
  pageId?: string;
}): Promise<SharedEventPage> {
  const backend = getActiveCloudBackend();
  const params = new URLSearchParams({
    conversation_id: options.conversationId,
    limit: String(options.limit ?? 100),
  });
  if (options.pageId) params.set("page_id", options.pageId);
  return callCloudProxy<SharedEventPage>({
    backend,
    method: "GET",
    path: `/api/shared-events/search?${params.toString()}`,
  });
}
