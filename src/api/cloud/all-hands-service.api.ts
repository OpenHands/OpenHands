import { getActiveBackend } from "../backend-registry/active-store";
import type { Backend } from "../backend-registry/types";
import { callCloudProxy } from "./proxy";

/**
 * All Hands Mode: the members of an organization follow up on a conversation
 * that an automation running as a service account started. The cloud backend
 * answers 404 on these routes for any other conversation, and for a caller
 * who is not a member of the conversation's organization.
 */

export interface AllHandsViewer {
  user_id: string;
  email: string | null;
}

export type AllHandsMessageStatus = "queued" | "started" | "failed";

/** A follow-up a member sent. */
export interface AllHandsMessage {
  id: string;
  user_id: string;
  email: string | null;
  status: AllHandsMessageStatus;
  /** The text, while the message is queued. */
  content: string | null;
  created_at: string;
  started_at: string | null;
  /** The conversation event the message became once it started. */
  event_id: string | null;
}

/** Why the caller cannot send: the mode is off, the automation run has not
 * ended, or the conversation's sandbox is gone. */
export type AllHandsBlockedReason = "disabled" | "run_active" | "archived";

export interface AllHandsState {
  enabled: boolean;
  can_send: boolean;
  blocked_reason: AllHandsBlockedReason | null;
  can_view_audit: boolean;
  viewers: AllHandsViewer[];
  messages: AllHandsMessage[];
}

export type AllHandsAuditEventType =
  "opened" | "message_sent" | "message_started";

export interface AllHandsAuditEvent {
  id: number;
  type: AllHandsAuditEventType;
  user_id: string;
  email: string | null;
  message_id: string | null;
  event_id: string | null;
  created_at: string;
}

export interface AllHandsAuditPage {
  items: AllHandsAuditEvent[];
  next_page_id: string | null;
}

function getActiveCloudBackend(): Backend {
  const active = getActiveBackend().backend;
  if (active.kind !== "cloud") {
    throw new Error("All Hands Mode calls require a cloud backend.");
  }
  return active;
}

const basePath = (conversationId: string) =>
  `/api/all-hands/conversations/${encodeURIComponent(conversationId)}`;

/**
 * Say the caller has the conversation open and get its All Hands state, via
 * `POST /api/all-hands/conversations/{id}/heartbeat`. The first call of a
 * visit is recorded in the conversation's audit log.
 */
export async function sendAllHandsHeartbeat(
  conversationId: string,
): Promise<AllHandsState> {
  return callCloudProxy<AllHandsState>({
    backend: getActiveCloudBackend(),
    method: "POST",
    path: `${basePath(conversationId)}/heartbeat`,
  });
}

/**
 * Queue a follow-up message via
 * `POST /api/all-hands/conversations/{id}/messages`. It runs when the agent is
 * free, with the conversation's agent profile and the service account's
 * secrets.
 */
export async function sendAllHandsMessage(
  conversationId: string,
  text: string,
): Promise<AllHandsMessage> {
  return callCloudProxy<AllHandsMessage>({
    backend: getActiveCloudBackend(),
    method: "POST",
    path: `${basePath(conversationId)}/messages`,
    body: { text },
  });
}

/**
 * Page through the conversation's audit log, oldest first, via
 * `GET /api/all-hands/conversations/{id}/audit`. Owners and Admins only.
 */
export async function getAllHandsAuditLog(
  conversationId: string,
  pageId?: string,
): Promise<AllHandsAuditPage> {
  const params = new URLSearchParams();
  if (pageId) params.set("page_id", pageId);
  const query = params.toString();
  return callCloudProxy<AllHandsAuditPage>({
    backend: getActiveCloudBackend(),
    method: "GET",
    path: `${basePath(conversationId)}/audit${query ? `?${query}` : ""}`,
  });
}
