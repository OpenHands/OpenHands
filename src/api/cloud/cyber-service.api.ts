import { getActiveBackend } from "../backend-registry/active-store";
import { callCloudProxy } from "./proxy";

/**
 * A hostname the organization added for verification. `pending` has never
 * been verified; `needs_attention` was, but its DNS record is gone or the
 * verification is too old. Only the server decides this.
 */
export interface CyberDomain {
  id: string;
  hostname: string;
  status: "pending" | "verified" | "needs_attention";
  /** The DNS TXT record that proves control of the hostname. */
  record_name: string;
  record_value: string;
  added_by_you: boolean;
  created_at: string;
  last_checked_at: string | null;
  last_check_result: "found" | "not_found" | "error" | null;
  expires_at: string | null;
  /** Whether the user confirmed, in the current wording, that they may test it. */
  authorized: boolean;
}

export interface CyberDomainList {
  items: CyberDomain[];
  /** The wording a confirmation must name (see `confirmCyberAuthorization`). */
  authorization_text_version: string;
}

const DOMAINS_PATH = "/api/v1/cyber/domains";

function call<T>(
  method: "GET" | "POST" | "DELETE",
  path: string,
  body?: object,
) {
  return callCloudProxy<T>({
    backend: getActiveBackend().backend,
    method,
    path,
    ...(body ? { body } : {}),
  });
}

export const listCyberDomains = () =>
  call<CyberDomainList>("GET", DOMAINS_PATH);

export const addCyberDomain = (hostname: string) =>
  call<CyberDomain>("POST", DOMAINS_PATH, { hostname });

/** Looks the domain's DNS record up now. The answer carries the new status. */
export const checkCyberDomain = (domainId: string) =>
  call<CyberDomain>("POST", `${DOMAINS_PATH}/${domainId}/check`);

export const removeCyberDomain = (domainId: string) =>
  call<void>("DELETE", `${DOMAINS_PATH}/${domainId}`);

export const confirmCyberAuthorization = (
  domainId: string,
  textVersion: string,
) =>
  call<CyberDomain>("POST", `${DOMAINS_PATH}/${domainId}/authorizations`, {
    text_version: textVersion,
  });

/** One security test: one conversation, one hostname. */
export interface CyberRun {
  id: string;
  conversation_id: string;
  hostname: string;
  status: "starting" | "running" | "finished" | "stopped" | "failed";
  /** Why a test was stopped: "user", "verification_lapsed", "time_limit", "error". */
  stop_reason: string | null;
  /** The step the agent says it is on. */
  phase: "discover" | "check" | "report" | null;
  started_at: string | null;
  ended_at: string | null;
}

export type CyberSeverity = "critical" | "high" | "medium" | "low" | "info";
export type CyberConfidence = "confirmed" | "likely" | "needs_review";

/**
 * Something a security test found. Every text in it came from a site that was
 * tested, through an agent: show it as plain text, never as markup.
 */
export interface CyberFinding {
  id: string;
  run_id: string;
  title: string;
  severity: CyberSeverity;
  confidence: CyberConfidence;
  location: string;
  summary: string;
  /** Secret values are already masked by the server. */
  evidence: string;
  impact: string;
  remediation: string;
  confidence_note: string;
  status: "open" | "dismissed";
  created_at: string;
  /** The agent fixing it, when one was started. */
  fix: {
    conversation_id: string | null;
    repository: string;
    status: "working" | "pull_request";
    pull_request_number: number | null;
  } | null;
}

export interface CyberFindingList {
  /** Most serious first, then most certain. */
  items: CyberFinding[];
  open_count: number;
}

const CYBER_PATH = "/api/v1/cyber";

/** The security test of a conversation; the request fails with 404 for a conversation that is not one. */
export const getCyberRunForConversation = (conversationId: string) =>
  call<CyberRun>("GET", `${CYBER_PATH}/runs/by-conversation/${conversationId}`);

/** Ends the test now: the server cuts off its network activity. */
export const stopCyberRun = (runId: string) =>
  call<CyberRun>("POST", `${CYBER_PATH}/runs/${runId}/stop`);

export const listCyberRunFindings = (runId: string) =>
  call<CyberFindingList>("GET", `${CYBER_PATH}/runs/${runId}/findings`);

export const listCyberFindings = () =>
  call<CyberFindingList>("GET", `${CYBER_PATH}/findings`);

export const setCyberFindingStatus = (
  findingId: string,
  status: CyberFinding["status"],
) =>
  callCloudProxy<CyberFinding>({
    backend: getActiveBackend().backend,
    method: "PATCH",
    path: `${CYBER_PATH}/findings/${findingId}`,
    body: { status },
  });

/** The test's findings as a Markdown file. */
export const downloadCyberRunReport = (runId: string) =>
  callCloudProxy<Blob>({
    backend: getActiveBackend().backend,
    method: "GET",
    path: `${CYBER_PATH}/runs/${runId}/report`,
    responseType: "blob",
  });
