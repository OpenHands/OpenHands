import { isHttpError } from "@openhands/typescript-client";
import { AgentServerClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "./agent-server-client-options";

/**
 * A GitHub pull request's state as the Overview shows it. The Agent Server
 * reports `state` (`open` / `closed` / `merged`) plus a separate `draft` flag;
 * an open draft is shown as `draft`.
 */
export type PullRequestDisplayState = "open" | "draft" | "merged" | "closed";

/** Combined CI result of the pull request's head commit. */
export type PullRequestChecksResult =
  "success" | "failure" | "pending" | "none";

export interface PullRequestStatus {
  state: PullRequestDisplayState;
  checks: PullRequestChecksResult;
}

/** `detail.code` of the 409 the route answers when no GitHub token is set. */
const MISSING_PROVIDER_TOKEN_CODE = "missing_provider_token";

/**
 * Each status costs the server several GitHub calls, and the drawer lists up
 * to 30 pull requests. Capping in-flight requests keeps the burst within
 * GitHub's concurrency limits and leaves browser connections to the same
 * origin free for the rest of Canvas.
 */
const MAX_CONCURRENT_STATUS_REQUESTS = 4;

/** Fail a stalled status fast; the row keeps its plain link. */
const STATUS_REQUEST_TIMEOUT_MS = 30_000;

let activeStatusRequests = 0;
const statusRequestWaiters: Array<() => void> = [];

/**
 * Hold one of the request slots. A waiter whose `signal` aborts (its row
 * unmounted, e.g. the drawer closed) leaves the queue without sending.
 */
function acquireStatusRequestSlot(signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(signal.reason);
  if (activeStatusRequests < MAX_CONCURRENT_STATUS_REQUESTS) {
    activeStatusRequests += 1;
    return Promise.resolve();
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      statusRequestWaiters.splice(statusRequestWaiters.indexOf(grant), 1);
      reject(signal?.reason);
    };
    function grant() {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }
    statusRequestWaiters.push(grant);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** Hand the slot straight to the next waiter so the cap is never exceeded. */
function releaseStatusRequestSlot() {
  const next = statusRequestWaiters.shift();
  if (next) next();
  else activeStatusRequests -= 1;
}

function pullRequestStatusPath(owner: string, repo: string, number: number) {
  return `/api/git/repositories/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/pull-requests/${number}`;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function toDisplayState(
  state: unknown,
  draft: unknown,
): PullRequestDisplayState | null {
  switch (state) {
    case "open":
      return draft === true ? "draft" : "open";
    case "merged":
    case "closed":
      return state;
    default:
      return null;
  }
}

function toChecksResult(checks: unknown): PullRequestChecksResult | null {
  switch (checks) {
    case "success":
    case "failure":
    case "pending":
    case "none":
      return checks;
    default:
      return null;
  }
}

/**
 * Narrow the server payload to the values the Overview can label. A value
 * this Canvas does not know (e.g. a state added by a newer server) yields
 * `null`, so the row falls back to its plain link instead of a wrong label.
 */
function normalizePullRequestStatus(raw: unknown): PullRequestStatus | null {
  if (!isRecord(raw)) return null;
  const state = toDisplayState(raw.state, raw.draft);
  const checks = toChecksResult(raw.checks);
  return state && checks ? { state, checks } : null;
}

/**
 * 404: the backend predates the route (agent-server < 1.62.0) or GitHub does
 * not find the PR. 409 `missing_provider_token`: the backend has no GitHub
 * token. Neither is an error the user can act on from the Overview.
 */
function isStatusUnavailable(error: unknown): boolean {
  if (!isHttpError(error)) return false;
  if (error.status === 404) return true;
  if (error.status !== 409 || !isRecord(error.response)) return false;
  const { detail } = error.response;
  return isRecord(detail) && detail.code === MISSING_PROVIDER_TOKEN_CODE;
}

class PullRequestStatusService {
  /**
   * Read a GitHub pull request's state and CI result from the active local
   * Agent Server, which uses the GitHub token it already holds.
   *
   * Uses the generic `AgentServerClient` verb helper (as `LLMBalanceService`
   * does) because `@openhands/typescript-client` has no dedicated method for
   * this route yet.
   *
   * Resolves `null` when the status is unavailable (see
   * {@link isStatusUnavailable}) or the payload is not one the Overview can
   * label. Other failures, such as a 429 rate limit, a 502/504 provider
   * failure or a timeout, reject. An aborted `signal` drops a request that is
   * still waiting for a slot; `AgentServerClient` cannot abort one already
   * sent, which the timeout bounds instead.
   */
  static async getGithubPullRequestStatus(
    repository: string,
    number: number,
    signal?: AbortSignal,
  ): Promise<PullRequestStatus | null> {
    const [owner, repo, ...extraSegments] = repository.split("/");
    if (!owner || !repo || extraSegments.length > 0) return null;

    await acquireStatusRequestSlot(signal);
    let client: AgentServerClient | undefined;
    try {
      signal?.throwIfAborted();
      const { host, apiKey } = getAgentServerClientOptions();
      client = new AgentServerClient({
        host,
        ...(apiKey ? { apiKey } : {}),
        timeout: STATUS_REQUEST_TIMEOUT_MS,
      });
      const data = await client.get<unknown>(
        pullRequestStatusPath(owner, repo, number),
        {
          params: { provider: "github" },
          acceptableStatusCodes: new Set([200]),
          responseType: "json",
        },
      );
      return normalizePullRequestStatus(data);
    } catch (error) {
      if (isStatusUnavailable(error)) return null;
      throw error;
    } finally {
      client?.close();
      releaseStatusRequestSlot();
    }
  }
}

export default PullRequestStatusService;
