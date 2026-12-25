/**
 * The live state of one GitHub pull request, from the Agent Server's
 * `GET /api/git/repositories/{owner}/{repo}/pull-requests/{number}`, which
 * reads it with the user's provider token. Without a token it answers 409
 * with `{"code": "missing_provider_token"}`, and callers show the link alone.
 */
import { AgentServerClient } from "@openhands/typescript-client/clients";
import { getAgentServerClientOptions } from "../agent-server-client-options";

export interface PullRequestStatus {
  repository: string;
  number: number;
  title: string;
  url: string;
  state: "open" | "closed" | "merged";
  draft?: boolean;
  /** The combined CI result of the head commit. */
  checks: "success" | "failure" | "pending" | "none";
}

/**
 * How many states are read at once. Each read costs the server several GitHub
 * calls and one screen can list dozens of pull requests, so the rest wait
 * their turn: the burst stays inside GitHub's concurrency limits and leaves
 * the browser's connections to the server free for the rest of Canvas.
 */
const MAX_CONCURRENT_READS = 4;

let activeReads = 0;
const waitingReads: Array<() => void> = [];

/**
 * Take one of the turns, waiting for one if all are taken. A wait whose
 * `signal` aborts leaves the line without ever reading.
 */
function takeTurn(signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(signal.reason);
  if (activeReads < MAX_CONCURRENT_READS) {
    activeReads += 1;
    return Promise.resolve();
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      waitingReads.splice(waitingReads.indexOf(grant), 1);
      reject(signal?.reason);
    };
    function grant() {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }
    waitingReads.push(grant);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

/** Hand the turn straight to the next in line, so the cap is never exceeded. */
function giveTurnBack() {
  const next = waitingReads.shift();
  if (next) next();
  else activeReads -= 1;
}

/**
 * Read one pull request's state. At most {@link MAX_CONCURRENT_READS} reads
 * run at a time, across every caller. Aborting `signal` drops a read that is
 * still waiting its turn. The generic client call takes no signal, so a read
 * already sent runs to its end or the client's timeout, then frees its turn.
 */
export async function getPullRequestStatus(
  owner: string,
  repo: string,
  number: number,
  signal?: AbortSignal,
): Promise<PullRequestStatus> {
  await takeTurn(signal);
  try {
    signal?.throwIfAborted();
    return await new AgentServerClient(
      getAgentServerClientOptions(),
    ).request<PullRequestStatus>({
      method: "GET",
      path: `/api/git/repositories/${encodeURIComponent(owner)}/${encodeURIComponent(repo)}/pull-requests/${number}`,
      params: { provider: "github" },
    });
  } finally {
    giveTurnBack();
  }
}
