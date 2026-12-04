/**
 * Groundbox REST client for the Agent Canvas host (Electron main), and the
 * one recipe Canvas needs from it: start an agent-server in a sandbox and
 * hand back the HTTPS URL and session key to register as a backend.
 *
 * It runs in Node, never in the page: Groundbox's `/v1` API sends no CORS
 * headers, and the `gbx_` key stays out of renderer memory.
 */

import { randomBytes, randomUUID } from "node:crypto";

export const DEFAULT_GROUNDBOX_API_URL = "https://api.groundbox.dev/v1";

/** Port the agent-server listens on inside the sandbox. */
export const AGENT_SERVER_PORT = 8000;
/** The agent-server image's own user; Groundbox runs commands as root. */
const SERVER_USER = "openhands";
const SERVER_BINARY = "/usr/local/bin/openhands-agent-server";

/**
 * The sandbox pauses (memory kept, billing stopped) after this long without
 * a request, and the next request from Canvas wakes it.
 */
export const IDLE_PAUSE_SECONDS = 15 * 60;
/** Hard cap; on reaching it the sandbox pauses rather than being deleted. */
export const SANDBOX_TIMEOUT_MINUTES = 24 * 60;

const MAX_ATTEMPTS = 5;
const GATEWAY_STATUSES = new Set([502, 503, 504]);
const READY_TIMEOUT_MS = 15 * 60 * 1000;
const HEALTH_TIMEOUT_MS = 3 * 60 * 1000;
const POLL_MS = 2000;

/**
 * A request Groundbox refused. The message never repeats Groundbox's own
 * text, which can echo parts of the request.
 */
export class GroundboxApiError extends Error {
  /**
   * @param {number} status
   * @param {string | null} code
   * @param {string | null} [limit]
   */
  constructor(status, code, limit = null) {
    super(refusalMessage(status, code, limit));
    this.name = "GroundboxApiError";
    this.status = status;
    this.code = code;
    this.limit = limit;
  }
}

function refusalMessage(status, code, limit) {
  if (code === "trial_credit_exhausted") {
    return "Your Groundbox free credit is used up. Add a card at https://app.groundbox.dev to keep starting sandboxes.";
  }
  if (code === "trial_limit") {
    return `Groundbox trial limit reached (${limit ?? "unknown"}). Add a card at https://app.groundbox.dev to lift it.`;
  }
  if (status === 401) {
    return "Groundbox did not accept the saved key. Sign in to Groundbox again.";
  }
  return `Groundbox request failed (${status}${code ? ` ${code}` : ""}).`;
}

const defaultSleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function retryAfterMs(response, attempt) {
  const seconds = Number.parseFloat(response.headers.get("retry-after") ?? "");
  if (Number.isFinite(seconds))
    return Math.min(Math.max(seconds, 0), 60) * 1000;
  return Math.min(2 ** attempt, 30) * 1000;
}

/**
 * @param {object} options
 * @param {() => string | null} options.getApiKey
 * @param {string} [options.baseUrl]
 * @param {typeof fetch} [options.fetchImpl]
 * @param {(ms: number) => Promise<void>} [options.sleep]
 */
export function createGroundboxClient({
  getApiKey,
  baseUrl = DEFAULT_GROUNDBOX_API_URL,
  fetchImpl = globalThis.fetch,
  sleep = defaultSleep,
}) {
  /**
   * A 429 means nothing was done, so it is always retried. A gateway error
   * may come after the work was done, so it is retried only when a repeat is
   * harmless.
   */
  async function request(method, path, { body, idempotencyKey } = {}) {
    const key = getApiKey();
    if (!key) throw new GroundboxApiError(401, "not_signed_in");
    const repeatable =
      method === "GET" || method === "DELETE" || Boolean(idempotencyKey);
    const headers = { Authorization: `Bearer ${key}` };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (idempotencyKey) headers["Idempotency-Key"] = idempotencyKey;

    for (let attempt = 0; ; attempt += 1) {
      const response = await fetchImpl(`${baseUrl}${path}`, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
      });
      const retry =
        response.status === 429 ||
        (repeatable && GATEWAY_STATUSES.has(response.status));
      if (retry && attempt < MAX_ATTEMPTS - 1) {
        await sleep(retryAfterMs(response, attempt));
        continue;
      }
      if (response.ok) {
        const text = await response.text();
        return text ? JSON.parse(text) : {};
      }
      let code = null;
      let limit = null;
      try {
        const error = (await response.json())?.error ?? {};
        code = typeof error.code === "string" ? error.code : null;
        limit = error.details?.limit ?? null;
      } catch {
        // Not Groundbox's JSON.
      }
      throw new GroundboxApiError(response.status, code, limit);
    }
  }

  const sandboxPath = (id) => `/sandboxes/${encodeURIComponent(id)}`;

  return {
    /**
     * @param {object} body
     * @param {string} [idempotencyKey] Reused on retries so one sandbox is made
     */
    createSandbox(body, idempotencyKey = randomUUID()) {
      return request("POST", "/sandboxes", { body, idempotencyKey });
    },
    getSandbox(id) {
      return request("GET", sandboxPath(id));
    },
    startCommand(id, body) {
      return request("POST", `${sandboxPath(id)}/commands`, { body });
    },
    exposePort(id, port, isPublic) {
      return request("POST", `${sandboxPath(id)}/previews`, {
        body: { port, public: isPublic },
      });
    },
    async deleteSandbox(id) {
      try {
        await request("DELETE", sandboxPath(id));
      } catch (error) {
        // Already gone is what was asked for.
        if (!(error instanceof GroundboxApiError && error.status === 404)) {
          throw error;
        }
      }
    },
  };
}

/**
 * Wait for a sandbox to leave `queued` / `starting`. The first sandbox from
 * an image waits while Groundbox turns the image into a disk.
 */
export async function waitForRunning(
  client,
  id,
  { timeoutMs = READY_TIMEOUT_MS, sleep = defaultSleep, now = Date.now } = {},
) {
  const deadline = now() + timeoutMs;
  for (;;) {
    const sandbox = await client.getSandbox(id);
    if (sandbox.status === "running") return sandbox;
    if (["failed", "stopped", "shut_down"].includes(sandbox.status)) {
      throw new Error(
        `The Groundbox sandbox ${sandbox.status} before it was ready.`,
      );
    }
    if (now() >= deadline) {
      throw new Error("The Groundbox sandbox did not start in time.");
    }
    await sleep(POLL_MS);
  }
}

/** Poll the agent-server's unauthenticated health route until it answers. */
export async function waitForHealthy(
  host,
  {
    timeoutMs = HEALTH_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
    sleep = defaultSleep,
    now = Date.now,
  } = {},
) {
  const deadline = now() + timeoutMs;
  for (;;) {
    try {
      const response = await fetchImpl(`${host}/health`);
      if (response.ok) return;
    } catch {
      // Not listening yet.
    }
    if (now() >= deadline) {
      throw new Error(
        "The agent server in the Groundbox sandbox did not start.",
      );
    }
    await sleep(POLL_MS);
  }
}

/**
 * Start an agent-server in a new sandbox.
 *
 * The preview URL is public, so the server gets a random session key that
 * every request must carry (`X-Session-API-Key`), and a random
 * `OH_SECRET_KEY` so its encrypted settings work.
 *
 * @param {object} options
 * @param {ReturnType<typeof createGroundboxClient>} options.client
 * @param {string} options.image e.g. ghcr.io/openhands/agent-server:1.66.0-python
 * @param {typeof fetch} [options.fetchImpl]
 * @param {(ms: number) => Promise<void>} [options.sleep]
 * @param {(stage: string) => void} [options.onStage]
 * @returns {Promise<{ sandboxId: string, host: string, sessionApiKey: string }>}
 */
export async function launchAgentServer({
  client,
  image,
  fetchImpl = globalThis.fetch,
  sleep = defaultSleep,
  onStage = () => {},
}) {
  const sessionApiKey = randomBytes(24).toString("hex");
  onStage("creating");
  const created = await client.createSandbox({
    image,
    timeout_minutes: SANDBOX_TIMEOUT_MINUTES,
    on_timeout: "pause",
    idle_timeout_seconds: IDLE_PAUSE_SECONDS,
    wake_on_request: true,
    metadata: { created_by: "openhands-agent-canvas" },
  });
  const sandboxId = created.id;
  try {
    onStage("starting");
    if (created.status !== "running") {
      await waitForRunning(client, sandboxId, { sleep });
    }
    // Groundbox does not run the image's ENTRYPOINT, so start the server as
    // the image's own user; root's home (the default cwd) is closed to it.
    await client.startCommand(sandboxId, {
      args: [
        "runuser",
        "-u",
        SERVER_USER,
        "--",
        SERVER_BINARY,
        "--host",
        "0.0.0.0",
        "--port",
        String(AGENT_SERVER_PORT),
      ],
      cwd: "/",
      env: {
        OH_SESSION_API_KEYS_0: sessionApiKey,
        OH_SECRET_KEY: randomBytes(32).toString("hex"),
        HOME: `/home/${SERVER_USER}`,
        USER: SERVER_USER,
      },
      timeout_s: SANDBOX_TIMEOUT_MINUTES * 60,
    });
    const preview = await client.exposePort(sandboxId, AGENT_SERVER_PORT, true);
    const host = String(preview.url ?? "").replace(/\/+$/, "");
    if (!host)
      throw new Error("Groundbox returned no URL for the agent server.");
    onStage("connecting");
    await waitForHealthy(host, { fetchImpl, sleep });
    return { sandboxId, host, sessionApiKey };
  } catch (error) {
    await client.deleteSandbox(sandboxId).catch(() => {});
    throw error;
  }
}
