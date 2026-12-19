/**
 * `window.marsBridge` for the web build.
 *
 * The desktop app gets the bridge from Electron's preload; a browser gets it
 * from the Agent Canvas server instead, which hosts the same main-process
 * bridge and exposes it same-origin under `/mars/rpc/<method>` (see
 * scripts/mars-web-bridge.mjs). Every method here is one POST carrying the
 * call's arguments, so the rest of the Managed Agents UI runs unchanged: it
 * only ever talks to the `MarsBridge` interface.
 *
 * Connections resolve to a path-prefixed backend on this origin
 * (`/mars/sessions/<id>`), which the server proxies to the port-forward
 * tunnel it holds for the session. The DigitalOcean token is used only on the
 * server to dial that tunnel and never reaches the page.
 *
 * The server wants its session key on these routes. Each RPC carries it as
 * `X-Session-API-Key` (the key this page already holds for the agent-server);
 * the server answers with an HttpOnly cookie that the browser then sends by
 * itself on the proxied REST calls and the WebSocket upgrade.
 */

import {
  getAgentServerBaseUrl,
  getBakedSessionApiKey,
} from "#/api/agent-server-config";
import {
  getEffectiveLocalBackend,
  getRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { isCanvasRootBackend, isPageOrigin } from "./canvas-root-backend";
import type { MarsBridge } from "./mars-tunnel-backend";

export const MARS_WEB_HEALTH_PATH = "/mars/health";
const RPC_PREFIX = "/mars/rpc/";
const PROBE_TIMEOUT_MS = 1_500;

interface RpcEnvelope<T> {
  result?: T;
  error?: { message?: string; status?: number };
}

/** A bridge call the server refused; `status` is the HTTP status it chose. */
export class MarsWebBridgeError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "MarsWebBridgeError";
    this.status = status;
  }
}

/** This page's own Canvas backend, holding a typed or paired key. */
function holdsCanvasRootKey(backend: Backend): boolean {
  return isCanvasRootBackend(backend) && backend.apiKey.trim().length > 0;
}

/**
 * The Canvas key for a bridge call, which goes to this page's own origin.
 *
 * 1. The key baked into the page (the launcher's), when it is the key for
 *    this origin.
 * 2. Otherwise the key typed on the API key screen or redeemed by a pairing
 *    link, which is saved on this origin's backend.
 *
 * No key goes to a bridge on another origin, and a key saved for another
 * backend (one the build points elsewhere, or a DigitalOcean session) is
 * never sent.
 */
export function getMarsBridgeHeaders(baseUrl = ""): Record<string, string> {
  if (baseUrl && !isPageOrigin(baseUrl)) {
    return {};
  }

  const bakedKey = getBakedSessionApiKey();
  if (bakedKey && isPageOrigin(getAgentServerBaseUrl())) {
    return { "X-Session-API-Key": bakedKey };
  }

  // Prefer the active backend when it holds this origin's key, so an older
  // key saved for the same origin cannot shadow the one in use.
  const active = getEffectiveLocalBackend();
  const rootBackend =
    active && holdsCanvasRootKey(active)
      ? active
      : getRegisteredBackends().find(holdsCanvasRootKey);
  if (rootBackend) {
    return { "X-Session-API-Key": rootBackend.apiKey.trim() };
  }

  return {};
}

async function rpc<T>(
  baseUrl: string,
  method: string,
  args: unknown[],
  fetchImpl: typeof fetch,
): Promise<T> {
  const response = await fetchImpl(`${baseUrl}${RPC_PREFIX}${method}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...getMarsBridgeHeaders(baseUrl),
    },
    body: JSON.stringify({ args }),
  });
  let envelope: RpcEnvelope<T> = {};
  try {
    envelope = (await response.json()) as RpcEnvelope<T>;
  } catch {
    // A non-JSON body (edge error page) falls through to the status line.
  }
  if (!response.ok) {
    throw new MarsWebBridgeError(
      envelope.error?.message ?? `${response.status} ${response.statusText}`,
      envelope.error?.status ?? response.status,
    );
  }
  return envelope.result as T;
}

/**
 * @param baseUrl Origin (and path prefix) the Agent Canvas server is on;
 *   empty means the page's own origin.
 */
export function createMarsWebBridge(
  baseUrl = "",
  fetchImpl: typeof fetch = (...params) => fetch(...params),
): MarsBridge {
  const call =
    <T>(method: string) =>
    (...args: unknown[]) =>
      rpc<T>(baseUrl, method, args, fetchImpl);
  return {
    getAuthState: call("getAuthState"),
    // A page signs in with beginSignIn and the calls after it; this one is
    // the desktop's, which opens a browser on the host.
    signInWithOAuth: async () => {
      throw new MarsWebBridgeError("Use beginSignIn in the browser.", 400);
    },
    beginSignIn: call("beginSignIn"),
    awaitSignIn: call("awaitSignIn"),
    completeSignIn: call("completeSignIn"),
    cancelSignIn: call("cancelSignIn"),
    createPairingLink: call("createPairingLink"),
    savePat: call("savePat"),
    setActiveConnection: call("setActiveConnection"),
    signOut: call("signOut"),
    listSessions: call("listSessions"),
    listAgentConfigs: call("listAgentConfigs"),
    listConfigSessions: call("listConfigSessions"),
    listSandboxSizes: call("listSandboxSizes"),
    createOpenHandsAgent: call("createOpenHandsAgent"),
    createSession: call("createSession"),
    pauseSession: call("pauseSession"),
    resumeSession: call("resumeSession"),
    destroySession: call("destroySession"),
    deleteAgentConfig: call("deleteAgentConfig"),
    openTunnel: call("openTunnel"),
    closeTunnel: call("closeTunnel"),
    getTunnel: call("getTunnel"),
  };
}

/** What `GET /mars/health` says about the bridge. */
interface MarsWebBridgeHealth {
  /** False when this server cannot pair another device (a separate MARS_WEB_KEY). */
  canPair?: boolean;
}

/** The bridge's health answer, or null when this server does not host it. */
async function readMarsWebBridgeHealth(
  baseUrl: string,
  fetchImpl: typeof fetch,
  timeoutMs: number,
): Promise<MarsWebBridgeHealth | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetchImpl(`${baseUrl}${MARS_WEB_HEALTH_PATH}`, {
      signal: controller.signal,
    });
    if (!response.ok) return null;
    // A server that answers every path with index.html is also a 200; only
    // the bridge says `{ ok: true }`.
    try {
      const body = (await response.json()) as {
        ok?: unknown;
        canPair?: unknown;
      };
      if (body?.ok !== true) return null;
      return typeof body.canPair === "boolean" ? { canPair: body.canPair } : {};
    } catch {
      return null;
    }
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** Whether the server this page came from hosts the MARS web bridge. */
export async function probeMarsWebBridge(
  baseUrl = "",
  fetchImpl: typeof fetch = (...params) => fetch(...params),
  timeoutMs = PROBE_TIMEOUT_MS,
): Promise<boolean> {
  return (
    (await readMarsWebBridgeHealth(baseUrl, fetchImpl, timeoutMs)) !== null
  );
}

/**
 * Install the web bridge as `window.marsBridge` when this page is served by
 * an Agent Canvas server that hosts it. A no-op in Electron (the preload has
 * already provided the bridge) and when the server does not offer MARS, so
 * the Managed Agents UI stays hidden exactly as before. Resolves before the
 * app renders because `getMarsBridge()` is read synchronously.
 */
export async function installMarsWebBridge(): Promise<boolean> {
  if (typeof window === "undefined" || window.marsBridge) return false;
  const health = await readMarsWebBridgeHealth(
    "",
    (...params) => fetch(...params),
    PROBE_TIMEOUT_MS,
  );
  if (!health) return false;
  const bridge = createMarsWebBridge();
  // A server that cannot pair (a separate MARS_WEB_KEY) refuses every link,
  // so the page does not offer Add another device at all.
  if (health.canPair === false) delete bridge.createPairingLink;
  window.marsBridge = bridge;
  return true;
}
