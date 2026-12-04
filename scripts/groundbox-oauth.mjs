/**
 * "Sign in with Groundbox": OAuth 2.1 authorization code with PKCE (S256)
 * against https://api.groundbox.dev, as a public client with no secret.
 *
 * The redirect lands on a loopback listener on an OS-assigned port.
 * Groundbox matches redirect URIs exactly, except loopback ones
 * (`http://127.0.0.1` / `http://localhost`), where any port is accepted, so
 * one registered `http://127.0.0.1/callback` covers every port.
 *
 * The client id is the one configured for this build (`groundbox.oauthClientId`
 * in config/defaults.json, or GROUNDBOX_OAUTH_CLIENT_ID); without one, the app
 * registers itself once through dynamic client registration (RFC 7591) and
 * reuses that id.
 *
 * The token Groundbox returns is a plain `gbx_` API key: no expiry, no
 * refresh token. Signing out revokes it (RFC 7009).
 */

import { createHash, randomBytes, randomUUID } from "node:crypto";
import { createServer } from "node:http";

export const GROUNDBOX_API_ORIGIN = "https://api.groundbox.dev";
export const GROUNDBOX_OAUTH_SCOPES = "sandboxes:read sandboxes:write";
export const GROUNDBOX_CLIENT_NAME = "OpenHands Agent Canvas";

const CALLBACK_PATH = "/callback";
const LOOPBACK_HOST = "127.0.0.1";
/** What a configured client registers; the port is not part of the match. */
export const GROUNDBOX_REDIRECT_URI = `http://${LOOPBACK_HOST}${CALLBACK_PATH}`;
const SIGN_IN_TIMEOUT_MS = 5 * 60 * 1000;
const API_KEY_PREFIX = "gbx_";

const DONE_PAGE = (title, detail) => `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>${title}</title>
<style>
  body { font-family: ui-sans-serif, system-ui, sans-serif; background: #0b0e14;
         color: #e6e6e6; display: grid; place-items: center; height: 100vh; margin: 0; }
  .card { text-align: center; max-width: 26rem; padding: 2rem; }
  h1 { font-size: 1.1rem; font-weight: 600; }
  p { color: #9aa0aa; font-size: .9rem; line-height: 1.5; }
</style></head>
<body><div class="card"><h1>${title}</h1><p>${detail}</p></div></body>
</html>`;

const SUCCESS_PAGE = DONE_PAGE(
  "Signed in to Groundbox",
  "You can close this tab and return to OpenHands.",
);
const FAILURE_PAGE = DONE_PAGE(
  "Groundbox sign-in did not finish",
  "Return to OpenHands and try again.",
);

const base64url = (buffer) => buffer.toString("base64url");

/** A PKCE verifier (43 chars) and its S256 challenge. */
export function createPkcePair() {
  const verifier = base64url(randomBytes(32));
  const challenge = base64url(createHash("sha256").update(verifier).digest());
  return { verifier, challenge };
}

/**
 * @param {object} options
 * @param {string} options.clientId
 * @param {string} options.redirectUri
 * @param {string} options.state
 * @param {string} options.codeChallenge
 * @param {boolean} [options.signUp] Open on the sign-up page (new users)
 * @param {string} [options.origin]
 */
export function buildAuthorizeUrl({
  clientId,
  redirectUri,
  state,
  codeChallenge,
  signUp = false,
  origin = GROUNDBOX_API_ORIGIN,
}) {
  const url = new URL("/oauth/authorize", origin);
  url.searchParams.set("response_type", "code");
  url.searchParams.set("client_id", clientId);
  url.searchParams.set("redirect_uri", redirectUri);
  url.searchParams.set("scope", GROUNDBOX_OAUTH_SCOPES);
  url.searchParams.set("state", state);
  url.searchParams.set("code_challenge", codeChallenge);
  url.searchParams.set("code_challenge_method", "S256");
  if (signUp) url.searchParams.set("prompt", "create");
  return url.toString();
}

async function readOAuthError(response, fallback) {
  try {
    const body = await response.json();
    if (typeof body?.error === "string") return `${fallback} (${body.error})`;
  } catch {
    // Not JSON; the status is all there is.
  }
  return `${fallback} (HTTP ${response.status})`;
}

/**
 * Register this app as a public OAuth client (RFC 7591). Used only when the
 * build has no configured client id.
 *
 * @returns {Promise<string>} The new client id
 */
export async function registerClient({
  fetchImpl = globalThis.fetch,
  origin = GROUNDBOX_API_ORIGIN,
} = {}) {
  const response = await fetchImpl(new URL("/oauth/register", origin), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      client_name: GROUNDBOX_CLIENT_NAME,
      redirect_uris: [GROUNDBOX_REDIRECT_URI],
      grant_types: ["authorization_code"],
      response_types: ["code"],
      token_endpoint_auth_method: "none",
    }),
  });
  if (!response.ok) {
    throw new Error(
      await readOAuthError(response, "Groundbox did not register OpenHands"),
    );
  }
  const body = await response.json();
  if (typeof body?.client_id !== "string" || !body.client_id) {
    throw new Error("Groundbox returned no client id.");
  }
  return body.client_id;
}

/**
 * Trade the authorization code for the API key.
 *
 * @returns {Promise<string>} A `gbx_` API key
 */
export async function exchangeCode({
  clientId,
  code,
  verifier,
  redirectUri,
  fetchImpl = globalThis.fetch,
  origin = GROUNDBOX_API_ORIGIN,
}) {
  const response = await fetchImpl(new URL("/oauth/token", origin), {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({
      grant_type: "authorization_code",
      code,
      redirect_uri: redirectUri,
      client_id: clientId,
      code_verifier: verifier,
    }).toString(),
  });
  if (!response.ok) {
    throw new Error(
      await readOAuthError(response, "Groundbox did not issue a key"),
    );
  }
  const body = await response.json();
  const key = body?.access_token;
  if (typeof key !== "string" || !key.startsWith(API_KEY_PREFIX)) {
    throw new Error("Groundbox returned no API key.");
  }
  return key;
}

/**
 * Run the whole sign-in: listen on loopback, open the system browser on the
 * consent page, wait for the redirect, exchange the code.
 *
 * @param {object} options
 * @param {string} options.clientId
 * @param {(url: string) => Promise<void>} options.openExternal
 * @param {boolean} [options.signUp]
 * @param {number} [options.timeoutMs]
 * @param {typeof fetch} [options.fetchImpl]
 * @param {string} [options.origin]
 * @returns {Promise<string>} A `gbx_` API key
 */
export async function signInWithGroundbox({
  clientId,
  openExternal,
  signUp = false,
  timeoutMs = SIGN_IN_TIMEOUT_MS,
  fetchImpl = globalThis.fetch,
  origin = GROUNDBOX_API_ORIGIN,
}) {
  const state = randomUUID();
  const { verifier, challenge } = createPkcePair();
  const server = createServer();
  let redirectUri = "";

  const code = new Promise((resolve, reject) => {
    server.on("request", (req, res) => {
      const url = new URL(req.url ?? "/", `http://${LOOPBACK_HOST}`);
      if (req.method !== "GET" || url.pathname !== CALLBACK_PATH) {
        res.writeHead(404).end();
        return;
      }
      // A stray request (a prefetch, another tab) must not end the sign-in.
      if (url.searchParams.get("state") !== state) {
        res.writeHead(400).end();
        return;
      }
      const error = url.searchParams.get("error");
      const value = url.searchParams.get("code");
      res.writeHead(error || !value ? 400 : 200, {
        "Content-Type": "text/html; charset=utf-8",
      });
      res.end(error || !value ? FAILURE_PAGE : SUCCESS_PAGE);
      if (error === "access_denied") {
        reject(new Error("Groundbox sign-in was cancelled."));
      } else if (error || !value) {
        reject(new Error(`Groundbox sign-in failed (${error ?? "no code"}).`));
      } else {
        resolve(value);
      }
    });
  });

  const failed = new Promise((_, reject) => server.on("error", reject));
  let timer;
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(
      () => reject(new Error("Timed out waiting for Groundbox sign-in.")),
      timeoutMs,
    );
    timer.unref?.();
  });

  try {
    await Promise.race([
      new Promise((resolve) => server.listen(0, LOOPBACK_HOST, resolve)),
      failed,
    ]);
    const { port } = /** @type {import("node:net").AddressInfo} */ (
      server.address()
    );
    redirectUri = `http://${LOOPBACK_HOST}:${port}${CALLBACK_PATH}`;
    await openExternal(
      buildAuthorizeUrl({
        clientId,
        redirectUri,
        state,
        codeChallenge: challenge,
        signUp,
        origin,
      }),
    );
    const value = await Promise.race([code, failed, timeout]);
    return await exchangeCode({
      clientId,
      code: value,
      verifier,
      redirectUri,
      fetchImpl,
      origin,
    });
  } finally {
    clearTimeout(timer);
    server.close();
  }
}

/**
 * Revoke a key on sign-out. Best effort: a failed revoke must not keep the
 * local copy around.
 */
export async function revokeKey({
  key,
  clientId,
  fetchImpl = globalThis.fetch,
  origin = GROUNDBOX_API_ORIGIN,
}) {
  try {
    const body = new URLSearchParams({ token: key });
    if (clientId) body.set("client_id", clientId);
    await fetchImpl(new URL("/oauth/revoke", origin), {
      method: "POST",
      headers: { "Content-Type": "application/x-www-form-urlencoded" },
      body: body.toString(),
    });
  } catch {
    // Offline on sign-out; the local key is still forgotten.
  }
}
