/**
 * Sign-in providers: GitHub and Google, both with the authorization-code flow
 * and PKCE (S256), run entirely by the host. The page only ever sees the
 * provider's authorize URL; the code, verifier and provider tokens stay here,
 * and every provider token is dropped as soon as the identity is known.
 *
 * Endpoints are fixed per provider. `OH_CANVAS_AUTH_GITHUB_BASE_URL` and
 * `OH_CANVAS_AUTH_GOOGLE_BASE_URL` point a provider at a stand-in server for
 * tests and live checks; request data never chooses an endpoint.
 */

import { createHash, createPublicKey, randomBytes, verify } from "node:crypto";

import { readProviderSecret } from "./secrets.mjs";

const FETCH_TIMEOUT_MS = 10_000;
const GOOGLE_ISSUERS = ["https://accounts.google.com", "accounts.google.com"];
const JWKS_CACHE_MS = 60 * 60 * 1000;

export class ProviderError extends Error {}

export function createPkce() {
  const verifier = randomBytes(32).toString("base64url");
  const challenge = createHash("sha256").update(verifier).digest("base64url");
  return { verifier, challenge };
}

async function fetchJson(fetchImpl, url, init, what) {
  const response = await fetchImpl(url, {
    ...init,
    redirect: "error",
    signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new ProviderError(`${what} answered ${response.status}`);
  }
  return response.json();
}

function trimBase(value) {
  return value ? value.trim().replace(/\/+$/, "") : null;
}

/**
 * @param {{ clientId: string, clientSecret: string, baseUrl?: string | null, fetchImpl?: typeof fetch }} options
 */
export function createGitHubProvider({
  clientId,
  clientSecret,
  baseUrl = null,
  fetchImpl = globalThis.fetch,
}) {
  const base = trimBase(baseUrl);
  const web = base ?? "https://github.com";
  const api = base ? `${base}/api` : "https://api.github.com";
  const apiHeaders = {
    Accept: "application/vnd.github+json",
    "User-Agent": "openhands-agent-canvas",
    "X-GitHub-Api-Version": "2022-11-28",
  };

  return {
    id: "github",
    label: "GitHub",

    authorizeUrl({ state, challenge, redirectUri }) {
      const url = new URL(`${web}/login/oauth/authorize`);
      url.search = new URLSearchParams({
        client_id: clientId,
        redirect_uri: redirectUri,
        // No scope: the public profile is all a sign-in needs.
        scope: "",
        state,
        code_challenge: challenge,
        code_challenge_method: "S256",
        allow_signup: "false",
      }).toString();
      return url.href;
    },

    /** Trade the code for the person's numeric GitHub ID and profile. */
    async identify({ code, verifier, redirectUri }) {
      const grant = await fetchJson(
        fetchImpl,
        `${web}/login/oauth/access_token`,
        {
          method: "POST",
          headers: {
            Accept: "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
          },
          body: new URLSearchParams({
            client_id: clientId,
            client_secret: clientSecret,
            code,
            redirect_uri: redirectUri,
            code_verifier: verifier,
          }).toString(),
        },
        "GitHub token exchange",
      );
      if (typeof grant?.access_token !== "string") {
        // GitHub answers 200 with {error} for a bad code.
        throw new ProviderError("GitHub refused the sign-in code");
      }
      const user = await fetchJson(
        fetchImpl,
        `${api}/user`,
        {
          headers: {
            ...apiHeaders,
            Authorization: `Bearer ${grant.access_token}`,
          },
        },
        "GitHub /user",
      );
      if (!Number.isSafeInteger(user?.id) || user.id <= 0) {
        throw new ProviderError("GitHub returned no user ID");
      }
      return {
        provider: "github",
        subject: String(user.id),
        login: typeof user.login === "string" ? user.login : null,
        name: typeof user.name === "string" && user.name ? user.name : null,
        avatarUrl: typeof user.avatar_url === "string" ? user.avatar_url : null,
        email: null,
      };
    },

    /**
     * Public profile of a GitHub login, for "is this who you mean?" before
     * an invite. Null when GitHub has no such user.
     */
    lookupUser(login) {
      return publicUser(`users/${encodeURIComponent(login)}`);
    },

    /** The same public profile by numeric ID, for members who never signed in. */
    lookupUserById(id) {
      return publicUser(`user/${encodeURIComponent(id)}`);
    },
  };

  async function publicUser(path) {
    const response = await fetchImpl(`${api}/${path}`, {
      headers: apiHeaders,
      redirect: "error",
      signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
    });
    if (response.status === 404) return null;
    if (!response.ok) {
      throw Object.assign(
        new ProviderError(`GitHub user lookup answered ${response.status}`),
        { status: response.status },
      );
    }
    const user = await response.json();
    if (!Number.isSafeInteger(user?.id)) return null;
    return {
      id: String(user.id),
      login: user.login,
      name: user.name ?? null,
      avatar_url: user.avatar_url ?? null,
      html_url: user.html_url ?? `https://github.com/${user.login}`,
    };
  }
}

/**
 * @param {{ clientId: string, clientSecret: string, baseUrl?: string | null, fetchImpl?: typeof fetch, now?: () => number }} options
 */
export function createGoogleProvider({
  clientId,
  clientSecret,
  baseUrl = null,
  fetchImpl = globalThis.fetch,
  now = Date.now,
}) {
  const base = trimBase(baseUrl);
  const endpoints = base
    ? {
        authorize: `${base}/o/oauth2/v2/auth`,
        token: `${base}/token`,
        certs: `${base}/oauth2/v3/certs`,
        issuers: [base],
      }
    : {
        authorize: "https://accounts.google.com/o/oauth2/v2/auth",
        token: "https://oauth2.googleapis.com/token",
        certs: "https://www.googleapis.com/oauth2/v3/certs",
        issuers: GOOGLE_ISSUERS,
      };
  let jwks = null;

  async function signingKey(kid) {
    if (!jwks || now() - jwks.at > JWKS_CACHE_MS || !jwks.keys.has(kid)) {
      const body = await fetchJson(
        fetchImpl,
        endpoints.certs,
        {},
        "Google certs",
      );
      const keys = new Map();
      for (const jwk of body?.keys ?? []) {
        if (jwk?.kty === "RSA" && typeof jwk.kid === "string")
          keys.set(jwk.kid, jwk);
      }
      jwks = { at: now(), keys };
    }
    const jwk = jwks.keys.get(kid);
    if (!jwk) throw new ProviderError("Google ID token names an unknown key");
    return createPublicKey({ key: jwk, format: "jwk" });
  }

  async function verifyIdToken(idToken, nonce) {
    const parts = String(idToken).split(".");
    if (parts.length !== 3)
      throw new ProviderError("Malformed Google ID token");
    const header = JSON.parse(Buffer.from(parts[0], "base64url").toString());
    if (header.alg !== "RS256")
      throw new ProviderError("Unexpected ID token algorithm");
    const key = await signingKey(header.kid);
    const ok = verify(
      "sha256",
      Buffer.from(`${parts[0]}.${parts[1]}`),
      key,
      Buffer.from(parts[2], "base64url"),
    );
    if (!ok) throw new ProviderError("Google ID token signature is invalid");
    const claims = JSON.parse(Buffer.from(parts[1], "base64url").toString());
    const t = Math.floor(now() / 1000);
    const audiences = Array.isArray(claims.aud) ? claims.aud : [claims.aud];
    if (
      !endpoints.issuers.includes(claims.iss) ||
      !audiences.includes(clientId) ||
      (audiences.length > 1 && claims.azp !== clientId) ||
      (claims.azp !== undefined && claims.azp !== clientId) ||
      typeof claims.exp !== "number" ||
      claims.exp + 60 < t ||
      typeof claims.iat !== "number" ||
      claims.iat - 60 > t ||
      claims.nonce !== nonce ||
      typeof claims.sub !== "string" ||
      !claims.sub
    ) {
      throw new ProviderError(
        "Google ID token claims do not match this sign-in",
      );
    }
    return claims;
  }

  return {
    id: "google",
    label: "Google",
    usesNonce: true,

    authorizeUrl({ state, challenge, redirectUri, nonce }) {
      const url = new URL(endpoints.authorize);
      url.search = new URLSearchParams({
        client_id: clientId,
        redirect_uri: redirectUri,
        response_type: "code",
        scope: "openid email profile",
        state,
        nonce,
        code_challenge: challenge,
        code_challenge_method: "S256",
        prompt: "select_account",
      }).toString();
      return url.href;
    },

    async identify({ code, verifier, redirectUri, nonce }) {
      const grant = await fetchJson(
        fetchImpl,
        endpoints.token,
        {
          method: "POST",
          headers: { "Content-Type": "application/x-www-form-urlencoded" },
          body: new URLSearchParams({
            grant_type: "authorization_code",
            code,
            client_id: clientId,
            client_secret: clientSecret,
            redirect_uri: redirectUri,
            code_verifier: verifier,
          }).toString(),
        },
        "Google token exchange",
      );
      if (typeof grant?.id_token !== "string") {
        throw new ProviderError("Google returned no ID token");
      }
      const claims = await verifyIdToken(grant.id_token, nonce);
      const email =
        typeof claims.email === "string"
          ? claims.email.trim().toLowerCase()
          : null;
      return {
        provider: "google",
        subject: claims.sub,
        login: email,
        name:
          typeof claims.name === "string" && claims.name ? claims.name : null,
        avatarUrl: typeof claims.picture === "string" ? claims.picture : null,
        email,
        emailVerified: claims.email_verified === true,
      };
    },
  };
}

/**
 * The providers this host offers. Each needs its client id (environment) and
 * its client secret, read from the OS keyring only (see secrets.mjs); a
 * provider whose secret is missing or unreadable stays off, the others are
 * unaffected.
 *
 * @param {Record<string, string | undefined>} env
 * @param {{ fetchImpl?: typeof fetch, keyring?: { read: (account: string) => string | null, label?: string } | null, keyringMissing?: string, log?: (m: string) => void }} [options]
 */
export function resolveProviders(
  env,
  {
    fetchImpl = globalThis.fetch,
    keyring = null,
    keyringMissing = "there is no keyring.",
    log = () => {},
  } = {},
) {
  const providers = new Map();
  /** @param {"github" | "google"} id */
  const credentials = (id) => {
    const clientId = env[`OH_CANVAS_${id.toUpperCase()}_CLIENT_ID`]?.trim();
    if (!clientId) return null;
    if (!keyring) {
      log(`${id} sign-in is off: ${keyringMissing}`);
      return null;
    }
    const secret = readProviderSecret(id, keyring);
    if (!secret.value) {
      log(
        `${id} sign-in is off: ${secret.reason} in ${keyring.label ?? "the keyring"} (node auth/secrets.mjs set ${id}-client-secret).`,
      );
      return null;
    }
    return { clientId, clientSecret: secret.value };
  };
  const github = credentials("github");
  if (github) {
    providers.set(
      "github",
      createGitHubProvider({
        ...github,
        baseUrl: env.OH_CANVAS_AUTH_GITHUB_BASE_URL,
        fetchImpl,
      }),
    );
  }
  const google = credentials("google");
  if (google) {
    providers.set(
      "google",
      createGoogleProvider({
        ...google,
        baseUrl: env.OH_CANVAS_AUTH_GOOGLE_BASE_URL,
        fetchImpl,
      }),
    );
  }
  return providers;
}
