/**
 * For the dev launchers, with member sign-in on (`--members`): the front
 * takes the ingress's port with the routes the ingress had, so every port a
 * browser, the verify harness or an agent uses stays the same. People sign
 * in; agents use keys a write member makes on the Members page; scripts may
 * still bring the stack's session key, which the front passes on for the
 * agent-server to check. On loopback, the launcher prints a one-time sign-in
 * link for this computer (localSignInLink).
 */

import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { resolveAuthConfig } from "../auth/index.mjs";
import { authStateDir } from "../auth/secrets.mjs";
import { openMemberStore } from "../auth/store.mjs";
import { loadSigningKey } from "../auth/tokens.mjs";
import { DEFAULT_BIND_HOST } from "../scripts/bind-host.mjs";
import { openSecretStore } from "../scripts/mars-secret-store.mjs";

/** The script a launcher runs as its public entry point. */
export const FRONT_SCRIPT = join(
  dirname(fileURLToPath(import.meta.url)),
  "server.mjs",
);

/**
 * Where pages (the static or Vite server) listen: behind the front, on
 * loopback only, so there is no way in that skips sign-in.
 *
 * @param {{ members?: boolean, bindHost: string }} config
 */
export function pagesHost(config) {
  return config.members ? DEFAULT_BIND_HOST : config.bindHost;
}

/**
 * The agent server's trust in the front's tokens (`OH_AUTH_PUBLIC_KEYS_0_*`):
 * the public half of the signing key the front will load from the same
 * store, so the agent server needs a member's or agent's token from its
 * first request. A trust already set (a deployment, the verify stand-in)
 * stays.
 *
 * @param {Record<string, string | undefined>} env The front's environment
 * @param {{ host: string, port: number }} bind Where the front listens
 */
export function agentServerTrust(env, { host, port }) {
  if (env.OH_AUTH_PUBLIC_KEYS_0_KID) return {};
  const { publicOrigin } = resolveAuthConfig({ env, host, port });
  const log = (message) => console.warn(`[front] ${message}`);
  const key = loadSigningKey({
    env,
    secretStore: openSecretStore({ env, dir: authStateDir(env), log }),
    log,
  });
  return {
    OH_AUTH_PUBLIC_KEYS_0_KID: key.kid,
    OH_AUTH_PUBLIC_KEYS_0_PUBLIC_KEY: JSON.stringify(key.publicJwk),
    OH_AUTH_PUBLIC_KEYS_0_ISSUER: publicOrigin,
    OH_AUTH_PUBLIC_KEYS_0_AUDIENCE: "agent-server",
  };
}

/**
 * A one-time link that signs this computer's own write member in, for a
 * front on loopback; null otherwise (a public front has providers instead).
 *
 * @param {Record<string, string | undefined>} env The front's environment
 * @param {{ host: string, port: number }} bind Where the front listens
 */
export function localSignInLink(env, { host, port }) {
  const { publicOrigin, localLink } = resolveAuthConfig({ env, host, port });
  if (!localLink) return null;
  const store = openMemberStore({ dir: authStateDir(env) });
  try {
    return `${publicOrigin}/auth/local?link=${store.createLocalLink()}`;
  } finally {
    store.close();
  }
}

/**
 * What the front gets on top of the launcher's environment: where the
 * members database lives and the settings key that keeps the signing key.
 * `secrets` is what the launcher took out of its own environment at start
 * (auth/secrets.mjs takeAuthSecrets): only the front gets it back.
 *
 * @param {{ stateDir?: string | null, secretKey?: string | null }} config
 * @param {Record<string, string>} [secrets]
 */
export function frontEnv(config, secrets = {}) {
  return {
    ...(config.stateDir ? { OH_CANVAS_AUTH_STATE_DIR: config.stateDir } : {}),
    ...(config.secretKey ? { OH_SECRET_KEY: config.secretKey } : {}),
    ...secrets,
  };
}
