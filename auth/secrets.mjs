#!/usr/bin/env node
/**
 * The GitHub and Google OAuth client secrets live in the operating system's
 * keyring and nowhere else: the macOS Keychain, or the Secret Service through
 * `secret-tool` on Linux (scripts/mars-secret-store.mjs drives both). Not the
 * environment, not the encrypted secrets file, not memory. With no keyring,
 * or no readable entry, that provider's sign-in stays off; each provider is
 * checked on its own.
 *
 * Store or check a secret (the value comes on stdin, never on the command
 * line):
 *
 *   node auth/secrets.mjs set github-client-secret
 *   node auth/secrets.mjs set google-client-secret
 *   node auth/secrets.mjs status
 *
 * Run it as the user the Canvas host runs as, in the same session, so it
 * reaches the keyring the host will read. On Linux that means the same
 * `DBUS_SESSION_BUS_ADDRESS` and an unlocked keyring.
 *
 * The token signing key is not one of these: the host makes it itself and
 * keeps it in its usual secret store (tokens.mjs). `set signing-key` pins
 * one there; `status` exits 1 when any lookup fails.
 */

import { existsSync } from "node:fs";
import { homedir } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";

import {
  openOsKeychain,
  openSecretStore,
} from "../scripts/mars-secret-store.mjs";
import { SIGNING_KEY_ACCOUNT } from "./tokens.mjs";

/** Keyring account for each provider's client secret. */
export const PROVIDER_SECRETS = {
  github: "canvas-auth-github-client-secret",
  google: "canvas-auth-google-client-secret",
};

/** Retired: the provider client secrets are never read from the environment. */
const RETIRED_SECRET_ENV_NAMES = [
  "OH_CANVAS_GITHUB_CLIENT_SECRET",
  "OH_CANVAS_GOOGLE_CLIENT_SECRET",
];

/** Kept by the auth-owning process alone: a pinned token signing key. */
export const SIGNING_KEY_ENV_NAME = "OH_CANVAS_AUTH_SIGNING_KEY";

/** The environment a child process gets: the same, minus every auth secret. */
export function withoutAuthSecrets(env) {
  const copy = { ...env };
  dropAuthSecrets(copy);
  return copy;
}

/**
 * For a launcher: take every auth secret out of `env` (its own
 * `process.env`) and return what the sign-in process alone should be given
 * back in its spawn environment: the signing-key override, if set.
 */
export function takeAuthSecrets(env) {
  const signingKey = env[SIGNING_KEY_ENV_NAME];
  dropAuthSecrets(env);
  return signingKey ? { [SIGNING_KEY_ENV_NAME]: signingKey } : {};
}

/**
 * Remove every auth secret from `env` in place. A launcher calls it on its
 * own `process.env` first thing, after keeping what the sign-in process
 * needs, so no tool it runs (secret-tool included) inherits a secret.
 */
export function dropAuthSecrets(env) {
  for (const name of [...RETIRED_SECRET_ENV_NAMES, SIGNING_KEY_ENV_NAME]) {
    delete env[name];
  }
}

/**
 * Why this host has no keyring, in words that say what to fix.
 *
 * @param {{ env?: Record<string, string | undefined>, platform?: string }} [options]
 */
export function missingKeyringReason({
  env = process.env,
  platform = process.platform,
} = {}) {
  if (platform === "darwin") {
    return "the macOS Keychain tool /usr/bin/security is missing.";
  }
  if (platform === "linux") {
    return env.DBUS_SESSION_BUS_ADDRESS
      ? "secret-tool is not installed (Debian/Ubuntu: apt install libsecret-tools, plus a Secret Service such as gnome-keyring)."
      : "there is no D-Bus session (DBUS_SESSION_BUS_ADDRESS is unset). Run the host in a session with an unlocked Secret Service, e.g. gnome-keyring-daemon --unlock --components=secrets.";
  }
  return `there is no supported keyring on ${platform}.`;
}

/**
 * A provider's client secret from the keyring, or a fixed reason there is
 * none. Never the keyring tool's own error text: it is not ours to log.
 *
 * @param {keyof typeof PROVIDER_SECRETS} provider
 * @param {{ read: (account: string) => string | null } | null} keyring
 * @returns {{ value: string } | { value: null, reason: string }}
 */
export function readProviderSecret(provider, keyring) {
  if (!keyring) return { value: null, reason: "no keyring" };
  let value;
  try {
    value = keyring.read(PROVIDER_SECRETS[provider])?.trim();
  } catch {
    return { value: null, reason: "keyring refused access" };
  }
  return value ? { value } : { value: null, reason: "entry missing" };
}

/** Where the host keeps its auth state; matches resolveAuthConfig. */
export function authStateDir(env) {
  return (
    env.OH_CANVAS_AUTH_STATE_DIR?.trim() ||
    env.OH_CANVAS_SAFE_STATE_DIR?.trim() ||
    path.join(homedir(), ".openhands", "agent-canvas")
  );
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8").trim();
}

const SET_NAMES = {
  "github-client-secret": "github",
  "google-client-secret": "google",
};

async function main(argv) {
  // Values come on stdin; nothing this command runs inherits a sign-in secret.
  dropAuthSecrets(process.env);
  const keyring = openOsKeychain({ env: process.env, exists: existsSync });
  const out = console.log;
  const err = console.error;
  const [command, name] = argv;
  const known =
    command === "status" ||
    (command === "set" && (name in SET_NAMES || name === "signing-key"));
  if (!known) {
    err(
      `usage: secrets.mjs status | set <${[...Object.keys(SET_NAMES), "signing-key"].join("|")}>`,
    );
    return 2;
  }
  // The signing key is not a provider secret: it lives in the host's usual
  // secret store (keyring, else the OH_SECRET_KEY file), as tokens.mjs reads it.
  const hostStore = () =>
    openSecretStore({ env: process.env, dir: authStateDir(process.env) });
  if (command === "status") {
    let failed = !keyring;
    out(
      keyring
        ? `keyring: ${keyring.label}`
        : `No keyring: ${missingKeyringReason()}`,
    );
    for (const provider of /** @type {const} */ (["github", "google"])) {
      const found = readProviderSecret(provider, keyring);
      if (!found.value) failed = true;
      out(
        `${provider}-client-secret (${PROVIDER_SECRETS[provider]}): ${
          found.value ? "stored" : found.reason
        }`,
      );
    }
    const store = hostStore();
    let signingKey;
    try {
      signingKey = store.read(SIGNING_KEY_ACCOUNT)
        ? "stored"
        : "entry missing (the host makes one)";
    } catch {
      signingKey = "store refused access";
      failed = true;
    }
    out(
      `signing-key (${SIGNING_KEY_ACCOUNT}): ${signingKey} in ${store.label}`,
    );
    return failed ? 1 : 0;
  }
  const value = await readStdin();
  if (!value) {
    err("Give the value on stdin.");
    return 1;
  }
  if (name === "signing-key") {
    const store = hostStore();
    if (!store.isPersistent) {
      err(
        "No persistent secret store: start a keyring session or set OH_SECRET_KEY.",
      );
      return 1;
    }
    try {
      store.write(SIGNING_KEY_ACCOUNT, value);
    } catch {
      err(`${store.label} refused to save the signing key.`);
      return 1;
    }
    out(`signing-key stored in ${store.label}.`);
    return 0;
  }
  if (!keyring) {
    err(`No keyring: ${missingKeyringReason()}`);
    return 1;
  }
  try {
    keyring.write(PROVIDER_SECRETS[SET_NAMES[name]], value);
  } catch {
    err(
      `${keyring.label} refused to save ${name}. Is the keyring unlocked for this user?`,
    );
    return 1;
  }
  out(`${name} stored in ${keyring.label}.`);
  return 0;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  process.exitCode = await main(process.argv.slice(2));
}
