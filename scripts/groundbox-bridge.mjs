/**
 * Groundbox for the Electron desktop app: "Sign in with Groundbox" and
 * "start an agent-server in a Groundbox sandbox", exposed to the renderer
 * over IPC (see electron/preload-main.cjs, `window.groundboxBridge`).
 *
 * The `gbx_` key never reaches the page. It is kept in the app's user-data
 * folder encrypted with Electron's `safeStorage` (the OS keychain holds the
 * encryption key); where `safeStorage` is unavailable it lives only in this
 * process's memory. The renderer only learns whether a key is saved, and gets
 * back an ordinary backend: the sandbox's HTTPS URL and the session key of
 * the agent-server inside it.
 */

import {
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  DEFAULT_GROUNDBOX_API_URL,
  createGroundboxClient,
  launchAgentServer,
} from "./groundbox-api.mjs";
import {
  registerClient,
  revokeKey,
  signInWithGroundbox,
} from "./groundbox-oauth.mjs";

export const GROUNDBOX_IPC = {
  getAuthState: "groundbox:getAuthState",
  signIn: "groundbox:signIn",
  signOut: "groundbox:signOut",
  launchSandbox: "groundbox:launchSandbox",
  deleteSandbox: "groundbox:deleteSandbox",
};

const CREDENTIALS_FILENAME = "groundbox-credentials.json";
const SANDBOX_ID_PATTERN = /^sbx_[A-Za-z0-9]+$/;

/**
 * `groundbox`, `images` and `versions` from config/defaults.json. The
 * packaged app copies `config/` beside `scripts/`.
 */
export function readCanvasDefaults() {
  try {
    const file = fileURLToPath(
      new URL("../config/defaults.json", import.meta.url),
    );
    return JSON.parse(readFileSync(file, "utf-8"));
  } catch {
    return {};
  }
}

/**
 * Env wins over shipped defaults, so a private OAuth client or another
 * agent-server image can be used without rebuilding.
 */
export function readGroundboxConfig(
  env = process.env,
  defaults = readCanvasDefaults(),
) {
  const shipped = defaults.groundbox ?? {};
  const repository =
    defaults.images?.agentServer ?? "ghcr.io/openhands/agent-server";
  const version = defaults.versions?.agentServer ?? "latest";
  return {
    apiUrl:
      env.GROUNDBOX_API_URL || shipped.apiUrl || DEFAULT_GROUNDBOX_API_URL,
    oauthClientId:
      env.GROUNDBOX_OAUTH_CLIENT_ID || shipped.oauthClientId || null,
    agentServerImage:
      env.GROUNDBOX_AGENT_SERVER_IMAGE || `${repository}:${version}-python`,
  };
}

/**
 * The saved key and, when this install registered itself, its OAuth client
 * id. Only the key is encrypted; a public client id is not a secret.
 *
 * @param {object} options
 * @param {string | null} [options.userDataPath]
 * @param {Pick<import("electron").SafeStorage, "isEncryptionAvailable" | "encryptString" | "decryptString"> | null} [options.safeStorage]
 */
export function createGroundboxCredentials({
  userDataPath = null,
  safeStorage = null,
} = {}) {
  const file =
    userDataPath && safeStorage?.isEncryptionAvailable?.()
      ? path.join(userDataPath, CREDENTIALS_FILENAME)
      : null;
  let state = { apiKey: null, clientId: null };

  if (file && existsSync(file)) {
    try {
      const saved = JSON.parse(readFileSync(file, "utf-8"));
      state = {
        apiKey: saved.apiKey
          ? safeStorage.decryptString(Buffer.from(saved.apiKey, "base64"))
          : null,
        clientId: typeof saved.clientId === "string" ? saved.clientId : null,
      };
    } catch {
      // Unreadable (another machine's keychain, say): start signed out.
    }
  }

  function save() {
    if (!file) return;
    mkdirSync(path.dirname(file), { recursive: true });
    const tmp = `${file}.tmp`;
    writeFileSync(
      tmp,
      JSON.stringify({
        apiKey: state.apiKey
          ? safeStorage.encryptString(state.apiKey).toString("base64")
          : null,
        clientId: state.clientId,
      }),
      { mode: 0o600 },
    );
    renameSync(tmp, file);
  }

  return {
    isPersistent: Boolean(file),
    getApiKey: () => state.apiKey,
    getClientId: () => state.clientId,
    setApiKey(apiKey) {
      state = { ...state, apiKey };
      save();
    },
    setClientId(clientId) {
      state = { ...state, clientId };
      save();
    },
    clearApiKey() {
      state = { ...state, apiKey: null };
      if (file && !state.clientId) rmSync(file, { force: true });
      else save();
    },
  };
}

/**
 * @param {object} [options]
 * @param {string | null} [options.userDataPath]
 * @param {import("electron").SafeStorage | null} [options.safeStorage]
 * @param {(url: string) => Promise<void>} [options.openExternal]
 * @param {Record<string, string | undefined>} [options.env]
 * @param {ReturnType<typeof createGroundboxCredentials>} [options.credentials]
 * @param {typeof fetch} [options.fetchImpl]
 * @param {(ms: number) => Promise<void>} [options.sleep]
 * @param {ReturnType<typeof readCanvasDefaults>} [options.defaults] Override for tests
 */
export function createGroundboxBridge({
  userDataPath = null,
  safeStorage = null,
  openExternal = async () => {},
  env = process.env,
  credentials,
  fetchImpl = globalThis.fetch,
  sleep,
  defaults = readCanvasDefaults(),
} = {}) {
  const config = readGroundboxConfig(env, defaults);
  const store =
    credentials ?? createGroundboxCredentials({ userDataPath, safeStorage });
  const client = createGroundboxClient({
    getApiKey: store.getApiKey,
    baseUrl: config.apiUrl,
    fetchImpl,
    sleep,
  });
  const origin = new URL(config.apiUrl).origin;
  let signingIn = null;

  async function clientId() {
    if (config.oauthClientId) return config.oauthClientId;
    const saved = store.getClientId();
    if (saved) return saved;
    const id = await registerClient({ fetchImpl, origin });
    store.setClientId(id);
    return id;
  }

  return {
    getAuthState() {
      return {
        signedIn: Boolean(store.getApiKey()),
        isPersistent: store.isPersistent,
      };
    },

    /** Opens the system browser; resolves once the key is saved. */
    signIn({ signUp = false } = {}) {
      // A second click while the browser is open joins the first sign-in.
      signingIn ??= (async () => {
        try {
          const apiKey = await signInWithGroundbox({
            clientId: await clientId(),
            openExternal,
            signUp: Boolean(signUp),
            fetchImpl,
            origin,
          });
          store.setApiKey(apiKey);
          return this.getAuthState();
        } finally {
          signingIn = null;
        }
      })();
      return signingIn;
    },

    async signOut() {
      const key = store.getApiKey();
      store.clearApiKey();
      if (key) {
        await revokeKey({
          key,
          clientId: config.oauthClientId ?? store.getClientId(),
          fetchImpl,
          origin,
        });
      }
      return this.getAuthState();
    },

    /** A new sandbox running the pinned agent-server, ready to register. */
    launchSandbox() {
      return launchAgentServer({
        client,
        image: config.agentServerImage,
        fetchImpl,
        sleep,
      });
    },

    async deleteSandbox(sandboxId) {
      if (
        typeof sandboxId !== "string" ||
        !SANDBOX_ID_PATTERN.test(sandboxId)
      ) {
        throw new Error("Not a Groundbox sandbox id.");
      }
      await client.deleteSandbox(sandboxId);
    },

    /** @param {import("electron").IpcMain} ipcMain */
    registerIpc(ipcMain) {
      for (const [method, channel] of Object.entries(GROUNDBOX_IPC)) {
        ipcMain.handle(channel, (_event, ...args) => this[method](...args));
      }
    },
  };
}
