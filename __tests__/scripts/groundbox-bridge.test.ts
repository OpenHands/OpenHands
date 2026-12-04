// @vitest-environment node
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import {
  afterAll,
  afterEach,
  beforeAll,
  describe,
  expect,
  it,
  vi,
} from "vitest";
import { server as mswServer } from "#/mocks/node";

import {
  GROUNDBOX_IPC,
  createGroundboxBridge,
  createGroundboxCredentials,
  readGroundboxConfig,
} from "../../scripts/groundbox-bridge.mjs";

beforeAll(() => mswServer.close());
afterAll(() => mswServer.listen({ onUnhandledFrame: "bypass" }));

/** Reversible "encryption" so a test can tell the file holds no plain key. */
const fakeSafeStorage = {
  isEncryptionAvailable: () => true,
  encryptString: (s: string) => Buffer.from(`enc:${s}`).reverse(),
  decryptString: (b: Buffer) =>
    Buffer.from(b).reverse().toString().replace(/^enc:/, ""),
};

const dirs: string[] = [];
function tempDir() {
  const dir = mkdtempSync(path.join(tmpdir(), "gbx-bridge-"));
  dirs.push(dir);
  return dir;
}
afterEach(() => {
  for (const dir of dirs.splice(0))
    rmSync(dir, { recursive: true, force: true });
});

function json(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/** OAuth endpoints, plus a browser that consents at once. */
function fakeOAuth() {
  const calls: string[] = [];
  const fetchImpl = vi.fn(async (url: URL | string) => {
    const { pathname } = new URL(String(url));
    calls.push(pathname);
    if (pathname === "/oauth/register") return json({ client_id: "dyn-1" });
    if (pathname === "/oauth/token") return json({ access_token: "gbx_new" });
    if (pathname === "/oauth/revoke")
      return new Response(null, { status: 200 });
    return json({}, 404);
  });
  const openExternal = vi.fn(async (url: string) => {
    const authorize = new URL(url);
    const callback = new URL(authorize.searchParams.get("redirect_uri")!);
    callback.searchParams.set("code", "code-1");
    callback.searchParams.set("state", authorize.searchParams.get("state")!);
    void fetch(callback);
  });
  return {
    calls,
    fetchImpl: fetchImpl as unknown as typeof fetch,
    openExternal,
  };
}

describe("readGroundboxConfig", () => {
  it("runs the pinned agent-server image unless env overrides it", () => {
    const defaults = {
      images: { agentServer: "ghcr.io/openhands/agent-server" },
      versions: { agentServer: "1.66.0" },
      groundbox: { oauthClientId: "" },
    };
    expect(readGroundboxConfig({}, defaults)).toEqual({
      apiUrl: "https://api.groundbox.dev/v1",
      oauthClientId: null,
      agentServerImage: "ghcr.io/openhands/agent-server:1.66.0-python",
    });
    expect(
      readGroundboxConfig(
        {
          GROUNDBOX_OAUTH_CLIENT_ID: "partner",
          GROUNDBOX_AGENT_SERVER_IMAGE: "img:tag",
        },
        defaults,
      ),
    ).toMatchObject({ oauthClientId: "partner", agentServerImage: "img:tag" });
  });

  it("ships with Groundbox's verified OpenHands client", () => {
    expect(readGroundboxConfig({}).oauthClientId).toMatch(/^gbc_/);
  });

  it("ships with the image pinned in config/defaults.json", () => {
    expect(readGroundboxConfig({}).agentServerImage).toMatch(
      /^ghcr\.io\/openhands\/agent-server:\d+\.\d+\.\d+-python$/,
    );
  });
});

describe("createGroundboxCredentials", () => {
  it("keeps the key encrypted on disk and reads it back", () => {
    const dir = tempDir();
    const store = createGroundboxCredentials({
      userDataPath: dir,
      safeStorage: fakeSafeStorage,
    });
    store.setApiKey("gbx_secret");
    store.setClientId("dyn-1");

    const raw = readFileSync(
      path.join(dir, "groundbox-credentials.json"),
      "utf8",
    );
    expect(raw).not.toContain("gbx_secret");
    const reopened = createGroundboxCredentials({
      userDataPath: dir,
      safeStorage: fakeSafeStorage,
    });
    expect(reopened.isPersistent).toBe(true);
    expect(reopened.getApiKey()).toBe("gbx_secret");
    expect(reopened.getClientId()).toBe("dyn-1");
  });

  it("keeps the key in memory only without safeStorage", () => {
    const store = createGroundboxCredentials({ userDataPath: tempDir() });
    store.setApiKey("gbx_secret");
    expect(store.isPersistent).toBe(false);
    expect(store.getApiKey()).toBe("gbx_secret");
  });
});

describe("createGroundboxBridge", () => {
  it("without a shipped client, registers once and reuses it", async () => {
    const oauth = fakeOAuth();
    const dir = tempDir();
    const bridge = createGroundboxBridge({
      userDataPath: dir,
      safeStorage: fakeSafeStorage,
      openExternal: oauth.openExternal,
      fetchImpl: oauth.fetchImpl,
      env: {},
      defaults: { groundbox: { oauthClientId: "" } },
    });

    await expect(bridge.signIn()).resolves.toEqual({
      signedIn: true,
      isPersistent: true,
    });
    await bridge.signOut();
    await bridge.signIn();

    expect(oauth.calls.filter((p) => p === "/oauth/register")).toHaveLength(1);
    const clientIds = oauth.openExternal.mock.calls.map(([url]) =>
      new URL(url).searchParams.get("client_id"),
    );
    expect(clientIds).toEqual(["dyn-1", "dyn-1"]);
  });

  it("uses a configured partner client without registering", async () => {
    const oauth = fakeOAuth();
    const bridge = createGroundboxBridge({
      openExternal: oauth.openExternal,
      fetchImpl: oauth.fetchImpl,
      env: { GROUNDBOX_OAUTH_CLIENT_ID: "partner-1" },
    });

    await bridge.signIn({ signUp: true });

    expect(oauth.calls).not.toContain("/oauth/register");
    const authorize = new URL(oauth.openExternal.mock.calls[0][0]);
    expect(authorize.searchParams.get("client_id")).toBe("partner-1");
    expect(authorize.searchParams.get("prompt")).toBe("create");
  });

  it("forgets and revokes the key on sign-out", async () => {
    const oauth = fakeOAuth();
    const bridge = createGroundboxBridge({
      openExternal: oauth.openExternal,
      fetchImpl: oauth.fetchImpl,
      env: { GROUNDBOX_OAUTH_CLIENT_ID: "partner-1" },
    });
    await bridge.signIn();

    await expect(bridge.signOut()).resolves.toMatchObject({ signedIn: false });
    expect(oauth.calls.at(-1)).toBe("/oauth/revoke");
  });

  it("only deletes Groundbox sandbox ids", async () => {
    const bridge = createGroundboxBridge({ env: {} });
    await expect(bridge.deleteSandbox("../keys")).rejects.toThrow(
      "Not a Groundbox sandbox id.",
    );
  });

  it("registers one IPC handler per channel", () => {
    const handle = vi.fn();
    createGroundboxBridge({ env: {} }).registerIpc({ handle } as never);
    expect(handle.mock.calls.map(([channel]) => channel)).toEqual(
      Object.values(GROUNDBOX_IPC),
    );
  });
});
