// @vitest-environment node
import { spawn, spawnSync } from "node:child_process";
import { createPublicKey, generateKeyPairSync, verify } from "node:crypto";
import { mkdtempSync, readFileSync } from "node:fs";
import { EventEmitter } from "node:events";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  afterEach,
  beforeAll,
  afterAll,
  describe,
  expect,
  it,
  vi,
} from "vitest";

import {
  createCanvasAuth,
  resolveAuthConfig,
  safeReturnPath,
} from "../../auth/index.mjs";
import { takeAuthSecrets, withoutAuthSecrets } from "../../auth/secrets.mjs";
import { openMemberStore } from "../../auth/store.mjs";
import {
  createEncryptedFileStore,
  createMemoryStore,
} from "../../scripts/mars-secret-store.mjs";
import { server as mswServer } from "#/mocks/node";
import {
  STAND_IN_CLIENT_SECRET,
  startProviderStandIn,
} from "./canvas-auth-stand-in.mjs";
import { createTestKeyring } from "./test-keyring.mjs";

type StandIn = Awaited<ReturnType<typeof startProviderStandIn>>;
type Auth = ReturnType<typeof createCanvasAuth>;

const ENGEL = {
  id: 900001,
  login: "enyst",
  name: "Engel",
  avatar_url: "https://avatars.example/e",
};
const ROSA = {
  id: 4242,
  login: "rosa",
  name: "Rosa",
  avatar_url: "https://avatars.example/r",
};
const MALLORY = {
  id: 666,
  login: "mallory",
  name: "Mallory",
  avatar_url: null,
};
const LEGACY_KEY = "legacy-session-key";

/** Make an agent and its key as a write member does on the Members page. */
async function makeKey(
  writer: ReturnType<typeof browser>,
  role: "read" | "write",
  name = `${role} agent`,
) {
  const response = await writer.post("/auth/agents", { name, role });
  expect(response.status).toBe(201);
  return (await response.json()) as {
    member: { id: string; display_name: string; role: string };
    secret: string;
  };
}

/** Revoke an agent's key the one way there is: disable the agent. */
const disableAgent = (
  writer: ReturnType<typeof browser>,
  agent: { member: { id: string } },
) =>
  writer.patch(`/auth/members/${encodeURIComponent(agent.member.id)}`, {
    status: "disabled",
  });

let standIn: StandIn;

// These tests talk to real local servers, so the app's request mocks step aside.
beforeAll(async () => {
  mswServer.close();
  standIn = await startProviderStandIn();
});
afterAll(async () => {
  await standIn.close();
  mswServer.listen({ onUnhandledFrame: "bypass" });
});

interface Host {
  origin: string;
  auth: Auth;
  stateDir: string;
  /** What reached the agent-server stand-in behind the host. */
  toAgentServer: {
    method: string;
    url: string;
    key: string | undefined;
    authorization: string | undefined;
    cookie: string | undefined;
  }[];
  close: () => Promise<void>;
}

const hosts: Host[] = [];
afterEach(async () => {
  while (hosts.length) await hosts.pop()!.close();
});

/** A test keyring holding both stand-in client secrets. */
function keyringWithSecrets() {
  const { keyring } = createTestKeyring();
  keyring.write("canvas-auth-github-client-secret", STAND_IN_CLIENT_SECRET);
  keyring.write("canvas-auth-google-client-secret", STAND_IN_CLIENT_SECRET);
  return keyring;
}

async function startHost(
  extraEnv: Record<string, string> = {},
  {
    keyring = keyringWithSecrets(),
    secretStore = createMemoryStore(),
    log = () => {},
    fetchImpl = globalThis.fetch,
  }: {
    keyring?: ReturnType<typeof createTestKeyring>["keyring"] | null;
    secretStore?: {
      read: (account: string) => string | null;
      write: (account: string, value: string) => unknown;
      isPersistent: boolean;
    };
    log?: (m: string) => void;
    fetchImpl?: typeof fetch;
  } = {},
): Promise<Host> {
  const stateDir =
    extraEnv.OH_CANVAS_AUTH_STATE_DIR ??
    mkdtempSync(join(tmpdir(), "canvas-auth-"));
  const toAgentServer: Host["toAgentServer"] = [];
  let auth: Auth | null = null;
  const server: Server = createServer((req, res) => {
    if (auth!.handleHttp(req, res)) return;
    if ((req.url ?? "").startsWith("/api/")) {
      if (auth!.gateAgentServer(req, res)) return;
      toAgentServer.push({
        method: req.method!,
        url: req.url!,
        key: req.headers["x-session-api-key"] as string | undefined,
        authorization: req.headers.authorization,
        cookie: req.headers.cookie,
      });
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end("{}");
      return;
    }
    if (auth!.guardPage(req, res)) return;
    res.writeHead(200, { "Content-Type": "text/html" });
    res.end("<html>app</html>");
  });
  await new Promise<void>((done) => server.listen(0, "127.0.0.1", done));
  const port = (server.address() as { port: number }).port;
  const env = {
    OH_CANVAS_AUTH_STATE_DIR: stateDir,
    OH_CANVAS_GITHUB_CLIENT_ID: "gh-client",
    OH_CANVAS_AUTH_GITHUB_BASE_URL: standIn.githubBase,
    OH_CANVAS_GOOGLE_CLIENT_ID: "google-client",
    OH_CANVAS_AUTH_GOOGLE_BASE_URL: standIn.googleBase,
    OH_CANVAS_FIRST_MEMBER: `github:${ENGEL.id}`,
    ...extraEnv,
  };
  const config = resolveAuthConfig({ env, host: "127.0.0.1", port });
  auth = createCanvasAuth({
    env,
    config: config!,
    secretStore,
    keyring,
    log,
    fetchImpl,
  });
  const host: Host = {
    origin: `http://127.0.0.1:${port}`,
    auth,
    stateDir,
    toAgentServer,
    close: async () => {
      await new Promise((done) => server.close(done));
      auth!.dispose();
    },
  };
  hosts.push(host);
  return host;
}

/** A browser: keeps the session cookie and sends Origin + X-OH-Auth on writes. */
function browser(host: Host) {
  let cookie: string | null = null;
  const send = async (
    method: string,
    path: string,
    body?: unknown,
    headers: Record<string, string> = {},
  ) => {
    const response = await fetch(`${host.origin}${path}`, {
      method,
      redirect: "manual",
      headers: {
        ...(cookie ? { Cookie: cookie } : {}),
        ...(method === "GET"
          ? {}
          : {
              Origin: host.origin,
              "X-OH-Auth": "1",
              "Content-Type": "application/json",
            }),
        ...headers,
      },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const setCookie = response.headers.get("set-cookie");
    if (setCookie) {
      const pair = setCookie.split(";")[0];
      cookie = pair.endsWith("=") ? null : pair;
    }
    return response;
  };
  return {
    send,
    get: (path: string, headers?: Record<string, string>) =>
      send("GET", path, undefined, headers),
    post: (path: string, body?: unknown, headers?: Record<string, string>) =>
      send("POST", path, body ?? {}, headers),
    patch: (path: string, body: unknown) => send("PATCH", path, body),
    del: (path: string) => send("DELETE", path),
    get cookie() {
      return cookie;
    },
    /** Run the whole provider round trip; returns the callback response. */
    async signIn(
      provider: "github" | "google",
      user: object,
      { invite }: { invite?: string } = {},
    ) {
      standIn.signInAs(provider, user);
      const begin = await this.post(`/auth/${provider}/begin`, {
        invite,
        return_to: "/conversations/abc",
      });
      if (!begin.ok) return begin;
      const { authorize_url } = await begin.json();
      const atProvider = await fetch(authorize_url, { redirect: "manual" });
      const callback = new URL(atProvider.headers.get("location")!);
      return send("GET", callback.pathname + callback.search);
    },
  };
}

async function signedInWriter(host: Host) {
  const engel = browser(host);
  const response = await engel.signIn("github", ENGEL);
  expect(response.status).toBe(302);
  return engel;
}

/** Turn Guest on, as a write member does on the Members page. */
async function turnGuestOn(writer: ReturnType<typeof browser>) {
  const response = await writer.patch("/auth/members/guest", {
    status: "active",
  });
  expect(response.status).toBe(200);
}

async function invite(by: ReturnType<typeof browser>, body: object) {
  const response = await by.post("/auth/invites", body);
  expect(response.status).toBe(201);
  const created = await response.json();
  return {
    ...created,
    secret: new URL(created.url).hash.replace("#invite=", ""),
  };
}

function decodeJwt(token: string) {
  const [header, payload] = token
    .split(".")
    .slice(0, 2)
    .map((part) => JSON.parse(Buffer.from(part, "base64url").toString()));
  return { header, payload };
}

describe("sign-in", () => {
  it("signs the first GitHub writer in on a fresh store, refreshes their profile and returns them where they started", async () => {
    const host = await startHost();
    const engel = browser(host);

    const callback = await engel.signIn("github", ENGEL);

    expect(callback.status).toBe(302);
    expect(callback.headers.get("location")).toBe("/conversations/abc");
    expect(callback.headers.get("set-cookie")).toMatch(
      /^oh_session=.+; Path=\/; HttpOnly; SameSite=Lax; Max-Age=7776000$/,
    );
    const me = await (await engel.get("/auth/me")).json();
    expect(me.member).toMatchObject({
      display_name: "Engel",
      avatar_url: ENGEL.avatar_url,
      role: "write",
      is_guest: false,
    });
  });

  it("ignores a retired bulk setting that names a non-member", async () => {
    const host = await startHost({
      OH_CANVAS_SEED_MEMBERS: `github:${MALLORY.id}:write`,
    });
    const mallory = browser(host);

    const callback = await mallory.signIn("github", MALLORY);

    expect(callback.status).toBe(403);
    expect(await callback.text()).toContain("not a member");
    expect(mallory.cookie).toBeNull();
  });

  it("retains a writer and an invited reader when restarted without bootstrap", async () => {
    const first = await startHost();
    const writer = await signedInWriter(first);
    const reader = browser(first);
    const invitation = await invite(writer, {
      role: "read",
      for_provider: "github",
      for_subject: String(ROSA.id),
    });
    expect(
      (await reader.signIn("github", ROSA, { invite: invitation.secret }))
        .status,
    ).toBe(302);
    const writerBefore = (await (await writer.get("/auth/me")).json()).member;
    const readerBefore = (await (await reader.get("/auth/me")).json()).member;
    await hosts.pop()!.close();

    const restarted = await startHost({
      OH_CANVAS_AUTH_STATE_DIR: first.stateDir,
      OH_CANVAS_FIRST_MEMBER: "",
    });
    const writerAgain = await signedInWriter(restarted);
    const readerAgain = browser(restarted);
    expect((await readerAgain.signIn("github", ROSA)).status).toBe(302);
    expect(
      (await (await writerAgain.get("/auth/me")).json()).member,
    ).toMatchObject({
      id: writerBefore.id,
      role: "write",
    });
    expect(
      (await (await readerAgain.get("/auth/me")).json()).member,
    ).toMatchObject({
      id: readerBefore.id,
      role: "read",
    });
  });

  it("finishes a provider return only once", async () => {
    const host = await startHost();
    const engel = browser(host);
    standIn.signInAs("github", ENGEL);
    const { authorize_url } = await (
      await engel.post("/auth/github/begin", {})
    ).json();
    const callback = new URL(
      (await fetch(authorize_url, { redirect: "manual" })).headers.get(
        "location",
      )!,
    );

    const first = await fetch(
      `${host.origin}${callback.pathname}${callback.search}`,
      { redirect: "manual" },
    );
    const replay = await fetch(
      `${host.origin}${callback.pathname}${callback.search}`,
      { redirect: "manual" },
    );

    expect(first.status).toBe(302);
    expect(replay.status).toBe(400);
    expect(await replay.text()).toContain("no longer open");
  });

  it("refuses a return the provider marked as an error", async () => {
    const host = await startHost();
    const engel = browser(host);

    const callback = await engel.signIn("github", null as unknown as object);

    expect(callback.status).toBe(400);
    expect(engel.cookie).toBeNull();
  });

  it("keeps a return path on this host", () => {
    expect(safeReturnPath("/conversations/1?x=1")).toBe("/conversations/1?x=1");
    for (const bad of [
      "https://evil.example/",
      "//evil.example",
      "/\\evil.example",
      "/%2F%2Fevil.example",
      "/auth/token",
      "/a/..//evil.example",
    ]) {
      expect(safeReturnPath(bad)).toBe("/");
    }
  });
});

describe("invites", () => {
  it("lets only the named GitHub account redeem an invite, once, at the invite's role", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const created = await invite(engel, {
      role: "read",
      for_provider: "github",
      for_subject: String(ROSA.id),
      display: { login: "rosa" },
    });
    expect(created.url).toBe(
      `${host.origin}/auth/sign-in#invite=${created.secret}`,
    );

    const mallory = await browser(host).signIn("github", MALLORY, {
      invite: created.secret,
    });
    const rosa = browser(host);
    const accepted = await rosa.signIn("github", ROSA, {
      invite: created.secret,
    });
    const again = await browser(host).post("/auth/github/begin", {
      invite: created.secret,
    });

    expect(mallory.status).toBe(403);
    expect(accepted.status).toBe(302);
    expect((await (await rosa.get("/auth/me")).json()).member.role).toBe(
      "read",
    );
    expect(again.status).toBe(400);
    expect((await (await engel.get("/auth/invites")).json()).invites).toEqual(
      [],
    );
  });

  it("binds a Google invite to the verified email's stable subject", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const created = await invite(engel, {
      role: "write",
      for_provider: "google",
      for_subject: "Ana@Example.com",
    });
    const ana = {
      sub: "google-sub-ana",
      email: "ana@example.com",
      name: "Ana",
    };

    const unverified = await browser(host).signIn(
      "google",
      { ...ana, email_verified: false },
      { invite: created.secret },
    );
    const first = await browser(host).signIn("google", ana, {
      invite: created.secret,
    });
    // Same Google account later, no invite: found by sub.
    const later = browser(host);
    const second = await later.signIn("google", {
      ...ana,
      email: "ana.renamed@example.com",
    });

    expect(unverified.status).toBe(403);
    expect(first.status).toBe(302);
    expect(second.status).toBe(302);
    expect((await (await later.get("/auth/me")).json()).member).toMatchObject({
      display_name: "Ana",
      role: "write",
    });
  });

  it("refuses an invite for someone who is already a member, and can be revoked", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);

    const duplicate = await engel.post("/auth/invites", {
      role: "read",
      for_provider: "github",
      for_subject: String(ENGEL.id),
    });
    const created = await invite(engel, {
      role: "read",
      for_provider: "github",
      for_subject: String(ROSA.id),
    });
    const revoked = await engel.del(`/auth/invites/${created.invite.id}`);
    const after = await browser(host).signIn("github", ROSA, {
      invite: created.secret,
    });

    expect(duplicate.status).toBe(409);
    expect((await duplicate.json()).error.code).toBe("conflict");
    expect(revoked.status).toBe(204);
    expect(after.status).toBe(400);
  });

  it("looks a GitHub login up for a write member only", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    await turnGuestOn(engel);
    standIn.addGitHubUser(ROSA);
    const guest = browser(host);
    await guest.post("/auth/guest", {});

    const found = await engel.get("/auth/github/users/rosa");
    const missing = await engel.get("/auth/github/users/nobody-here");
    const forGuest = await guest.get("/auth/github/users/rosa");

    expect(await found.json()).toMatchObject({
      id: String(ROSA.id),
      login: "rosa",
      html_url: "https://github.com/rosa",
    });
    expect(missing.status).toBe(404);
    expect(forGuest.status).toBe(403);
  });
});

describe("cross-site requests", () => {
  it("refuses a cookie write without the exact Origin and the custom header", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const body = {
      role: "read",
      for_provider: "github",
      for_subject: String(ROSA.id),
    };

    const sibling = await engel.post("/auth/invites", body, {
      Origin: "https://blog.liberty-labs.org",
    });
    const noHeader = await engel.post("/auth/invites", body, {
      "X-OH-Auth": "",
    });
    const noOrigin = await fetch(`${host.origin}/auth/token`, {
      method: "POST",
      headers: { Cookie: engel.cookie!, "X-OH-Auth": "1" },
    });

    expect([sibling.status, noHeader.status, noOrigin.status]).toEqual([
      403, 403, 403,
    ]);
    expect(
      (await engel.get("/auth/invites").then((r) => r.json())).invites,
    ).toEqual([]);
  });
});

describe("access tokens", () => {
  it("mints a 15-minute ES384 token the published key verifies, scoped by role", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    await turnGuestOn(engel);
    const guest = browser(host);
    await guest.post("/auth/guest", {});
    const jwks = await (await fetch(`${host.origin}/auth/jwks.json`)).json();

    const write = await (
      await engel.post("/auth/token", { audience: "agent-server" })
    ).json();
    const read = await (
      await guest.post("/auth/token", { audience: "agent-server" })
    ).json();
    const unknown = await engel.post("/auth/token", { audience: "elsewhere" });

    const { header, payload } = decodeJwt(write.token);
    const key = createPublicKey({ key: jwks.keys[0], format: "jwk" });
    const [h, p, s] = write.token.split(".");
    expect(
      verify(
        "sha384",
        Buffer.from(`${h}.${p}`),
        { key, dsaEncoding: "ieee-p1363" },
        Buffer.from(s, "base64url"),
      ),
    ).toBe(true);
    expect(header).toMatchObject({ alg: "ES384", kid: jwks.keys[0].kid });
    expect(payload).toMatchObject({
      iss: host.origin,
      aud: "agent-server",
      name: "Engel",
      scope: "api",
    });
    expect(payload.sub).toMatch(/^member:/);
    expect(payload.exp - payload.nbf).toBe(900);
    expect(decodeJwt(read.token).payload).toMatchObject({
      sub: "member:guest",
      scope: "api:read",
    });
    expect(unknown.status).toBe(400);
  });

  it("mints nothing without a session", async () => {
    const host = await startHost();
    expect((await browser(host).post("/auth/token", {})).status).toBe(401);
  });
});

describe("agent-server requests", () => {
  // The host forwards these; the agent-server stand-in records what arrives.
  const raw = (host: Host, path: string, init: RequestInit) =>
    fetch(`${host.origin}${path}`, init);

  it("sends a member's session on as a role-scoped token and never forwards the session cookie", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    await turnGuestOn(engel);
    const guest = browser(host);
    await guest.post("/auth/guest", {});

    await engel.get("/api/settings", { Cookie: `${engel.cookie}; theme=dark` });
    await engel.get("/api/conversations/search");
    await guest.get("/api/settings");
    await engel.post("/api/conversations", {}, { "X-OH-Auth": "" });
    await raw(host, "/api/settings", {
      headers: { "X-Session-API-Key": LEGACY_KEY, Cookie: engel.cookie! },
    });
    await raw(host, "/api/settings", {});

    const [settings, search, guestRead, write, sessionKey, anonymous] =
      host.toAgentServer;
    const token = settings.authorization!.replace(/^Bearer /, "");
    expect(decodeJwt(token).payload).toMatchObject({
      aud: "agent-server",
      name: "Engel",
      scope: "api",
    });
    // One token serves the member's requests until it nears expiry.
    expect(search.authorization).toBe(settings.authorization);
    expect(write.authorization).toBe(settings.authorization);
    expect(write.method).toBe("POST");
    expect(
      decodeJwt(guestRead.authorization!.replace(/^Bearer /, "")).payload,
    ).toMatchObject({ sub: "member:guest", scope: "api:read" });
    // Our cookie stays at the host; other cookies go on.
    expect(settings.cookie).toBe("theme=dark");
    expect(search.cookie).toBeUndefined();
    // The agent-server's own session key goes on as it came, for the
    // agent-server to check; the member's cookie does not turn it into a
    // member token, and stays at the host.
    expect(sessionKey.key).toBe(LEGACY_KEY);
    expect(sessionKey.authorization).toBeUndefined();
    expect(sessionKey.cookie).toBeUndefined();
    expect(host.toAgentServer).toHaveLength(6);
    expect(anonymous.authorization).toBeUndefined();
    const log = readFileSync(join(host.stateDir, "audit.jsonl"), "utf8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    // The agent-server logs its own writes; the front does not repeat them.
    expect(log.map((e) => e.action)).not.toContain("agent_server.write");
  });

  it("refuses a member's write, socket or named-origin read from another origin", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);

    const fromSibling = await raw(host, "/api/conversations", {
      method: "POST",
      headers: { Cookie: engel.cookie!, Origin: "http://sibling.localhost" },
    });
    const withoutOrigin = await raw(host, "/api/conversations", {
      method: "DELETE",
      headers: { Cookie: engel.cookie! },
    });
    const readFromSibling = await raw(
      host,
      "/api/conversations/abc/workspace/a.txt",
      {
        headers: { Cookie: engel.cookie!, Origin: "http://sibling.localhost" },
      },
    );
    const ended: string[] = [];
    const socket = { end: (reply: string) => ended.push(reply) };
    const siblingSocket = host.auth.gateAgentServerUpgrade(
      {
        method: "GET",
        url: "/sockets/events/abc",
        headers: {
          cookie: engel.cookie!,
          origin: "http://sibling.localhost",
          host: new URL(host.origin).host,
        },
      } as never,
      socket as never,
    );

    expect(
      [fromSibling, withoutOrigin, readFromSibling].map((r) => r.status),
    ).toEqual([403, 403, 403]);
    expect(siblingSocket).toBe(true);
    expect(ended).toEqual([expect.stringContaining("403 Forbidden")]);
    expect(host.toAgentServer).toEqual([]);
  });

  it("ends a member's access, open sockets included, at sign-out, and mints no workspace cookie", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const sessionCookie = engel.cookie!;
    const socket = Object.assign(new EventEmitter(), {
      end: vi.fn(),
      destroy: vi.fn(),
    });
    const ownRequest = {
      method: "GET",
      url: "/sockets/events/abc",
      headers: {
        cookie: sessionCookie,
        origin: host.origin,
        host: new URL(host.origin).host,
      } as Record<string, string>,
    };

    const workspaceSession = await engel.post("/api/auth/workspace-session");
    const encodedWorkspaceSession = await engel.post(
      "/api/auth/%77orkspace-session",
    );
    const ownSocket = host.auth.gateAgentServerUpgrade(
      ownRequest as never,
      socket as never,
    );
    await engel.post("/auth/sign-out", {});
    await vi.waitFor(() => expect(socket.destroy).toHaveBeenCalled());
    await raw(host, "/api/settings", { headers: { Cookie: sessionCookie } });

    // Answered by the host: the agent-server never mints a cookie for a member.
    expect(workspaceSession.status).toBe(204);
    expect(encodedWorkspaceSession.status).toBe(204);
    expect(ownSocket).toBe(false);
    expect(ownRequest.headers.authorization).toMatch(/^Bearer /);
    expect(ownRequest.headers.cookie).toBeUndefined();
    // The revoked session gets no token.
    expect(host.toAgentServer).toEqual([
      expect.objectContaining({
        url: "/api/settings",
        authorization: undefined,
      }),
    ]);
  });
});

describe("agent keys", () => {
  // People sign in, agents use keys.
  const raw = (host: Host, path: string, init: RequestInit = {}) =>
    // The host's gate is under test here, not an agent-server API call.

    fetch(`${host.origin}${path}`, init);

  it("makes an agent a member with a key, shown once and kept only as a digest; only write members make agents", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const created = await invite(engel, {
      role: "read",
      for_provider: "github",
      for_subject: String(ROSA.id),
    });
    const rosa = browser(host);
    await rosa.signIn("github", ROSA, { invite: created.secret });

    const made = await makeKey(engel, "write", "Grumpy");
    const members = (await (await engel.get("/auth/members")).json()).members;
    const byReader = await rosa.post("/auth/agents", {
      name: "x",
      role: "read",
    });
    const unnamed = await engel.post("/auth/agents", {
      name: " ",
      role: "read",
    });
    const disabled = await disableAgent(engel, made);

    expect(made.secret).toMatch(/^ohk_[A-Za-z0-9_-]{43}$/);
    expect(made.member.id).toMatch(/^agent:/);
    expect(members).toContainEqual(
      expect.objectContaining({
        id: made.member.id,
        display_name: "Grumpy",
        role: "write",
        is_agent: true,
      }),
    );
    expect(JSON.stringify(members)).not.toContain(made.secret);
    expect(
      readFileSync(join(host.stateDir, "members.sqlite")).includes(made.secret),
    ).toBe(false);
    expect([byReader.status, unnamed.status, disabled.status]).toEqual([
      403, 400, 200,
    ]);
    const log = readFileSync(join(host.stateDir, "audit.jsonl"), "utf8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    expect(
      log
        .filter((e) => e.action === "agent.create")
        .map((e) => [e.actor.name, e.name, e.role]),
    ).toEqual([["Engel", "Grumpy", "write"]]);
  });

  it("never counts an agent as the last writer, so the last person can't be replaced by a key", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    await makeKey(engel, "write", "Grumpy");
    const engelId = (await (await engel.get("/auth/me")).json()).member.id;

    const lastPerson = await engel.patch(`/auth/members/${engelId}`, {
      role: "read",
    });

    expect(lastPerson.status).toBe(409);
    expect((await lastPerson.json()).error.code).toBe("last_writer");
  });

  it("swaps a key for a token with its name and role, drops other credentials, and refuses a revoked key at once", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const writer = await makeKey(engel, "write", "Grumpy");
    const reader = await makeKey(engel, "read", "Demo bot");

    await raw(host, "/api/conversations", {
      method: "POST",
      headers: { Authorization: `Bearer ${writer.secret}` },
    });
    await raw(host, "/api/settings?session_api_key=old&limit=5", {
      headers: { Authorization: `Bearer ${reader.secret}` },
    });
    // A key travels as Bearer only: in the session-key header it goes on as
    // it came, for the agent-server, which knows only its own session key.
    await raw(host, "/api/settings", {
      headers: { "X-Session-API-Key": reader.secret },
    });
    // Nor as a cookie, which a page could hold: the request goes on with no
    // credential (the agent server answers 401 to that) and /auth refuses it.
    await raw(host, "/api/settings", {
      headers: { Cookie: `oh_session=${reader.secret}` },
    });
    const meAsCookie = await raw(host, "/auth/me", {
      headers: { Cookie: `oh_session=${reader.secret}` },
    });
    await disableAgent(engel, writer);
    const afterRevoke = await raw(host, "/api/settings", {
      headers: { Authorization: `Bearer ${writer.secret}` },
    });

    const [write, read, asSessionKey, cookieOnly] = host.toAgentServer;
    expect(asSessionKey.key).toBe(reader.secret);
    expect(asSessionKey.authorization).toBeUndefined();
    expect(cookieOnly.authorization).toBeUndefined();
    expect(write.key).toBeUndefined();
    expect(
      decodeJwt(write.authorization!.replace(/^Bearer /, "")).payload,
    ).toMatchObject({
      sub: `member:${writer.member.id}`,
      name: "Grumpy",
      scope: "api",
    });
    expect(
      decodeJwt(read.authorization!.replace(/^Bearer /, "")).payload,
    ).toMatchObject({ name: "Demo bot", scope: "api:read" });
    // A key in the query (the sockets' old way) never reaches the backend.
    expect(read.url).toBe("/api/settings?limit=5");
    expect([meAsCookie.status, afterRevoke.status]).toEqual([401, 401]);
    expect(host.toAgentServer).toHaveLength(4);
  });

  it("passes a socket that brings no credential to the agent-server, which checks its first frame", () => {
    return startHost().then((host) => {
      const ended: string[] = [];
      const refused = host.auth.gateAgentServerUpgrade(
        {
          method: "GET",
          url: "/sockets/events/abc?session_api_key=old",
          headers: { host: new URL(host.origin).host },
        } as never,
        { end: (reply: string) => ended.push(reply) } as never,
      );
      expect(refused).toBe(false);
      expect(ended).toEqual([]);
    });
  });

  it("turns a key into a browser session for an agent, which sees the app with the key's role and manages nothing", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const writer = await makeKey(engel, "write", "Grumpy");
    const agent = browser(host);

    const signIn = await agent.post(
      "/auth/key-session",
      {},
      { Authorization: `Bearer ${writer.secret}` },
    );
    const me = await (await agent.get("/auth/me")).json();
    const page = await agent.get("/conversations", { Accept: "text/html" });
    await agent.get("/api/settings");
    const makeKeyAsAgent = await agent.post("/auth/agents", {
      name: "x",
      role: "write",
    });
    // A token would outlive a revoked key.
    const tokenAsAgent = await agent.post("/auth/token", {
      audience: "agent-server",
    });
    const badKey = await browser(host).post(
      "/auth/key-session",
      {},
      {
        Authorization: "Bearer ohk_nope",
      },
    );
    // Signing the agent's browser out ends that browser only, not the key.
    const second = browser(host);
    await second.post(
      "/auth/key-session",
      {},
      { Authorization: `Bearer ${writer.secret}` },
    );
    await second.post("/auth/sign-out", {});
    const keyAfterSignOut = await raw(host, "/api/settings", {
      headers: { Authorization: `Bearer ${writer.secret}` },
    });
    await disableAgent(engel, writer);
    const afterRevoke = await agent.get("/auth/me");

    expect(signIn.status).toBe(204);
    expect(me.member).toMatchObject({
      display_name: "Grumpy",
      role: "write",
      is_agent: true,
    });
    expect(page.status).toBe(200);
    expect(keyAfterSignOut.status).toBe(200);
    expect(
      decodeJwt(host.toAgentServer[0].authorization!.replace(/^Bearer /, ""))
        .payload,
    ).toMatchObject({ sub: `member:${writer.member.id}`, name: "Grumpy" });
    expect([
      makeKeyAsAgent.status,
      tokenAsAgent.status,
      badKey.status,
      afterRevoke.status,
    ]).toEqual([403, 403, 401, 401]);
  });
});

describe("members", () => {
  it("ends a member's sessions when their role changes, and never removes the last writer", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const created = await invite(engel, {
      role: "write",
      for_provider: "github",
      for_subject: String(ROSA.id),
    });
    const rosa = browser(host);
    await rosa.signIn("github", ROSA, { invite: created.secret });
    const rosaId = (await (await rosa.get("/auth/me")).json()).member.id;
    const engelId = (await (await engel.get("/auth/me")).json()).member.id;

    const lowered = await engel.patch(`/auth/members/${rosaId}`, {
      role: "read",
    });
    const rosaAfter = await rosa.get("/auth/me");
    const lastWriter = await engel.patch(`/auth/members/${engelId}`, {
      status: "disabled",
    });

    expect((await lowered.json()).member).toMatchObject({
      role: "read",
      status: "active",
    });
    expect(rosaAfter.status).toBe(401);
    expect(lastWriter.status).toBe(409);
    expect((await lastWriter.json()).error.code).toBe("last_writer");
  });

  it("shows read members names and roles only, and write members everything", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    await turnGuestOn(engel);
    const guest = browser(host);
    await guest.post("/auth/guest", {});

    const full = (await (await engel.get("/auth/members")).json()).members;
    const limited = (await (await guest.get("/auth/members")).json()).members;

    const engelRow = full.find((m: { is_guest: boolean }) => !m.is_guest);
    expect(engelRow).toMatchObject({
      status: "active",
      signed_in: true,
      identities: [
        {
          provider: "github",
          display_login: "enyst",
          profile_url: "https://github.com/enyst",
        },
      ],
    });
    expect(engelRow.last_seen).toMatch(/^\d{4}-\d\d-\d\dT/);
    expect(limited.map((m: object) => Object.keys(m).sort())).toEqual(
      Array(limited.length).fill([
        "avatar_url",
        "display_name",
        "id",
        "is_agent",
        "is_guest",
        "role",
      ]),
    );
  });

  it("shows a member who never signed in by their GitHub name, login and picture", async () => {
    standIn.addGitHubUser(ROSA);
    const first = await startHost({
      OH_CANVAS_FIRST_MEMBER: `github:${ROSA.id}`,
    });
    await hosts.pop()!.close();
    const host = await startHost({ OH_CANVAS_AUTH_STATE_DIR: first.stateDir });
    const engel = await signedInWriter(host);

    await vi.waitFor(async () => {
      const { members } = await (await engel.get("/auth/members")).json();
      expect(
        members.find(
          (m: { display_name: string }) => m.display_name === "Rosa",
        ),
      ).toMatchObject({
        avatar_url: ROSA.avatar_url,
        signed_in: false,
        identities: [
          {
            display_login: "rosa",
            profile_url: "https://github.com/rosa",
          },
        ],
      });
    });
  });

  it("goes on to the next member when one GitHub lookup times out", async () => {
    standIn.addGitHubUser(ROSA);
    // The store lists "1000" before "4242", so the timeout comes first.
    const timesOut = (url: string) => url.endsWith("/api/user/1000");
    const lookupsOff: typeof fetch = (input, init) =>
      /\/api\/user\/\d+$/.test(String(input))
        ? Promise.reject(new Error("offline"))
        : fetch(input, init);
    const first = await startHost(
      { OH_CANVAS_FIRST_MEMBER: "github:1000" },
      { fetchImpl: lookupsOff },
    );
    await hosts.pop()!.close();
    await startHost(
      {
        OH_CANVAS_AUTH_STATE_DIR: first.stateDir,
        OH_CANVAS_FIRST_MEMBER: `github:${ROSA.id}`,
      },
      { fetchImpl: lookupsOff },
    );
    await hosts.pop()!.close();
    const host = await startHost(
      { OH_CANVAS_AUTH_STATE_DIR: first.stateDir },
      {
        fetchImpl: (input, init) =>
          timesOut(String(input))
            ? Promise.reject(
                new DOMException("The operation timed out.", "TimeoutError"),
              )
            : fetch(input, init),
      },
    );
    const engel = await signedInWriter(host);

    await vi.waitFor(async () => {
      const { members } = await (await engel.get("/auth/members")).json();
      const names = members.map(
        (m: { display_name: string }) => m.display_name,
      );
      expect(names).toContain("github:1000");
      expect(
        members.find(
          (m: { display_name: string }) => m.display_name === "Rosa",
        ),
      ).toMatchObject({ signed_in: false, last_seen: null });
    });
  });

  it("signs a member out everywhere and keeps a write log of who changed what", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const second = await signedInWriter(host);
    const engelId = (await (await engel.get("/auth/me")).json()).member.id;

    expect(
      (await engel.post(`/auth/members/${engelId}/sessions/revoke`)).status,
    ).toBe(204);

    expect((await second.get("/auth/me")).status).toBe(401);
    const log = readFileSync(join(host.stateDir, "audit.jsonl"), "utf8")
      .trim()
      .split("\n")
      .map((l) => JSON.parse(l));
    expect(log.map((e) => e.action)).toEqual([
      "sign_in",
      "sign_in",
      "member.sessions_revoke",
    ]);
    expect(log[2]).toMatchObject({
      actor: { id: engelId, name: "Engel", role: "write" },
      member: engelId,
      sessions: 2,
    });
  });

  it("signs out the current device", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const oldCookie = engel.cookie!;

    const out = await engel.post("/auth/sign-out");

    expect(out.status).toBe(204);
    expect(out.headers.get("set-cookie")).toContain("Max-Age=0");
    expect(
      (
        await fetch(`${host.origin}/auth/me`, {
          headers: { Cookie: oldCookie },
        })
      ).status,
    ).toBe(401);
  });
});

describe("guest", () => {
  it("is a listed member that starts off and a write member turns on and off", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    const signInPage = async () =>
      (await fetch(`${host.origin}/auth/sign-in`)).text();
    const config = async () =>
      (await (await fetch(`${host.origin}/auth/config`)).json()).guest;

    const listed = (await (await engel.get("/auth/members")).json()).members;
    const whileOff = await browser(host).post("/auth/guest", {});
    const offPage = await signInPage();
    const offConfig = await config();

    await turnGuestOn(engel);
    const guest = browser(host);
    const signIn = await guest.post("/auth/guest", {});
    const onPage = await signInPage();
    const onConfig = await config();

    const off = await engel.patch("/auth/members/guest", {
      status: "disabled",
    });

    expect(listed.find((m: { id: string }) => m.id === "guest")).toMatchObject({
      display_name: "Guest",
      role: "read",
      status: "disabled",
      is_guest: true,
    });
    expect([whileOff.status, offConfig]).toEqual([404, false]);
    expect(offPage).not.toContain("data-guest");
    expect([signIn.status, onConfig]).toEqual([200, true]);
    expect(onPage).toContain("data-guest");
    expect(off.status).toBe(200);
    // Turning Guest off ends every guest session at once.
    expect((await guest.get("/auth/me")).status).toBe(401);
    expect((await browser(host).post("/auth/guest", {})).status).toBe(404);
  });

  it("signs a visitor in as the read member Guest, whose role cannot be raised", async () => {
    const host = await startHost();
    const engel = await signedInWriter(host);
    await turnGuestOn(engel);
    const guest = browser(host);

    const response = await guest.post("/auth/guest", {
      return_to: "/projects",
    });
    const raise = await engel.patch("/auth/members/guest", { role: "write" });

    expect(await response.json()).toEqual({ return_to: "/projects" });
    expect(response.headers.get("set-cookie")).toContain("Max-Age=86400");
    expect((await (await guest.get("/auth/me")).json()).member).toMatchObject({
      id: "guest",
      role: "read",
      is_guest: true,
    });
    expect(raise.status).toBe(400);
    expect(
      (
        await guest.post("/auth/invites", {
          role: "write",
          for_provider: "github",
          for_subject: "1",
        })
      ).status,
    ).toBe(403);
  });
});

describe("pages", () => {
  it("sends a page navigation without a session to sign-in, and lets API calls through", async () => {
    const host = await startHost();

    const page = await fetch(`${host.origin}/conversations/1`, {
      redirect: "manual",
      headers: { Accept: "text/html" },
    });
    const asset = await fetch(`${host.origin}/assets/app.js`, {
      redirect: "manual",
      headers: { Accept: "*/*" },
    });
    const engel = await signedInWriter(host);
    const signedIn = await engel.get("/conversations/1", {
      Accept: "text/html",
    });

    expect(page.status).toBe(302);
    expect(page.headers.get("location")).toBe(
      "/auth/sign-in?return_to=%2Fconversations%2F1",
    );
    expect(asset.status).toBe(200);
    expect(signedIn.status).toBe(200);
  });

  it("uses the browser language on the sign-in page and callback errors", async () => {
    const host = await startHost();
    const headers = { "Accept-Language": "sv, en;q=0.3, ar-EG;q=0.8" };
    const signIn = await fetch(`${host.origin}/auth/sign-in`, { headers });
    const html = await signIn.text();
    expect(html).toContain('lang="ar" dir="rtl"');
    expect(html).toContain("تسجيل الدخول باستخدام GitHub");
    expect(html).toContain("تابع إلى مساحة العمل والمحادثات.");

    const callback = await fetch(`${host.origin}/auth/github/callback`, {
      headers,
    });
    expect(callback.status).toBe(400);
    expect(await callback.text()).toContain("انتهت محاولة تسجيل الدخول");

    const traditional = await fetch(`${host.origin}/auth/sign-in`, {
      headers: { "Accept-Language": "zh-Hant-HK" },
    });
    expect(await traditional.text()).toContain('lang="zh-TW"');
    const fallback = await fetch(`${host.origin}/auth/sign-in`, {
      headers: { "Accept-Language": "sv-SE" },
    });
    expect(await fallback.text()).toContain('lang="en"');
  });

  it("serves a sign-in page with a strict policy and one button per configured provider", async () => {
    const host = await startHost();
    const response = await fetch(`${host.origin}/auth/sign-in`);
    const html = await response.text();

    expect(response.headers.get("content-security-policy")).toContain(
      "script-src 'self'",
    );
    expect(html).toContain('<svg class="brand" aria-hidden="true"');
    expect(html).toContain("prefers-color-scheme: light");
    expect(html).toContain("Continue to your workspace and conversations.");
    expect(html).toContain('data-provider="github"');
    expect(html).toContain('data-provider="google"');
    expect(html).not.toContain("<script>");
    const script = await (await fetch(`${host.origin}/auth/sign-in.js`)).text();
    expect(() => new Function(script)).not.toThrow();
  });
});

describe("provider secrets", () => {
  it("takes a client secret from the OS keyring only, never the environment or the encrypted file", async () => {
    const { keyring } = createTestKeyring();
    const secretFile = createEncryptedFileStore({
      dir: mkdtempSync(join(tmpdir(), "canvas-auth-file-")),
      secretKey: "test-secret-key",
    });
    secretFile.write(
      "canvas-auth-github-client-secret",
      STAND_IN_CLIENT_SECRET,
    );
    const fakeSecretsEverywhere = {
      OH_CANVAS_GITHUB_CLIENT_SECRET: STAND_IN_CLIENT_SECRET,
    };

    const before = await startHost(fakeSecretsEverywhere, {
      keyring,
      secretStore: secretFile,
    });
    const beforeConfig = await (
      await fetch(`${before.origin}/auth/config`)
    ).json();
    const beforeBegin = await browser(before).post("/auth/github/begin", {});
    keyring.write("canvas-auth-github-client-secret", STAND_IN_CLIENT_SECRET);
    const after = await startHost(fakeSecretsEverywhere, {
      keyring,
      secretStore: secretFile,
    });
    const afterConfig = await (
      await fetch(`${after.origin}/auth/config`)
    ).json();
    const signIn = await browser(after).signIn("github", ENGEL);

    expect(beforeConfig.providers).toEqual([]);
    expect(beforeBegin.status).toBe(404);
    expect(afterConfig.providers).toEqual(["github"]);
    expect(signIn.status).toBe(302);
  });

  it("turns each provider on by its own entry, and says what is missing", async () => {
    const { keyring } = createTestKeyring();
    keyring.write("canvas-auth-google-client-secret", STAND_IN_CLIENT_SECRET);
    const messages: string[] = [];

    const host = await startHost({}, { keyring, log: (m) => messages.push(m) });
    const noKeyring = await startHost({}, { keyring: null });
    const config = await (await fetch(`${host.origin}/auth/config`)).json();
    const none = await (await fetch(`${noKeyring.origin}/auth/config`)).json();

    expect(config.providers).toEqual(["google"]);
    expect(none.providers).toEqual([]);
    expect(messages.join("\n")).toMatch(
      /github sign-in is off: entry missing in Secret Service/,
    );
  });

  it("keeps the secrets out of every process a launcher starts except the front", () => {
    const env = {
      PATH: "/usr/bin",
      OH_CANVAS_GITHUB_CLIENT_ID: "gh-client",
      OH_CANVAS_GITHUB_CLIENT_SECRET: "gh-secret",
      OH_CANVAS_GOOGLE_CLIENT_SECRET: "google-secret",
      OH_CANVAS_AUTH_SIGNING_KEY: "{}",
    };

    expect(withoutAuthSecrets(env)).toEqual({
      PATH: "/usr/bin",
      OH_CANVAS_GITHUB_CLIENT_ID: "gh-client",
    });
  });

  // The subprocess finds the test keyring through PATH, which only the Linux
  // Secret Service path honours; macOS would reach the developer's Keychain.
  it.runIf(process.platform === "linux")(
    "stores a secret with the setup command only where a keyring is, and says what to fix otherwise",
    () => {
      const script = join(process.cwd(), "auth/secrets.mjs");
      const run = (env: Record<string, string | undefined>, args: string[]) =>
        spawnSync(process.execPath, [script, ...args], {
          input: "a-client-secret",
          encoding: "utf8",
          env: { ...process.env, ...env },
        });
      const testKeyring = createTestKeyring();

      const noSession = run({ DBUS_SESSION_BUS_ADDRESS: "" }, [
        "set",
        "github-client-secret",
      ]);
      const stored = run(testKeyring.env, ["set", "github-client-secret"]);
      const status = run(testKeyring.env, ["status"]);

      expect(noSession.status).toBe(1);
      expect(noSession.stderr).toMatch(/No keyring: there is no D-Bus session/);
      expect(stored.status).toBe(0);
      expect(testKeyring.keyring.read("canvas-auth-github-client-secret")).toBe(
        "a-client-secret",
      );
      expect(status.status).toBe(1);
      expect(status.stdout).toMatch(/github-client-secret .*: stored/);
      expect(status.stdout).toMatch(/google-client-secret .*: entry missing/);
      expect(run(testKeyring.env, ["set", "google-client-secret"]).status).toBe(
        0,
      );
      expect(run(testKeyring.env, ["status"]).status).toBe(0);
    },
  );

  it("logs a fixed reason when the keyring refuses, never the keyring tool's own words", async () => {
    const messages: string[] = [];
    const refusing = {
      ...createTestKeyring().keyring,
      read(): string | null {
        throw new Error("Secret Service refused to read: leaked-bytes-123");
      },
    };

    const host = await startHost(
      {},
      { keyring: refusing, log: (m) => messages.push(m) },
    );
    const config = await (await fetch(`${host.origin}/auth/config`)).json();

    expect(config.providers).toEqual([]);
    expect(messages.join("\n")).toMatch(
      /github sign-in is off: keyring refused access/,
    );
    expect(messages.join("\n")).not.toContain("leaked-bytes-123");
  });

  it("stops on an unreadable signing key with a fixed message, never the keyring tool's words", async () => {
    const refusing = {
      ...createMemoryStore(),
      label: "Secret Service",
      read(): string | null {
        throw new Error("Secret Service refused to read: leaked-bytes-456");
      },
    };

    const failure = await startHost({}, { secretStore: refusing }).then(
      () => null,
      (error: Error) => error.message,
    );

    expect(failure).toMatch(
      /could not read the token signing key \(canvas-auth-signing-key\) from Secret Service/,
    );
    expect(failure).not.toContain("leaked-bytes-456");
  });

  it("gives a launcher's sign-in secrets back to the front alone", () => {
    const launcherEnv: Record<string, string | undefined> = {
      PATH: "/usr/bin",
      OH_CANVAS_GITHUB_CLIENT_SECRET: "retired",
      OH_CANVAS_AUTH_SIGNING_KEY: "{}",
    };

    const forFront = takeAuthSecrets(launcherEnv);

    expect(launcherEnv).toEqual({ PATH: "/usr/bin" });
    expect(forFront).toEqual({ OH_CANVAS_AUTH_SIGNING_KEY: "{}" });
  });

  // A real front process, so the order is what is tested: secrets leave the
  // environment before the first keyring tool runs.
  it.runIf(process.platform === "linux")(
    "lets no keyring tool the front runs inherit a sign-in secret, and still honours the signing-key override",
    async () => {
      const testKeyring = createTestKeyring();
      testKeyring.keyring.write(
        "canvas-auth-github-client-secret",
        STAND_IN_CLIENT_SECRET,
      );
      const { privateKey } = generateKeyPairSync("ec", {
        namedCurve: "P-384",
      });
      const jwk = privateKey.export({ format: "jwk" });
      const port = 20000 + Math.floor(Math.random() * 20000);
      const front = spawn(
        process.execPath,
        [
          join(process.cwd(), "front/server.mjs"),
          "--port",
          String(port),
          "--route",
          "/api=http://127.0.0.1:9",
          "--default",
          "http://127.0.0.1:8",
        ],
        {
          stdio: "ignore",
          env: {
            ...process.env,
            ...testKeyring.env,
            OH_CANVAS_AUTH_STATE_DIR: mkdtempSync(join(tmpdir(), "ia-")),
            OH_CANVAS_FIRST_MEMBER: `github:${ENGEL.id}`,
            OH_CANVAS_GITHUB_CLIENT_ID: "gh-client",
            OH_CANVAS_GOOGLE_CLIENT_ID: "google-client",
            OH_CANVAS_GITHUB_CLIENT_SECRET: "retired-github",
            OH_CANVAS_GOOGLE_CLIENT_SECRET: "retired-google",
            OH_CANVAS_AUTH_SIGNING_KEY: JSON.stringify(jwk),
          },
        },
      );
      try {
        let config: { providers: string[] } | null = null;
        for (let i = 0; i < 100 && !config; i += 1) {
          config = await fetch(`http://127.0.0.1:${port}/auth/config`)
            .then((r) => r.json())
            .catch(() => null);
          if (!config) await new Promise((r) => setTimeout(r, 50));
        }
        const jwks = await (
          await fetch(`http://127.0.0.1:${port}/auth/jwks.json`)
        ).json();

        expect(config?.providers).toEqual(["github"]);
        expect(jwks.keys[0].x).toBe(jwk.x);
        expect(testKeyring.inherited()).toEqual([]);
      } finally {
        front.kill();
      }
    },
  );
});

describe("configuration", () => {
  it("is always on, and needs a public origin off loopback", () => {
    expect(
      resolveAuthConfig({ env: {}, host: "127.0.0.1", port: 8000 }),
    ).toMatchObject({ publicOrigin: "http://127.0.0.1:8000", secure: false });
    expect(() =>
      resolveAuthConfig({
        env: {},
        host: "0.0.0.0",
        port: 8000,
      }),
    ).toThrow(/OH_CANVAS_PUBLIC_URL/);
    expect(() =>
      resolveAuthConfig({
        env: {
          OH_CANVAS_FIRST_MEMBER: "invalid-bootstrap",
        },
        host: "127.0.0.1",
        port: 8000,
      }),
    ).toThrow(/OH_CANVAS_FIRST_MEMBER/);
    expect(
      resolveAuthConfig({
        env: {
          PUBLIC_URL: "https://openhands.liberty-labs.org",
        },
        host: "127.0.0.1",
        port: 8000,
      }),
    ).toMatchObject({
      publicOrigin: "https://openhands.liberty-labs.org",
      secure: true,
    });
  });
});

describe("the launcher's one-time sign-in link", () => {
  it("signs this computer's write member in once", async () => {
    const host = await startHost();
    const store = openMemberStore({ dir: host.stateDir });
    const link = store.createLocalLink();
    store.close();

    const person = browser(host);
    const first = await person.get(`/auth/local?link=${link}`);
    expect(first.status).toBe(302);
    expect(first.headers.get("location")).toBe("/");
    const me = await (await person.get("/auth/me")).json();
    expect(me.member).toMatchObject({
      id: "local",
      display_name: "This computer",
      role: "write",
    });

    const again = await browser(host).get(`/auth/local?link=${link}`);
    expect(again.status).toBe(401);
    expect(await again.text()).toContain("used or has expired");
  });

  it("is not a session cookie, and a new link ends the older one", async () => {
    const host = await startHost();
    const store = openMemberStore({ dir: host.stateDir });
    const older = store.createLocalLink();
    const link = store.createLocalLink();
    store.close();

    const asCookie = await fetch(`${host.origin}/auth/me`, {
      headers: { Cookie: `oh_session=${link}` },
    });
    expect(asCookie.status).toBe(401);
    expect((await browser(host).get(`/auth/local?link=${older}`)).status).toBe(
      401,
    );
    expect((await browser(host).get(`/auth/local?link=${link}`)).status).toBe(
      302,
    );
  });

  it("refuses an expired link, a disabled member and a public origin", async () => {
    let t = Date.UTC(2026, 11, 14);
    const dir = mkdtempSync(join(tmpdir(), "canvas-auth-store-"));
    const store = openMemberStore({ dir, now: () => t });
    store.addFirstMember(String(ENGEL.id));
    const old = store.createLocalLink();
    t += 16 * 60 * 1000;
    expect(store.redeemLocalLink(old)).toBeNull();
    const fresh = store.createLocalLink();
    store.updateMember("local", { role: "write", status: "disabled" });
    expect(store.redeemLocalLink(fresh)).toBeNull();
    store.updateMember("local", { role: "write", status: "active" });
    expect(store.redeemLocalLink(store.createLocalLink())).toMatchObject({
      secret: expect.any(String),
    });
    store.close();

    const host = await startHost({
      OH_CANVAS_PUBLIC_URL: "https://canvas.example",
    });
    const hostStore = openMemberStore({ dir: host.stateDir });
    const link = hostStore.createLocalLink();
    hostStore.close();
    const response = await browser(host).get(`/auth/local?link=${link}`);
    expect(response.status).not.toBe(302);
  });
});

describe("member store sessions", () => {
  it("slides a session on use, but not on a check that is not use", () => {
    let t = Date.UTC(2026, 11, 9);
    const store = openMemberStore({
      dir: mkdtempSync(join(tmpdir(), "canvas-auth-store-")),
      now: () => t,
    });
    const id = store.addFirstMember(String(ENGEL.id));
    const { secret, expiresAt } = store.createSession(id);

    t += 60 * 60 * 1000;
    // The host's socket sweep: still valid, and nothing moves.
    expect(store.resolveSession(secret, { touch: false })?.session).toEqual({
      id: expect.any(String),
      expiresAt,
    });
    expect(store.resolveSession(secret)?.session.expiresAt).toBeGreaterThan(
      expiresAt,
    );
    store.close();
  });
});
