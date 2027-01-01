// @vitest-environment node
import { mkdtempSync } from "node:fs";
import {
  createServer,
  get,
  type IncomingMessage,
  type Server,
} from "node:http";
import { connect as netConnect, type AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { server as mswServer } from "#/mocks/node";

import {
  buildConfig,
  openGuardedAgent,
  parseArgs,
  startFront,
} from "../../front/server.mjs";
import { openMemberStore } from "../../auth/store.mjs";
import {
  agentServerTrust,
  FRONT_SCRIPT,
  frontEnv,
  localSignInLink,
} from "../../front/launch.mjs";

/** A fresh state directory whose Guest a write member has turned on. */
function guestOnStateDir(): string {
  const dir = mkdtempSync(path.join(tmpdir(), "front-"));
  const store = openMemberStore({ dir });
  store.ensureGuest();
  store.updateMember("guest", { role: "read", status: "active" });
  store.close();
  return dir;
}

// Real sockets to real local servers: no request mocking here.
beforeAll(() => mswServer.close());
afterAll(() => mswServer.listen({ onUnhandledFrame: "bypass" }));

const loopbackHost = "127.0.0.1";

type Seen = {
  upstream: string;
  url: string;
  cookie?: string;
  authorization?: string;
};

function listen(server: Server): Promise<number> {
  return new Promise((resolve) => {
    server.listen(0, loopbackHost, () =>
      resolve((server.address() as AddressInfo).port),
    );
  });
}

function close(server: Server): Promise<void> {
  return new Promise((resolve) => {
    server.close(() => resolve());
    server.closeAllConnections?.();
  });
}

/** An upstream that records what reached it and refuses sockets. */
function recordingUpstream(name: string, seen: Seen[]): Server {
  const record = (req: IncomingMessage) =>
    seen.push({
      upstream: name,
      url: req.url!,
      ...(req.headers.cookie ? { cookie: req.headers.cookie } : {}),
      ...(req.headers.authorization
        ? { authorization: req.headers.authorization }
        : {}),
    });
  const server = createServer((req, res) => {
    // The front's check that the agent-server wants a credential.
    if (
      req.url === "/api/conversations/count" &&
      !req.headers.authorization &&
      !req.headers["x-session-api-key"]
    ) {
      res.writeHead(401);
      res.end();
      return;
    }
    record(req);
    if (req.url === "/server_info") {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ version: "fixture" }));
      return;
    }
    res.writeHead(200, { "Content-Type": "text/plain" });
    res.end(name);
  });
  server.on("upgrade", (req, socket) => {
    record(req);
    socket.end("HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
  });
  return server;
}

describe("front/server.mjs configuration", () => {
  it("refuses to start unless both the agent-server and pages are given", () => {
    const args = parseArgs([
      "--route",
      "/api=http://127.0.0.1:18000",
      "--default",
      "http://127.0.0.1:3001",
    ]);
    expect(() =>
      buildConfig(parseArgs(["--default", "http://127.0.0.1:3001"])),
    ).toThrow(/needs the agent-server/);
    expect(() =>
      buildConfig(parseArgs(["--route", "/api=http://127.0.0.1:18000"])),
    ).toThrow(/needs the pages/);
    expect(buildConfig(args)).toMatchObject({
      port: 8000,
      host: "127.0.0.1",
      routes: { "/api": "http://127.0.0.1:18000" },
      defaultBackend: "http://127.0.0.1:3001",
    });
  });

  it("forwards only to this machine", () => {
    const build = (...argv: string[]) => buildConfig(parseArgs(argv));
    expect(() =>
      build(
        "--route",
        "/api=http://agent.example:18000",
        "--default",
        "http://127.0.0.1:3001",
      ),
    ).toThrow(/forwards only to this machine: \/api=/);
    expect(() =>
      build(
        "--route",
        "/api=http://127.0.0.1:18000",
        "--default",
        "http://10.0.0.5:3001",
      ),
    ).toThrow(/forwards only to this machine: --default=/);
    expect(
      build(
        "--route",
        "/api=http://[::1]:18000",
        "--route",
        "/sockets=http://localhost:18000/",
        "--default",
        "http://127.0.0.1:3001",
      ).routes,
    ).toEqual({
      // Any spelling of the agent-server's port is the agent-server.
      "/api": "http://[::1]:18000",
      "/sockets": "http://[::1]:18000",
    });
    expect(() =>
      build(
        "--route",
        "/api=http://127.0.0.1:18000",
        "--default",
        "http://localhost:18000",
      ),
    ).toThrow(/pages need their own port/);
    expect(() =>
      build(
        "--route",
        "/api=http://127.0.0.1:18000/service",
        "--default",
        "http://127.0.0.1:3001",
      ),
    ).toThrow(/bare service origin/);
  });

  it("uses the checked connection for a forward and checks a new peer after restart", async () => {
    const ports: (number | undefined)[] = [];
    const server = createServer((req, res) => {
      ports.push(req.socket.remotePort);
      res.writeHead(req.url === "/api/conversations/count" ? 401 : 200);
      res.end();
    });
    const port = await listen(server);
    const origin = `http://${loopbackHost}:${port}`;
    const agent = await openGuardedAgent(origin);
    expect(agent).toBeTruthy();
    try {
      await new Promise<void>((resolve, reject) => {
        get(origin + "/health", { agent: agent! }, (res) => {
          res.resume();
          res.once("end", resolve);
        }).on("error", reject);
      });
      expect(ports).toHaveLength(2);
      expect(ports[0]).toBe(ports[1]);
      await close(server);
      const restarting = createServer((_req, res) => res.writeHead(503).end());
      await new Promise<void>((resolve) =>
        restarting.listen(port, loopbackHost, resolve),
      );
      try {
        expect(await openGuardedAgent(origin)).toBeNull();
        await expect(
          new Promise((resolve, reject) => {
            get(origin + "/health", { agent: agent! }, resolve).on(
              "error",
              reject,
            );
          }),
        ).rejects.toThrow();
      } finally {
        await close(restarting);
      }
    } finally {
      agent?.destroy();
      if (server.listening) await close(server);
    }
  });

  it("is what a launcher starts in the ingress's place", () => {
    expect(FRONT_SCRIPT).toMatch(/front[/\\]server\.mjs$/);
    expect(
      frontEnv(
        { stateDir: "/state", secretKey: "sk" },
        { OH_CANVAS_AUTH_SIGNING_KEY: "jwk" },
      ),
    ).toEqual({
      OH_CANVAS_AUTH_STATE_DIR: "/state",
      OH_SECRET_KEY: "sk",
      OH_CANVAS_AUTH_SIGNING_KEY: "jwk",
    });
  });
});

describe("what a launcher gives the agent-server and the person", () => {
  const env = () => ({
    OH_CANVAS_SECRET_STORE: "file",
    OH_SECRET_KEY: "launcher-test-secret",
    OH_CANVAS_AUTH_STATE_DIR: mkdtempSync(path.join(tmpdir(), "front-")),
  });
  const bind = { host: "127.0.0.1", port: 18990 };

  it("trusts the signing key the front will load, unless a trust is set", () => {
    const e = env();
    const trust = agentServerTrust(e, bind);
    expect(trust).toMatchObject({
      OH_AUTH_PUBLIC_KEYS_0_ISSUER: "http://127.0.0.1:18990",
      OH_AUTH_PUBLIC_KEYS_0_AUDIENCE: "agent-server",
    });
    expect(
      JSON.parse(trust.OH_AUTH_PUBLIC_KEYS_0_PUBLIC_KEY ?? "{}"),
    ).not.toHaveProperty("d");
    // The same store gives the same key, so the front and the trust agree.
    expect(agentServerTrust(e, bind)).toEqual(trust);
    expect(
      agentServerTrust({ ...e, OH_AUTH_PUBLIC_KEYS_0_KID: "set" }, bind),
    ).toEqual({});
  });

  it("prints a one-time link on loopback and none for a public origin", () => {
    const e = env();
    const link = localSignInLink(e, bind);
    expect(link).toMatch(
      /^http:\/\/127\.0\.0\.1:18990\/auth\/local\?link=[\w-]+$/,
    );
    expect(localSignInLink(e, bind)).not.toBe(link);
    expect(
      localSignInLink(
        {
          ...e,
          OH_CANVAS_PUBLIC_URL: "https://canvas.example",
          OH_CANVAS_GITHUB_CLIENT_ID: "id",
        },
        bind,
      ),
    ).toBeNull();
    // A LAN bind gets no link, even with a loopback public URL.
    expect(
      localSignInLink(
        { ...e, OH_CANVAS_PUBLIC_URL: "http://127.0.0.1:18990" },
        { host: "0.0.0.0", port: 18990 },
      ),
    ).toBeNull();
  });
});

describe("front/server.mjs with its upstreams", () => {
  const seen: Seen[] = [];
  const agentServer = recordingUpstream("agent-server", seen);
  const pages = recordingUpstream("pages", seen);
  const editor = recordingUpstream("editor", seen);
  let front: Server;
  let origin: string;
  let port: number;
  let stateDir: string;

  beforeAll(async () => {
    const agentServerPort = await listen(agentServer);
    const pagesPort = await listen(pages);
    const editorPort = await listen(editor);
    // A fixed port: sign-in on loopback uses it for the page's own origin.
    const probe = createServer();
    const frontPort = await listen(probe);
    await close(probe);
    const env: Record<string, string> = {
      OH_CANVAS_SECRET_STORE: "memory",
      OH_CANVAS_AUTH_STATE_DIR: (stateDir = guestOnStateDir()),
    };
    const config = buildConfig(
      parseArgs([
        "--port",
        String(frontPort),
        "--route",
        `/api=http://${loopbackHost}:${agentServerPort}`,
        "--route",
        `/sockets=http://${loopbackHost}:${agentServerPort}/`,
        "--route",
        `/server_info=http://${loopbackHost}:${agentServerPort}`,
        "--runtime-services-info",
        '{"fixture":true}',
        "--route",
        `/vscode=http://${loopbackHost}:${editorPort}`,
        "--default",
        `http://${loopbackHost}:${pagesPort}`,
      ]),
    );
    front = await startFront(config, { env });
    port = (front.address() as AddressInfo).port;
    origin = `http://${loopbackHost}:${port}`;
  });

  afterAll(async () => {
    await close(front);
    await Promise.all([close(agentServer), close(pages), close(editor)]);
  });

  async function guestSession(): Promise<string> {
    const response = await fetch(`${origin}/auth/guest`, {
      method: "POST",
      headers: { Origin: origin, "X-OH-Auth": "1" },
      redirect: "manual",
    });
    return response.headers.getSetCookie()[0].split(";")[0];
  }

  function upgrade(url: string, headers: string): Promise<string> {
    return new Promise((resolve) => {
      const sock = netConnect({ host: loopbackHost, port }, () => {
        sock.write(
          `GET ${url} HTTP/1.1\r\n` +
            `Host: ${loopbackHost}:${port}\r\n` +
            headers +
            "Upgrade: websocket\r\n" +
            "Connection: Upgrade\r\n" +
            "Sec-WebSocket-Version: 13\r\n" +
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        );
      });
      sock.once("data", (data) => {
        sock.destroy();
        resolve(data.toString("latin1").split("\r\n")[0]);
      });
      sock.on("error", () => resolve(""));
    });
  }

  it("answers /auth itself and sends a page navigation without a session to sign-in", async () => {
    seen.length = 0;
    const config = await fetch(`${origin}/auth/config`);
    expect(await config.json()).toMatchObject({ guest: true });
    const page = await fetch(`${origin}/settings`, {
      headers: { Accept: "text/html" },
      redirect: "manual",
    });
    expect(page.status).toBe(302);
    expect(page.headers.get("location")).toBe(
      "/auth/sign-in?return_to=%2Fsettings",
    );
    expect(seen).toEqual([]);
  });

  it("gives a member's token to the agent-server only, and the session cookie to no upstream", async () => {
    const session = await guestSession();
    const cookie = `${session}; theme=dark`;
    seen.length = 0;

    // The front is under test here, not an agent-server API call.
    // eslint-disable-next-line local/no-direct-agent-server-fetch
    await fetch(`${origin}/api/conversations`, { headers: { Cookie: cookie } });
    await fetch(`${origin}/assets/app.js`, { headers: { Cookie: cookie } });
    await fetch(`${origin}/vscode/`, { headers: { Cookie: cookie } });
    const socketHeaders = `Cookie: ${cookie}\r\nOrigin: ${origin}\r\n`;
    await upgrade("/sockets/events", socketHeaders);
    await upgrade("/vscode/socket", socketHeaders);

    expect(seen).toEqual([
      {
        upstream: "agent-server",
        url: "/api/conversations",
        cookie: "theme=dark",
        authorization: expect.stringMatching(/^Bearer /),
      },
      { upstream: "pages", url: "/assets/app.js", cookie: "theme=dark" },
      { upstream: "editor", url: "/vscode/", cookie: "theme=dark" },
      {
        upstream: "agent-server",
        url: "/sockets/events",
        cookie: "theme=dark",
        authorization: expect.stringMatching(/^Bearer /),
      },
      { upstream: "editor", url: "/vscode/socket", cookie: "theme=dark" },
    ]);
  });

  it("augments server info over the member's guarded connection", async () => {
    const cookie = await guestSession();
    const response = await fetch(origin + "/server_info", {
      headers: { Cookie: cookie },
    });
    expect(await response.json()).toMatchObject({
      version: "fixture",
      runtime_services: { fixture: true },
    });
  });

  it("refuses a member's socket from another origin, and every automation socket", async () => {
    const session = await guestSession();
    seen.length = 0;

    const foreign = await upgrade(
      "/sockets/events",
      `Cookie: ${session}\r\nOrigin: https://evil.example\r\n`,
    );
    const automation = await upgrade(
      "/api/automation/v1/events",
      `Cookie: ${session}\r\nOrigin: ${origin}\r\n`,
    );

    expect(foreign).toBe("HTTP/1.1 403 Forbidden");
    expect(automation).toBe("HTTP/1.1 403 Forbidden");
    expect(seen).toEqual([]);
  });

  it("answers automation itself: it does not run with member sign-in", async () => {
    const session = await guestSession();
    seen.length = 0;
    // eslint-disable-next-line local/no-direct-agent-server-fetch
    const response = await fetch(`${origin}/api/automation/v1/automations`, {
      headers: { Cookie: session },
    });
    expect(response.status).toBe(404);
    expect(seen).toEqual([]);
  });

  it("keeps an unready agent-server closed", async () => {
    const env: Record<string, string> = {
      OH_CANVAS_SECRET_STORE: "memory",
      OH_CANVAS_AUTH_STATE_DIR: mkdtempSync(path.join(tmpdir(), "front-")),
    };
    const probe = createServer();
    const openPort = await listen(probe);
    await close(probe);
    const requests: string[] = [];
    const unready = createServer((req, res) => {
      requests.push(req.url!);
      res.writeHead(503).end();
    });
    const unreadyPort = await listen(unready);
    const open = await startFront(
      buildConfig(
        parseArgs([
          "--port",
          String(openPort),
          "--route",
          `/api=http://${loopbackHost}:${unreadyPort}`,
          "--default",
          `http://${loopbackHost}:${(pages.address() as AddressInfo).port}`,
        ]),
      ),
      { env },
    );
    seen.length = 0;
    // eslint-disable-next-line local/no-direct-agent-server-fetch
    const response = await fetch(
      `http://${loopbackHost}:${openPort}/api/conversations`,
    );
    expect(response.status).toBe(503);
    expect(requests).toEqual(["/api/conversations/count"]);
    expect(seen).toEqual([]);
    await close(open);
    await close(unready);
  });

  it("forwards an agent key as a token, refuses a token it does not know, and passes the session key on", async () => {
    const store = openMemberStore({ dir: stateDir });
    const { secret } = store.createAgent({ name: "Grumpy", role: "read" });
    store.close();
    seen.length = 0;
    // eslint-disable-next-line local/no-direct-agent-server-fetch
    const agent = await fetch(`${origin}/api/conversations`, {
      headers: { Authorization: `Bearer ${secret}` },
    });
    // eslint-disable-next-line local/no-direct-agent-server-fetch
    const unknown = await fetch(`${origin}/api/conversations`, {
      headers: { Authorization: "Bearer not-a-key" },
    });
    // The agent-server's own key goes on as it came; the agent-server checks it.
    // eslint-disable-next-line local/no-direct-agent-server-fetch
    const sessionKey = await fetch(`${origin}/api/conversations`, {
      headers: { "X-Session-API-Key": "the-session-key" },
    });
    expect([agent.status, unknown.status, sessionKey.status]).toEqual([
      200, 401, 200,
    ]);
    expect(seen).toEqual([
      {
        upstream: "agent-server",
        url: "/api/conversations",
        authorization: expect.stringMatching(/^Bearer /),
      },
      { upstream: "agent-server", url: "/api/conversations" },
    ]);
  });
});
