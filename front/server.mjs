#!/usr/bin/env node
/**
 * The front: the one door people reach when member sign-in is on.
 *
 * A small reverse proxy that owns who you are and nothing else. It serves
 * sign-in and the member API under /auth, turns a member's session cookie
 * into a short-lived agent-server token on forwarded /api requests and
 * sockets, and sends a page navigation without a session to sign-in.
 * Everything else goes, with the session cookie taken off, to the upstreams
 * behind it:
 *
 *   /auth/*                 answered here (auth/)
 *   /api/automation/*       404: automation does not run with member sign-in
 *   /api/* and its sockets  the agent-server, with the member's token
 *   other --route prefixes  as given, with no token (an editor, say)
 *   everything else         --default: the static server or dev server
 *
 * Pages and the agent-server stay upstream and unchanged; behind the front
 * they listen on loopback only, so there is no way in that skips sign-in.
 *
 * Usage:
 *   OH_CANVAS_PUBLIC_URL=https://openhands.example.org \
 *   node front/server.mjs --port 8000 \
 *     --route "/api=http://127.0.0.1:18000" \
 *     --default "http://127.0.0.1:3001"
 *
 * Member sign-in settings are read from the environment (see
 * auth/index.mjs). The flags match scripts/ingress.mjs, so a launcher can
 * start the front where it would start the ingress.
 */

import http, { createServer } from "node:http";
import https from "node:https";
import process from "node:process";
import { pathToFileURL } from "node:url";

import { AGENT_SERVER_ROUTE, mountCanvasAuth } from "../auth/index.mjs";
import {
  DEFAULT_BIND_HOST,
  isForeignLoopbackRequest,
  isLoopbackHostname,
  resolveBindHost,
} from "../scripts/bind-host.mjs";
import {
  createProxyHandlers,
  createRouter,
  isBenignSocketError,
  isServerInfoRequest,
  matchesPathPrefix,
  proxyServerInfoRequest,
} from "../scripts/proxy-utils.mjs";

/** Automation does not run with member sign-in (deliberate cut, for now). */
const AUTOMATION_PREFIX = "/api/automation";
const FORBIDDEN_UPGRADE = "HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n";

// ═══════════════════════════════════════════════════════════════════════════
// Configuration
// ═══════════════════════════════════════════════════════════════════════════

export function parseArgs(argv = process.argv.slice(2)) {
  const args = {
    port: null,
    host: null,
    routes: {},
    defaultBackend: null,
    basePath: "/",
    noReferrerPrefixes: [],
    runtimeServicesInfo: null,
  };
  for (let i = 0; i < argv.length; i++) {
    switch (argv[i]) {
      case "-p":
      case "--port":
        args.port = parseInt(argv[++i], 10);
        break;
      case "-H":
      case "--host":
        args.host = argv[++i];
        break;
      case "-r":
      case "--route": {
        // Format: "/path=http://host:port"
        const value = argv[++i] ?? "";
        const eq = value.indexOf("=");
        if (eq <= 0) throw new Error(`--route needs /path=url: ${value}`);
        args.routes[value.slice(0, eq)] = value.slice(eq + 1);
        break;
      }
      case "-d":
      case "--default":
        args.defaultBackend = argv[++i];
        break;
      case "--base-path":
        args.basePath = argv[++i] || "/";
        break;
      case "--no-referrer-prefix": {
        const prefix = argv[++i];
        if (!prefix?.startsWith("/")) {
          throw new Error(
            `--no-referrer-prefix value must start with '/': ${prefix ?? "(empty)"}`,
          );
        }
        args.noReferrerPrefixes.push(prefix);
        break;
      }
      case "--runtime-services-info":
        args.runtimeServicesInfo = argv[++i] || null;
        break;
      case "-h":
      case "--help":
        args.help = true;
        break;
      default:
        throw new Error(`Unknown option: ${argv[i]}`);
    }
  }
  return args;
}

function showHelp() {
  console.log(`
The front: member sign-in in front of the agent-server and Canvas pages.

USAGE:
  node front/server.mjs [options]

OPTIONS:
  -p, --port <port>           Port to listen on (default: 8000)
  -H, --host <host>           Address to bind (default: 127.0.0.1 loopback)
  -r, --route <path=url>      An upstream by path prefix (repeatable). "/api"
                              is the agent-server and is required.
  -d, --default <url>         Pages: the static server or dev server (required)
  --base-path <path>          Where Canvas is mounted (default: /)
  --no-referrer-prefix <p>    Send "Referrer-Policy: no-referrer" under <p>
  --runtime-services-info     Runtime services JSON for /server_info
  -h, --help                  Show this help

Member sign-in itself is configured with OH_CANVAS_* variables; see
auth/index.mjs.
`);
}

function normalizeUpstream(value, prefix) {
  const url = URL.canParse(value) ? new URL(value) : null;
  if (
    !url ||
    !["http:", "https:"].includes(url.protocol) ||
    !isLoopbackHostname(url.hostname.replace(/^\[|\]$/g, "")) ||
    url.username ||
    url.password ||
    url.hash
  ) {
    throw new Error(
      `The front forwards only to this machine: ${prefix}=${url?.origin ?? "(invalid)"} must be a loopback HTTP(S) upstream without userinfo or a fragment.`,
    );
  }
  return url.pathname === "/" && !url.search ? url.origin : url.href;
}

/**
 * Check a dedicated keep-alive connection and hand that connection to one
 * forward. A restart between the check and forward must fail the request:
 * the agent may never open a replacement socket for it.
 */
export async function openGuardedAgent(target) {
  const url = new URL(target);
  const transport = url.protocol === "https:" ? https : http;
  const agent = new transport.Agent({
    keepAlive: true,
    maxSockets: 1,
    rejectUnauthorized: true,
  });
  try {
    const guarded = await new Promise((resolve, reject) => {
      const probe = transport.get(
        new URL("/api/conversations/count", url),
        {
          agent,
          signal: AbortSignal.timeout(5000),
        },
        (response) => {
          response.on("error", reject);
          if (response.statusCode !== 401 && response.statusCode !== 403) {
            console.error(
              `The agent-server at ${url.origin} answered ${response.statusCode} to a request with no credential. Members stay out until it requires one.`,
            );
            response.destroy();
            resolve(false);
            return;
          }
          response.once("end", () => resolve(true));
          response.resume();
        },
      );
      probe.on("error", reject);
      // get() has requested its socket. The next request can only reuse it.
      agent.createConnection = (_options, done) => {
        done(new Error("The checked agent-server connection closed."));
      };
    });
    if (
      guarded &&
      Object.values(agent.freeSockets).some((sockets) => sockets.length)
    )
      return agent;
  } catch {
    // A missing, interrupted or timed-out probe leaves this forward closed.
  }
  agent.destroy();
  return null;
}

function portOf(value) {
  const url = new URL(value);
  return url.port || (url.protocol === "https:" ? "443" : "80");
}

/** The front's settings; throws when it could not do its job. */
export function buildConfig(args) {
  if (!args.routes[AGENT_SERVER_ROUTE]) {
    throw new Error(
      `The front needs the agent-server: --route "${AGENT_SERVER_ROUTE}=http://127.0.0.1:<port>".`,
    );
  }
  if (!args.defaultBackend) {
    throw new Error(
      "The front needs the pages: --default http://127.0.0.1:<static server port>.",
    );
  }
  // The front adds credentials on the way out, so every upstream must be a
  // service on this machine.
  const routes = Object.fromEntries(
    Object.entries(args.routes).map(([prefix, url]) => [
      prefix,
      normalizeUpstream(url, prefix),
    ]),
  );
  const defaultBackend = normalizeUpstream(args.defaultBackend, "--default");
  const agentServer = routes[AGENT_SERVER_ROUTE];
  if (agentServer !== new URL(agentServer).origin)
    throw new Error("Configure the agent-server with a bare service origin.");
  if (portOf(agentServer) === portOf(defaultBackend)) {
    throw new Error(
      `The pages need their own port: --default ${defaultBackend} is a backend's.`,
    );
  }
  for (const [prefix, url] of Object.entries(routes)) {
    if (portOf(url) === portOf(agentServer)) routes[prefix] = agentServer;
  }
  return {
    port: Number.isInteger(args.port) ? args.port : 8000,
    host: resolveBindHost({ flag: args.host }),
    routes,
    defaultBackend,
    basePath: args.basePath || "/",
    noReferrerPrefixes: args.noReferrerPrefixes ?? [],
    runtimeServicesInfo: args.runtimeServicesInfo || null,
  };
}

// ═══════════════════════════════════════════════════════════════════════════
// Server
// ═══════════════════════════════════════════════════════════════════════════

/**
 * @param {ReturnType<typeof buildConfig>} config
 * @param {{ env?: Record<string, string | undefined>, auth?: ReturnType<typeof mountCanvasAuth> }} [options]
 *   `auth` lets tests supply a fixture issuer.
 */
export function startFront(config, { env = process.env, auth } = {}) {
  const host = config.host || DEFAULT_BIND_HOST;
  // First, before anything runs a tool: mounting takes the sign-in secrets
  // out of this process's environment.
  const canvasAuth =
    auth ??
    mountCanvasAuth({
      env,
      host,
      port: config.port,
      basePath: config.basePath,
    });
  if (!canvasAuth) throw new Error("Member sign-in did not start.");

  const prefixed = createRouter(config.routes);
  const agentServer = prefixed(AGENT_SERVER_ROUTE);
  const proxy = createProxyHandlers({ label: `front:${config.port}` });
  const uninstallDiagnostics = proxy.installDiagnostics();

  const server = createServer((req, res) => {
    if (isForeignLoopbackRequest(req, host, { env })) {
      res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Forbidden");
      return;
    }
    const url = req.url ?? "/";
    if (canvasAuth.handleHttp(req, res)) return;
    const backend = prefixed(url);

    if (!backend) {
      // Pages. A navigation without a session goes to sign-in first.
      if (canvasAuth.guardPage(req, res)) return;
      canvasAuth.stripSessionCookie(req);
      proxy.proxyHttp(req, res, config.defaultBackend);
      return;
    }

    if (config.noReferrerPrefixes.some((p) => matchesPathPrefix(url, p))) {
      res.setHeader("Referrer-Policy", "no-referrer");
    }
    if (matchesPathPrefix(url, AUTOMATION_PREFIX)) {
      res.writeHead(404, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          error: {
            code: "not_found",
            message: "Automation is not running here.",
          },
        }),
      );
      return;
    }
    if (backend === agentServer) {
      // A member's session became a token, or the request was refused.
      if (canvasAuth.gateAgentServer(req, res)) return;
    }
    // No upstream gets the member session cookie.
    canvasAuth.stripSessionCookie(req);
    if (backend !== agentServer) {
      proxy.proxyHttp(req, res, backend);
      return;
    }
    openGuardedAgent(agentServer).then((agent) => {
      if (res.destroyed) {
        agent?.destroy();
        return;
      }
      if (!agent) {
        res.writeHead(503, { "Content-Type": "text/plain; charset=utf-8" });
        res.end(
          "The agent-server does not require a credential, so the front keeps it closed.",
        );
        return;
      }
      res.once("close", () => agent.destroy());
      if (
        config.runtimeServicesInfo &&
        isServerInfoRequest(req) &&
        (req.method === "GET" || req.method === "HEAD")
      ) {
        proxyServerInfoRequest(
          req,
          res,
          backend,
          config.runtimeServicesInfo,
          agent,
        );
        return;
      }
      proxy.proxyHttp(req, res, backend, { agent });
    });
  });

  server.on("upgrade", (req, socket, head) => {
    if (isForeignLoopbackRequest(req, host, { upgrade: true, env })) {
      socket.end(FORBIDDEN_UPGRADE);
      return;
    }
    const url = req.url ?? "/";
    if (matchesPathPrefix(url, AUTOMATION_PREFIX)) {
      socket.end(FORBIDDEN_UPGRADE);
      return;
    }
    const backend = prefixed(url);
    if (
      backend === agentServer &&
      canvasAuth.gateAgentServerUpgrade(req, socket)
    ) {
      return;
    }
    canvasAuth.stripSessionCookie(req);
    if (backend !== agentServer) {
      proxy.proxyWebSocket(req, socket, head, backend ?? config.defaultBackend);
      return;
    }
    openGuardedAgent(agentServer).then((agent) => {
      if (socket.destroyed) {
        agent?.destroy();
        return;
      }
      if (!agent) {
        socket.end(
          "HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n",
        );
        return;
      }
      socket.once("close", () => agent.destroy());
      proxy.proxyWebSocket(req, socket, head, backend, { agent });
    });
  });

  server.on("clientError", (err, socket) => {
    if (!isBenignSocketError(err)) {
      console.error("Client error:", err.message);
    }
    if (socket.writable) {
      socket.end("HTTP/1.1 400 Bad Request\r\n\r\n");
    } else {
      socket.destroy();
    }
  });
  server.on("close", uninstallDiagnostics);
  server.on("close", () => canvasAuth.dispose());

  return new Promise((resolveListen, rejectListen) => {
    server.once("error", rejectListen);
    server.listen(config.port, host, () => {
      server.off("error", rejectListen);
      console.log("");
      console.log(
        `Front (member sign-in) listening on http://${host}:${config.port}/`,
      );
      console.log(`  Sign-in: ${canvasAuth.config.publicOrigin}/auth/sign-in`);
      const sorted = Object.entries(config.routes).sort(
        ([a], [b]) => b.length - a.length,
      );
      for (const [prefix, url] of sorted) {
        const note = url === agentServer ? " (agent-server, member token)" : "";
        console.log(`  ${prefix} -> ${url}${note}`);
      }
      console.log(`  * (pages) -> ${config.defaultBackend}`);
      console.log("");
      resolveListen(server);
    });
  });
}

// ═══════════════════════════════════════════════════════════════════════════
// Main
// ═══════════════════════════════════════════════════════════════════════════

const isMainModule =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isMainModule) {
  try {
    const args = parseArgs();
    if (args.help) {
      showHelp();
      process.exit(0);
    }
    const config = buildConfig(args);
    const server = await startFront(config);
    const stop = () => {
      server.close();
      process.exit(0);
    };
    process.on("SIGINT", stop);
    process.on("SIGTERM", stop);
  } catch (err) {
    console.error(err instanceof Error ? err.message : err);
    process.exit(1);
  }
}
