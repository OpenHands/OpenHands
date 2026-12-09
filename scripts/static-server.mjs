/**
 * Combined static file server + reverse proxy.
 *
 * Replaces `sirv-cli` for the static launcher. The reason a plain static
 * server is not enough: Vite's dev server (used by `npm run dev`) configures
 * a proxy for `/api`, `/sockets`, `/server_info`, `/alive`, `/health`,
 * `/ready`, `/docs`, `/redoc`, `/openapi.json` (see vite.config.ts) so
 * requests to those paths are forwarded to
 * the agent-server even when the browser is hitting Vite directly on :3001.
 * sirv-cli has no proxy support, so under `--single` it falls back to
 * index.html for any of those paths — making `/server_info` look like HTML
 * to the SPA when the user hits the static port directly (e.g. via a tunnel
 * that exposes :3001).
 *
 * This script provides Vite-equivalent behaviour: serve static files from
 * --dir, fall back to index.html for HTML navigations, and reverse-proxy
 * configured prefixes to upstream backends. The proxy + WebSocket logic is
 * deliberately kept identical in spirit to scripts/ingress.mjs so the two
 * servers route the same way.
 *
 * Usage (mirrors scripts/ingress.mjs's --route flag style):
 *   node scripts/static-server.mjs \
 *     --port 3001 --dir build \
 *     --route "/api/automation=http://localhost:18001" \
 *     --route "/api=http://localhost:18000" \
 *     --route "/server_info=http://localhost:18000" \
 *     --route "/sockets=http://localhost:18000"
 */

import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, resolve } from "node:path";
import process from "node:process";
import { pathToFileURL } from "node:url";
import sirv from "sirv";

import {
  applySessionKeyPolicy,
  DEFAULT_BIND_HOST,
  isForeignLoopbackRequest,
} from "./bind-host.mjs";
import { resolveFeaturePolicy } from "./feature-policy.mjs";
import { mountMarsWebBridge } from "./mars-web-bridge.mjs";
import {
  createProxyHandlers,
  createRouter,
  isServerInfoRequest,
  matchesPathPrefix,
  proxyServerInfoRequest,
} from "./proxy-utils.mjs";

// ─────────────────────────────────────────────────────────────────────────────
// SPA fallback helpers
// ─────────────────────────────────────────────────────────────────────────────

const ASSET_LIKE_EXTENSIONS = new Set([
  ".br",
  ".css",
  ".gif",
  ".gz",
  ".html",
  ".htm",
  ".ico",
  ".jpeg",
  ".jpg",
  ".js",
  ".json",
  ".map",
  ".mjs",
  ".mp3",
  ".png",
  ".svg",
  ".ttf",
  ".txt",
  ".wav",
  ".webmanifest",
  ".webp",
  ".woff",
  ".woff2",
  ".xml",
]);

// ─────────────────────────────────────────────────────────────────────────────
// Args
// ─────────────────────────────────────────────────────────────────────────────

function isEnvFlagEnabled(value) {
  if (typeof value !== "string") return false;
  const normalized = value.trim().toLowerCase();
  return normalized === "1" || normalized === "true";
}

export function parseArgs(argv = process.argv.slice(2), env = process.env) {
  const config = {
    port: 3001,
    host: DEFAULT_BIND_HOST,
    dir: "build",
    routes: {},
    rejectPrefixes: [],
    noReferrerPrefixes: [],
    sessionApiKey: null,
    authRequired: false,
    allowLanSessionKey: false,
    runtimeServicesInfo: null,
    lockToCloud: null,
    basePath: "/",
    vscodeBasePath: null,
    // Also settable via the --disable-telemetry flag below.
    disableTelemetry: isEnvFlagEnabled(env.AGENT_CANVAS_DISABLE_TELEMETRY),
    // Resolved after the argument loop so a bad policy cannot break --help.
    featurePolicy: null,
    contentSecurityPolicy: null,
  };

  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    switch (flag) {
      case "-p":
      case "--port":
        config.port = Number.parseInt(argv[++i], 10);
        break;
      case "-H":
      case "--host":
        config.host = argv[++i];
        break;
      case "-d":
      case "--dir":
        config.dir = argv[++i];
        break;
      case "-r":
      case "--route": {
        const value = argv[++i];
        const eq = value.indexOf("=");
        if (eq < 0) {
          throw new Error(`Invalid --route (expected /prefix=url): ${value}`);
        }
        const prefix = value.slice(0, eq);
        const url = value.slice(eq + 1);
        if (!prefix.startsWith("/")) {
          throw new Error(`--route prefix must start with '/': ${prefix}`);
        }
        config.routes[prefix] = url;
        break;
      }
      case "--session-api-key":
        config.sessionApiKey = argv[++i] || null;
        break;
      case "--runtime-services-info":
        config.runtimeServicesInfo = argv[++i] || null;
        break;
      case "--lock-to-cloud":
        config.lockToCloud = argv[++i] || null;
        break;
      case "--base-path":
        config.basePath = normalizeBasePath(argv[++i]);
        break;
      case "--vscode-base-path": {
        const prefix = argv[++i];
        if (!prefix || !prefix.startsWith("/")) {
          throw new Error(
            `--vscode-base-path value must start with '/': ${prefix ?? "(empty)"}`,
          );
        }
        config.vscodeBasePath = prefix.replace(/\/+$/, "") || "/";
        break;
      }

      case "--auth-required":
        config.authRequired = true;
        break;
      case "--disable-telemetry":
        config.disableTelemetry = true;
        break;
      case "--allow-lan-session-key":
        config.allowLanSessionKey = true;
        break;
      case "--reject-prefix": {
        const prefix = argv[++i];
        if (!prefix || !prefix.startsWith("/")) {
          throw new Error(
            `--reject-prefix value must start with '/': ${prefix ?? "(empty)"}`,
          );
        }
        config.rejectPrefixes.push(prefix);
        break;
      }
      case "--no-referrer-prefix": {
        const prefix = argv[++i];
        if (!prefix || !prefix.startsWith("/")) {
          throw new Error(
            `--no-referrer-prefix value must start with '/': ${prefix ?? "(empty)"}`,
          );
        }
        config.noReferrerPrefixes.push(prefix);
        break;
      }
      case "-h":
      case "--help":
        showHelp();
        process.exit(0);
      default:
        throw new Error(`Unknown flag: ${flag}`);
    }
  }

  // Throws on an invalid policy so startup fails instead of serving full
  // Canvas. After the loop above so `--help` still works when the environment
  // holds a bad policy — that is when the operator most needs the usage text.
  config.featurePolicy = resolveFeaturePolicy(env);
  config.contentSecurityPolicy = resolveContentSecurityPolicy(
    config.lockToCloud,
    env,
  );

  // Fallback: allow the session API key to be supplied via the
  // SESSION_API_KEY environment variable instead of the command line, so
  // launchers never have to expose it in `ps`/`/proc/<pid>/cmdline` on
  // shared hosts. Only used in local mode (never with --auth-required).
  if (!config.sessionApiKey && !config.authRequired && env.SESSION_API_KEY) {
    config.sessionApiKey = env.SESSION_API_KEY;
  }

  // Guard: --session-api-key and --auth-required are semantically
  // mutually exclusive. The first auto-injects the key (local mode);
  // the second forces the user to paste it (public mode). Combining
  // both is a misconfiguration.
  if (config.sessionApiKey && config.authRequired) {
    console.error(
      "ERROR: --session-api-key and --auth-required are mutually exclusive.\n" +
        "  Use --session-api-key for local mode (key auto-injected).\n" +
        "  Use --auth-required for public mode (user pastes key).",
    );
    process.exit(1);
  }

  // Guard: advertising the editor and routing it are the same decision, so
  // they cannot be allowed to drift. This flag is what the frontend gates the
  // editor control on; if it named a prefix with no route behind it, the
  // control would render and the navigation would fall through to the SPA —
  // which is precisely the bug this flag exists to prevent.
  if (config.vscodeBasePath && !config.routes[config.vscodeBasePath]) {
    console.error(
      `ERROR: --vscode-base-path ${config.vscodeBasePath} has no matching --route.\n` +
        "  This server would advertise an editor it does not serve.\n" +
        `  Add --route ${config.vscodeBasePath}=<editor-url>, or drop --vscode-base-path.`,
    );
    process.exit(1);
  }

  return config;
}

// Monaco is loaded from this CDN path by @monaco-editor/loader; a test keeps it
// in step with the installed loader. The whole host would also serve any npm
// package or GitHub file.
export const MONACO_CDN_PATH =
  "https://cdn.jsdelivr.net/npm/monaco-editor@0.55.1/";

/**
 * The Content-Security-Policy a cloud-locked Canvas is served with, or null.
 *
 * Apps run in Canvas with the user's session, so code and data may only come
 * from this origin, the cloud and its runtime hosts, and the few services
 * Canvas itself calls. Runtime hosts are siblings of the cloud's host
 * (app.all-hands.dev -> *.all-hands.dev). AGENT_CANVAS_CONTENT_SECURITY_POLICY
 * replaces the policy; set it empty to send none. Local Canvas sends none: it
 * connects to whatever backends the user adds.
 */
export function resolveContentSecurityPolicy(lockToCloud, env = process.env) {
  const override = env.AGENT_CANVAS_CONTENT_SECURITY_POLICY;
  if (override !== undefined) return override.trim() || null;
  if (!lockToCloud) return null;

  const cloud = new URL(lockToCloud);
  const labels = cloud.hostname.split(".");
  // An IP address or a single-label host such as localhost has no siblings.
  const hasSiblings = labels.length > 1 && !/^[\d.]+$|:/.test(cloud.hostname);
  const parent = (labels.length > 2 ? labels.slice(1) : labels).join(".");
  const ws = cloud.protocol === "https:" ? "wss:" : "ws:";
  const runtime = [
    cloud.origin,
    ...(hasSiblings
      ? [`${cloud.protocol}//*.${parent}`, `${ws}//*.${parent}`]
      : []),
  ];
  const directives = {
    "default-src": ["'self'"],
    // 'unsafe-inline' for the injected runtime config and router bootstrap;
    // blob: for App bundles, which are imported from blob URLs.
    "script-src": [
      "'self'",
      "'unsafe-inline'",
      "blob:",
      "https://z.openhands.dev",
      MONACO_CDN_PATH,
    ],
    "style-src": [
      "'self'",
      "'unsafe-inline'",
      "https://fonts.googleapis.com",
      MONACO_CDN_PATH,
    ],
    "font-src": [
      "'self'",
      "data:",
      "https://fonts.gstatic.com",
      MONACO_CDN_PATH,
    ],
    "img-src": ["'self'", "data:", "blob:", "https:"],
    "media-src": ["'self'", "data:", "blob:"],
    // Telemetry, the public git-provider APIs of the conversation panel and
    // the default dictation endpoint.
    "connect-src": [
      "'self'",
      ...runtime,
      "https://z.openhands.dev",
      "https://api.github.com",
      "https://gitlab.com",
      "https://api.openai.com",
    ],
    "frame-src": ["'self'", "blob:", ...runtime],
    "worker-src": ["'self'", "blob:"],
    "object-src": ["'none'"],
    "base-uri": ["'self'"],
    "form-action": ["'self'"],
    "frame-ancestors": ["'self'"],
  };
  return Object.entries(directives)
    .map(([name, sources]) => `${name} ${sources.join(" ")}`)
    .join("; ");
}

function normalizeBasePath(value) {
  const raw = (value ?? "").trim();
  if (!raw || raw === "/") return "/";

  const withLeadingSlash = raw.startsWith("/") ? raw : `/${raw}`;
  return withLeadingSlash.replace(/\/+$/, "");
}

function showHelp() {
  console.log(`
Combined static file server + reverse proxy.

USAGE:
  node scripts/static-server.mjs [options]

OPTIONS:
  -p, --port  <port>           Port to bind (default: 3001)
  -H, --host  <host>           Hostname to bind (default: 127.0.0.1 loopback).
                               Use 0.0.0.0 or :: to expose on the LAN; the
                               session key is then not injected unless you also
                               pass --allow-lan-session-key.
  -d, --dir   <dir>            Directory to serve (default: build)
  -r, --route <prefix=url>     Proxy <prefix> (and subpaths) to <url>;
                               may be repeated. WebSockets supported.
  --session-api-key <key>      Inject session API key into index.html so the
                               pre-built frontend authenticates to agent-server
                               without needing VITE_SESSION_API_KEY baked in.
                               Alternatively set SESSION_API_KEY env var (not
                               shown in process listings), which is preferred on
                               shared hosts.
  --auth-required              Inject authRequired flag into index.html so the
                               pre-built frontend shows the API key entry screen
                               (public mode) without VITE_AUTH_REQUIRED baked in.
  --allow-lan-session-key      Permit --session-api-key when --host is not
                               loopback (Docker/container entrypoints only).
  --runtime-services-info <json>
                               Inject a JSON description of the local runtime
                               services into index.html so the pre-built
                               frontend can populate the agent's
                               <RUNTIME_SERVICES> system-prompt block without
                               VITE_RUNTIME_SERVICES_INFO baked in.
  --lock-to-cloud <cloud-url>  Lock backend setup to a single OpenHands Cloud
                               URL. Hides manual/local backend setup and the
                               custom Cloud URL field in the pre-built frontend.
  --disable-telemetry          Disable all product telemetry (including the
                               anonymous install event) in the pre-built
                               frontend at runtime, without VITE_DO_NOT_TRACK
                               baked in. Injects
                               window.__AGENT_CANVAS_DO_NOT_TRACK__ = true.
                               Equivalent to AGENT_CANVAS_DISABLE_TELEMETRY=1.
  --base-path <path>           Mount the SPA under <path> (default: /).
                               For example, --base-path /canvas serves
                               index.html and assets under /canvas.
  --vscode-base-path <path>    Advertise to the frontend that this origin
                               serves the editor under <path>, so the editor
                               control renders here. Requires a matching
                               --route; the server refuses to start otherwise,
                               since advertising a prefix it does not route
                               produces a control that opens the SPA. Omit on
                               any origin without the editor route.
  --reject-prefix <prefix>     Return 503 for requests matching <prefix>
  --no-referrer-prefix <p>     Send "Referrer-Policy: no-referrer" on proxied
                               responses under <p>. For upstreams whose URL
                               carries a credential in the query string.
                               instead of SPA-fallbacking to index.html;
                               may be repeated. Useful in --frontend-only
                               mode to cleanly reject API paths.
  -h, --help                   Show this help

ENVIRONMENT:
  AGENT_CANVAS_FEATURES        Inline JSON feature policy, e.g.
                               {"version":1,"disabled":["backends.add"]}.
                               IDs are listed in config/features.json.
  AGENT_CANVAS_FEATURES_FILE   Path to a JSON file with the same policy.
                               Setting both, or an invalid policy, is a
                               startup error.

ROUTING:
  • Routes are matched by longest prefix first (most-specific wins).
  • Reject prefixes are checked before SPA fallback — matching requests
    get 503 immediately.
  • Anything that does not match a route or reject prefix is served
    from --dir.
  • Unknown paths fall back to index.html (SPA mode), unless they look
    like an asset request (have a known file extension), in which case
    a 404 is returned.
`);
}

// ─────────────────────────────────────────────────────────────────────────────
// Runtime config injection
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Build a tiny inline script that seeds runtime config into the page.
 *
 * - `sessionApiKey`: exposed to the app two ways so a fresh-localStorage
 *   browser can authenticate even though the published bundle has no
 *   VITE_SESSION_API_KEY baked in:
 *     1. `window.__AGENT_CANVAS_SESSION_API_KEY__` — read by
 *        `getBakedSessionApiKey()` in `agent-server-config.ts` as a fallback
 *        when the env var is empty. This is symmetric with how
 *        `__AGENT_CANVAS_AUTH_REQUIRED__` works for the auth-required flag.
 *     2. Written to `openhands-agent-server-config.sessionApiKey` in
 *        localStorage for compatibility with the legacy storage key. Useful
 *        for any code path that still reads it (e.g. e2e test fixtures).
 *        Always overwrites when the stored value differs so a rotated key
 *        is not shadowed by a stale one.
 *
 * - `authRequired`: sets `window.__AGENT_CANVAS_AUTH_REQUIRED__ = true` so the
 *   pre-built frontend shows the API key entry screen (public mode) without
 *   VITE_AUTH_REQUIRED baked in.
 *
 * - `runtimeServicesInfo`: a JSON string describing the local services
 *   (agent-server, automation, …), exposed as
 *   `window.__AGENT_CANVAS_RUNTIME_SERVICES_INFO__`. Read by
 *   `parseRuntimeServicesInfo()` in `agent-server-adapter.ts` as a fallback
 *   when `VITE_RUNTIME_SERVICES_INFO` is empty, so static builds (Docker /
 *   published binary) still populate the agent's `<RUNTIME_SERVICES>` block.
 *
 * - `lockToCloud`: an OpenHands Cloud URL exposed as
 *   `window.__AGENT_CANVAS_LOCK_TO_CLOUD__`. Read by `getLockedCloudHost()` in
 *   `agent-server-config.ts` so pre-built frontend bundles can hide manual
 *   backend setup and the custom Cloud URL field at runtime.
 *
 * - `basePath`: the path prefix the SPA is mounted under, exposed as
 *   `window.__AGENT_CANVAS_BASE_PATH__` so runtime static assets like locale
 *   files can resolve through the same subpath as the built bundle.
 *
 * - `vscodeBasePath`: the prefix *this origin* serves the editor under, exposed
 *   as `window.__AGENT_CANVAS_VSCODE_BASE_PATH__`. Read by
 *   `getOriginVSCodeBasePath()` in `#/utils/vscode-origin` to decide whether the
 *   editor control can render here at all. Absent means this origin serves no
 *   editor — which is the correct answer for the public-mode instance, whose
 *   route table deliberately omits it.
 *
 * - `disableTelemetry`: sets `window.__AGENT_CANVAS_DO_NOT_TRACK__ = true` so a
 *   published bundle disables all telemetry (including the anonymous install
 *   event) at runtime without VITE_DO_NOT_TRACK baked in. Read by
 *   `isDoNotTrackEnabled()` in `#/services/telemetry`. Enabled by
 *   AGENT_CANVAS_DISABLE_TELEMETRY=1 or the --disable-telemetry flag.
 *
 * - `featurePolicy`: the operator's resolved feature policy (see
 *   `feature-policy.mjs`), exposed as `window.__AGENT_CANVAS_FEATURE_POLICY__`.
 *   Read by `readInjectedFeaturePolicy()` in `#/feature-policy/feature-policy`.
 */
export function serializeForInlineScript(value) {
  return JSON.stringify(value)
    .replace(/</g, "\\u003c")
    .replace(/>/g, "\\u003e")
    .replace(/\u2028/g, "\\u2028")
    .replace(/\u2029/g, "\\u2029");
}

function makeConfigInjectionScript(
  sessionApiKey,
  authRequired,
  runtimeServicesInfo,
  lockToCloud,
  basePath,
  vscodeBasePath,
  disableTelemetry,
  featurePolicy,
) {
  const parts = [];

  if (sessionApiKey) {
    const keyLiteral = serializeForInlineScript(sessionApiKey);
    // Window global — read at module init by getBakedSessionApiKey().
    // Set first so it's available even if the localStorage write throws.
    parts.push(`window.__AGENT_CANVAS_SESSION_API_KEY__=${keyLiteral};`);
    // Always overwrite when the stored key differs from the runtime key.
    // A previous session may have persisted a now-stale key; the runtime
    // value (from --session-api-key) is the server's truth.
    parts.push(
      `try{` +
        `var _k='openhands-agent-server-config',` +
        `_c=JSON.parse(localStorage.getItem(_k)||'{}');` +
        `if(_c.sessionApiKey!==${keyLiteral}){` +
        `_c.sessionApiKey=${keyLiteral};` +
        `localStorage.setItem(_k,JSON.stringify(_c));` +
        `}` +
        `}catch(e){}`,
    );
  }

  if (authRequired) {
    parts.push(`window.__AGENT_CANVAS_AUTH_REQUIRED__=true;`);
  }

  if (runtimeServicesInfo) {
    // Stored as the raw JSON string so the browser-side parser
    // (parseRuntimeServicesInfo) can JSON.parse it exactly like the
    // VITE_RUNTIME_SERVICES_INFO env var. JSON.stringify produces a safe JS
    // string literal for the inline <script>.
    parts.push(
      `window.__AGENT_CANVAS_RUNTIME_SERVICES_INFO__=${serializeForInlineScript(runtimeServicesInfo)};`,
    );
  }

  if (lockToCloud) {
    parts.push(
      `window.__AGENT_CANVAS_LOCK_TO_CLOUD__=${serializeForInlineScript(lockToCloud)};`,
    );
  }

  if (basePath && basePath !== "/") {
    parts.push(
      `window.__AGENT_CANVAS_BASE_PATH__=${serializeForInlineScript(basePath)};`,
    );
  }

  if (vscodeBasePath) {
    parts.push(
      `window.__AGENT_CANVAS_VSCODE_BASE_PATH__=${serializeForInlineScript(vscodeBasePath)};`,
    );
  }

  if (disableTelemetry) {
    parts.push(`window.__AGENT_CANVAS_DO_NOT_TRACK__=true;`);
  }

  if (featurePolicy) {
    parts.push(
      `window.__AGENT_CANVAS_FEATURE_POLICY__=${serializeForInlineScript(featurePolicy)};`,
    );
  }

  if (parts.length === 0) return "";

  return `<script>(function(){${parts.join("")}}());</script>`;
}

/**
 * Serve index.html with runtime config injected into <head>.
 * Returns true if the response was written, false if the file was not found.
 */
async function serveInjectedIndexHtml(
  req,
  res,
  indexPath,
  {
    sessionApiKey,
    authRequired,
    runtimeServicesInfo,
    lockToCloud,
    basePath,
    vscodeBasePath,
    disableTelemetry,
    featurePolicy,
  } = {},
) {
  let content;
  try {
    content = await readFile(indexPath, "utf8");
  } catch {
    return false;
  }

  const script = makeConfigInjectionScript(
    sessionApiKey,
    authRequired,
    runtimeServicesInfo,
    lockToCloud,
    basePath,
    vscodeBasePath,
    disableTelemetry,
    featurePolicy,
  );
  // Inject right before </head> so the key is available before any app code runs.
  // replace() targets the first (and only) </head> in well-formed HTML.
  const injected = content.includes("</head>")
    ? content.replace("</head>", `${script}\n</head>`)
    : content.includes("</body>")
      ? content.replace("</body>", `${script}\n</body>`)
      : script + content;

  const buf = Buffer.from(injected, "utf8");
  res.writeHead(200, {
    "Content-Type": "text/html; charset=utf-8",
    "Content-Length": buf.length,
    "Cache-Control": sessionApiKey ? "no-store" : "no-cache",
  });
  if (req.method === "HEAD") {
    res.end();
  } else {
    res.end(buf);
  }
  return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// Static file serving
// ─────────────────────────────────────────────────────────────────────────────

function parseUrlPath(req, res) {
  const rawPath = (req.url ?? "/").split("?")[0];
  try {
    return decodeURIComponent(rawPath);
  } catch {
    res.writeHead(400);
    res.end("Bad Request");
    return null;
  }
}

function isGetOrHead(req) {
  return req.method === "GET" || req.method === "HEAD";
}

function needsRuntimeInjection(injectionOpts) {
  return Boolean(
    injectionOpts.sessionApiKey ||
    injectionOpts.authRequired ||
    injectionOpts.runtimeServicesInfo ||
    injectionOpts.lockToCloud ||
    injectionOpts.vscodeBasePath ||
    injectionOpts.disableTelemetry ||
    injectionOpts.featurePolicy ||
    (injectionOpts.basePath && injectionOpts.basePath !== "/"),
  );
}

function looksLikeAssetRequest(urlPath) {
  const last = urlPath.split("/").pop() ?? "";
  return ASSET_LIKE_EXTENSIONS.has(extname(last).toLowerCase());
}

function matchesAnyPrefix(urlPath, prefixes) {
  return prefixes.some((prefix) => matchesPathPrefix(urlPath, prefix));
}

function rejectUnavailable(res) {
  res.writeHead(503, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("Service Unavailable (no backend configured for this route)");
}

function notFound(res) {
  res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("Not Found");
}

function isMountedPath(urlPath, basePath) {
  return (
    basePath === "/" ||
    urlPath === basePath ||
    urlPath.startsWith(`${basePath}/`)
  );
}

function stripBasePathFromUrl(rawUrl, basePath) {
  if (basePath === "/") return rawUrl;

  const [rawPath = "/", ...rest] = (rawUrl || "/").split("?");
  const suffix = rawPath.slice(basePath.length) || "/";
  const path = suffix.startsWith("/") ? suffix : `/${suffix}`;
  return rest.length > 0 ? `${path}?${rest.join("?")}` : path;
}

function redirectToMountedPath(req, res, urlPath, basePath) {
  if (basePath === "/" || !isGetOrHead(req) || looksLikeAssetRequest(urlPath)) {
    return false;
  }

  const [, query = ""] = (req.url ?? "/").split("?", 2);
  const path = urlPath === "/" ? "/" : urlPath;
  const location = `${basePath}${path}${query ? `?${query}` : ""}`;
  res.writeHead(308, { Location: location });
  res.end();
  return true;
}

function setStaticHeaders(res, pathname) {
  const extension = extname(pathname).toLowerCase();
  if (extension === ".js" || extension === ".mjs") {
    res.setHeader("Content-Type", "application/javascript; charset=utf-8");
  }

  if (pathname.startsWith("/assets/")) {
    res.setHeader("Cache-Control", "public, max-age=31536000, immutable");
    return;
  }
  res.setHeader("Cache-Control", "no-cache");
}

function createStaticMiddleware(dirAbs) {
  return sirv(dirAbs, {
    // Builds replace hashed assets while the local server is running.
    dev: true,
    etag: true,
    single: false,
    setHeaders: setStaticHeaders,
  });
}

async function handleStatic(
  req,
  res,
  dirAbs,
  staticMiddleware,
  injectionOpts = {},
  rejectPrefixes = [],
  basePath = "/",
) {
  const urlPath = parseUrlPath(req, res);
  if (urlPath === null) return;

  if (!isMountedPath(urlPath, basePath)) {
    if (matchesAnyPrefix(urlPath, rejectPrefixes)) {
      rejectUnavailable(res);
      return;
    }
    if (!redirectToMountedPath(req, res, urlPath, basePath)) notFound(res);
    return;
  }

  const mountedUrl = stripBasePathFromUrl(req.url ?? "/", basePath);
  const mountedPath = parseUrlPath({ ...req, url: mountedUrl }, res);
  if (mountedPath === null) return;

  const injectRuntimeConfig = needsRuntimeInjection(injectionOpts);
  const indexPath = resolve(dirAbs, "index.html");

  if (
    injectRuntimeConfig &&
    isGetOrHead(req) &&
    (mountedPath === "/" || mountedPath === "/index.html")
  ) {
    if (await serveInjectedIndexHtml(req, res, indexPath, injectionOpts))
      return;
  }

  const mountedReq = Object.create(req);
  mountedReq.url = mountedUrl;

  staticMiddleware(mountedReq, res, async () => {
    if (matchesAnyPrefix(mountedPath, rejectPrefixes)) {
      rejectUnavailable(res);
      return;
    }

    if (isGetOrHead(req) && !looksLikeAssetRequest(mountedPath)) {
      if (await serveInjectedIndexHtml(req, res, indexPath, injectionOpts)) {
        return;
      }
    }

    notFound(res);
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Server
// ─────────────────────────────────────────────────────────────────────────────

export function startStaticServer(config) {
  const host = config.host || DEFAULT_BIND_HOST;
  const route = createRouter(config.routes);
  const proxy = createProxyHandlers({ label: `static:${config.port}` });
  const dirAbs = resolve(config.dir);
  const policy = applySessionKeyPolicy({
    host,
    sessionApiKey: config.sessionApiKey || null,
    authRequired: config.authRequired || false,
    allowLanSessionKey: config.allowLanSessionKey || false,
  });
  const injectionOpts = {
    sessionApiKey: policy.sessionApiKey,
    authRequired: policy.authRequired,
    runtimeServicesInfo: config.runtimeServicesInfo || null,
    lockToCloud: config.lockToCloud || null,
    basePath: normalizeBasePath(config.basePath),
    vscodeBasePath: config.vscodeBasePath || null,
    disableTelemetry: config.disableTelemetry || false,
    featurePolicy: config.featurePolicy || null,
  };
  const basePath = injectionOpts.basePath;
  const rejectPrefixes = config.rejectPrefixes ?? [];
  const noReferrerPrefixes = config.noReferrerPrefixes ?? [];
  const staticMiddleware = createStaticMiddleware(dirAbs);

  const uninstallDiagnostics = proxy.installDiagnostics();
  // DigitalOcean Managed Agents for the browser: with MARS_WEB=1, host the MARS
  // bridge and proxies to sessions' tunnel listeners, behind the session key
  // (see mars-web-bridge.mjs). Deliberately `config.sessionApiKey`, not
  // `policy.sessionApiKey`: the policy decides whether the key may be baked
  // into the HTML on a LAN bind (Docker binds `::` and strips it), while the
  // bridge only ever checks a key the client sends — the one the user types
  // on the API key screen. A LAN bind with no key at all refuses to mount.
  const marsWeb = mountMarsWebBridge({
    host,
    sessionApiKey: config.sessionApiKey || null,
  });

  const server = createServer((req, res) => {
    if (isForeignLoopbackRequest(req, host)) {
      res.writeHead(403, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Forbidden");
      return;
    }
    const url = req.url ?? "/";
    if (marsWeb?.handleHttp(req, res)) return;
    const backend = route(url);
    if (backend) {
      // The editor is advertised as `<origin><prefix>/?tkn=<token>`, and that
      // token is agent-server's session key. The workbench loads webviews,
      // previews and extension content from that document, so without this a
      // Referer carrying the key rides along on those subrequests.
      if (matchesAnyPrefix(url, noReferrerPrefixes)) {
        res.setHeader("Referrer-Policy", "no-referrer");
      }
      if (
        config.runtimeServicesInfo &&
        isServerInfoRequest(req) &&
        (req.method === "GET" || req.method === "HEAD")
      ) {
        proxyServerInfoRequest(req, res, backend, config.runtimeServicesInfo);
        return;
      }
      proxy.proxyHttp(req, res, backend);
      return;
    }
    if (config.contentSecurityPolicy) {
      res.setHeader("Content-Security-Policy", config.contentSecurityPolicy);
    }
    handleStatic(
      req,
      res,
      dirAbs,
      staticMiddleware,
      injectionOpts,
      rejectPrefixes,
      basePath,
    ).catch((err) => {
      console.error(`Static handler error for ${req.url}:`, err);
      if (!res.headersSent) {
        res.writeHead(500);
        res.end("Internal Server Error");
      }
    });
  });

  server.on("upgrade", (req, socket, head) => {
    if (isForeignLoopbackRequest(req, host, { upgrade: true })) {
      socket.end("HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
      return;
    }
    if (marsWeb?.handleUpgrade(req, socket, head)) return;
    const backend = route(req.url ?? "/");
    if (backend) {
      proxy.proxyWebSocket(req, socket, head, backend);
      return;
    }
    socket.destroy();
  });
  server.on("close", uninstallDiagnostics);
  server.on("close", () => {
    void marsWeb?.dispose().catch(() => {});
  });

  return new Promise((resolveListen) => {
    server.listen(config.port, host, () => {
      const displayPath = basePath === "/" ? "/" : `${basePath}/`;
      console.log("");
      console.log(
        `Static-server + proxy listening on http://${host}:${config.port}${displayPath}`,
      );
      console.log(`  Static dir: ${dirAbs}`);
      console.log(`  Base path: ${basePath}`);
      const sortedRoutes = Object.entries(config.routes).sort(
        ([a], [b]) => b.length - a.length,
      );
      for (const [prefix, backend] of sortedRoutes) {
        console.log(`  ${prefix} -> ${backend}`);
      }
      if (rejectPrefixes.length > 0) {
        for (const prefix of rejectPrefixes) {
          console.log(`  ${prefix} -> 503 (rejected)`);
        }
      }
      if (config.lockToCloud) {
        console.log(`  Backend setup locked to Cloud: ${config.lockToCloud}`);
      }
      if (config.featurePolicy?.disabled.length) {
        console.log(
          `  Features disabled: ${config.featurePolicy.disabled.join(", ")}`,
        );
      }
      console.log("  * (default) -> static files + SPA fallback");
      console.log("");
      resolveListen(server);
    });
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Main
// ─────────────────────────────────────────────────────────────────────────────

const isMainModule =
  process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;

if (isMainModule) {
  try {
    const config = parseArgs();
    await startStaticServer(config);
  } catch (err) {
    console.error(err instanceof Error ? err.message : err);
    process.exit(1);
  }
}
