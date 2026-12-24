import { request as httpRequest } from "node:http";
import { request as httpsRequest } from "node:https";
import { createProxyServer } from "httpxy";

const DEFAULT_PROXY_TIMEOUT_MS = 120_000;
const SERVER_INFO_PATH = "/server_info";
const BENIGN_SOCKET_ERRORS = new Set([
  "ECONNRESET",
  "EPIPE",
  "ECONNABORTED",
  "ERR_STREAM_PREMATURE_CLOSE",
]);

export function matchesPathPrefix(url, prefix) {
  return (
    url === prefix ||
    url.startsWith(prefix + "/") ||
    url.startsWith(prefix + "?")
  );
}

export function createRouter(routes, defaultBackend = null) {
  const sortedRoutes = Object.entries(routes).sort(
    ([a], [b]) => b.length - a.length,
  );

  return function route(url) {
    for (const [prefix, backend] of sortedRoutes) {
      if (matchesPathPrefix(url, prefix)) {
        return backend;
      }
    }
    return defaultBackend;
  };
}

export function isBenignSocketError(err) {
  return Boolean(err && BENIGN_SOCKET_ERRORS.has(err.code));
}

function firstForwardedValue(value) {
  return value?.split(",")[0].trim();
}

// changeOrigin rewrites Host, and httpxy's upgrade path adds no X-Forwarded-Host.
// The editor proxy and code-server compare Origin against the client-facing
// host, so forward it with the browser-visible port: code-server appends
// X-Forwarded-Port when X-Forwarded-Host carries none.
function forwardClientOrigin(req) {
  const host =
    firstForwardedValue(req.headers["x-forwarded-host"]) || req.headers.host;
  if (!host) return;
  const proto =
    firstForwardedValue(req.headers["x-forwarded-proto"]) ||
    (req.socket.encrypted ? "https" : "http");
  let hasPort = false;
  try {
    hasPort = new URL(`http://${host}`).port !== "";
  } catch {
    // Malformed Host: forward it untouched and let the upstream reject it.
    return;
  }
  req.headers["x-forwarded-host"] = host;
  req.headers["x-forwarded-proto"] = proto;
  if (!hasPort) {
    // Traefik reports "wss" on upgrades.
    req.headers["x-forwarded-port"] = /^(https|wss)$/i.test(proto)
      ? "443"
      : "80";
  }
}

function parseBackendUrl(backendUrl) {
  const url = new URL(backendUrl);
  if (url.protocol !== "http:" && url.protocol !== "https:") {
    throw new Error("Invalid backend URL");
  }
  return {
    hostname: url.hostname,
    port:
      Number.parseInt(url.port, 10) || (url.protocol === "https:" ? 443 : 80),
    protocol: url.protocol,
  };
}

function writeInvalidBackendUrlResponse(req, res) {
  const message = "Invalid backend URL";
  console.error(`Proxy error for ${req.url}: ${message}`);
  if (!res.headersSent) {
    res.writeHead(502, { "Content-Type": "text/plain; charset=utf-8" });
    res.end(`Bad Gateway: ${message}`);
  } else {
    res.destroy();
  }
}

function isHttpsTarget(target) {
  const protocol =
    typeof target === "string" ? target.slice(0, 6) : target?.protocol;
  return typeof protocol === "string" && protocol.toLowerCase() === "https:";
}

export function isServerInfoRequest(req) {
  const pathname = new URL(req.url ?? "/", "http://localhost").pathname;
  return pathname === SERVER_INFO_PATH;
}

export function proxyServerInfoRequest(
  req,
  res,
  backendUrl,
  runtimeServicesInfo,
) {
  let backend;
  try {
    backend = parseBackendUrl(backendUrl);
  } catch {
    writeInvalidBackendUrlResponse(req, res);
    return;
  }

  const request = backend.protocol === "https:" ? httpsRequest : httpRequest;
  const proxyReq = request(
    {
      hostname: backend.hostname,
      port: backend.port,
      path: req.url,
      method: req.method,
      headers: {
        ...req.headers,
        host: `${backend.hostname}:${backend.port}`,
      },
    },
    (proxyRes) => {
      const chunks = [];

      proxyRes.on("data", (chunk) => {
        chunks.push(Buffer.from(chunk));
      });

      proxyRes.on("error", (err) => {
        if (!isBenignSocketError(err)) {
          console.error(`Upstream response error for ${req.url}:`, err.message);
        }
        if (!res.headersSent) {
          res.writeHead(502);
          res.end(`Bad Gateway: ${err.message}`);
        } else {
          res.destroy();
        }
      });

      proxyRes.on("end", () => {
        const statusCode = proxyRes.statusCode ?? 502;
        const headers = { ...proxyRes.headers };
        const originalBody = Buffer.concat(chunks);

        if (statusCode < 200 || statusCode >= 300 || req.method === "HEAD") {
          res.writeHead(statusCode, headers);
          res.end(req.method === "HEAD" ? "" : originalBody);
          return;
        }

        try {
          const serverInfo = JSON.parse(originalBody.toString("utf8"));
          const runtimeServices =
            typeof runtimeServicesInfo === "string"
              ? JSON.parse(runtimeServicesInfo)
              : runtimeServicesInfo;
          const body = Buffer.from(
            JSON.stringify({
              ...serverInfo,
              runtime_services: runtimeServices,
            }),
            "utf8",
          );

          delete headers["content-length"];
          delete headers["transfer-encoding"];
          headers["content-type"] = "application/json; charset=utf-8";
          headers["cache-control"] = "no-store";
          res.writeHead(statusCode, headers);
          res.end(body);
        } catch (err) {
          console.warn(
            `Could not append runtime_services to ${SERVER_INFO_PATH}: ${
              err instanceof Error ? err.message : String(err)
            }`,
          );
          res.writeHead(statusCode, headers);
          res.end(originalBody);
        }
      });
    },
  );

  proxyReq.on("error", (err) => {
    if (!isBenignSocketError(err)) {
      console.error(`Proxy error for ${req.url}:`, err.message);
    }
    if (!res.headersSent) {
      res.writeHead(502);
      res.end(`Bad Gateway: ${err.message}`);
    } else {
      res.destroy();
    }
  });

  req.on("error", (err) => {
    if (!isBenignSocketError(err)) {
      console.error(`Client request error for ${req.url}:`, err.message);
    }
    proxyReq.destroy();
  });

  res.on("error", (err) => {
    if (!isBenignSocketError(err)) {
      console.error(`Client response error for ${req.url}:`, err.message);
    }
    proxyReq.destroy();
  });

  req.pipe(proxyReq, { end: true });
}

/**
 * An `onResponse` for createProxyHandlers' proxyHttp that rewrites a JSON
 * body through `transform` — buffered, re-serialized, and sent with a fixed
 * Content-Length, as proxyServerInfoRequest does. Any other response, an
 * encoded one, and a JSON body past `limit` bytes stream through untouched
 * (what was buffered first, then the rest), never truncated into broken
 * JSON.
 *
 * @param {(body: unknown) => unknown} transform
 * @param {{ limit: number }} options
 */
export function rewriteJsonResponse(transform, { limit }) {
  return (proxyRes, req, res) => {
    const status = proxyRes.statusCode ?? 502;
    const headers = { ...proxyRes.headers };
    const encoding = headers["content-encoding"];
    const isJson = /\bapplication\/json\b/i.test(headers["content-type"] ?? "");
    if (
      !isJson ||
      req.method === "HEAD" ||
      (encoding && encoding !== "identity")
    ) {
      res.writeHead(status, headers);
      proxyRes.pipe(res);
      return;
    }
    const chunks = [];
    let size = 0;
    let streaming = false;
    proxyRes.on("data", (chunk) => {
      if (streaming) return;
      size += chunk.length;
      if (size <= limit) {
        chunks.push(chunk);
        return;
      }
      streaming = true;
      res.writeHead(status, headers);
      for (const buffered of chunks.splice(0)) res.write(buffered);
      res.write(chunk);
      proxyRes.pipe(res);
    });
    proxyRes.on("end", () => {
      if (streaming) return;
      let body = Buffer.concat(chunks);
      try {
        body = Buffer.from(
          JSON.stringify(transform(JSON.parse(body.toString("utf8")))),
        );
      } catch {
        // Not JSON after all; pass it through as received.
      }
      delete headers["transfer-encoding"];
      headers["content-length"] = String(body.length);
      res.writeHead(status, headers);
      res.end(body);
    });
  };
}

function once(fn) {
  let called = false;
  return (...args) => {
    if (called) return;
    called = true;
    fn(...args);
  };
}

function textErrorBody(message) {
  return {
    contentType: "text/plain; charset=utf-8",
    body: `Bad Gateway: ${message}`,
  };
}

function writeProxyError(res, message, errorBody) {
  if (res.destroyed) return;
  if (!res.headersSent) {
    const { contentType, body } = errorBody(message);
    res.writeHead(502, { "Content-Type": contentType });
    res.end(body);
    return;
  }
  res.destroy();
}

/**
 * @param {object} [options]
 * @param {string} [options.label] Prefix for log lines and metrics
 * @param {number} [options.timeout] Client socket idle timeout in ms; 0 = none
 * @param {number} [options.proxyTimeout] Upstream response timeout in ms; 0 = none
 * @param {boolean} [options.xfwd] Add X-Forwarded-* headers upstream
 * @param {(message: string) => { contentType: string, body: string }} [options.errorBody]
 *   The 502 written when the upstream fails before a response started
 * @param {(proxySocket: import("node:net").Socket) => void} [options.onProxySocket]
 *   Called with each upstream socket of an established WebSocket proxy
 */
export function createProxyHandlers({
  label = "proxy",
  timeout = DEFAULT_PROXY_TIMEOUT_MS,
  proxyTimeout = DEFAULT_PROXY_TIMEOUT_MS,
  xfwd = true,
  errorBody = textErrorBody,
  onProxySocket,
} = {}) {
  const proxy = createProxyServer({
    ws: true,
    changeOrigin: true,
    xfwd,
    // httpxy attaches a new callback for every request when `timeout` is set.
    // Own the downstream deadline below so keep-alive sockets retain one listener.
    timeout: 0,
    proxyTimeout,
  });
  const timedDownstreamSockets = new WeakSet();
  if (onProxySocket) proxy.on("proxySocket", onProxySocket);
  const metrics = {
    activeHttpRequests: 0,
    activeWebSockets: 0,
    totalHttpRequests: 0,
    totalWebSockets: 0,
    totalErrors: 0,
  };

  /** Per-request `onResponse` handlers; see proxyHttp. */
  const responseHandlers = new WeakMap();
  proxy.on("proxyRes", (proxyRes, req, res) => {
    responseHandlers.get(req)?.(proxyRes, req, res);
  });

  proxy.on("error", (err, _req, resOrSocket, target) => {
    metrics.totalErrors += 1;
    const targetText = target ? ` -> ${target}` : "";
    if (!isBenignSocketError(err)) {
      console.error(`[${label}] Proxy error${targetText}: ${err.message}`);
    }
    if (resOrSocket && typeof resOrSocket.writeHead === "function") {
      writeProxyError(resOrSocket, err.message, errorBody);
    } else if (resOrSocket && typeof resOrSocket.destroy === "function") {
      resOrSocket.destroy();
    }
  });

  /**
   * @param {import("node:http").IncomingMessage} req
   * @param {import("node:http").ServerResponse} res
   * @param {string} target
   * @param {object} [options]
   * @param {Record<string, string>} [options.headers] Set on the upstream request
   * @param {(proxyRes: import("node:http").IncomingMessage, req: import("node:http").IncomingMessage, res: import("node:http").ServerResponse) => void} [options.onResponse]
   *   Writes the response itself instead of it being piped through (e.g.
   *   rewriteJsonResponse).
   */
  function proxyHttp(req, res, target, { headers, onResponse } = {}) {
    if (timeout > 0 && !timedDownstreamSockets.has(req.socket)) {
      const socket = req.socket;
      timedDownstreamSockets.add(socket);
      socket.setTimeout(timeout, () => socket.destroy());
    }

    if (xfwd) forwardClientOrigin(req);
    metrics.activeHttpRequests += 1;
    metrics.totalHttpRequests += 1;
    const finish = once(() => {
      metrics.activeHttpRequests = Math.max(0, metrics.activeHttpRequests - 1);
    });
    res.on("close", finish);
    res.on("finish", finish);
    res.on("error", finish);

    const handleProxyError = (err) => {
      metrics.totalErrors += 1;
      if (!isBenignSocketError(err)) {
        console.error(
          `[${label}] Proxy error for ${req.url} -> ${target}:`,
          err,
        );
      }
      writeProxyError(
        res,
        err instanceof Error ? err.message : String(err),
        errorBody,
      );
      finish();
    };

    const options = { target, headers };
    if (!isHttpsTarget(target)) {
      // One upstream connection per request for plain-HTTP backends (the
      // local Agent Server, automation, static server). httpxy's default
      // keep-alive agent hands a pooled socket to the next request even when
      // the backend is about to close it: uvicorn closes the connection a few
      // ms after an unhandled-exception 500 that said `Connection:
      // keep-alive`, and the request after it failed with ECONNRESET, which
      // the client saw as a 502 (#20784). HTTPS backends (Cloud) keep the
      // pool, where a new connection costs a TLS handshake.
      options.agent = false;
    }
    if (onResponse) {
      responseHandlers.set(req, onResponse);
      options.selfHandleResponse = true;
    }
    try {
      proxy.web(req, res, options).catch(handleProxyError);
    } catch (err) {
      handleProxyError(err);
    }
  }

  function proxyWebSocket(req, socket, head, target) {
    if (xfwd) forwardClientOrigin(req);
    metrics.activeWebSockets += 1;
    metrics.totalWebSockets += 1;
    const finish = once(() => {
      metrics.activeWebSockets = Math.max(0, metrics.activeWebSockets - 1);
    });
    socket.on("close", finish);
    socket.on("error", finish);

    try {
      proxy.ws(req, socket, { target }, head).catch((err) => {
        metrics.totalErrors += 1;
        if (!isBenignSocketError(err)) {
          console.error(
            `[${label}] WebSocket proxy error for ${req.url} -> ${target}:`,
            err,
          );
        }
        socket.destroy();
        finish();
      });
    } catch (err) {
      metrics.totalErrors += 1;
      if (!isBenignSocketError(err)) {
        console.error(
          `[${label}] WebSocket proxy error for ${req.url} -> ${target}:`,
          err,
        );
      }
      socket.destroy();
      finish();
    }
  }

  function dumpMetrics() {
    console.log(
      `[${label}] active_http=${metrics.activeHttpRequests} ` +
        `active_ws=${metrics.activeWebSockets} ` +
        `total_http=${metrics.totalHttpRequests} ` +
        `total_ws=${metrics.totalWebSockets} ` +
        `total_errors=${metrics.totalErrors}`,
    );
  }

  function installDiagnostics(signal = "SIGUSR1") {
    process.on(signal, dumpMetrics);
    return () => {
      process.off(signal, dumpMetrics);
    };
  }

  return {
    proxyHttp,
    proxyWebSocket,
    dumpMetrics,
    installDiagnostics,
    metrics,
  };
}
