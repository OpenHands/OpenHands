import {
  createServer,
  request,
  type IncomingMessage,
  type Server,
} from "node:http";
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { WebSocket, WebSocketServer } from "ws";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  MONACO_CDN_PATH,
  parseArgs,
  resolveContentSecurityPolicy,
  serializeForInlineScript,
  startStaticServer,
} from "../../scripts/static-server.mjs";

// parseArgs reads process.env by default; keep an operator's exported policy
// out of these tests, as vite.config.ts does for the dev-server define.
beforeEach(() => {
  vi.stubEnv("AGENT_CANVAS_FEATURES", "");
  vi.stubEnv("AGENT_CANVAS_FEATURES_FILE", "");
});

afterEach(() => {
  vi.unstubAllEnvs();
});

describe("static-server.mjs", () => {
  const servers: Server[] = [];
  const tempDirs: string[] = [];

  afterEach(async () => {
    await Promise.all(
      servers.splice(0).map(
        (server) =>
          new Promise<void>((resolve) => {
            server.close(() => resolve());
          }),
      ),
    );

    for (const dir of tempDirs.splice(0)) {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  async function startServer(
    dir: string,
    overrides: Partial<Parameters<typeof startStaticServer>[0]> = {},
  ) {
    const server = await startStaticServer({
      port: 0,
      host: "127.0.0.1",
      dir,
      routes: {},
      ...overrides,
    });
    servers.push(server);

    const address = server.address();
    if (!address || typeof address === "string") {
      throw new Error("Static server did not bind to a TCP port");
    }

    return `http://127.0.0.1:${address.port}`;
  }

  async function startHttpServer(server: Server) {
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => {
        server.off("error", reject);
        resolve();
      });
    });
    servers.push(server);
    const address = server.address();
    if (!address || typeof address === "string") {
      throw new Error("Server did not bind to a TCP port");
    }
    return `http://127.0.0.1:${address.port}`;
  }

  async function getJson(url: string) {
    return new Promise<{ status: number; body: unknown }>((resolve, reject) => {
      const req = request(url, { method: "GET" }, (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          body += chunk;
        });
        res.on("end", () => {
          try {
            resolve({
              status: res.statusCode ?? 0,
              body: JSON.parse(body),
            });
          } catch (error) {
            reject(error);
          }
        });
      });
      req.on("error", reject);
      req.end();
    });
  }

  async function getText(url: string) {
    return new Promise<{ status: number; body: string }>((resolve, reject) => {
      const req = request(url, { method: "GET" }, (res) => {
        let body = "";
        res.setEncoding("utf8");
        res.on("data", (chunk) => {
          body += chunk;
        });
        res.on("end", () => {
          resolve({
            status: res.statusCode ?? 0,
            body,
          });
        });
      });
      req.on("error", reject);
      req.end();
    });
  }

  describe("parseArgs", () => {
    it("defaults host to IPv4 loopback", () => {
      expect(parseArgs([]).host).toBe("127.0.0.1");
    });

    it("defaults sessionApiKey to null", () => {
      const config = parseArgs([]);
      expect(config.sessionApiKey).toBeNull();
    });

    it("parses --session-api-key", () => {
      const config = parseArgs(["--session-api-key", "my-test-key"]);
      expect(config.sessionApiKey).toBe("my-test-key");
    });

    it("treats empty string as null for session key", () => {
      const config = parseArgs(["--session-api-key", ""]);
      expect(config.sessionApiKey).toBeNull();
    });

    it("falls back to the SESSION_API_KEY env var when no flag is given", () => {
      const previous = process.env.SESSION_API_KEY;
      try {
        process.env.SESSION_API_KEY = "env-key";
        const config = parseArgs([]);
        expect(config.sessionApiKey).toBe("env-key");
      } finally {
        if (previous === undefined) {
          delete process.env.SESSION_API_KEY;
        } else {
          process.env.SESSION_API_KEY = previous;
        }
      }
    });

    it("prefers --session-api-key over the SESSION_API_KEY env var", () => {
      const previous = process.env.SESSION_API_KEY;
      try {
        process.env.SESSION_API_KEY = "env-key";
        const config = parseArgs(["--session-api-key", "argv-key"]);
        expect(config.sessionApiKey).toBe("argv-key");
      } finally {
        if (previous === undefined) {
          delete process.env.SESSION_API_KEY;
        } else {
          process.env.SESSION_API_KEY = previous;
        }
      }
    });

    it("ignores the SESSION_API_KEY env var in public mode (--auth-required)", () => {
      const previous = process.env.SESSION_API_KEY;
      try {
        process.env.SESSION_API_KEY = "env-key";
        const config = parseArgs(["--auth-required"]);
        expect(config.sessionApiKey).toBeNull();
        expect(config.authRequired).toBe(true);
      } finally {
        if (previous === undefined) {
          delete process.env.SESSION_API_KEY;
        } else {
          process.env.SESSION_API_KEY = previous;
        }
      }
    });

    it("defaults runtimeServicesInfo to null", () => {
      const config = parseArgs([]);
      expect(config.runtimeServicesInfo).toBeNull();
    });

    it("defaults lockToCloud to null", () => {
      const config = parseArgs([]);
      expect(config.lockToCloud).toBeNull();
    });

    it("parses --lock-to-cloud", () => {
      const config = parseArgs([
        "--lock-to-cloud",
        "https://cloud.example.com",
      ]);
      expect(config.lockToCloud).toBe("https://cloud.example.com");
    });

    it("treats empty string as null for lockToCloud", () => {
      const config = parseArgs(["--lock-to-cloud", ""]);
      expect(config.lockToCloud).toBeNull();
    });

    it("defaults disableTelemetry to false", () => {
      const config = parseArgs([], {});
      expect(config.disableTelemetry).toBe(false);
    });

    it("parses --disable-telemetry", () => {
      const config = parseArgs(["--disable-telemetry"], {});
      expect(config.disableTelemetry).toBe(true);
    });

    it("enables disableTelemetry from AGENT_CANVAS_DISABLE_TELEMETRY=1", () => {
      const config = parseArgs([], { AGENT_CANVAS_DISABLE_TELEMETRY: "1" });
      expect(config.disableTelemetry).toBe(true);
    });

    it("enables disableTelemetry from AGENT_CANVAS_DISABLE_TELEMETRY=true", () => {
      const config = parseArgs([], { AGENT_CANVAS_DISABLE_TELEMETRY: "true" });
      expect(config.disableTelemetry).toBe(true);
    });

    it("ignores a falsy AGENT_CANVAS_DISABLE_TELEMETRY value", () => {
      const config = parseArgs([], { AGENT_CANVAS_DISABLE_TELEMETRY: "0" });
      expect(config.disableTelemetry).toBe(false);
    });

    it("defaults basePath to root", () => {
      const config = parseArgs([]);
      expect(config.basePath).toBe("/");
    });

    it("parses and normalizes --base-path", () => {
      const config = parseArgs(["--base-path", "canvas/"]);
      expect(config.basePath).toBe("/canvas");
    });

    it("treats empty string as root for basePath", () => {
      const config = parseArgs(["--base-path", ""]);
      expect(config.basePath).toBe("/");
    });

    it("parses --runtime-services-info", () => {
      const json = '{"mode":"docker"}';
      const config = parseArgs(["--runtime-services-info", json]);
      expect(config.runtimeServicesInfo).toBe(json);
    });

    it("treats empty string as null for runtime services info", () => {
      const config = parseArgs(["--runtime-services-info", ""]);
      expect(config.runtimeServicesInfo).toBeNull();
    });
  });

  describe("serializeForInlineScript", () => {
    it("escapes '<' and '>' to prevent breaking out of script tags", () => {
      const input = "</script><script>alert(1)</script>";
      const result = serializeForInlineScript(input);
      expect(result).not.toContain("<");
      expect(result).not.toContain(">");
      expect(result).toBe(
        '"\\u003c/script\\u003e\\u003cscript\\u003ealert(1)\\u003c/script\\u003e"',
      );
    });

    it("escapes line and paragraph separators U+2028 and U+2029", () => {
      const input = "line1\u2028line2\u2029line3";
      const result = serializeForInlineScript(input);
      expect(result).toContain("\\u2028");
      expect(result).toContain("\\u2029");
      expect(result).not.toContain("\u2028");
      expect(result).not.toContain("\u2029");
    });

    it("serializes complex objects properly with escaping", () => {
      const input = { key: "<test>", count: 42 };
      const result = serializeForInlineScript(input);
      expect(result).toBe('{"key":"\\u003ctest\\u003e","count":42}');
    });
  });

  describe("--vscode-base-path", () => {
    it("parses the prefix and normalizes a trailing slash", () => {
      const config = parseArgs([
        "--route",
        "/vscode=http://127.0.0.1:8001",
        "--vscode-base-path",
        "/vscode/",
      ]);
      expect(config.vscodeBasePath).toBe("/vscode");
    });

    it("defaults to null so an origin advertises nothing unless asked", () => {
      expect(parseArgs([]).vscodeBasePath).toBeNull();
    });

    it("rejects a value that is not a path", () => {
      expect(() => parseArgs(["--vscode-base-path", "vscode"])).toThrow(
        /must start with '\//,
      );
    });

    // The guard that makes this flag trustworthy: advertising the editor and
    // routing it are the same decision, so a prefix with no route behind it
    // must not start. Without it, the frontend would render the control and
    // the navigation would fall through to the SPA — the exact bug the flag
    // exists to prevent.
    it("refuses to start when the advertised prefix has no matching route", () => {
      const exit = vi.spyOn(process, "exit").mockImplementation((() => {
        throw new Error("process.exit");
      }) as never);
      const error = vi.spyOn(console, "error").mockImplementation(() => {});

      try {
        expect(() =>
          parseArgs([
            "--route",
            "/api=http://127.0.0.1:8000",
            "--vscode-base-path",
            "/vscode",
          ]),
        ).toThrow("process.exit");
        expect(exit).toHaveBeenCalledWith(1);
        expect(error.mock.calls[0][0]).toContain("has no matching --route");
      } finally {
        exit.mockRestore();
        error.mockRestore();
      }
    });
  });

  describe("vscode base path injection", () => {
    async function startServerAdvertising(
      dir: string,
      vscodeBasePath: string | null,
    ) {
      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir,
        routes: {},
        vscodeBasePath,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") {
        throw new Error("Static server did not bind to a TCP port");
      }
      return `http://127.0.0.1:${address.port}`;
    }

    function makeBuildDir() {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );
      return buildDir;
    }

    // Read by getOriginVSCodeBasePath() in src/utils/vscode-origin.ts, which
    // is what lets the frontend tell "this server has an editor" apart from
    // "this origin can reach it".
    it("exposes the prefix on window.__AGENT_CANVAS_VSCODE_BASE_PATH__", async () => {
      const origin = await startServerAdvertising(makeBuildDir(), "/vscode");
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).toContain(
        'window.__AGENT_CANVAS_VSCODE_BASE_PATH__="/vscode"',
      );
    });

    // Public mode: the same document, served without the advertisement, is
    // what hides the control on an origin that has no editor route.
    it("injects nothing when the origin serves no editor", async () => {
      const origin = await startServerAdvertising(makeBuildDir(), null);
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).not.toContain("__AGENT_CANVAS_VSCODE_BASE_PATH__");
    });
  });

  describe("runtime services info exposure", () => {
    async function startServerWithRuntimeInfo(
      dir: string,
      runtimeServicesInfo: string,
    ) {
      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir,
        routes: {},
        runtimeServicesInfo,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") {
        throw new Error("Static server did not bind to a TCP port");
      }
      return `http://127.0.0.1:${address.port}`;
    }

    // Legacy compatibility for older Docker / published-binary frontend
    // bundles, which read runtime services from this injected window global.
    // New bundles read /server_info.runtime_services instead.
    it("exposes the JSON on window.__AGENT_CANVAS_RUNTIME_SERVICES_INFO__", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const info = JSON.stringify({
        mode: "docker",
        services: {
          agent_server: { url_from_agent: "http://127.0.0.1:18000" },
        },
      });
      const origin = await startServerWithRuntimeInfo(buildDir, info);
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).toContain("window.__AGENT_CANVAS_RUNTIME_SERVICES_INFO__");
      // Stored as a JSON *string* (note the escaped quotes) so older browser
      // code can JSON.parse it.
      expect(body).toContain('\\"mode\\"');
      expect(body).toContain("docker");
    });

    it("does not inject when runtimeServicesInfo is null", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir: buildDir,
        routes: {},
        runtimeServicesInfo: null,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") throw new Error("No port");
      const origin = `http://127.0.0.1:${(address as { port: number }).port}`;

      const body = await (await fetch(`${origin}/`)).text();
      expect(body).not.toContain("__AGENT_CANVAS_RUNTIME_SERVICES_INFO__");
    });

    it("adds runtime_services to proxied /server_info", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const upstreamOrigin = await startHttpServer(
        createServer((_req, res) => {
          res.writeHead(200, { "Content-Type": "application/json" });
          res.end(JSON.stringify({ version: "1.48.0" }));
        }),
      );
      const runtimeServicesInfo = JSON.stringify({
        mode: "docker",
        services: {
          agent_server: { url_from_agent: "http://127.0.0.1:18000" },
        },
      });

      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir: buildDir,
        routes: { "/server_info": upstreamOrigin },
        runtimeServicesInfo,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") throw new Error("No port");
      const origin = `http://127.0.0.1:${address.port}`;

      const response = await getJson(`${origin}/server_info`);
      const body = response.body as {
        version?: string;
        runtime_services?: unknown;
      };

      expect(response.status).toBe(200);
      expect(body.version).toBe("1.48.0");
      expect(body.runtime_services).toEqual(JSON.parse(runtimeServicesInfo));
    });

    it("returns 502 when proxied /server_info target URL is invalid", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const runtimeServicesInfo = JSON.stringify({
        mode: "docker",
        services: {},
      });
      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir: buildDir,
        routes: { "/server_info": "not-a-url" },
        runtimeServicesInfo,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") throw new Error("No port");
      const origin = `http://127.0.0.1:${address.port}`;

      const response = await getText(`${origin}/server_info`);

      expect(response.status).toBe(502);
      expect(response.body).toContain("Bad Gateway");
      expect(response.body).toContain("Invalid backend URL");
      expect(server.listening).toBe(true);
    });
  });

  describe("lock-to-cloud injection", () => {
    async function startServerLockedToCloud(dir: string, lockToCloud: string) {
      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir,
        routes: {},
        lockToCloud,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") {
        throw new Error("Static server did not bind to a TCP port");
      }
      return `http://127.0.0.1:${address.port}`;
    }

    it("exposes the locked Cloud URL on window.__AGENT_CANVAS_LOCK_TO_CLOUD__", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerLockedToCloud(
        buildDir,
        "https://cloud.example.com",
      );
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).toContain("window.__AGENT_CANVAS_LOCK_TO_CLOUD__");
      expect(body).toContain('"https://cloud.example.com"');
    });

    it("injects lock-to-cloud into SPA fallback index.html", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerLockedToCloud(
        buildDir,
        "https://cloud.example.com",
      );
      const response = await fetch(`${origin}/some/deep/route`);
      const body = await response.text();

      expect(response.status).toBe(200);
      expect(body).toContain("__AGENT_CANVAS_LOCK_TO_CLOUD__");
    });
  });

  describe("content security policy", () => {
    it("is sent only by a cloud-locked Canvas", () => {
      expect(parseArgs([], {}).contentSecurityPolicy).toBeNull();
      expect(
        parseArgs(["--lock-to-cloud", "https://app.all-hands.dev"], {})
          .contentSecurityPolicy,
      ).toContain("default-src 'self'");
    });

    it("lets Canvas connect to the cloud and its sibling runtime hosts only", () => {
      const policy = resolveContentSecurityPolicy(
        "https://app.all-hands.dev",
        {},
      );
      const directive = (name: string) =>
        policy!.split("; ").find((d) => d.startsWith(`${name} `));

      expect(directive("connect-src")).toBe(
        "connect-src 'self' https://app.all-hands.dev https://*.all-hands.dev " +
          "wss://*.all-hands.dev https://z.openhands.dev https://api.github.com " +
          "https://gitlab.com https://api.openai.com",
      );
      expect(directive("script-src")).toBe(
        `script-src 'self' 'unsafe-inline' blob: https://z.openhands.dev ${MONACO_CDN_PATH}`,
      );
      expect(directive("frame-ancestors")).toBe("frame-ancestors 'self'");
    });

    it.each([
      ["https://app.oh.example.co.uk", "https://*.oh.example.co.uk"],
      ["https://example.com", "https://*.example.com"],
    ])("derives the runtime hosts of %s", (cloud, siblings) => {
      expect(resolveContentSecurityPolicy(cloud, {})).toContain(siblings);
    });

    it("names no sibling hosts for localhost", () => {
      const policy = resolveContentSecurityPolicy("http://localhost:3000", {});

      expect(policy).toContain(
        "connect-src 'self' http://localhost:3000 https:",
      );
      expect(policy).not.toContain("*.");
    });

    it.each([
      ["", null],
      ["  default-src 'none'  ", "default-src 'none'"],
    ])(
      "is replaced by AGENT_CANVAS_CONTENT_SECURITY_POLICY=%j",
      (value, expected) => {
        expect(
          resolveContentSecurityPolicy("https://app.all-hands.dev", {
            AGENT_CANVAS_CONTENT_SECURITY_POLICY: value,
          }),
        ).toBe(expected);
      },
    );

    it("allows the Monaco path @monaco-editor/loader loads from", () => {
      const loaderConfig = readFileSync(
        path.join(
          process.cwd(),
          "node_modules/@monaco-editor/loader/lib/cjs/config/index.js",
        ),
        "utf8",
      );

      expect(loaderConfig).toContain(`${MONACO_CDN_PATH}min/vs`);
    });

    it("is sent with the page and its assets", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(path.join(buildDir, "index.html"), "<html></html>");
      mkdirSync(path.join(buildDir, "assets"));
      writeFileSync(path.join(buildDir, "assets", "app.js"), "");

      const origin = await startServer(buildDir, {
        contentSecurityPolicy: "default-src 'self'",
      });

      for (const route of ["/", "/deep/route", "/assets/app.js"]) {
        const response = await fetch(`${origin}${route}`);
        expect(response.headers.get("content-security-policy")).toBe(
          "default-src 'self'",
        );
      }
    });
  });

  describe("disable-telemetry injection", () => {
    async function startServerWithDisabledTelemetry(dir: string) {
      const origin = await startServer(dir, { disableTelemetry: true });
      return origin;
    }

    it("exposes window.__AGENT_CANVAS_DO_NOT_TRACK__ when enabled", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerWithDisabledTelemetry(buildDir);
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).toContain("window.__AGENT_CANVAS_DO_NOT_TRACK__=true");
    });

    it("injects the flag into the SPA fallback index.html", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerWithDisabledTelemetry(buildDir);
      const response = await fetch(`${origin}/some/deep/route`);
      const body = await response.text();

      expect(response.status).toBe(200);
      expect(body).toContain("window.__AGENT_CANVAS_DO_NOT_TRACK__=true");
    });

    it("does not inject the flag when telemetry is not disabled", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServer(buildDir);
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).not.toContain("__AGENT_CANVAS_DO_NOT_TRACK__");
    });
  });

  describe("feature policy injection", () => {
    it("reads the policy from AGENT_CANVAS_FEATURES", () => {
      const config = parseArgs([], {
        AGENT_CANVAS_FEATURES: '{"version":1,"disabled":["backends.add"]}',
      });
      expect(config.featurePolicy).toEqual({
        version: 1,
        disabled: ["backends.add"],
      });
    });

    it("exposes the policy on window.__AGENT_CANVAS_FEATURE_POLICY__", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServer(buildDir, {
        featurePolicy: { version: 1, disabled: ["backends.add"] },
      });
      const body = await (await fetch(`${origin}/conversations`)).text();

      expect(body).toContain(
        'window.__AGENT_CANVAS_FEATURE_POLICY__={"version":1,"disabled":["backends.add"]}',
      );
    });

    it("does not inject a policy when none is configured", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServer(buildDir);
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).not.toContain("__AGENT_CANVAS_FEATURE_POLICY__");
    });
  });

  describe("session key injection", () => {
    async function startServerWithKey(dir: string, sessionApiKey: string) {
      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir,
        routes: {},
        sessionApiKey,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") {
        throw new Error("Static server did not bind to a TCP port");
      }
      return `http://127.0.0.1:${address.port}`;
    }

    it("injects session key script into index.html", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerWithKey(buildDir, "test-session-key");
      const response = await fetch(`${origin}/`);

      expect(response.status).toBe(200);
      const body = await response.text();
      expect(body).toContain("openhands-agent-server-config");
      expect(body).toContain("test-session-key");
      expect(body).toContain("sessionApiKey");
    });

    // Regression test: the published `agent-canvas` binary builds without
    // VITE_SESSION_API_KEY baked in, so the React app reads the key from
    // `window.__AGENT_CANVAS_SESSION_API_KEY__` (see
    // `getBakedSessionApiKey()` in `src/api/agent-server-config.ts`).
    // Without this assignment, `makeDefaultLocalBackend()` returns null
    // on a fresh install and the user gets the Manage Backends modal
    // instead of onboarding.
    it("exposes the session key on window.__AGENT_CANVAS_SESSION_API_KEY__", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerWithKey(buildDir, "runtime-key");
      const response = await fetch(`${origin}/`);
      const body = await response.text();

      expect(body).toContain("window.__AGENT_CANVAS_SESSION_API_KEY__");
      expect(body).toContain('"runtime-key"');
      // The window assignment must precede the localStorage write so the
      // global is set even if storage access throws (private mode, etc.).
      const windowIdx = body.indexOf("__AGENT_CANVAS_SESSION_API_KEY__");
      const localStorageIdx = body.indexOf("openhands-agent-server-config");
      expect(windowIdx).toBeGreaterThan(-1);
      expect(localStorageIdx).toBeGreaterThan(-1);
      expect(windowIdx).toBeLessThan(localStorageIdx);
    });

    it("injects session key into SPA fallback index.html", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerWithKey(buildDir, "fallback-key");
      const response = await fetch(`${origin}/some/deep/route`);

      expect(response.status).toBe(200);
      const body = await response.text();
      expect(body).toContain("fallback-key");
    });

    it("does not inject into non-html asset responses", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      mkdirSync(path.join(buildDir, "assets"));
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );
      writeFileSync(
        path.join(buildDir, "assets", "app.js"),
        "console.log('app');",
      );

      const origin = await startServerWithKey(buildDir, "should-not-inject");
      const response = await fetch(`${origin}/assets/app.js`);

      expect(response.status).toBe(200);
      const body = await response.text();
      expect(body).not.toContain("should-not-inject");
    });

    it("sets Cache-Control: no-store when session key is injected", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServerWithKey(buildDir, "cache-test-key");
      const response = await fetch(`${origin}/`);

      expect(response.headers.get("cache-control")).toBe("no-store");
    });

    it("sets Cache-Control: no-cache when session key is not present but other config is injected", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir: buildDir,
        routes: {},
        authRequired: true,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") throw new Error("No port");
      const origin = `http://127.0.0.1:${(address as { port: number }).port}`;

      const response = await fetch(`${origin}/`);

      expect(response.headers.get("cache-control")).toBe("no-cache");
    });

    it("does not inject the env session key when bound off-loopback", async () => {
      const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      try {
        const server = await startStaticServer({
          ...parseArgs(["--host", "0.0.0.0"], {
            SESSION_API_KEY: "lan-secret",
          }),
          port: 0,
          dir: buildDir,
        });
        servers.push(server);
        const address = server.address();
        if (!address || typeof address === "string") {
          throw new Error("Static server did not bind to a TCP port");
        }
        const origin = `http://127.0.0.1:${address.port}`;
        const body = await (await fetch(`${origin}/`)).text();

        expect(body).not.toContain("lan-secret");
        expect(body).not.toContain("__AGENT_CANVAS_SESSION_API_KEY__");
        expect(body).toContain("__AGENT_CANVAS_AUTH_REQUIRED__");
        expect(warn).toHaveBeenCalled();
      } finally {
        warn.mockRestore();
      }
    });

    it("injects the session key off-loopback only with --allow-lan-session-key", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const server = await startStaticServer({
        port: 0,
        host: "0.0.0.0",
        dir: buildDir,
        routes: {},
        sessionApiKey: "container-key",
        allowLanSessionKey: true,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") {
        throw new Error("Static server did not bind to a TCP port");
      }
      const origin = `http://127.0.0.1:${address.port}`;
      const body = await (await fetch(`${origin}/`)).text();

      expect(body).toContain("container-key");
      expect(body).toContain("__AGENT_CANVAS_SESSION_API_KEY__");
    });

    it("escapes HTML special characters and script closing tags in injected values", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const payload = '</script><script>alert("xss")</script>';
      const origin = await startServerWithKey(buildDir, payload);
      const response = await fetch(`${origin}/`);
      const body = await response.text();

      expect(body).not.toContain("</script><script>");
      expect(body).toContain("\\u003c/script\\u003e\\u003cscript\\u003e");
    });

    it("does not inject when sessionApiKey is null", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const server = await startStaticServer({
        port: 0,
        host: "127.0.0.1",
        dir: buildDir,
        routes: {},
        sessionApiKey: null,
      });
      servers.push(server);
      const address = server.address();
      if (!address || typeof address === "string") throw new Error("No port");
      const origin = `http://127.0.0.1:${(address as { port: number }).port}`;

      const response = await fetch(`${origin}/`);
      const body = await response.text();
      expect(body).not.toContain("openhands-agent-server-config");
      expect(body).not.toContain("__AGENT_CANVAS_SESSION_API_KEY__");
    });

    it("injects session key into HTML without </head> tag (falls back to </body>)", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><body>no-head</body></html>",
      );

      const origin = await startServerWithKey(buildDir, "no-head-key");
      const response = await fetch(`${origin}/`);

      expect(response.status).toBe(200);
      const body = await response.text();
      expect(body).toContain("no-head-key");
      expect(body).toContain("openhands-agent-server-config");
      // Script should appear before </body>, not at the very front of the document
      expect(body.indexOf("no-head-key")).toBeLessThan(body.indexOf("</body>"));
      expect(body.indexOf("no-head-key")).toBeGreaterThan(0);
    });
  });

  it("serves nested build assets on all platforms", async () => {
    const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
    tempDirs.push(buildDir);
    mkdirSync(path.join(buildDir, "assets"));
    writeFileSync(path.join(buildDir, "index.html"), "<main>app</main>");
    writeFileSync(
      path.join(buildDir, "assets", "entry.client-test.js"),
      "export const loaded = true;\n",
    );

    const origin = await startServer(buildDir);
    const response = await fetch(`${origin}/assets/entry.client-test.js`);

    expect(response.status).toBe(200);
    expect(response.headers.get("content-type")).toContain(
      "application/javascript",
    );
    await expect(response.text()).resolves.toContain("loaded = true");
  });

  it("serves the current build after assets are replaced", async () => {
    const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
    tempDirs.push(buildDir);
    mkdirSync(path.join(buildDir, "assets"));
    writeFileSync(path.join(buildDir, "index.html"), "<main>app</main>");
    const oldAsset = path.join(buildDir, "assets", "old.js");
    writeFileSync(oldAsset, "old build");
    const origin = await startServer(buildDir);

    rmSync(oldAsset);
    writeFileSync(path.join(buildDir, "assets", "new.js"), "new build");

    const removed = await fetch(`${origin}/assets/old.js`);
    expect(removed.status).toBe(404);
    await removed.text();
    const replacement = await fetch(`${origin}/assets/new.js`);
    expect(replacement.status).toBe(200);
    expect(replacement.headers.get("cache-control")).toBe(
      "public, max-age=31536000, immutable",
    );
    await expect(replacement.text()).resolves.toBe("new build");
    const navigation = await fetch(`${origin}/conversations`, {
      headers: { Accept: "text/html" },
    });
    await expect(navigation.text()).resolves.toContain("<main>app</main>");
  });

  describe("base path mounting", () => {
    it("serves index.html and injects the base path under the mount", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(
        path.join(buildDir, "index.html"),
        "<html><head></head><body>app</body></html>",
      );

      const origin = await startServer(buildDir, { basePath: "/canvas" });
      const response = await fetch(`${origin}/canvas/conversations/abc`);
      const body = await response.text();

      expect(response.status).toBe(200);
      expect(body).toContain("window.__AGENT_CANVAS_BASE_PATH__");
      expect(body).toContain('"/canvas"');
    });

    it("serves static assets from underneath the mount", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      mkdirSync(path.join(buildDir, "assets"));
      writeFileSync(path.join(buildDir, "index.html"), "<main>app</main>");
      writeFileSync(
        path.join(buildDir, "assets", "entry.client-test.js"),
        "export const loaded = true;\n",
      );

      const origin = await startServer(buildDir, { basePath: "/canvas" });
      const response = await fetch(
        `${origin}/canvas/assets/entry.client-test.js`,
      );

      expect(response.status).toBe(200);
      expect(response.headers.get("content-type")).toContain(
        "application/javascript",
      );
      await expect(response.text()).resolves.toContain("loaded = true");
    });

    it("redirects app routes outside the mount to the configured base path", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(path.join(buildDir, "index.html"), "<main>app</main>");

      const origin = await startServer(buildDir, { basePath: "/canvas" });
      const response = await fetch(`${origin}/conversations/abc?tab=files`, {
        redirect: "manual",
      });

      expect(response.status).toBe(308);
      expect(response.headers.get("location")).toBe(
        "/canvas/conversations/abc?tab=files",
      );
    });

    it("does not redirect asset-like requests outside the configured mount", async () => {
      const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(buildDir);
      writeFileSync(path.join(buildDir, "index.html"), "<main>app</main>");

      const origin = await startServer(buildDir, { basePath: "/canvas" });
      const response = await fetch(`${origin}/assets/missing.js`, {
        redirect: "manual",
      });

      expect(response.status).toBe(404);
    });
  });

  describe("--no-referrer-prefix", () => {
    it("defaults to none", () => {
      expect(parseArgs([]).noReferrerPrefixes).toEqual([]);
    });

    it("collects repeated prefixes", () => {
      const config = parseArgs([
        "--no-referrer-prefix",
        "/vscode",
        "--no-referrer-prefix",
        "/editor",
      ]);
      expect(config.noReferrerPrefixes).toEqual(["/vscode", "/editor"]);
    });

    it("rejects a prefix without a leading slash", () => {
      expect(() => parseArgs(["--no-referrer-prefix", "vscode"])).toThrow(
        /must start with/,
      );
    });

    // Behaviour on a live proxied response is covered in ingress.test.ts,
    // which drives a real child process; an in-process proxy deadlocks against
    // the MSW interceptor this suite installs globally.
  });

  it("keeps paths confined to the static directory", async () => {
    const parentDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-parent-"));
    tempDirs.push(parentDir);
    const buildDir = path.join(parentDir, "build");
    mkdirSync(buildDir);
    writeFileSync(path.join(buildDir, "index.html"), "<main>app</main>");
    writeFileSync(path.join(parentDir, "secret.txt"), "secret\n");

    const origin = await startServer(buildDir);
    const response = await fetch(`${origin}/../secret.txt`);

    expect(response.status).not.toBe(200);
    await expect(response.text()).resolves.not.toContain("secret");
  });

  it("returns 502 when backend target URL is invalid", async () => {
    const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
    tempDirs.push(buildDir);
    writeFileSync(path.join(buildDir, "index.html"), "<main>app</main>");

    const server = await startStaticServer({
      port: 0,
      host: "127.0.0.1",
      dir: buildDir,
      routes: { "/api/invalid": "not-a-url" },
    });
    servers.push(server);
    const address = server.address();
    if (!address || typeof address === "string") throw new Error("No port");
    const origin = `http://127.0.0.1:${address.port}`;

    const response = await getText(`${origin}/api/invalid/test`);

    expect(response.status).toBe(502);
    expect(response.body).toContain("Bad Gateway");
    expect(response.body).toContain("Invalid URL");
    expect(server.listening).toBe(true);
  });

  describe("editor route origin forwarding", () => {
    // Mirrors the two checks an upgrade meets upstream: code_server_proxy.cjs
    // compares Origin to X-Forwarded-Host || Host, then code-server appends
    // X-Forwarded-Port when that host carries none.
    function rejectedStatus(req: IncomingMessage): number {
      const origin = req.headers.origin;
      if (!origin) return 0;
      const originUrl = new URL(origin);
      const forwardedHost = String(
        req.headers["x-forwarded-host"] ?? req.headers.host ?? "",
      )
        .split(",")[0]
        .trim();
      if (originUrl.host !== forwardedHost) return 401;
      const forwardedPort = String(req.headers["x-forwarded-port"] ?? "")
        .split(",")[0]
        .trim();
      const hasPort = new URL(`host://${forwardedHost}`).port !== "";
      const host =
        !hasPort && forwardedPort
          ? `${forwardedHost}:${forwardedPort}`
          : forwardedHost;
      const parsed = new URL(`host://${host}`);
      const defaultPort = originUrl.protocol === "https:" ? "443" : "80";
      const port = parsed.port === defaultPort ? "" : parsed.port;
      return parsed.hostname === originUrl.hostname && port === originUrl.port
        ? 0
        : 403;
    }

    async function startEditor() {
      const seen: IncomingMessage[] = [];
      const editor = new WebSocketServer({ noServer: true });
      const upstream = createServer((req, res) => {
        seen.push(req);
        const status = rejectedStatus(req);
        res.writeHead(status || 200, { "content-type": "text/plain" });
        res.end(status ? "" : "ok");
      });
      upstream.on("upgrade", (req, socket, head) => {
        seen.push(req);
        const status = rejectedStatus(req);
        if (status) {
          socket.end(
            `HTTP/1.1 ${status} Rejected\r\nConnection: close\r\nContent-Length: 0\r\n\r\n`,
          );
          return;
        }
        editor.handleUpgrade(req, socket, head, (client) => {
          client.on("message", (data) => client.send(data));
        });
      });
      return { url: await startHttpServer(upstream), seen };
    }

    // The loopback guard answers a foreign Host or Origin itself, so the cases
    // that need the upstream's answer bind like the Docker image.
    function startCanvas(routes: Record<string, string>, host = "127.0.0.1") {
      const dir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
      tempDirs.push(dir);
      writeFileSync(path.join(dir, "index.html"), "<html></html>");
      return startServer(dir, { routes, host });
    }

    function upgrade(
      url: string,
      headers: Record<string, string>,
    ): Promise<{ opened?: boolean; status?: number; error?: string }> {
      return new Promise((resolve) => {
        const client = new WebSocket(url, { headers });
        client.on("open", () => {
          client.close();
          resolve({ opened: true });
        });
        client.on("unexpected-response", (_request, response) => {
          response.resume();
          resolve({ status: response.statusCode });
        });
        client.on("error", (err) => resolve({ error: err.message }));
        client.on("error", () => {});
      });
    }

    it("forwards the browser Origin so the editor accepts the upgrade", async () => {
      const editor = await startEditor();
      const origin = await startCanvas({ "/vscode": editor.url });
      const result = await upgrade(
        `${origin.replace("http", "ws")}/vscode/?reconnectionToken=t`,
        { origin },
      );

      expect(result).toEqual({ opened: true });
      const request = editor.seen.find((req) => req.headers.upgrade);
      expect(new URL(origin).host).toBe(request?.headers["x-forwarded-host"]);
    });

    it("still rejects an upgrade from another origin", async () => {
      const editor = await startEditor();
      const origin = await startCanvas({ "/vscode": editor.url }, "0.0.0.0");
      const result = await upgrade(
        `${origin.replace("http", "ws")}/vscode/?reconnectionToken=t`,
        { origin: "http://evil.example" },
      );

      expect(result.status).toBe(401);
    });

    it.each<{ proxy: string; forwarded: Record<string, string> }>([
      { proxy: "nginx or Caddy", forwarded: { "x-forwarded-proto": "https" } },
      {
        proxy: "Traefik",
        forwarded: { "x-forwarded-proto": "wss", "x-forwarded-port": "443" },
      },
    ])(
      "uses the client-facing port behind a TLS reverse proxy ($proxy)",
      async ({ forwarded }) => {
        const editor = await startEditor();
        const origin = await startCanvas({ "/vscode": editor.url }, "0.0.0.0");
        const result = await upgrade(
          `${origin.replace("http", "ws")}/vscode/?reconnectionToken=t`,
          {
            origin: "https://canvas.example.com",
            host: "canvas.example.com",
            "x-forwarded-host": "canvas.example.com",
            ...forwarded,
          },
        );

        expect(result).toEqual({ opened: true });
        expect(editor.seen.some((req) => req.headers.upgrade)).toBe(true);
        expect(editor.seen.at(-1)?.headers["x-forwarded-port"]).toBe("443");
      },
    );

    it("keeps HTTP requests on the editor route working", async () => {
      const editor = await startEditor();
      const origin = await startCanvas({ "/vscode": editor.url });
      const response = await fetch(`${origin}/vscode/ping`, {
        headers: { origin },
      });

      expect(response.status).toBe(200);
    });
  });
});

describe("static-server.mjs MARS web bridge (Docker arguments)", () => {
  const servers: Server[] = [];
  const tempDirs: string[] = [];

  afterEach(async () => {
    await Promise.all(
      servers.splice(0).map(
        (server) =>
          new Promise<void>((resolve) => {
            server.close(() => resolve());
          }),
      ),
    );
    for (const dir of tempDirs.splice(0)) {
      rmSync(dir, { recursive: true, force: true });
    }
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  function makeBuildDir() {
    const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
    tempDirs.push(buildDir);
    writeFileSync(
      path.join(buildDir, "index.html"),
      "<html><head></head><body>app</body></html>",
    );
    return buildDir;
  }

  async function start(
    overrides: Partial<Parameters<typeof startStaticServer>[0]>,
  ) {
    const server = await startStaticServer({
      port: 0,
      dir: makeBuildDir(),
      routes: {},
      ...overrides,
    });
    servers.push(server);
    const address = server.address();
    if (!address || typeof address === "string") {
      throw new Error("Static server did not bind to a TCP port");
    }
    return `http://127.0.0.1:${address.port}`;
  }

  // docker/entrypoint.sh passes the key via SESSION_API_KEY with --host ::
  // but no --allow-lan-session-key: HTML omits the key while the opted-in
  // bridge still mounts behind it.
  it("mounts with MARS_WEB=1 and the entrypoint's non-loopback host and key", async () => {
    vi.stubEnv("MARS_WEB", "1");
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const origin = await start({ host: "::", sessionApiKey: "docker-key" });
    expect(await (await fetch(`${origin}/mars/health`)).json()).toEqual({
      ok: true,
      authRequired: true,
    });
    const page = await (await fetch(`${origin}/`)).text();
    expect(page).not.toContain("docker-key");
    expect(
      warn.mock.calls.some((c) => String(c[0]).includes("[mars-web]")),
    ).toBe(false);
  });

  it("does not mount on a LAN bind with no key (public mode), and warns", async () => {
    vi.stubEnv("MARS_WEB", "1");
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    const origin = await start({ host: "::", authRequired: true });
    const response = await fetch(`${origin}/mars/health`);
    expect(response.headers.get("content-type")).toMatch(/text\/html/);
    expect(
      warn.mock.calls.some((c) =>
        /\[mars-web\].*not loopback/.test(String(c[0])),
      ),
    ).toBe(true);
  });

  // The public-mode instance binds `::` with no key, so a container-wide
  // MARS_WEB=1 would make it warn on every start, or, with MARS_WEB_KEY set
  // too, host a second bridge with its own sign-in state.
  it("pins the entrypoint's public-mode instance to MARS_WEB=0", () => {
    const entrypoint = readFileSync(
      path.resolve(import.meta.dirname, "../../docker/entrypoint.sh"),
      "utf-8",
    );
    expect(
      entrypoint.match(/^.*node \/opt\/agent-canvas\/static-server\.mjs/gm),
    ).toEqual([
      'SESSION_API_KEY="$EFFECTIVE_SESSION_KEY" node /opt/agent-canvas/static-server.mjs',
      "  MARS_WEB=0 node /opt/agent-canvas/static-server.mjs",
    ]);
  });

  it.each([undefined, "0"])(
    "does not mount with MARS_WEB=%s",
    async (value) => {
      vi.stubEnv("MARS_WEB", value);
      const origin = await start({ host: "127.0.0.1", sessionApiKey: "k" });
      const response = await fetch(`${origin}/mars/health`);
      expect(response.headers.get("content-type")).toMatch(/text\/html/);
    },
  );
});

describe("static-server.mjs loopback Host and Origin protection", () => {
  const servers: Server[] = [];
  const tempDirs: string[] = [];

  afterEach(async () => {
    await Promise.all(
      servers.splice(0).map(
        (server) =>
          new Promise<void>((resolve) => {
            server.close(() => resolve());
          }),
      ),
    );
    for (const dir of tempDirs.splice(0)) {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  function sendRawHttp(
    port: number,
    pathName: string,
    headers: Record<string, string>,
    method = "GET",
  ) {
    return new Promise<{ status: number; body: string }>((resolve, reject) => {
      const req = request(
        { host: "127.0.0.1", port, path: pathName, method, headers },
        (res) => {
          let body = "";
          res.setEncoding("utf8");
          res.on("data", (chunk) => {
            body += chunk;
          });
          res.on("end", () => resolve({ status: res.statusCode ?? 0, body }));
        },
      );
      req.on("error", reject);
      req.end();
    });
  }

  function sendRawUpgrade(
    port: number,
    pathName: string,
    headers: Record<string, string>,
  ) {
    return new Promise<{ status: number; upgraded: boolean }>(
      (resolve, reject) => {
        const req = request({
          host: "127.0.0.1",
          port,
          path: pathName,
          headers: {
            Connection: "Upgrade",
            Upgrade: "websocket",
            "Sec-WebSocket-Key": "dGhlIHNhbXBsZSBub25jZQ==",
            "Sec-WebSocket-Version": "13",
            ...headers,
          },
        });
        req.on("upgrade", (_res, socket) => {
          socket.destroy();
          resolve({ status: 101, upgraded: true });
        });
        req.on("response", (res) => {
          res.resume();
          resolve({ status: res.statusCode ?? 0, upgraded: false });
        });
        req.on("error", reject);
        req.end();
      },
    );
  }

  it("rejects DNS-rebound and userinfo-spoofed Host headers on loopback without leaking the session key", async () => {
    let backendHits = 0;
    const backend = createServer((_req, res) => {
      backendHits += 1;
      res.writeHead(200);
      res.end("ok");
    });
    await new Promise<void>((resolve) =>
      backend.listen(0, "127.0.0.1", resolve),
    );
    servers.push(backend);
    const backendAddr = backend.address();
    if (!backendAddr || typeof backendAddr === "string") {
      throw new Error("Backend did not bind to a port");
    }

    const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-dns-"));
    tempDirs.push(buildDir);
    writeFileSync(
      path.join(buildDir, "index.html"),
      "<html><head></head><body>app</body></html>",
    );

    const server = await startStaticServer({
      port: 0,
      host: "127.0.0.1",
      dir: buildDir,
      routes: { "/api": `http://127.0.0.1:${backendAddr.port}` },
      sessionApiKey: "super-secret-loopback-key",
    });
    servers.push(server);
    const addr = server.address();
    if (!addr || typeof addr === "string") {
      throw new Error("Static server did not bind to a port");
    }

    for (const badHost of [
      "evil.example:8000",
      "localhost.evil.example:8000",
      `evil.example@127.0.0.1:${addr.port}`,
      ".localhost:8000",
    ]) {
      const rootRes = await sendRawHttp(addr.port, "/", { Host: badHost });
      expect(rootRes.status).toBe(403);
      expect(rootRes.body).not.toContain("super-secret-loopback-key");

      const apiRes = await sendRawHttp(addr.port, "/api/health", {
        Host: badHost,
      });
      expect(apiRes.status).toBe(403);
    }
    expect(backendHits).toBe(0);

    const okLocalhost = await sendRawHttp(addr.port, "/", {
      Host: `app.localhost:${addr.port}`,
    });
    expect(okLocalhost.status).toBe(200);
    expect(okLocalhost.body).toContain("super-secret-loopback-key");
  });

  it("rejects cross-origin WebSocket upgrades and unsafe POSTs on loopback while allowing reverse-proxy Hosts off-loopback", async () => {
    let backendUpgrades = 0;
    let backendPosts = 0;
    const backend = createServer((req, res) => {
      if (req.method === "POST") backendPosts += 1;
      res.writeHead(200);
      res.end("ok");
    });
    backend.on("upgrade", (_req, socket) => {
      backendUpgrades += 1;
      socket.write(
        "HTTP/1.1 101 Switching Protocols\r\n" +
          "Upgrade: websocket\r\n" +
          "Connection: Upgrade\r\n" +
          "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n",
      );
      socket.end();
    });
    await new Promise<void>((resolve) =>
      backend.listen(0, "127.0.0.1", resolve),
    );
    servers.push(backend);
    const backendAddr = backend.address();
    if (!backendAddr || typeof backendAddr === "string") {
      throw new Error("Backend did not bind to a port");
    }

    const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-ws-"));
    tempDirs.push(buildDir);
    writeFileSync(
      path.join(buildDir, "index.html"),
      "<html><body></body></html>",
    );

    const loopbackServer = await startStaticServer({
      port: 0,
      host: "127.0.0.1",
      dir: buildDir,
      routes: {
        "/api": `http://127.0.0.1:${backendAddr.port}`,
        "/sockets": `http://127.0.0.1:${backendAddr.port}`,
      },
    });
    servers.push(loopbackServer);
    const lbAddr = loopbackServer.address();
    if (!lbAddr || typeof lbAddr === "string") throw new Error("No port");

    expect(
      await sendRawUpgrade(lbAddr.port, "/sockets/events", {
        Host: `127.0.0.1:${lbAddr.port}`,
        Origin: "https://evil.example",
      }),
    ).toEqual({ status: 403, upgraded: false });

    expect(
      await sendRawUpgrade(lbAddr.port, "/sockets/events", {
        Host: `127.0.0.1:${lbAddr.port}`,
        Origin: "null",
      }),
    ).toEqual({ status: 403, upgraded: false });

    const crossPost = await sendRawHttp(
      lbAddr.port,
      "/api/conversations",
      { Host: `127.0.0.1:${lbAddr.port}`, Origin: "https://evil.example" },
      "POST",
    );
    expect(crossPost.status).toBe(403);
    expect(backendUpgrades).toBe(0);
    expect(backendPosts).toBe(0);

    // Cross-port loopback Origin (e.g. ingress proxying to static child) works.
    expect(
      await sendRawUpgrade(lbAddr.port, "/sockets/events", {
        Host: `127.0.0.1:${lbAddr.port}`,
        Origin: "http://localhost:8000",
      }),
    ).toEqual({ status: 101, upgraded: true });
    expect(backendUpgrades).toBe(1);

    // Off-loopback binds still accept reverse-proxy Host and Origin headers.
    const lanWarn = vi.spyOn(console, "warn").mockImplementation(() => {});
    try {
      const lanServer = await startStaticServer({
        port: 0,
        host: "0.0.0.0",
        dir: buildDir,
        routes: { "/api": `http://127.0.0.1:${backendAddr.port}` },
        authRequired: true,
      });
      servers.push(lanServer);
      const lanAddr = lanServer.address();
      if (!lanAddr || typeof lanAddr === "string") throw new Error("No port");

      const proxied = await sendRawHttp(lanAddr.port, "/api/health", {
        Host: "canvas.example.com",
        Origin: "https://canvas.example.com",
      });
      expect(proxied.status).toBe(200);
    } finally {
      lanWarn.mockRestore();
    }
  });
});
