import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import type { Server } from "node:http";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";

import { parseArgs, startStaticServer } from "../../scripts/static-server.mjs";

describe("static-server.mjs provider upload limits", () => {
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
    tempDirs
      .splice(0)
      .forEach((dir) => rmSync(dir, { recursive: true, force: true }));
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

  async function startServerWithProviderLimits(
    dir: string,
    providerUploadLimits: string,
  ) {
    return startServer(dir, { providerUploadLimits });
  }

  function buildDirWithIndex(): string {
    const buildDir = mkdtempSync(path.join(tmpdir(), "agent-canvas-build-"));
    tempDirs.push(buildDir);
    writeFileSync(
      path.join(buildDir, "index.html"),
      "<html><head></head><body>app</body></html>",
    );
    return buildDir;
  }

  it("parses --provider-upload-limits", () => {
    const config = parseArgs(["--provider-upload-limits", '{"anthropic":10}']);
    expect(config.providerUploadLimits).toBe('{"anthropic":10}');
  });

  it("falls back to the environment variable", () => {
    const config = parseArgs([], {
      AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS: '{"gemini":25}',
    } as NodeJS.ProcessEnv);
    expect(config.providerUploadLimits).toBe('{"gemini":25}');
  });

  it("treats an explicitly empty flag as disabling the environment fallback", () => {
    // Operators disable overrides by passing the flag empty; the exported env
    // var they may have set for other tooling must not sneak back in.
    const config = parseArgs(["--provider-upload-limits", ""], {
      AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS: '{"gemini":25}',
    } as NodeJS.ProcessEnv);
    expect(config.providerUploadLimits).toBeNull();
  });

  it("prefers the flag over the environment variable", () => {
    const config = parseArgs(["--provider-upload-limits", '{"anthropic":10}'], {
      AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS: '{"gemini":25}',
    } as NodeJS.ProcessEnv);
    expect(config.providerUploadLimits).toBe('{"anthropic":10}');
  });

  it("exposes the limits on window.__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__", async () => {
    const buildDir = buildDirWithIndex();

    const origin = await startServerWithProviderLimits(
      buildDir,
      '{"anthropic":10}',
    );
    const body = await (await fetch(`${origin}/`)).text();

    expect(body).toContain("window.__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__");
    // The value is injected as a JSON string (the same shape the other
    // runtime globals use), so the quotes are escaped in the inline script.
    expect(body).toContain('{\\"anthropic\\":10}');
  });

  it("does not inject the global when no limits are configured", async () => {
    const buildDir = buildDirWithIndex();

    const origin = await startServer(buildDir);
    const body = await (await fetch(`${origin}/`)).text();

    expect(body).not.toContain("__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__");
  });
});
