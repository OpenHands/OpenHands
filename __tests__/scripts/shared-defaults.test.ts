// @vitest-environment node
import { spawnSync } from "node:child_process";
import { cpSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { afterEach, describe, expect, it } from "vitest";
import {
  DEFAULT_SHARED_DEFAULTS_PATH,
  INVALID_SHARED_DEFAULTS_CODE,
  loadSharedDefaults,
  validateSharedDefaults,
} from "../../scripts/shared-defaults.mjs";
import { assertPortsFree } from "../../scripts/dev-safe.mjs";
import {
  STARTUP_PORTS_HINT,
  formatStartupFailureSummary,
} from "../../electron/lib/startup-failure-summary.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..");

// Exact shape shipped in the v1.49.0 tag (missing packages/telemetry/python
// and the restructured ports/paths/images/mars entries).
const V1_49_0_STALE_DEFAULTS = {
  _comment: "Minimal release-overwritten config from v1.49.0",
  versions: {
    agentServer: "1.66.0",
    agentCanvas: "1.49.0",
    automation: "1.39.0",
  },
  compatibility: {
    minimumAgentServer: "1.63.1",
  },
  ports: {
    frontend: 5173,
    backend: 8000,
    agentServer: 18000,
    agentServerRegistry: 18002,
  },
  paths: {
    agentServerWorkspace: "/workspace",
  },
};

// Exact shape shipped in the working v1.48.0 tag.
const V1_48_0_VALID_DEFAULTS = {
  _comment: "Full shared defaults contract from v1.48.0",
  versions: {
    agentServer: "1.66.0",
    agentCanvas: "1.48.0",
    automation: "1.38.0",
  },
  compatibility: {
    minimumAgentServer: "1.63.1",
  },
  python: {
    uvxRequest: ">=3.12,<3.15",
  },
  images: {
    agentServer: "ghcr.io/openhands/agent-server",
    agentCanvas: "ghcr.io/openhands/agent-canvas",
  },
  ports: {
    agentServer: 18000,
    automation: 18001,
    proxy: 8000,
    vscode: 8001,
  },
  paths: {
    stateSubdir: "agent-canvas",
    conversations: "agent-canvas/conversations",
    bashEvents: "agent-canvas/bash_events",
    automationDb: "automation/automations.db",
    canvasBasePath: "/canvas",
    vscodeBasePath: "/vscode",
  },
  packages: {
    agentServer: "openhands-agent-server",
    automation: "openhands-automation",
    tools: "openhands-tools",
    workspace: "openhands-workspace",
  },
  mars: {
    apiBaseUrl: "https://api.digitalocean.com",
    oauthClientId: "",
  },
  telemetry: {
    posthogApiKey: "phc_kBtz5nKmxVRRQ7HtPwr2QX9eMC5j65zE86QKocVNwb4U",
    posthogHost: "https://us.i.posthog.com",
  },
};

describe("shared-defaults validation and launcher error handling", () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop();
      if (dir) rmSync(dir, { recursive: true, force: true });
    }
  });

  function makeTempDir(prefix: string): string {
    const dir = mkdtempSync(path.join(tmpdir(), prefix));
    tempDirs.push(dir);
    return dir;
  }

  it("accepts the current repository config/defaults.json and v1.48.0 format", () => {
    expect(() =>
      loadSharedDefaults(DEFAULT_SHARED_DEFAULTS_PATH),
    ).not.toThrow();
    expect(() => validateSharedDefaults(V1_48_0_VALID_DEFAULTS)).not.toThrow();
  });

  it("accepts an empty PostHog API key (telemetry disabled)", () => {
    expect(() =>
      validateSharedDefaults({
        ...V1_48_0_VALID_DEFAULTS,
        telemetry: { ...V1_48_0_VALID_DEFAULTS.telemetry, posthogApiKey: "" },
      }),
    ).not.toThrow();
  });

  it("rejects the v1.49.0 stale config format with a clear error listing missing sections", () => {
    let thrown: (Error & { code?: string; missingEntries?: string[] }) | null =
      null;
    try {
      validateSharedDefaults(V1_49_0_STALE_DEFAULTS);
    } catch (err) {
      thrown = err as Error & { code?: string; missingEntries?: string[] };
    }

    expect(thrown).not.toBeNull();
    expect(thrown?.code).toBe(INVALID_SHARED_DEFAULTS_CODE);
    expect(thrown?.message).toMatch(
      /config\/defaults\.json is stale or outdated/i,
    );
    expect(thrown?.message).toContain("packages");
    expect(thrown?.message).toContain("telemetry");
    expect(thrown?.message).toContain("python");
    expect(thrown?.message).toContain("ports.automation");
    expect(thrown?.message).toContain("paths.automationDb");
    expect(thrown?.message).toContain("paths.vscodeBasePath");
  });

  it("CLI check passes on main and v1.48.0 configs and fails on v1.49.0 config", () => {
    const tmp = makeTempDir("defaults-cli-");
    const v148Path = path.join(tmp, "v148.json");
    const v149Path = path.join(tmp, "v149.json");
    writeFileSync(v148Path, JSON.stringify(V1_48_0_VALID_DEFAULTS, null, 2));
    writeFileSync(v149Path, JSON.stringify(V1_49_0_STALE_DEFAULTS, null, 2));

    const cliScript = path.join(repoRoot, "scripts", "shared-defaults.mjs");
    const mainRes = spawnSync(process.execPath, [cliScript], {
      encoding: "utf-8",
    });
    expect(mainRes.status, mainRes.stderr).toBe(0);

    const v148Res = spawnSync(process.execPath, [cliScript, v148Path], {
      encoding: "utf-8",
    });
    expect(v148Res.status, v148Res.stderr).toBe(0);

    const v149Res = spawnSync(process.execPath, [cliScript, v149Path], {
      encoding: "utf-8",
    });
    expect(v149Res.status).toBe(1);
    expect(v149Res.stderr).toMatch(
      /config\/defaults\.json is stale or outdated/i,
    );
    expect(v149Res.stderr).toContain("packages");
    expect(v149Res.stderr).toContain("telemetry");
    expect(v149Res.stderr).toContain("python");
  });

  it("fails with stale-config error (no port hint) when importing the launcher against a v1.49.0-format config", async () => {
    const appDir = makeTempDir("launcher-stale-defaults-");
    cpSync(path.join(repoRoot, "scripts"), path.join(appDir, "scripts"), {
      recursive: true,
    });
    mkdirSync(path.join(appDir, "config"), { recursive: true });
    writeFileSync(
      path.join(appDir, "config", "defaults.json"),
      JSON.stringify(V1_49_0_STALE_DEFAULTS, null, 2),
    );

    const entryUrl = pathToFileURL(
      path.join(appDir, "scripts", "dev-with-automation.mjs"),
    ).href;

    let thrown: (Error & { code?: string }) | null = null;
    try {
      await import(entryUrl);
    } catch (err) {
      thrown = err as Error & { code?: string };
    }

    expect(thrown).not.toBeNull();
    expect(thrown?.code).toBe(INVALID_SHARED_DEFAULTS_CODE);
    expect(thrown?.message).toMatch(
      /config\/defaults\.json is stale or outdated/i,
    );
    expect(thrown?.message).toContain("packages");
    expect(thrown?.message).not.toContain(
      "Cannot read properties of undefined (reading 'agentServer')",
    );

    const summary = formatStartupFailureSummary(thrown);
    expect(summary).toContain("config/defaults.json is stale or outdated");
    expect(summary).not.toContain(
      "Ensure ports 8000, 18000, and 18001 are free",
    );
  });

  it("still appends the ports hint when startup fails because a required port is occupied", async () => {
    const blocker = net.createServer();
    await new Promise<void>((resolve) => {
      blocker.listen(0, "127.0.0.1", () => resolve());
    });

    try {
      const address = blocker.address();
      if (!address || typeof address === "string") {
        throw new Error("Expected numeric bound port");
      }

      let thrown: (Error & { code?: string }) | null = null;
      try {
        await assertPortsFree([{ name: "ingress", port: address.port }]);
      } catch (err) {
        thrown = err as Error & { code?: string };
      }

      expect(thrown).not.toBeNull();
      expect(thrown?.code).toBe("EADDRINUSE");

      const summary = formatStartupFailureSummary(thrown);
      expect(summary).toContain(`port ${address.port}`);
      expect(summary).toContain(STARTUP_PORTS_HINT.trim());
    } finally {
      await new Promise<void>((resolve) => blocker.close(() => resolve()));
    }
  });
});
