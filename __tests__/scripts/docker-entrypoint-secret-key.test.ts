// @vitest-environment node
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, describe, expect, it } from "vitest";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

const entrypoint = readFileSync(
  path.join(repoRoot, "docker/entrypoint.sh"),
  "utf-8",
);

function extractSecretKeyHarness(): string {
  const helpersStart = entrypoint.indexOf("secret_key_python() {");
  const helpersEnd = entrypoint.indexOf("# ── Load centralized defaults", helpersStart);
  const blockStart = entrypoint.indexOf("# OH_SECRET_KEY is required");
  const blockEnd = entrypoint.indexOf("# API key", blockStart);
  if (helpersStart < 0 || helpersEnd < 0 || blockStart < 0 || blockEnd < 0) {
    throw new Error("could not locate secret-key region in docker/entrypoint.sh");
  }
  return `${entrypoint.slice(helpersStart, helpersEnd)}\n${entrypoint.slice(blockStart, blockEnd)}`;
}

const secretKeyHarness = extractSecretKeyHarness();
const scratch = mkdtempSync(path.join(tmpdir(), "oh-entrypoint-secret-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

function quote(value: string): string {
  return `'${value.replace(/'/g, "'\\''")}'`;
}

function runSecretKeyInit(stateDir: string, env: NodeJS.ProcessEnv = {}) {
  return spawnSync(
    "bash",
    [
      "-c",
      [
        "set -uo pipefail",
        "log() { printf '[agent-canvas] %s\\n' \"$*\"; }",
        "log_error() { printf '[agent-canvas] ERROR: %s\\n' \"$*\" >&2; }",
        `STATE_DIR=${quote(stateDir)}`,
        secretKeyHarness,
        "printf 'KEY=%s\\n' \"$OH_SECRET_KEY\"",
      ].join("\n"),
    ],
    {
      encoding: "utf-8",
      env: {
        ...process.env,
        OH_SECRET_KEY: undefined,
        ...env,
      },
    },
  );
}

function parseKey(output: string): string {
  const match = output.match(/^KEY=(.+)$/m);
  if (!match) throw new Error(`missing KEY line in output: ${output}`);
  return match[1];
}

function isSdkCompatibleSecretKey(value: string) {
  return /^[A-Za-z0-9]{43}=$/.test(
    createHash("sha256").update(value).digest("base64"),
  );
}

describe("docker/entrypoint.sh secret key initialization", () => {
  it.skipIf(process.platform === "win32")(
    "generates an SDK-compatible secret key",
    () => {
      const stateDir = path.join(scratch, "fresh");
      const result = runSecretKeyInit(stateDir);

      expect(result.status).toBe(0);
      const generated = parseKey(result.stdout);
      expect(generated).toMatch(/^[a-f0-9]{64}$/);
      expect(isSdkCompatibleSecretKey(generated)).toBe(true);
      expect(readFileSync(path.join(stateDir, "secret-key.txt"), "utf8")).toBe(
        generated,
      );
    },
  );

  it.skipIf(process.platform === "win32")(
    "replaces a persisted key rejected by SDK cipher derivation",
    () => {
      const stateDir = path.join(scratch, "invalid");
      const secretPath = path.join(stateDir, "secret-key.txt");
      const invalid = "a".repeat(64);
      spawnSync("mkdir", ["-p", stateDir]);
      writeFileSync(secretPath, invalid);
      expect(isSdkCompatibleSecretKey(invalid)).toBe(false);

      const result = runSecretKeyInit(stateDir);

      expect(result.status).toBe(0);
      const regenerated = parseKey(result.stdout);
      expect(regenerated).not.toBe(invalid);
      expect(isSdkCompatibleSecretKey(regenerated)).toBe(true);
      expect(readFileSync(secretPath, "utf8")).toBe(regenerated);
      expect(result.stdout).toContain("Ignoring invalid persisted OH_SECRET_KEY");
    },
  );

  it.skipIf(process.platform === "win32")(
    "preserves an explicitly provided secret key",
    () => {
      const stateDir = path.join(scratch, "explicit");
      const explicit = "a".repeat(64);
      const result = runSecretKeyInit(stateDir, { OH_SECRET_KEY: explicit });

      expect(result.status).toBe(0);
      expect(parseKey(result.stdout)).toBe(explicit);
      expect(existsSync(path.join(stateDir, "secret-key.txt"))).toBe(false);
    },
  );
});
