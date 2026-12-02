// @vitest-environment node
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import {
  generateRandomApiKey,
  generateRandomSecretKey,
  getOrCreatePersistedApiKey,
  isSdkCompatibleSecretKey,
  resetPersistedSessionApiKeyCache,
} from "../../scripts/dev-safe.mjs";

let tempDirs: string[] = [];

afterEach(() => {
  resetPersistedSessionApiKeyCache();
  for (const dir of tempDirs) {
    rmSync(dir, { recursive: true, force: true });
  }
  tempDirs = [];
  vi.restoreAllMocks();
});

function makeTempDir() {
  const dir = mkdtempSync(join(tmpdir(), "oh-dev-safe-keys-"));
  tempDirs.push(dir);
  return dir;
}

describe("dev-safe secret key persistence", () => {
  it("generates secret keys accepted by the SDK cipher derivation", () => {
    for (let i = 0; i < 25; i += 1) {
      expect(isSdkCompatibleSecretKey(generateRandomSecretKey())).toBe(true);
    }
  });

  it("reuses a persisted compatible secret key", () => {
    const dir = makeTempDir();
    const secretPath = join(dir, "secret-key.txt");
    const existing = generateRandomSecretKey();
    writeFileSync(secretPath, `${existing}\n`);

    expect(getOrCreatePersistedApiKey(secretPath, "secret")).toBe(existing);
    expect(readFileSync(secretPath, "utf8")).toBe(`${existing}\n`);
  });

  it("replaces a persisted secret key rejected by SDK cipher derivation", () => {
    const dir = makeTempDir();
    const secretPath = join(dir, "secret-key.txt");
    const invalid = "a".repeat(64);
    expect(isSdkCompatibleSecretKey(invalid)).toBe(false);
    writeFileSync(secretPath, `${invalid}\n`);
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

    const regenerated = getOrCreatePersistedApiKey(secretPath, "secret");

    expect(regenerated).not.toBe(invalid);
    expect(isSdkCompatibleSecretKey(regenerated)).toBe(true);
    expect(readFileSync(secretPath, "utf8")).toBe(`${regenerated}\n`);
    expect(warn).toHaveBeenCalledWith(
      expect.stringContaining("Ignoring invalid persisted secret key"),
    );
  });

  it("keeps non-secret API keys as opaque session credentials", () => {
    const dir = makeTempDir();
    const apiKeyPath = join(dir, "api-key.txt");
    const apiKey = generateRandomApiKey();
    writeFileSync(apiKeyPath, `${apiKey}\n`);

    expect(getOrCreatePersistedApiKey(apiKeyPath, "session")).toBe(apiKey);
  });
});
