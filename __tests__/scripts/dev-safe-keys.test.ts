import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { describe, expect, it, vi } from "vitest";

import {
  generateRandomSecretKey,
  getOrCreatePersistedApiKey,
  isValidFernetSecretKey,
} from "../../scripts/dev-safe.mjs";

describe("dev-safe persisted keys", () => {
  it("generates Fernet-compatible secret keys", () => {
    const key = generateRandomSecretKey();

    expect(isValidFernetSecretKey(key)).toBe(true);
  });

  it("regenerates an invalid persisted secret key", () => {
    const dir = mkdtempSync(join(tmpdir(), "agent-canvas-secret-"));
    const secretPath = join(dir, "secret-key.txt");
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    writeFileSync(secretPath, `${"a".repeat(64)}\n`, { mode: 0o600 });

    const key = getOrCreatePersistedApiKey(secretPath, "secret");

    expect(isValidFernetSecretKey(key)).toBe(true);
    expect(key).toBe(readFileSync(secretPath, "utf8").trim());
    expect(key).not.toBe("a".repeat(64));
    expect(warn).toHaveBeenCalledWith(
      expect.stringContaining("Ignoring invalid persisted secret key"),
    );
    warn.mockRestore();
  });
});
