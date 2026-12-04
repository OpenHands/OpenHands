// @vitest-environment node
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import {
  DEFAULT_APPEARANCE,
  isValidAppearance,
  loadDesktopAppearance,
  resolveAppearanceFilePath,
  saveDesktopAppearance,
  windowBackgroundForAppearance,
} from "../../../electron/lib/desktop-appearance.mjs";

let userDataPath: string;

beforeEach(() => {
  userDataPath = mkdtempSync(join(tmpdir(), "desktop-appearance-"));
});

afterEach(() => {
  rmSync(userDataPath, { recursive: true, force: true });
});

describe("desktop-appearance", () => {
  it("defaults to dark when no persisted file exists", () => {
    expect(loadDesktopAppearance(userDataPath)).toBe(DEFAULT_APPEARANCE);
  });

  it("persists and restores valid light and dark appearances across restarts", () => {
    expect(saveDesktopAppearance(userDataPath, "light")).toBe(true);
    expect(loadDesktopAppearance(userDataPath)).toBe("light");

    const persisted = JSON.parse(
      readFileSync(resolveAppearanceFilePath(userDataPath), "utf8"),
    );
    expect(persisted).toEqual({ appearance: "light" });

    expect(saveDesktopAppearance(userDataPath, "dark")).toBe(true);
    expect(loadDesktopAppearance(userDataPath)).toBe("dark");
  });

  it.each(["system", "", null, undefined, 123, { appearance: "light" }])(
    "rejects invalid appearance value %j without writing to disk",
    (bad) => {
      expect(isValidAppearance(bad)).toBe(false);
      expect(saveDesktopAppearance(userDataPath, bad)).toBe(false);
      expect(loadDesktopAppearance(userDataPath)).toBe("dark");
    },
  );

  it.each([
    "{truncated",
    JSON.stringify({ appearance: "system" }),
    JSON.stringify("light"),
    "null",
  ])(
    "falls back to dark when persisted file contains malformed/invalid content (%s)",
    (raw) => {
      writeFileSync(resolveAppearanceFilePath(userDataPath), raw, "utf8");
      expect(loadDesktopAppearance(userDataPath)).toBe("dark");
    },
  );

  it("maps appearance to matching BrowserWindow pre-paint backgroundColor", () => {
    expect(windowBackgroundForAppearance("light")).toBe("#ffffff");
    expect(windowBackgroundForAppearance("dark")).toBe("#0b0e14");
    expect(windowBackgroundForAppearance("invalid")).toBe("#0b0e14");
  });
});
