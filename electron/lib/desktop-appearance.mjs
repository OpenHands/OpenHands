/**
 * Desktop shell appearance state ("dark" | "light") persisted in Electron's
 * userData directory so native window chrome and menus on Windows and Linux
 * restore the active palette's appearance on launch.
 */
import {
  mkdirSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";

export const DEFAULT_APPEARANCE = "dark";
export const APPEARANCE_FILE_NAME = "desktop-appearance.json";

const WINDOW_BACKGROUNDS = {
  dark: "#0b0e14",
  light: "#ffffff",
};

/**
 * True when `value` is a supported desktop appearance string.
 * @param {unknown} value
 * @returns {value is "dark" | "light"}
 */
export function isValidAppearance(value) {
  return value === "dark" || value === "light";
}

/**
 * Resolve the pre-paint BrowserWindow backgroundColor matching `appearance`.
 * @param {unknown} appearance
 * @returns {string}
 */
export function windowBackgroundForAppearance(appearance) {
  return isValidAppearance(appearance)
    ? WINDOW_BACKGROUNDS[appearance]
    : WINDOW_BACKGROUNDS[DEFAULT_APPEARANCE];
}

/**
 * @param {string} userDataPath
 * @returns {string}
 */
export function resolveAppearanceFilePath(userDataPath) {
  return join(userDataPath, APPEARANCE_FILE_NAME);
}

/**
 * Read persisted desktop appearance from disk, falling back to `"dark"` when
 * the file is absent, unreadable, or contains unexpected/corrupt data.
 * @param {string} userDataPath
 * @returns {"dark" | "light"}
 */
export function loadDesktopAppearance(userDataPath) {
  try {
    const raw = readFileSync(resolveAppearanceFilePath(userDataPath), "utf8");
    const parsed = JSON.parse(raw);
    if (
      parsed &&
      typeof parsed === "object" &&
      isValidAppearance(parsed.appearance)
    ) {
      return parsed.appearance;
    }
  } catch {
    // Missing or malformed preference file safely falls back to dark default.
  }
  return DEFAULT_APPEARANCE;
}

/**
 * Persist a valid `"dark" | "light"` desktop appearance to disk.
 * Rejects invalid values without modifying disk state.
 * @param {string} userDataPath
 * @param {unknown} appearance
 * @returns {boolean} True when persisted, false on invalid value or I/O failure.
 */
export function saveDesktopAppearance(userDataPath, appearance) {
  if (!isValidAppearance(appearance)) return false;

  const targetPath = resolveAppearanceFilePath(userDataPath);
  const tmpPath = `${targetPath}.${process.pid}.tmp`;
  const payload = `${JSON.stringify({ appearance })}\n`;

  try {
    mkdirSync(userDataPath, { recursive: true });
    writeFileSync(tmpPath, payload, "utf8");
    renameSync(tmpPath, targetPath);
    return true;
  } catch {
    try {
      rmSync(tmpPath, { force: true });
    } catch {
      // ignore cleanup failure
    }
    try {
      writeFileSync(targetPath, payload, "utf8");
      return true;
    } catch {
      return false;
    }
  }
}
