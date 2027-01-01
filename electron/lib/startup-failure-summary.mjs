// Mirrors INVALID_SHARED_DEFAULTS_CODE in scripts/shared-defaults.mjs without
// a cross-directory relative import (dev has electron/lib -> ../../scripts,
// while packaged builds place scripts/ beside main.mjs under Resources/app/).
export const INVALID_SHARED_DEFAULTS_CODE = "ERR_INVALID_SHARED_DEFAULTS";

export const STARTUP_PORTS_HINT =
  " Ensure ports 8000, 18000, and 18001 are free, then try again.";

/**
 * Format a desktop startup error for the splash screen and boot log.
 * Config-shape errors have nothing to do with port conflicts, so suppress the
 * generic ports hint for them while keeping it on port conflicts and other
 * startup failures.
 *
 * @param {unknown} err
 * @returns {string}
 */
export function formatStartupFailureSummary(err) {
  const message =
    err instanceof Error ? err.message : String(err ?? "Unknown startup error");
  if (
    typeof err === "object" &&
    err !== null &&
    "code" in err &&
    err.code === INVALID_SHARED_DEFAULTS_CODE
  ) {
    return message;
  }
  return message + STARTUP_PORTS_HINT;
}
