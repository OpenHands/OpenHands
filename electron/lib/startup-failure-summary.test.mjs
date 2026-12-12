import { describe, expect, it } from "vitest";
import {
  INVALID_SHARED_DEFAULTS_CODE,
  STARTUP_PORTS_HINT,
  formatStartupFailureSummary,
} from "./startup-failure-summary.mjs";

describe("formatStartupFailureSummary", () => {
  it("omits the generic ports hint for stale/invalid config/defaults.json errors", () => {
    const err = Object.assign(
      new Error(
        "config/defaults.json is stale or outdated (missing required entries: packages).",
      ),
      { code: INVALID_SHARED_DEFAULTS_CODE },
    );

    const summary = formatStartupFailureSummary(err);

    expect(summary).toBe(err.message);
    expect(summary).not.toContain(
      "Ensure ports 8000, 18000, and 18001 are free",
    );
  });

  it("keeps the generic ports hint for occupied-port and other startup errors", () => {
    const portErr = Object.assign(
      new Error("Cannot start: port 8000 is already in use."),
      { code: "EADDRINUSE" },
    );
    const genericErr = new Error("Timed out waiting for http://localhost:8000");

    expect(formatStartupFailureSummary(portErr)).toBe(
      portErr.message + STARTUP_PORTS_HINT,
    );
    expect(formatStartupFailureSummary(genericErr)).toBe(
      genericErr.message + STARTUP_PORTS_HINT,
    );
  });
});
