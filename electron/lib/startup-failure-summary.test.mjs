import { readFileSync } from "node:fs";
import { resolve } from "node:path";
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

describe("loading.html fatal status guard", () => {
  it("does not overwrite the fatal startup summary when trailing status updates arrive", () => {
    // Arrange
    const html = readFileSync(
      resolve(process.cwd(), "electron/loading.html"),
      "utf8",
    );
    const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
    expect(scriptMatch).not.toBeNull();
    document.documentElement.innerHTML = html;
    let onFatalCallback = null;
    window.desktopBoot = {
      onLogBatch: () => {},
      onFatal: (cb) => {
        onFatalCallback = cb;
      },
      setDetailsExpanded: () => {},
      copyLogs: async () => 0,
      quit: () => {},
    };
    // Execute the inline loading screen script in the jsdom window
    new Function(scriptMatch[1])();

    // Act
    window.__setLoadingStatus("Starting backend services...");
    expect(document.getElementById("status")?.textContent).toBe(
      "Starting backend services...",
    );
    onFatalCallback("agent-server exited with code 1");
    window.__setLoadingStatus("automation: shutting down...");

    // Assert
    expect(document.body.classList.contains("failed")).toBe(true);
    expect(document.getElementById("status")?.textContent).toBe(
      "agent-server exited with code 1",
    );
    delete window.desktopBoot;
  });
});
