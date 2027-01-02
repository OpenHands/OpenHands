import { tmpdir } from "node:os";
import { join } from "node:path";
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

  describe("when a write fails because the disk is full", () => {
    const stateDir = join(tmpdir(), "missing-openhands-home", "agent-canvas");
    const diskFullError = Object.assign(
      new Error(`ENOSPC: no space left on device, mkdir '${stateDir}'`),
      { code: "ENOSPC", syscall: "mkdir", path: stateDir },
    );
    const portsAdvice = STARTUP_PORTS_HINT.trim();

    it("reports free space with no free inodes on the disk of the nearest existing directory", () => {
      const measured = [];
      const readDisk = (dir) => {
        measured.push(dir);
        return { bsize: 4096, bavail: 131072, files: 65536, ffree: 0 };
      };

      const summary = formatStartupFailureSummary(diskFullError, readDisk);

      expect(measured).toEqual([tmpdir()]);
      expect(summary.startsWith(diskFullError.message)).toBe(true);
      expect(summary).toContain(`${tmpdir()} has 512 MB free`);
      expect(summary).toMatch(/no free inodes/);
      expect(summary).not.toContain(portsAdvice);
    });

    it("says less than 1 MB when only a few blocks are free", () => {
      const readDisk = () => ({
        bsize: 4096,
        bavail: 1,
        files: 65536,
        ffree: 0,
      });

      const summary = formatStartupFailureSummary(diskFullError, readDisk);

      expect(summary).toContain(`${tmpdir()} has less than 1 MB free`);
      expect(summary).toMatch(/no free inodes/);
    });

    it("reports a disk that has no free space", () => {
      const readDisk = () => ({ bsize: 4096, bavail: 0, files: 0, ffree: 0 });

      const summary = formatStartupFailureSummary(diskFullError, readDisk);

      expect(summary).toContain(`${tmpdir()} has no free space`);
      expect(summary).not.toMatch(/inodes/);
      expect(summary).not.toContain(portsAdvice);
    });

    it("still points at the disk when it cannot be measured", () => {
      const readDisk = () => {
        throw new Error("statfs failed");
      };

      const summary = formatStartupFailureSummary(diskFullError, readDisk);

      expect(summary.startsWith(diskFullError.message)).toBe(true);
      expect(summary).toMatch(/free up space/i);
      expect(summary).not.toContain(portsAdvice);
    });
  });
});
