// @vitest-environment node
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

/** A schedule as parsed from dependabot.yml, keyed only by the fields that
 * decide how often Dependabot runs. */
interface Schedule {
  interval?: string;
  cronjob?: string;
}

const config = readFileSync(
  path.join(repoRoot, ".github/dependabot.yml"),
  "utf-8",
);

/** The `schedule:` block of each `updates:` entry, parsed without a YAML
 * dependency (the file is a flat list of entries and `interval` / `cronjob`
 * are plain scalars). */
function schedules(source: string): Schedule[] {
  const blocks = source.split(/^ {2}- package-ecosystem:/m).slice(1);
  return blocks.map((block) => {
    const schedule: Schedule = {};
    const scheduleBlock = block.match(/^ {4}schedule:\n((?: {6}.*\n)+)/m)?.[1];
    scheduleBlock?.split("\n").forEach((line) => {
      const [, key, value] = line.match(/^ {6}(\w+):\s*(\S+)\s*$/m) ?? [];
      if (key === "interval") schedule.interval = value.trim();
      if (key === "cronjob") schedule.cronjob = value.trim();
    });
    return schedule;
  });
}

describe("dependabot config", () => {
  it("parses every update entry", () => {
    expect(schedules(config)).toHaveLength(2);
  });

  it("uses the exact daily 09:00 UTC schedule", () => {
    expect(schedules(config)).toEqual([
      { interval: "daily" },
      { interval: "daily" },
    ]);
    const times = config.match(/^ {6}time: "09:00"$/gm) ?? [];
    const timezones = config.match(/^ {6}timezone: "UTC"$/gm) ?? [];

    expect(times).toHaveLength(2);
    expect(timezones).toHaveLength(2);
  });
});
