#!/usr/bin/env node
/**
 * Write config/python-constraints.txt: the exact version of every Python
 * package the default agent-server and automation launches install.
 *
 * The launchers pass the file to uvx as --constraints (buildUvxConstraintsArgs
 * in dev-safe.mjs). Without it uvx resolves every transitive dependency from
 * PyPI again on each launch, so one upstream release can break every install
 * within minutes (OpenHands/OpenHands#20321).
 *
 * The requirements are read from the launch commands themselves, so the file
 * always covers what the launchers ask uvx for. Third-party versions follow
 * the dependency release-age policy in AGENTS.md: the resolution ignores
 * anything uploaded after the cutoff recorded in the file's header, seven days
 * before the run. The packages config/defaults.json pins with `==` are exempt.
 *
 * Run every hour by .github/workflows/bump-pins.yml, after bump-pins.mjs. It
 * rewrites the file when the launch requirements changed or the recorded
 * cutoff is a week behind, and changes nothing otherwise.
 *
 * Usage:
 *   node scripts/gen-python-constraints.mjs
 */
import { execFileSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { buildAgentServerCommand, UVX_CONSTRAINTS_FILE } from "./dev-safe.mjs";
import { buildAutomationCommand } from "./dev-with-automation.mjs";

const projectRoot = join(dirname(fileURLToPath(import.meta.url)), "..");
const DAY_MS = 24 * 60 * 60 * 1000;
const MIN_RELEASE_AGE_DAYS = 7;
const REFRESH_AFTER_DAYS = 7;
const REQUIREMENTS_HEADER = "# requirements: ";
const CUTOFF_HEADER = "# exclude-newer: ";

/**
 * What the default launch commands ask uvx to install.
 *
 * @returns {string[]} requirement specifiers, e.g. "openhands-sdk==1.2.3"
 */
export function launchRequirements() {
  // An empty uv version: the commands are only read here, never run.
  return [
    buildAgentServerCommand({}, ""),
    buildAutomationCommand({}, ""),
  ].flatMap(({ args }) =>
    args.filter((_, i) => args[i - 1] === "--from" || args[i - 1] === "--with"),
  );
}

/**
 * Newest upload time a third-party version may have: midnight UTC, seven days
 * before `now`.
 *
 * @param {Date} now
 * @returns {string} ISO 8601 timestamp
 */
export function releaseAgeCutoff(now) {
  const midnight = Date.UTC(
    now.getUTCFullYear(),
    now.getUTCMonth(),
    now.getUTCDate() - MIN_RELEASE_AGE_DAYS,
  );
  return new Date(midnight).toISOString().replace(".000Z", "Z");
}

/**
 * Whether a constraints file still matches the launch requirements and is
 * less than a week behind the cutoff a new one would get.
 *
 * @param {string} text current file contents ("" when there is none)
 * @param {string[]} requirements
 * @param {string} cutoff
 * @returns {boolean}
 */
export function isCurrent(text, requirements, cutoff) {
  const header = (prefix) =>
    text
      .split("\n")
      .find((line) => line.startsWith(prefix))
      ?.slice(prefix.length);
  const recordedCutoff = Date.parse(header(CUTOFF_HEADER) ?? "");
  return (
    header(REQUIREMENTS_HEADER) === requirements.join(" ") &&
    Date.parse(cutoff) - recordedCutoff < REFRESH_AFTER_DAYS * DAY_MS
  );
}

/**
 * Arguments for `uv pip compile` that resolve the requirements, read from
 * stdin, for every platform and every Python the launchers may use.
 *
 * @param {string[]} requirements
 * @param {string} cutoff
 * @param {string} pythonRequest python.uvxRequest from config/defaults.json
 * @returns {string[]}
 */
export function buildCompileArgs(requirements, cutoff, pythonRequest) {
  const oldestPython = />=\s*(\d+\.\d+)/.exec(pythonRequest)?.[1];
  if (!oldestPython) {
    throw new Error(`no lower bound in python.uvxRequest: ${pythonRequest}`);
  }
  const pinned = requirements
    .filter((requirement) => requirement.includes("=="))
    .map((requirement) => requirement.split("==")[0]);
  return [
    "pip",
    "compile",
    "--no-config",
    "--universal",
    "--python-version",
    oldestPython,
    "--exclude-newer",
    cutoff,
    // Pinned by config/defaults.json, so a release from today must resolve.
    ...pinned.flatMap((name) => [
      "--exclude-newer-package",
      `${name}=2100-01-01T00:00:00Z`,
    ]),
    "--no-header",
    "--no-annotate",
    "--quiet",
    "-",
  ];
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const defaults = JSON.parse(
    readFileSync(join(projectRoot, "config", "defaults.json"), "utf-8"),
  );
  const requirements = launchRequirements();
  const cutoff = releaseAgeCutoff(new Date());
  let current = "";
  try {
    current = readFileSync(UVX_CONSTRAINTS_FILE, "utf-8");
  } catch (error) {
    if (error.code !== "ENOENT") throw error;
  }

  if (isCurrent(current, requirements, cutoff)) {
    console.log("config/python-constraints.txt is current.");
  } else {
    let pins;
    try {
      pins = execFileSync(
        "uv",
        buildCompileArgs(requirements, cutoff, defaults.python.uvxRequest),
        { input: `${requirements.join("\n")}\n`, encoding: "utf-8" },
      );
    } catch (error) {
      // uv has already printed why: usually a pinned release that needs a
      // dependency younger than the release-age cutoff.
      console.error(
        `gen-python-constraints: no resolution with packages uploaded before ${cutoff}`,
      );
      process.exit(error.status ?? 1);
    }
    writeFileSync(
      UVX_CONSTRAINTS_FILE,
      [
        "# Exact versions of every Python package the default agent-server and",
        "# automation launches install. Passed to uvx as --constraints.",
        "# Written by scripts/gen-python-constraints.mjs; do not edit.",
        `${REQUIREMENTS_HEADER}${requirements.join(" ")}`,
        `${CUTOFF_HEADER}${cutoff}`,
        pins,
      ].join("\n"),
    );
    console.log(`Wrote config/python-constraints.txt (cutoff ${cutoff}).`);
  }
}
