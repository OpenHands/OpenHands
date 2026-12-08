// @vitest-environment node
// Loads scripts/dev-safe.mjs, which resolves file:// URLs relative to itself;
// see the note at the top of dev-safe.test.ts.
import { readFileSync } from "node:fs";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { server as mswServer } from "#/mocks/node";
import { UVX_CONSTRAINTS_FILE } from "../../scripts/dev-safe.mjs";
import {
  buildCompileArgs,
  isCurrent,
  launchRequirements,
  releaseAgeCutoff,
} from "../../scripts/gen-python-constraints.mjs";

beforeAll(() => mswServer.close());
afterAll(() => mswServer.listen({ onUnhandledFrame: "bypass" }));

const header = (requirements: string[], cutoff: string) =>
  `# requirements: ${requirements.join(" ")}\n# exclude-newer: ${cutoff}\n`;

describe("the committed constraints file", () => {
  it("was written for the requirements the launch commands ask for", () => {
    // A pin bump that skips the generator leaves a file uvx cannot combine
    // with the new release, and then no default launch starts.
    expect(readFileSync(UVX_CONSTRAINTS_FILE, "utf-8")).toContain(
      `# requirements: ${launchRequirements().join(" ")}\n`,
    );
  });
});

describe("releaseAgeCutoff", () => {
  it.each([
    ["2026-12-06T11:48:00Z", "2026-11-29T00:00:00Z"],
    ["2026-03-03T00:00:00Z", "2026-02-24T00:00:00Z"],
  ])("is midnight UTC seven days before %s", (now, cutoff) => {
    expect(releaseAgeCutoff(new Date(now))).toBe(cutoff);
  });
});

describe("isCurrent", () => {
  const requirements = ["pkg-a==1.2.3", "pkg-b>=6,<7"];
  const text = header(requirements, "2026-11-29T00:00:00Z");

  it("keeps a file written for the same requirements under a week ago", () => {
    expect(isCurrent(text, requirements, "2026-12-05T00:00:00Z")).toBe(true);
  });

  it("refreshes a file whose cutoff is a week behind", () => {
    expect(isCurrent(text, requirements, "2026-12-06T00:00:00Z")).toBe(false);
  });

  it("refreshes a file written for other requirements", () => {
    const bumped = ["pkg-a==1.2.4", "pkg-b>=6,<7"];

    expect(isCurrent(text, bumped, "2026-11-29T00:00:00Z")).toBe(false);
  });

  it("writes the file when there is none", () => {
    expect(isCurrent("", requirements, "2026-11-29T00:00:00Z")).toBe(false);
  });
});

describe("buildCompileArgs", () => {
  const args = buildCompileArgs(
    ["pkg-a==1.2.3", "pkg-b>=6,<7"],
    "2026-11-29T00:00:00Z",
    ">=3.12,<3.15",
  );
  const valuesOf = (flag: string) =>
    args.filter((_, i) => args[i - 1] === flag);

  it("resolves for the oldest Python the launchers allow", () => {
    expect(valuesOf("--python-version")).toEqual(["3.12"]);
  });

  it("applies the cutoff to every package except the exact pins", () => {
    expect(valuesOf("--exclude-newer")).toEqual(["2026-11-29T00:00:00Z"]);
    expect(valuesOf("--exclude-newer-package")).toEqual([
      "pkg-a=2100-01-01T00:00:00Z",
    ]);
  });

  it("stops when the Python request has no lower bound", () => {
    expect(() => buildCompileArgs([], "2026-11-29T00:00:00Z", "3.13")).toThrow(
      /lower bound/,
    );
  });
});
