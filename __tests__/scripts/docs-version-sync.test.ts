// @vitest-environment node
//
// Drift-detection: documented agent-server version examples must match the
// authoritative `versions.agentServer` pin in `config/defaults.json`.
//
// PR #670 bumped the central pin to 1.23.0 but left stale `1.22.1` examples in
// contributor guidance and several script JSDocs. This test fails when those
// references drift from the central pin so the next bump cannot silently leave
// docs behind.
import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

function read(rel: string): string {
  return readFileSync(path.join(repoRoot, rel), "utf-8");
}

const config = JSON.parse(read("config/defaults.json")) as {
  images: { agentCanvas: string };
  versions: { agentServer: string; agentCanvas: string };
};
const agentServerVersion = config.versions.agentServer;
const dockerImage = `${config.images.agentCanvas}:${config.versions.agentCanvas}`;

describe("docs/example references stay in sync with config/defaults.json", () => {
  it("the local-stack skill documents the current default version", () => {
    const localStackGuide = read(
      ".agents/skills/local-stack-runtime/references/guide.md",
    );
    expect(localStackGuide).toContain(
      `\`OH_AGENT_SERVER_VERSION\` — specific PyPI version (e.g., "${agentServerVersion}")`,
    );
    expect(localStackGuide).toContain(
      `Default: released PyPI version \`${agentServerVersion}\` for agent-server SDK libraries`,
    );
  });

  it("every README Docker image reference uses the pinned tag", () => {
    const imageRefPattern = /ghcr\.io\/openhands\/agent-canvas:[^\s`"]+/g;

    for (const file of ["README.md", "README.windows.md"]) {
      const refs = read(file).match(imageRefPattern) ?? [];
      expect(refs.length).toBeGreaterThan(0);
      for (const ref of refs) {
        expect(ref).toBe(dockerImage);
      }
    }
  });

  it("scripts/dev-safe.mjs JSDoc example matches the current default", () => {
    const devSafe = read("scripts/dev-safe.mjs");
    expect(devSafe).toContain(
      `OH_AGENT_SERVER_VERSION: Specific PyPI version (e.g., "${agentServerVersion}")`,
    );
  });

  it("scripts/check-sdk-version-sync.mjs examples match the current default", () => {
    const src = read("scripts/check-sdk-version-sync.mjs");
    expect(src).toContain(`EXPECTED_SDK_VERSION=${agentServerVersion}`);
    expect(src).toContain(`"version": "${agentServerVersion}"`);
    expect(src).toContain(`"openhands-sdk>=${agentServerVersion},<2.0.0"`);
    expect(src).toContain(`"openhands-tools==${agentServerVersion}"`);
    expect(src).toContain(`"openhands-workspace (>=${agentServerVersion})"`);
    expect(src).toContain(
      `">=${agentServerVersion}", "==${agentServerVersion}", "(>=${agentServerVersion})", "~=${agentServerVersion}"`,
    );
  });
});

// The README instructs `docker exec`, whose shell only sees the image
// environment: variables the entrypoint sets for itself (like `STATE_DIR`) are
// empty there, so the documented path must not depend on them.
describe("documented session-key path works from docker exec", () => {
  it("resolves to an absolute path without entrypoint-only variables", () => {
    const readme = read("README.md");
    const match = readme.match(
      /docker exec <container> sh -c 'cat "([^"]+api-key\.txt)"'/,
    );
    expect(match).not.toBeNull();
    const documentedPath = match![1];

    const result = spawnSync(
      "sh",
      ["-c", `HOME=/home/openhands; printf '%s' "${documentedPath}"`],
      { encoding: "utf-8", env: { PATH: process.env.PATH ?? "" } },
    );
    expect(result.status).toBe(0);
    expect(result.stdout).toBe(
      "/home/openhands/.openhands/agent-canvas/api-key.txt",
    );
  });
});
