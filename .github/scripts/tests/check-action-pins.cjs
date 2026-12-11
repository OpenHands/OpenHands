const assert = require("node:assert/strict");
const { execFileSync, spawnSync } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { test } = require("node:test");

const validator = path.resolve(__dirname, "../check-action-pins.cjs");
const sha = "0123456789abcdef0123456789abcdef01234567";
const versionedAction = `actions/checkout@${sha} # v7.0.1`;
const workflowPath = ".github/workflows/test.yml";
const compositePath = "tools/example/action.yaml";

function validate(t, files) {
  const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "action-pin-check-"));
  t.after(() => fs.rmSync(cwd, { recursive: true, force: true }));
  execFileSync("git", ["init", "--quiet"], { cwd });
  for (const [filename, source] of Object.entries(files)) {
    const target = path.join(cwd, filename);
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.writeFileSync(target, source);
  }
  execFileSync("git", ["add", "."], { cwd });
  const result = spawnSync(process.execPath, [validator], {
    cwd,
    encoding: "utf8",
  });
  if (result.error) throw result.error;
  return { status: result.status, output: result.stdout + result.stderr };
}

function workflowStep(ref) {
  return `on: push
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: ${ref}
`;
}

function calledWorkflow(ref) {
  return `on: push
jobs:
  invoke:
    uses: ${ref}
`;
}

function composite(ref) {
  return `name: Example
description: Example composite action
runs:
  using: composite
  steps:
    - uses: ${ref}
`;
}

test("allows release commit pins, local actions and workflows, and documented reusable workflow calls", (t) => {
  const result = validate(t, {
    ".github/workflows/pr.yml": `on: pull_request
jobs:
  pr-title:
    uses: OpenHands/release-actions/.github/workflows/pr-title.yml@main
  local:
    uses: ./.github/workflows/local.yaml
  remote:
    uses: example/shared/.github/workflows/check.yml@${sha} # v1.2.3
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: ./tools/example
      - uses: OpenHands/extensions/plugins/issue-duplicate-checker@${sha}
      - uses: docker://alpine@sha256:${"a".repeat(64)}
      - run: |
          echo 'uses: example/only-text@main'
`,
    ".github/workflows/local.yaml": `on: workflow_call
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: ${versionedAction}
        with:
          path: ./checkout
      - uses: example/action@${sha} # v1.2.3
        with:
          uses: example/only-input@main
`,
    [compositePath]: composite(versionedAction),
  });
  assert.equal(result.status, 0, result.output);
});

for (const [name, filename, render, ref, comment = ""] of [
  [
    "a tag on a workflow step",
    workflowPath,
    workflowStep,
    "actions/checkout@v7",
  ],
  [
    "an unlisted first-party workflow",
    ".github/workflows/pr.yml",
    calledWorkflow,
    "OpenHands/release-actions/.github/workflows/other.yml@main",
  ],
  [
    "an unlisted caller of an allowed first-party workflow",
    workflowPath,
    calledWorkflow,
    "OpenHands/release-actions/.github/workflows/pr-title.yml@main",
  ],
  [
    "a branch on the untagged first-party action",
    workflowPath,
    workflowStep,
    "OpenHands/extensions/plugins/issue-duplicate-checker@main",
  ],
  [
    "a short SHA in a nested composite",
    compositePath,
    composite,
    "example/action@0123456",
    " # v1.0.0",
  ],
  [
    "a SHA without a version comment",
    workflowPath,
    workflowStep,
    `actions/checkout@${sha}`,
  ],
  ["a Docker image tag", workflowPath, workflowStep, "docker://alpine:3"],
]) {
  test(`rejects ${name} and identifies the file and reference`, (t) => {
    const result = validate(t, { [filename]: render(ref + comment) });
    assert.equal(result.status, 1, result.output);
    assert.ok(result.output.includes(filename), result.output);
    assert.ok(result.output.includes(ref), result.output);
  });
}
