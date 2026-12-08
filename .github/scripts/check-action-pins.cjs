const { execFileSync } = require("node:child_process");
const { readFileSync } = require("node:fs");
const { isAlias, LineCounter, parseDocument } = require("yaml");

// These callers intentionally follow centrally maintained release and Cloud workflows.
const floatingWorkflows = new Map([
  [
    "bump-chart.yml",
    "OpenHands/OpenHands-Cloud/.github/workflows/bump-image-tag.yml@main",
  ],
  [
    "bump-pins.yml",
    "OpenHands/release-actions/.github/workflows/bump-pins.yml@main",
  ],
  [
    "pr-label.yml",
    "OpenHands/release-actions/.github/workflows/pr-title.yml@main",
  ],
  ["pr.yml", "OpenHands/release-actions/.github/workflows/pr-title.yml@main"],
  [
    "release-ready.yml",
    "OpenHands/release-actions/.github/workflows/release-ready.yml@main",
  ],
  [
    "release.yml",
    "OpenHands/release-actions/.github/workflows/release-please.yml@main",
  ],
]);

// This first-party commit has no corresponding release tag to put in a comment.
const untaggedCommit =
  "OpenHands/extensions/plugins/issue-duplicate-checker@fb020c71eb8e7cd2678f0251ab24327d3738da7d";

function pinError(ref, caller, tagComment) {
  if (typeof ref !== "string")
    return "expected an action or workflow reference";
  if (ref.startsWith("./") || ref.startsWith("$/")) return;
  if (caller && floatingWorkflows.get(caller) === ref) return;
  if (ref.startsWith("docker://")) {
    if (!/@sha256:[0-9a-f]{64}$/i.test(ref))
      return "pin the image to a SHA-256 digest";
    return;
  }
  if (!/@[0-9a-f]{40}$/i.test(ref)) return "pin to a full commit SHA";
  if (ref !== untaggedCommit && !tagComment)
    return "add the inline release tag, e.g. # v1.2.3";
}

function checkFile(path, caller) {
  const source = readFileSync(path, "utf8");
  const lineCounter = new LineCounter();
  const doc = parseDocument(source, { lineCounter });
  if (doc.errors.length) throw doc.errors[0];

  // Work with YAML nodes to retain source locations, including anchored steps.
  const resolve = (node) => (isAlias(node) ? node.resolve(doc) : node);
  function field(node, name) {
    const mapping = resolve(node);
    const pair = mapping?.items?.find(
      ({ key }) => String(key?.value).toLowerCase() === name,
    );
    return resolve(pair?.value);
  }

  function checkUses(owner, jobCaller) {
    const node = field(owner, "uses");
    if (!node) return;
    const [start, end] = node.range;
    const newline = source.indexOf("\n", end);
    const tail = source.slice(end, newline === -1 ? source.length : newline);
    const tagComment = /^[ \t}\]]*#[ \t]*[^#\s]+\s*$/.test(tail);
    const error = pinError(node.value, jobCaller, tagComment);
    if (error) {
      console.error(
        `${path}:${lineCounter.linePos(start).line}: ${node.value}: ${error}`,
      );
      process.exitCode = 1;
    }
  }

  function checkSteps(owner) {
    for (const step of field(owner, "steps")?.items ?? []) checkUses(step);
  }

  if (caller) {
    for (const { value: job } of field(doc.contents, "jobs")?.items ?? []) {
      checkUses(job, caller);
      checkSteps(job);
    }
  }
  // Action manifests declare their composite steps under runs.steps.
  checkSteps(field(doc.contents, "runs"));
}

const files = execFileSync(
  "git",
  [
    "ls-files",
    "-z",
    "--",
    ".github/workflows",
    "action.yml",
    "action.yaml",
    "*/action.yml",
    "*/action.yaml",
  ],
  { encoding: "utf8" },
)
  .split("\0")
  .filter(Boolean);
for (const path of files) {
  const workflow = /^\.github\/workflows\/([^/]+\.ya?ml)$/.exec(path);
  if (!workflow && !/(^|\/)action\.ya?ml$/.test(path)) continue;
  try {
    checkFile(path, workflow?.[1]);
  } catch (error) {
    console.error(`${path}: ${error.message}`);
    process.exitCode = 1;
  }
}
