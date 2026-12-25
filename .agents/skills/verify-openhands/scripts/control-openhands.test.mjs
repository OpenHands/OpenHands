// Fast checks for control-openhands that need no browser or running stack.
// They run with the rest of the suite (`npm test`), or alone:
//   npx vitest run .agents/skills/verify-openhands
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { EventEmitter } from "node:events";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { createServer } from "node:net";
import { createServer as createHttpServer } from "node:http";
import { tmpdir } from "node:os";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { setTimeout as delay } from "node:timers/promises";
import { test } from "vitest";
import { buildIdentity } from "./lib/build-id.mjs";
import { BUILD_INPUTS } from "./lib/build-inputs.mjs";
import {
  editorOffset,
  launcherEnvFor,
  lockedCloudOrigin,
  portsAfterRestart,
  runPorts,
} from "./lib/launcher-env.mjs";
import { redactStorage, redactStorageValue } from "./lib/redact-storage.mjs";
import { baselineLines, parseBaseline, withBaseline } from "./lib/baseline.mjs";
import {
  affectedFamilies,
  familyHead,
  parseServerLine,
  parseSourceLine,
  serverMapIds,
  specMatches,
} from "./lib/map-sources.mjs";
import { routePattern } from "./lib/route-pattern.mjs";
import {
  networkTiming,
  orderNetworkEntries,
} from "./lib/network-timing.mjs";
import {
  mapWords,
  resolveTestids,
  sourceControls,
  unnamedControls,
} from "./lib/testids.mjs";
import { tmuxPathFor } from "./lib/tmux-path.mjs";
import { runPins } from "./lib/run-pins.mjs";
import { browserCallLimit } from "./lib/call-limit.mjs";
import { HeldKeys, keyDownArguments } from "./lib/held-keys.mjs";
import { agentProfileRepoint } from "./lib/agent-profile-repoint.mjs";
import {
  canvasSize,
  encodeRecording,
  encoderSupport,
  ffmpegArgs,
  findFfmpeg,
  frameDurations,
  frameRepeats,
  playwrightFfmpegPaths,
  withoutPauses,
} from "./lib/recording.mjs";
import { MAX_PAGES, collectEvents, countImages } from "./lib/events-paging.mjs";
import {
  redactBody,
  redactUrl,
  redactBodyFields,
  networkEntryForOutput,
  BODY_FIELDS_LIMIT_BYTES,
} from "./lib/network-bodies.mjs";
import {
  observeWebSocket,
  webSocketMetadata,
  isWebSocketObservation,
} from "./lib/websocket-events.mjs";
import { buildLocator, parseRole, toCss } from "./lib/selectors.mjs";
import {
  classifyAttempt,
  judgeAssertion,
  knownBugBlocks,
  parseBugPredicate,
  proofVerdict,
  viewportToRestore,
} from "./lib/known-bug.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const cli = join(here, "control-openhands.mjs");

// A fake Playwright scope that records the locator chain it was asked for.
function recorder(path = []) {
  const step =
    (name) =>
    (...args) =>
      recorder([...path, [name, ...args]]);
  return {
    path,
    getByTestId: step("getByTestId"),
    getByRole: step("getByRole"),
    getByText: step("getByText"),
    getByLabel: step("getByLabel"),
    getByPlaceholder: step("getByPlaceholder"),
    getByTitle: step("getByTitle"),
    getByAltText: step("getByAltText"),
    nth: step("nth"),
    filter: step("filter"),
    locator: step("locator"),
  };
}

function run(args, env = {}, execArgv = []) {
  const result = spawnSync(process.execPath, [...execArgv, cli, ...args], {
    encoding: "utf8",
    env: {
      ...process.env,
      OH_VERIFY_HOME: mkdtempSync(join(tmpdir(), "cov-")),
      OH_VERIFY_RUN: "",
      ...env,
    },
  });
  let json;
  try {
    json = JSON.parse(result.stdout);
  } catch {
    json = undefined;
  }
  return { ...result, json };
}

// A live stop must run without blocking the worker's event loop. The launcher
// under test is that worker's own child, so a synchronous spawn leaves it a
// zombie while stop waits for its group to disappear; only Linux's /proc scan
// treats a zombie group as dead. Spawning asynchronously lets the worker reap
// the launcher on every platform.
function runAsync(args, env = {}, execArgv = []) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [...execArgv, cli, ...args], {
      env: {
        ...process.env,
        OH_VERIFY_HOME: mkdtempSync(join(tmpdir(), "cov-")),
        OH_VERIFY_RUN: "",
        ...env,
      },
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8");
    child.stderr.setEncoding("utf8");
    child.stdout.on("data", (chunk) => {
      stdout += chunk;
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk;
    });
    child.on("error", reject);
    child.on("close", (status) => {
      let json;
      try {
        json = JSON.parse(stdout);
      } catch {
        json = undefined;
      }
      resolve({ status, stdout, stderr, json });
    });
  });
}

test("scoped testid chain builds nested locators", () => {
  const loc = buildLocator(
    recorder(),
    "testid=add-secret-form >> testid=submit-button",
  );
  assert.deepEqual(loc.path, [
    ["getByTestId", "add-secret-form"],
    ["getByTestId", "submit-button"],
  ]);
});

test("role selectors carry name, exactness and state options", () => {
  assert.deepEqual(parseRole('button[name="Save"][exact]'), {
    role: "button",
    options: { name: "Save", exact: true },
  });
  assert.deepEqual(parseRole("checkbox[checked=false]").options, {
    checked: false,
  });
  const regex = parseRole('link[name="/^Docs/i"]').options.name;
  assert.ok(regex instanceof RegExp && regex.test("docs page"));
  assert.ok(
    parseRole('option[name^="deepseek-pro"]').options.name.test(
      "deepseek-pro (default)",
    ),
  );
  assert.ok(
    !parseRole('option[name^="pro"]').options.name.test("deepseek-pro"),
  );
  assert.ok(
    parseRole('button[name*="SAVE"]').options.name.test("Save changes"),
  );
  assert.throws(
    () => parseRole("button[colour=red]"),
    /Unsupported role attribute/,
  );
});

test("testid segments accept attribute filters", () => {
  const loc = buildLocator(
    recorder(),
    'testid=onboarding-modal[data-current-step="1"]',
  );
  assert.deepEqual(loc.path, [
    ["locator", '[data-testid="onboarding-modal"][data-current-step="1"]'],
  ]);
});

test("quoted text is exact, bare text is partial, other segments pass through", () => {
  const loc = buildLocator(
    recorder(),
    'text="Secrets" >> text=Sec >> has-text=QA_ >> nth=1 >> visible >> input[type=file]',
  );
  assert.deepEqual(loc.path, [
    ["getByText", "Secrets", { exact: true }],
    ["getByText", "Sec", { exact: false }],
    ["filter", { hasText: "QA_" }],
    ["nth", 1],
    ["filter", { visible: true }],
    ["locator", "input[type=file]"],
  ]);
});

test("--help lists every command family with examples", () => {
  const { status, stdout } = run(["--help"]);
  assert.equal(status, 0);
  for (const word of [
    "launch",
    "doctor",
    "browser",
    "conversation",
    "evidence",
    "map",
    "Examples:",
  ]) {
    assert.match(stdout, new RegExp(word));
  }
  assert.match(run(["browser", "--help"]).stdout, /testids/);
});

test("usage errors exit 2 with a hint; a missing run exits 3", () => {
  const unknown = run(["frobnicate"]);
  assert.equal(unknown.status, 2);
  assert.equal(unknown.json.ok, false);
  assert.ok(unknown.json.hint);
  const noRun = run(["doctor"]);
  assert.equal(noRun.status, 3);
  assert.match(noRun.json.hint, /control-openhands launch/);
});

// Exercise the real launch guard with deterministic OS inputs. An empty PATH
// stops an accepted measurement at the next prerequisite, before any build or
// service starts. The preload changes only memory readings in this child.
function launchWithMemory(memory, flags = []) {
  const emptyPath = mkdtempSync(join(tmpdir(), "cov-empty-path-"));
  const preload = `
    import fs from "node:fs";
    import os from "node:os";
    import { syncBuiltinESMExports } from "node:module";
    const memory = ${JSON.stringify(memory)};
    Object.defineProperty(process, "platform", { value: memory.platform });
    process.availableMemory = () => memory.availableMb * 1024 * 1024;
    os.freemem = () => memory.freeMb * 1024 * 1024;
    const readFileSync = fs.readFileSync;
    fs.readFileSync = (path, ...args) => {
      if (path !== "/proc/meminfo") return readFileSync(path, ...args);
      if (memory.meminfo !== undefined) return memory.meminfo;
      throw new Error("/proc/meminfo is unavailable");
    };
    syncBuiltinESMExports();
  `;
  try {
    return run(["launch", "--new", ...flags], { PATH: emptyPath }, [
      "--import",
      `data:text/javascript,${encodeURIComponent(preload)}`,
    ]);
  } finally {
    rmSync(emptyPath, { recursive: true, force: true });
  }
}

test.each([
  {
    name: "macOS launch accepts available memory beyond unused pages",
    platform: "darwin",
    freeMb: 300,
    availableMb: 8192,
    error: /uvx is not on PATH/,
  },
  {
    name: "macOS launch refuses genuinely low available memory",
    platform: "darwin",
    freeMb: 8192,
    availableMb: 1024,
    error: /Only 1024 MB of memory available/,
  },
  {
    name: "macOS launch refuses an unknown native memory reading",
    platform: "darwin",
    freeMb: 8192,
    availableMb: 0,
    error: /Only 0 MB of memory available/,
  },
  {
    name: "macOS launch honors a custom minimum against available memory",
    platform: "darwin",
    freeMb: 300,
    availableMb: 3000,
    flags: ["--min-free-mb", "4000"],
    error: /Only 3000 MB of memory available/,
  },
  {
    name: "Linux launch keeps using MemAvailable",
    platform: "linux",
    freeMb: 300,
    availableMb: 0,
    meminfo: "MemFree:        307200 kB\nMemAvailable:  8388608 kB\n",
    error: /uvx is not on PATH/,
  },
  {
    name: "Linux launch keeps the free memory fallback when proc is missing",
    platform: "linux",
    freeMb: 4096,
    availableMb: 0,
    error: /uvx is not on PATH/,
  },
  {
    name: "Linux launch keeps the free memory fallback without MemAvailable",
    platform: "linux",
    freeMb: 1024,
    availableMb: 8192,
    meminfo: "MemFree:       1048576 kB\n",
    error: /Only 1024 MB of memory available/,
  },
  {
    name: "other platforms keep the free memory fallback",
    platform: "win32",
    freeMb: 4096,
    availableMb: 0,
    error: /uvx is not on PATH/,
  },
])("$name", ({ flags, error, ...memory }) => {
  const result = launchWithMemory(memory, flags);
  assert.equal(result.status, 3);
  assert.match(result.json.error, error);
});

test("keys are refused on argv before any request is made", () => {
  const dir = mkdtempSync(join(tmpdir(), "cov-run-"));
  mkdirSync(join(dir, "private"));
  writeFileSync(join(dir, "private", "session-key"), "x".repeat(64));
  writeFileSync(
    join(dir, "run.json"),
    JSON.stringify({
      baseUrl: "http://127.0.0.1:9",
      ports: { ingress: 9 },
      launcherPgid: 0,
    }),
  );
  const result = run(
    ["llm", "set", "--profile", "x", "--model", "m", "--api-key", "secret"],
    { OH_VERIFY_RUN: dir },
  );
  assert.equal(result.status, 2);
  assert.match(result.json.error, /Do not pass keys on the command line/);
  assert.doesNotMatch(result.stdout, /secret"/);
});

test("toCss keeps testid/CSS chains in-page and defers engines to Playwright", () => {
  assert.equal(
    toCss("testid=chat-pane-header >> testid=ellipsis-button"),
    '[data-testid="chat-pane-header"] [data-testid="ellipsis-button"]',
  );
  assert.equal(
    toCss('testid=switch[data-state="on"] >> span.label'),
    '[data-testid="switch"][data-state="on"] span.label',
  );
  assert.equal(toCss('role=dialog >> role=button[name="Save"]'), null);
  assert.equal(toCss("testid=list >> nth=0"), null);
});

test("evidence retract is an evidence verb, not a conversation verb", () => {
  const res = spawnSync(process.execPath, [cli, "help", "evidence"], {
    encoding: "utf8",
  });
  assert.match(res.stdout, /evidence retract --feature ID/);
  const conv = spawnSync(process.execPath, [cli, "help", "conversation"], {
    encoding: "utf8",
  });
  assert.doesNotMatch(conv.stdout, /retract/);
  assert.match(conv.stdout, /--workspace PATH/);
});

test("browser help documents the input verbs agents asked for", () => {
  const res = spawnSync(process.execPath, [cli, "help", "browser"], {
    encoding: "utf8",
  });
  for (const verb of [
    "upload-via",
    "drop-files",
    "paste",
    "drag",
    "choose",
    "clipboard",
    "--expect-new-url",
    "--history",
  ])
    assert.match(res.stdout, new RegExp(verb.replace(/[-]/g, "\\-")));
});

test("has-text and visible need a previous segment", () => {
  assert.throws(
    () => buildLocator({ locator: () => ({}) }, "has-text=QA_x"),
    /narrows the previous segment/,
  );
});

test("global flags may come before the command", () => {
  const res = spawnSync(
    process.execPath,
    [cli, "--run", "/nonexistent-run", "status"],
    { encoding: "utf8" },
  );
  assert.doesNotMatch(res.stdout + res.stderr, /Unknown command/);
});

test("launch pins backend versions by flag and fixtures cover tarballs", () => {
  const launch = spawnSync(process.execPath, [cli, "help", "launch"], {
    encoding: "utf8",
  });
  assert.match(launch.stdout, /--sdk-version V/);
  assert.match(launch.stdout, /--automation-version V/);
  assert.match(launch.stdout, /not forwarded/);
  const fixture = spawnSync(process.execPath, [cli, "help", "fixture"], {
    encoding: "utf8",
  });
  assert.match(fixture.stdout, /fixture tarball/);
});

test("run pins record the backend a launch flag chose", () => {
  const versions = { agentServer: "1.73.1", agentCanvas: "1.57.0", automation: "2.1.0" };
  assert.deepEqual(runPins(versions, {}), versions);
  assert.equal(runPins(versions, { OH_AUTOMATION_VERSION: "1.43.1" }).automation, "1.43.1");
  assert.equal(runPins(versions, { OH_AGENT_SERVER_GIT_REF: "main" }).agentServer, "ref:main");
  assert.equal(runPins(versions, { OH_AUTOMATION_LOCAL_PATH: "/src/automation" }).automation, "path:/src/automation");
  assert.equal(runPins(versions, { OH_AUTOMATION_VERSION: "1.43.1" }).agentServer, "1.73.1");
});

test("restart takes machine settings from the current shell, run settings from the saved env", () => {
  const saved = {
    HTTPS_PROXY: "http://127.0.0.1:39647",
    PATH: "/old/bin",
    UV_INDEX_URL: "https://old.example/simple",
    OH_CANVAS_SAFE_BACKEND_PORT: "18831",
    HOME: "/run/private/home",
  };
  const current = { HTTPS_PROXY: "http://127.0.0.1:43131", PATH: "/new/bin" };
  const env = launcherEnvFor(saved, current, [
    "HTTPS_PROXY",
    "PATH",
    "UV_INDEX_URL",
  ]);
  assert.equal(env.HTTPS_PROXY, "http://127.0.0.1:43131");
  assert.equal(env.PATH, "/new/bin");
  assert.equal(env.UV_INDEX_URL, undefined);
  assert.equal(env.OH_CANVAS_SAFE_BACKEND_PORT, "18831");
  assert.equal(env.HOME, "/run/private/home");
});

test("route patterns find parameterized paths the way the map writes them", () => {
  const conversation = routePattern("/conversations/:conversationId");
  assert.ok(conversation.test("open `/conversations/<id>` first"));
  assert.ok(conversation.test("`/conversations/abc-123`"));
  assert.ok(conversation.test("`/conversations/:conversationId`"));
  assert.ok(!conversation.test("`/conversations`"));
  const optional = routePattern("/settings/:tab?");
  assert.ok(optional.test("`/settings`") && optional.test("`/settings/app`"));
  assert.ok(
    routePattern("/extensions/:extensionName/*").test(
      "`/extensions/demo-page/hello`",
    ),
  );
});

test("storage values hide secrets stored as plain strings and inside JSON", () => {
  const sidebar = JSON.stringify({ collapsed: true, width: 280, tabs: ["a"] });
  const out = redactStorage({
    "openhands-transcription-api-key": "sk-dummy-123",
    "openhands-session-key": JSON.stringify("abc"),
    "openhands-backends": JSON.stringify([
      { name: "Local", apiKey: "k-1", host: "http://127.0.0.1:1" },
    ]),
    "qa-profile": JSON.stringify({
      name: "Local",
      apiKey: { value: "k-2", rotated: false },
      tokens: ["k-3"],
      sessionKeys: { "k-4": { label: "laptop" } },
      password: 123456,
      refreshTokens: [],
      authenticated: true,
      connectionRevision: 3,
    }),
    // The zustand persist shape: the secret sits two objects deep.
    "qa-persisted": JSON.stringify({
      state: { apiKey: "k-5", authenticated: true },
      version: 0,
    }),
    "qa-sidebar": sidebar,
    "qa-json-string": JSON.stringify("local"),
    "qa-number": "42",
    "openhands-onboarded": "1",
    "openhands-theme": "light-plus",
  });
  assert.equal(out["openhands-transcription-api-key"], "<redacted>");
  assert.equal(out["openhands-session-key"], "<redacted>");
  assert.deepEqual(JSON.parse(out["openhands-backends"]), [
    { name: "Local", apiKey: "<redacted>", host: "http://127.0.0.1:1" },
  ]);
  // A secret-named field holding a number or a non-empty string, array or
  // object is hidden whole, property names included; empty values and
  // booleans next to it stay.
  assert.deepEqual(JSON.parse(out["qa-profile"]), {
    name: "Local",
    apiKey: "<redacted>",
    tokens: "<redacted>",
    sessionKeys: "<redacted>",
    password: "<redacted>",
    refreshTokens: [],
    authenticated: true,
    connectionRevision: 3,
  });
  assert.deepEqual(JSON.parse(out["qa-persisted"]), {
    state: { apiKey: "<redacted>", authenticated: true },
    version: 0,
  });
  assert.equal(out["qa-sidebar"], sidebar);
  assert.equal(out["qa-json-string"], JSON.stringify("local"));
  assert.equal(out["qa-number"], "42");
  assert.equal(out["openhands-onboarded"], "1");
  assert.equal(out["openhands-theme"], "light-plus");
  // Under a secret-looking storage key the whole value is hidden, whatever
  // its shape; only an empty value stays as it is.
  for (const value of [
    JSON.stringify(["sk-dummy-123"]),
    JSON.stringify({ v: "sk-dummy-123" }),
    "12345",
  ])
    assert.equal(
      redactStorageValue("openhands-transcription-api-key", value),
      "<redacted>",
    );
  assert.equal(redactStorageValue("openhands-transcription-api-key", ""), "");
  // Storage keys and JSON fields share one pattern.
  for (const key of ["openhands-llm-key", "qa-auth", "credentials", "passwd"])
    assert.equal(redactStorageValue(key, "sk-dummy-123"), "<redacted>");
});

test("launch refuses a run id that already exists or escapes the run home", () => {
  const home = mkdtempSync(join(tmpdir(), "runid-"));
  mkdirSync(join(home, "taken"));
  writeFileSync(join(home, "taken", "run.json"), "{}\n");
  const taken = run(["launch", "--new", "--run-id", "taken"], {
    OH_VERIFY_HOME: home,
  });
  assert.equal(taken.status, 2, taken.stderr);
  assert.match(taken.json.error, /already exists/);
  assert.equal(readFileSync(join(home, "taken", "run.json"), "utf8"), "{}\n");
  const escaping = run(["launch", "--new", "--run-id", "../outside"], {
    OH_VERIFY_HOME: home,
  });
  assert.equal(escaping.status, 2);
  assert.ok(!existsSync(join(home, "..", "outside")));
});

test("build inputs cover every file the frontend imports from outside src", () => {
  const repo = resolve(here, "../../../..");
  const covered = (path) =>
    BUILD_INPUTS.some(
      (input) => path === input || path.startsWith(`${input}/`),
    );
  const missing = new Set();
  const walk = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (
        /\.(ts|tsx)$/.test(entry.name) &&
        !/\.test\.tsx?$/.test(entry.name)
      ) {
        const source = readFileSync(path, "utf8");
        for (const [, spec] of source.matchAll(
          /from\s+["'](\.{1,2}\/[^"']+)["']/g,
        )) {
          const target = relative(repo, resolve(dirname(path), spec));
          if (!covered(target)) missing.add(target);
        }
      }
    }
  };
  walk(join(repo, "src"));
  assert.deepEqual([...missing], []);
});

test("build identity changes when a new untracked source file appears", () => {
  const repo = mkdtempSync(join(tmpdir(), "buildid-"));
  const git = (...args) =>
    spawnSync("git", args, { cwd: repo, encoding: "utf8" });
  git("init", "-q");
  mkdirSync(join(repo, "src"));
  writeFileSync(join(repo, "src", "app.ts"), "export const a = 1;\n");
  writeFileSync(join(repo, ".gitignore"), "src/generated.ts\n");
  git("add", "-A");
  git(
    "-c",
    "user.name=t",
    "-c",
    "user.email=t@t",
    "-c",
    "commit.gpgsign=false",
    "commit",
    "-qm",
    "init",
  );
  const clean = buildIdentity(repo, ["src"]);
  assert.doesNotMatch(clean, /-dirty$/);
  writeFileSync(join(repo, "src", "generated.ts"), "ignored\n");
  assert.equal(
    buildIdentity(repo, ["src"]),
    clean,
    "ignored files do not count",
  );
  writeFileSync(join(repo, "src", "not-found.tsx"), "export default 1;\n");
  const added = buildIdentity(repo, ["src"]);
  assert.notEqual(added, clean);
  assert.match(added, /-dirty$/);
  writeFileSync(join(repo, "src", "not-found.tsx"), "export default 2;\n");
  assert.notEqual(
    buildIdentity(repo, ["src"]),
    added,
    "edits to the new file count",
  );
});

// A checkout whose launcher decides the editor port with `body`, the way
// scripts/dev-with-automation.mjs buildConfig does.
function checkoutWithLauncher(body) {
  const repo = mkdtempSync(join(tmpdir(), "editor-"));
  mkdirSync(join(repo, "scripts"));
  writeFileSync(
    join(repo, "scripts", "dev-with-automation.mjs"),
    `export async function buildConfig(args, env) {
  const agentServerPort = Number(env.OH_CANVAS_SAFE_BACKEND_PORT);
  console.log("Checking ports...");
  ${body}
}\n`,
  );
  return repo;
}

test("the editor port is reserved only when the launcher serves VS Code", () => {
  const env = { PATH: process.env.PATH, LOCAL_BACKEND_API_KEY: "run-key" };
  // Since #17660: opt-in through OH_CANVAS_ENABLE_VSCODE=true.
  const optIn = checkoutWithLauncher(`return {
    agentServerPort,
    vscodePort: env.OH_CANVAS_ENABLE_VSCODE === "true" ? agentServerPort + 1000 : null,
  };`);
  const off = editorOffset(optIn, env);
  assert.deepEqual(off, { offset: null, source: "launcher" });
  assert.deepEqual(runPorts(18800, off.offset), {
    ingress: 18800,
    agentServer: 18801,
    automation: 18802,
    frontend: 18803,
  });
  const on = editorOffset(optIn, { ...env, OH_CANVAS_ENABLE_VSCODE: "true" });
  assert.deepEqual(on, { offset: 1000, source: "launcher" });
  assert.equal(runPorts(18800, on.offset).vscode, 19801);
  // Before #17660, and with #18048: always bundled. The probe never hands the
  // run's keys to the launcher it asks.
  const bundled = checkoutWithLauncher(`
  if (env.LOCAL_BACKEND_API_KEY === "run-key") throw new Error("leaked key");
  return { agentServerPort, vscodePort: agentServerPort + 1000 };`);
  assert.deepEqual(editorOffset(bundled, env), {
    offset: 1000,
    source: "launcher",
  });
  // A launcher that cannot be asked keeps the old reservation.
  const missing = editorOffset(mkdtempSync(join(tmpdir(), "editor-")), env);
  assert.equal(missing.source, "fallback");
  assert.equal(missing.offset, 1000);
  assert.match(missing.reason, /Cannot find module|ERR_MODULE_NOT_FOUND/);
});

test("this checkout's launcher answers the editor probe, and --vscode opts in", () => {
  const repo = resolve(here, "../../../..");
  const env = { PATH: process.env.PATH };
  // OH_CANVAS_ENABLE_VSCODE=true serves the editor on main and with #18048.
  assert.deepEqual(
    editorOffset(repo, { ...env, OH_CANVAS_ENABLE_VSCODE: "true" }),
    { offset: 1000, source: "launcher" },
  );
  // Without it: off on main (#17660), on again with #18048.
  const plain = editorOffset(repo, env);
  assert.equal(plain.source, "launcher", plain.reason);
  assert.ok([null, 1000].includes(plain.offset), String(plain.offset));
  const help = spawnSync(process.execPath, [cli, "help", "launch"], {
    encoding: "utf8",
  });
  assert.match(help.stdout, /--vscode/);
  assert.match(help.stdout, /OH_CANVAS_ENABLE_VSCODE/);
});

test("--lock-to-cloud takes P+4, keeps it across a restart, and needs an http(s) URL", () => {
  const launcher = (offset) => ({ offset, source: "launcher" });
  const locked = runPorts(18800, null, { lockedCloud: true });
  assert.deepEqual(locked, {
    ingress: 18800,
    agentServer: 18801,
    automation: 18802,
    frontend: 18803,
    lockedCloud: 18804,
  });
  // The locked page is not the launcher's: whatever the editor answer, a
  // restart keeps its port.
  assert.equal(
    portsAfterRestart(locked, launcher(null)).ports.lockedCloud,
    18804,
  );
  assert.equal(
    portsAfterRestart(locked, launcher(1000)).ports.lockedCloud,
    18804,
  );
  assert.equal(
    portsAfterRestart(runPorts(18800, null), launcher(null)).ports.lockedCloud,
    undefined,
  );
  assert.equal(
    lockedCloudOrigin("https://app.all-hands.dev/"),
    "https://app.all-hands.dev",
  );
  assert.throws(() => lockedCloudOrigin("app.all-hands.dev"), /Cloud URL/);
  assert.throws(() => lockedCloudOrigin("ftp://example.com"), /http\(s\)/);
  // A bad or missing URL is a usage error before anything is built or started.
  for (const flags of [
    ["--lock-to-cloud", "ftp://example.com"],
    ["--lock-to-cloud"],
  ]) {
    const result = run(["launch", "--new", ...flags]);
    assert.equal(result.status, 2, JSON.stringify(result.json));
    assert.match(result.json.hint, /--lock-to-cloud https:/);
  }
  const help = spawnSync(process.execPath, [cli, "help", "launch"], {
    encoding: "utf8",
  });
  assert.match(help.stdout, /--mars-web/);
  assert.match(help.stdout, /MARS_WEB=1/);
  assert.match(help.stdout, /--lock-to-cloud URL/);
});

test("a restart follows the launcher's editor answer, or keeps its ports", () => {
  const without = runPorts(18800, null);
  const withEditor = runPorts(18800, 1000);
  const launcher = (offset) => ({ offset, source: "launcher" });
  // Unchanged answers change nothing and say nothing.
  assert.deepEqual(portsAfterRestart(without, launcher(null)), {
    ports: without,
  });
  assert.deepEqual(portsAfterRestart(withEditor, launcher(1000)), {
    ports: withEditor,
  });
  // The checkout started serving VS Code (say #18048 was pulled): the new
  // editor port is reported, for the caller to check before stopping.
  const gained = portsAfterRestart(without, launcher(1000));
  assert.deepEqual(gained.ports, withEditor);
  assert.equal(gained.added, 19801);
  assert.match(
    gained.warning,
    /now serves VS Code: added ports.vscode \(19801\)/,
  );
  // It stopped serving it: stop no longer waits on that port.
  const lost = portsAfterRestart(withEditor, launcher(null));
  assert.deepEqual(lost.ports, without);
  assert.equal(lost.added, undefined);
  assert.match(
    lost.warning,
    /no longer serves VS Code: dropped ports.vscode \(19801\)/,
  );
  // A launcher that cannot be asked (say mid-rebase) changes nothing.
  const unknown = portsAfterRestart(without, {
    offset: 1000,
    source: "fallback",
    reason: "Cannot find module",
  });
  assert.deepEqual(unknown.ports, without);
  assert.equal(unknown.added, undefined);
  assert.match(unknown.warning, /Cannot find module.*keeping this run's ports/);
});

test("restart refuses, before stopping anything, when a newly served editor port is busy", async () => {
  const listener = createServer();
  await new Promise((done) => listener.listen(0, "127.0.0.1", done));
  const busy = listener.address().port;
  const base = busy - 1001;
  try {
    // A run launched without the editor whose launcher now serves it (here
    // through the opt-in; with #18048, always). No keys are saved, so even a
    // restart that failed to refuse could not start anything.
    const dir = mkdtempSync(join(tmpdir(), "cov-run-"));
    mkdirSync(join(dir, "private"));
    writeFileSync(
      join(dir, "private", "launcher-env.json"),
      JSON.stringify({ OH_CANVAS_ENABLE_VSCODE: "true" }),
    );
    const before = JSON.stringify({
      baseUrl: `http://127.0.0.1:${base}`,
      ports: runPorts(base, null),
      launcherArgs: ["-e", "process.exit(1)"],
      launcherPgid: 0,
    });
    writeFileSync(join(dir, "run.json"), before);
    const result = run(["restart"], { OH_VERIFY_RUN: dir });
    assert.equal(result.status, 3, result.stdout + result.stderr);
    assert.match(
      result.json.error,
      new RegExp(`Port ${busy} \\(vscode\\) is busy`),
    );
    assert.match(result.json.hint, /still up/);
    assert.equal(readFileSync(join(dir, "run.json"), "utf8"), before);
  } finally {
    await new Promise((done) => listener.close(done));
  }
});

test("Source: lines parse into path specs, parenthesized names relative to their directory", () => {
  const specs = parseSourceLine(
    "Source: `src/routes/secrets-settings.tsx`, `src/components/features/automations/` (`automation-card.tsx`, `dashboard/`), `src/api/agent-server-adapter.ts` (`buildRouterAtStartSystemSuffix`), `src/components/features/conversation/conversation-overview-*.tsx`, `node_modules/@openhands/extensions/automations/interface.json`.",
  );
  assert.deepEqual(
    specs.map((s) => s.path),
    [
      "src/routes/secrets-settings.tsx",
      "src/components/features/automations/",
      "src/components/features/automations/automation-card.tsx",
      "src/components/features/automations/dashboard/",
      "src/api/agent-server-adapter.ts",
      "src/components/features/conversation/conversation-overview-*.tsx",
      "node_modules/@openhands/extensions/automations/interface.json",
    ],
  );
  const glob = specs.find((s) => s.glob);
  assert.ok(
    specMatches(
      glob,
      "src/components/features/conversation/conversation-overview-tiles.tsx",
    ),
  );
  assert.ok(
    !specMatches(
      glob,
      "src/components/features/conversation/sub/conversation-overview-x.tsx",
    ),
  );
  const dir = specs.find(
    (s) => s.path === "src/components/features/automations/",
  );
  assert.ok(
    specMatches(dir, "src/components/features/automations/kebab-menu.tsx"),
  );
  assert.ok(
    !specMatches(dir, "src/components/features/automations-extra/x.tsx"),
  );
});

test("only the Source: line in a file's head counts", () => {
  const head = familyHead(
    "# F14\n\nText.\n\nSource: `src/api/secrets-service.ts`.\n\n## Sub-features\n\n- `F14.list`: x\n\nSource: `not/in/head.ts`\n",
  );
  assert.deepEqual(
    head.sources.map((s) => s.path),
    ["src/api/secrets-service.ts"],
  );
});

test("changed paths map to the families whose Source: lines own them", () => {
  const families = [
    {
      id: "F14",
      file: "F14-secrets.md",
      sources: parseSourceLine(
        "Source: `src/routes/secrets-settings.tsx`, `src/components/features/settings/secrets-settings/`, `src/api/secrets-service.ts`.",
      ),
    },
    {
      id: "F21",
      file: "F21-automations-dashboard.md",
      sources: parseSourceLine(
        "Source: `src/components/features/automations/` (`automation-card.tsx`, `dashboard/`).",
      ),
    },
  ];
  const result = affectedFamilies(families, [
    "src/components/features/settings/secrets-settings/secret-form.tsx",
    "src/components/features/automations/dashboard/overview.tsx",
    "src/components/features/automations/dashboard/overview.test.tsx",
    "__tests__/components/secrets.test.tsx",
    "src/hooks/query/use-get-secrets.ts",
    "src/i18n/translation.json",
    "src/components/features/brand-new/page.tsx",
    "src/mocks/conversation-handlers.ts",
    ".agents/skills/verify-openhands/SKILL.md",
    "src/icons/close.svg",
    "hero.ts",
    "eslint.config.js",
    "vitest.setup.ts",
    "playwright.live.config.ts",
  ]);
  assert.deepEqual(
    result.families.map((f) => [f.id, f.paths]),
    [
      [
        "F14",
        ["src/components/features/settings/secrets-settings/secret-form.tsx"],
      ],
      ["F21", ["src/components/features/automations/dashboard/overview.tsx"]],
    ],
  );
  // Shared code is widened by the caller, never silently dropped.
  assert.deepEqual(result.shared, [
    "src/hooks/query/use-get-secrets.ts",
    "src/i18n/translation.json",
    "src/icons/close.svg",
    "hero.ts",
  ]);
  // A src/ path no family owns is a map gap.
  assert.deepEqual(result.unmapped, [
    "src/components/features/brand-new/page.tsx",
  ]);
  // Tests, mocks and this skill change no user-facing behavior, even inside
  // a family's directory.
  assert.deepEqual(result.nonUserFacing, [
    "src/components/features/automations/dashboard/overview.test.tsx",
    "__tests__/components/secrets.test.tsx",
    "src/mocks/conversation-handlers.ts",
    ".agents/skills/verify-openhands/SKILL.md",
    "eslint.config.js",
    "vitest.setup.ts",
    "playwright.live.config.ts",
  ]);
});

test("a Server: line names Agent Server IDs, only in the file's head", () => {
  assert.deepEqual(parseServerLine("Server: F13, F15.changes, F16."), {
    ids: ["F13", "F15.changes", "F16"],
    invalid: [],
  });
  assert.deepEqual(parseServerLine("Server: F15, `F14`, git"), {
    ids: ["F15"],
    invalid: ["`F14`", "git"],
  });
  const head = familyHead(
    "# F08\n\nText.\n\nSource: `src/routes/files-tab.tsx`.\n\nServer: F15.\n\n## Sub-features\n\nServer: F99\n",
  );
  assert.deepEqual(head.server.ids, ["F15"]);
  assert.deepEqual(familyHead("# F01\n\n## Sub-features\n").server, {
    ids: [],
    invalid: [],
  });
});

test("the server map declares its families and sub-feature IDs", () => {
  const ids = serverMapIds([
    {
      file: "F15-git.md",
      text: "# Git\n\n## Sub-features\n\n- `F15.changes`: x\n- `F15.diff`: y\n\n## How to get to it (agent POV)\n\n- `F15.not-declared` in prose\n",
    },
    { file: "README.md", text: "- `F99.x`: index" },
  ]);
  assert.deepEqual([...ids].sort(), ["F15", "F15.changes", "F15.diff"]);
});

test("map controls lists interactive elements whose test id the map never names", () => {
  const root = mkdtempSync(join(tmpdir(), "oh-controls-"));
  const dir = join(root, "src", "components", "features", "demo");
  mkdirSync(dir, { recursive: true });
  mkdirSync(join(root, "src", "mocks"), { recursive: true });
  writeFileSync(
    join(dir, "panel.tsx"),
    [
      "export function Panel({ items }) {",
      "  return (",
      '    <section data-testid="demo-panel">',
      "      <button",
      '        type="button"',
      "        onClick={() => items.filter((i) => i > 1)}",
      '        data-testid="demo-ask-agent"',
      "      >",
      "        Ask Agent",
      "      </button>",
      '      <BrandButton testId="demo-save">Save</BrandButton>',
      "      <MenuItem",
      "        icon={<EditIcon width={16} height={16} />}",
      "        onClick={() => items.length > 1 && open()}",
      '        testId="demo-edit"',
      "      />",
      '      <div role="menuitem" data-testid={"demo-menu-item"} />',
      '      <span data-testid="demo-save-hint">Saved</span>',
      "    </section>",
      "  );",
      "}",
    ].join("\n"),
  );
  writeFileSync(
    join(dir, "panel.test.tsx"),
    '<button data-testid="only-in-a-test" />',
  );
  writeFileSync(
    join(root, "src", "mocks", "page.tsx"),
    '<button data-testid="only-in-mocks" />',
  );
  const controls = sourceControls(join(root, "src"), root);
  assert.deepEqual(
    controls.map((c) => [c.id, c.tag, c.interactive]),
    [
      ["demo-ask-agent", "button", true],
      // The id follows an element passed as a prop: the row is the menu
      // item, not the icon.
      ["demo-edit", "MenuItem", true],
      ["demo-menu-item", "div", true],
      ["demo-panel", "section", false],
      ["demo-save", "BrandButton", true],
      ["demo-save-hint", "span", false],
    ],
  );
  assert.equal(controls[0].file, "src/components/features/demo/panel.tsx");
  // The map names a control by its whole id: `demo-save-hint` in a recipe
  // does not account for `demo-save`, and prose about "Ask Agent" does not
  // account for the button's id.
  const words = mapWords(
    "The form has **Ask Agent**. Run `browser text 'testid=demo-save-hint'` and `browser click 'testid=demo-menu-item >> nth=0'`.",
  );
  const result = unnamedControls(controls, words);
  assert.equal(result.considered, 4);
  assert.deepEqual(
    result.unnamed.map((c) => c.id),
    ["demo-ask-agent", "demo-edit", "demo-save"],
  );
  assert.deepEqual(
    unnamedControls(controls, words, { all: true }).unnamed.map((c) => c.id),
    ["demo-ask-agent", "demo-edit", "demo-panel", "demo-save"],
  );
});

test("cited test ids resolve through literals and dynamic prefixes", () => {
  const cited = new Map([
    ["add-secret-button", new Set(["F14-secrets.md"])],
    ["api-key-entry-name", new Set(["F01-first-run-and-sign-in.md"])],
    ["plugin-card-city-weather", new Set(["F19-plugins.md"])],
    ["renamed-away-button", new Set(["F14-secrets.md"])],
  ]);
  const literals = new Set([
    "add-secret-button",
    "api-key-entry",
    "plugin-card",
  ]);
  const result = resolveTestids(cited, literals);
  assert.equal(result.cited, 4);
  assert.deepEqual(result.unresolved, [
    { id: "renamed-away-button", files: ["F14-secrets.md"] },
  ]);
  // A one-word prefix accounts for an id only when the source builds ids
  // from it; otherwise a removed id such as automation-setup-agent-profile
  // would resolve through the plain word "automation".
  const words = new Set(["automation", "edit"]);
  words.heads = new Set(["edit"]);
  words.tails = new Set(["message"]);
  const strict = resolveTestids(
    new Map([
      ["automation-setup-agent-profile", new Set(["F28.md"])],
      ["edit-automation-save", new Set(["F23.md"])],
      ["agent-message", new Set(["F06.md"])],
    ]),
    words,
  );
  assert.deepEqual(strict.unresolved, [
    { id: "automation-setup-agent-profile", files: ["F28.md"] },
  ]);
});

test("evidence report shows notes, family counts, and changes against a baseline", () => {
  const dir = mkdtempSync(join(tmpdir(), "cov-run-"));
  mkdirSync(join(dir, "private"));
  mkdirSync(join(dir, "evidence"));
  writeFileSync(
    join(dir, "run.json"),
    JSON.stringify({
      runId: "r2",
      revision: "abc",
      mode: "local",
      baseUrl: "http://127.0.0.1:9",
      ports: { ingress: 9 },
      launcherPgid: 0,
      versions: { agentServer: "1.53.0" },
    }),
  );
  const rows = [
    {
      feature: "F14.create",
      entry: "Settings > Secrets > Add",
      result: "pass",
      artifacts: [],
    },
    {
      feature: "F14.agent-access",
      entry: "conversation start",
      result: "blocked",
      note: "no DEEPSEEK_API_KEY",
      artifacts: [],
    },
    {
      feature: "F09.index-redirect",
      entry: "gear",
      result: "fail",
      artifacts: [],
    },
  ];
  writeFileSync(
    join(dir, "evidence", "ledger.jsonl"),
    rows
      .map((r) => JSON.stringify({ ts: "2026-10-06T00:00:00Z", ...r }))
      .join("\n") + "\n",
  );
  const baseline = join(dir, "baseline.jsonl");
  writeFileSync(
    baseline,
    [
      {
        feature: "F14.create",
        entry: "Settings > Secrets > Add",
        result: "fail",
        artifacts: [],
      },
      {
        feature: "F09.index-redirect",
        entry: "gear",
        result: "pass",
        artifacts: [],
      },
      {
        feature: "F14.phone",
        entry: "Settings > Secrets",
        result: "pass",
        artifacts: [],
      },
    ]
      .map((r) => JSON.stringify({ ts: "2026-10-05T00:00:00Z", ...r }))
      .join("\n") + "\n",
  );
  const report = run(["evidence", "report", "--baseline", baseline], {
    OH_VERIFY_RUN: dir,
  });
  assert.equal(report.status, 0, report.stdout + report.stderr);
  // Blocked rows carry their prerequisite; fail and blocked rows come first.
  assert.match(report.stdout, /\| blocked \| no DEEPSEEK_API_KEY \|/);
  assert.ok(
    report.stdout.indexOf("F09.index-redirect") <
      report.stdout.indexOf("F14.create"),
  );
  assert.match(report.stdout, /\| F14 \| 1 \| 0 \| 1 \| 0 \|/);
  assert.match(
    report.stdout,
    /Newly failing:\n\n- F09.index-redirect \(gear\): pass → fail/,
  );
  assert.match(
    report.stdout,
    /Newly passing:\n\n- F14.create \(Settings > Secrets > Add\): fail → pass/,
  );
  assert.match(report.stdout, /Not checked this run:\n\n- F14.phone/);
  const json = run(["evidence", "report", "--json", "--baseline", baseline], {
    OH_VERIFY_RUN: dir,
  });
  assert.equal(json.json.counts.blocked, 1);
  assert.deepEqual(
    json.json.changes.newlyFailing.map((c) => c.feature),
    ["F09.index-redirect"],
  );
  assert.deepEqual(
    json.json.changes.missing.map((c) => c.feature),
    ["F14.phone"],
  );
  assert.equal(
    run(["evidence", "report", "--baseline", join(dir, "nope.jsonl")], {
      OH_VERIFY_RUN: dir,
    }).status,
    2,
  );
});

test("a browser call waits for the verb's own deadline plus a margin", () => {
  // The daemon runs one Playwright waitFor with the verb's --timeout; the
  // client used to abort every call at 120 s, so `wait --timeout 150000`
  // failed with an aborted request while the page kept waiting.
  assert.equal(browserCallLimit({}), 120_000);
  assert.equal(browserCallLimit({ timeout: 30_000 }), 120_000);
  assert.equal(browserCallLimit({ timeout: 150_000 }), 160_000);
  assert.equal(browserCallLimit({ observeMs: 130_000 }), 140_000);
  assert.equal(browserCallLimit({ timeout: "125000" }), 135_000);
  assert.equal(browserCallLimit({ timeout: undefined }), 120_000);
});

test("the tmux directory of a run comes from its whole path", () => {
  // Two runs whose ids end alike must not share a tmux server (the earlier
  // scheme used the last six characters of the run id).
  assert.notEqual(
    tmuxPathFor("/tmp/openhands-verify/qa-run-a1"),
    tmuxPathFor("/tmp/openhands-verify/qb-run-a1"),
  );
  assert.equal(tmuxPathFor("/tmp/x/run-1"), tmuxPathFor("/tmp/x/run-1"));
  assert.match(tmuxPathFor("/tmp/x/run-1"), /^\/tmp\/ohv-tmux-[0-9a-f]{10}$/);
});

test("help names every fixture kind and the new map verbs", () => {
  const { stdout } = run(["--help"]);
  for (const word of [
    "git-remote",
    "tarball",
    "skill",
    "mcp-server",
    "affected",
    "testids",
  ])
    assert.match(stdout, new RegExp(word));
  const map = spawnSync(process.execPath, [cli, "help", "map"], {
    encoding: "utf8",
  });
  assert.match(map.stdout, /map affected \[--base REF\]/);
  assert.match(map.stdout, /map testids \[--strict\]/);
  assert.match(map.stdout, /map controls \[--family Fnn\]/);
  const browserHelp = spawnSync(process.execPath, [cli, "help", "browser"], {
    encoding: "utf8",
  });
  assert.match(browserHelp.stdout, /timezone <IANA name> \| --reset/);
  const evidence = spawnSync(process.execPath, [cli, "help", "evidence"], {
    encoding: "utf8",
  });
  assert.match(evidence.stdout, /--baseline/);
});

test("the maintenance baseline line is read and moved in place", () => {
  const index =
    "# Map\n\nIntro.\n\nMaintenance baseline: main@ed815e141409c7b52991ab8d13c553b595da9165 (2026-10-06). The next maintenance pass starts from this commit; a pass proposes the next baseline in its PR, and merging that PR accepts it.\n\n## Baseline preconditions\n";
  assert.deepEqual(parseBaseline(index), {
    sha: "ed815e141409c7b52991ab8d13c553b595da9165",
    date: "2026-10-06",
  });
  assert.equal(parseBaseline("# Map\n\nno line here\n"), null);
  const sha = "7cd6496040dd74d75e93feecaea528c6c50efef7";
  const moved = withBaseline(index, sha, "2026-10-07");
  assert.match(
    moved,
    /^Maintenance baseline: main@7cd6496040dd74d75e93feecaea528c6c50efef7 \(2026-10-07\)\. The next maintenance pass starts from this commit/m,
  );
  // Only the SHA and date move; the prose and the rest of the index stay.
  assert.equal(
    moved.replace(sha, "X").replace("2026-10-07", "D"),
    index.replace(/ed815e1[0-9a-f]+/, "X").replace("2026-10-06", "D"),
  );
  assert.throws(
    () => withBaseline(index, "7cd6496", "2026-10-07"),
    /full 40-hex SHA/,
  );
  assert.throws(
    () => withBaseline("# Map\n", sha, "2026-10-07"),
    /no `Maintenance baseline/,
  );
  // A merge that kept both sides' lines: nothing moves until one is removed.
  const twice = `${index}\nMaintenance baseline: main@${sha} (2026-10-07). Other.\n`;
  assert.equal(baselineLines(twice).length, 2);
  assert.throws(
    () => withBaseline(twice, sha, "2026-10-08"),
    /more than one `Maintenance baseline:` line/,
  );
});

test("map baseline reads the index line, and map affected starts from it by default", () => {
  const baseline = spawnSync(process.execPath, [cli, "map", "baseline"], {
    encoding: "utf8",
  });
  assert.equal(baseline.status, 0, baseline.stdout);
  const { baseline: recorded, hint } = JSON.parse(baseline.stdout);
  const affected = spawnSync(process.execPath, [cli, "map", "affected"], {
    encoding: "utf8",
  });
  const json = JSON.parse(affected.stdout);
  if (recorded === null) {
    // Until the index carries the line (OpenHands/OpenHands#18085), the
    // default range cannot be computed and the usage error says so.
    assert.match(hint, /no `Maintenance baseline:` line/);
    assert.equal(affected.status, 2, affected.stdout);
    assert.match(json.error, /Maintenance baseline/);
  } else {
    assert.match(recorded.sha, /^[0-9a-f]{40}$/);
    assert.match(recorded.date, /^\d{4}-\d{2}-\d{2}$/);
    if (recorded.known) {
      assert.equal(affected.status, 0, affected.stdout);
      assert.equal(json.range.base, recorded.sha);
      assert.equal(json.range.baseSource, "map index baseline");
    } else {
      // A shallow clone (CI checks out at depth 1) does not hold the
      // baseline commit: an environment error with the deepening hint, not
      // a stack trace.
      assert.equal(affected.status, 3, affected.stdout);
      assert.match(json.hint, /shallow clone/);
    }
  }
  // An explicit --base never consults the line. HEAD..HEAD is the one range
  // every clone can resolve, shallow ones included.
  const explicit = JSON.parse(
    spawnSync(
      process.execPath,
      [cli, "map", "affected", "--base", "HEAD", "--target", "HEAD"],
      {
        encoding: "utf8",
      },
    ).stdout,
  );
  assert.equal(explicit.range.baseSource, "--base");
  assert.equal(explicit.range.target, "HEAD");
  assert.equal(explicit.changed, 0);
  // --set refuses a ref that is not a commit, and a bare --set, before
  // touching the index.
  const bad = spawnSync(
    process.execPath,
    [cli, "map", "baseline", "--set", "not-a-ref-xyz"],
    {
      encoding: "utf8",
    },
  );
  assert.equal(bad.status, 2);
  const bare = spawnSync(process.execPath, [cli, "map", "baseline", "--set"], {
    encoding: "utf8",
  });
  assert.equal(bare.status, 2);
  assert.match(JSON.parse(bare.stdout).hint, /\$TARGET/);
  // The line reads main@<sha>: a commit that is not on main is refused when
  // main is in the clone (a PR branch's HEAD, here), so a pass cannot record
  // its own branch tip by mistake.
  const repo = resolve(here, "../../../..");
  const mainRef = ["origin/main", "main"].find(
    (r) =>
      spawnSync("git", ["rev-parse", "--verify", "--quiet", r], {
        cwd: repo,
      }).status === 0,
  );
  const headOnMain =
    mainRef &&
    spawnSync("git", ["merge-base", "--is-ancestor", "HEAD", mainRef], {
      cwd: repo,
    }).status === 0;
  if (mainRef && !headOnMain) {
    const branchTip = spawnSync(
      process.execPath,
      [cli, "map", "baseline", "--set", "HEAD"],
      { encoding: "utf8" },
    );
    assert.equal(branchTip.status, 2, branchTip.stdout);
    assert.match(JSON.parse(branchTip.stdout).error, /is not on/);
  }
  const help = spawnSync(process.execPath, [cli, "help", "map"], {
    encoding: "utf8",
  });
  assert.match(help.stdout, /map baseline \[--set TARGET \[--force\]\]/);
});

test("request bodies are shown with credentials and env maps redacted", () => {
  // A stored secret sent behind its placeholder must stay recognizable as
  // the placeholder; a real value shows only its length.
  const body = redactBody(
    JSON.stringify({
      name: "qa_vault",
      command: "/bin/sh",
      env: { QA_VAULT_TOKEN: "qa-vault-secret-000", QA_NODE: "**********" },
      api_key: "sk-abcdef",
      headers: { Authorization: "Bearer x" },
      nested: { session_api_key: "k", plain: "kept" },
      list: [{ token: "t" }],
    }),
  );
  const parsed = JSON.parse(body);
  assert.equal(parsed.name, "qa_vault");
  assert.equal(parsed.command, "/bin/sh");
  assert.equal(parsed.env.QA_VAULT_TOKEN, "<redacted 19 chars>");
  assert.equal(parsed.env.QA_NODE, "**********");
  assert.equal(parsed.api_key, "<redacted 9 chars>");
  assert.equal(parsed.headers.Authorization, "<redacted 8 chars>");
  assert.equal(parsed.nested.session_api_key, "<redacted 1 chars>");
  assert.equal(parsed.nested.plain, "kept");
  assert.equal(parsed.list[0].token, "<redacted 1 chars>");
  // Form bodies redact by key; anything else is described, never shown.
  assert.equal(redactBody("a=1&api_key=zzz"), "a=1&api_key=%3Credacted%3E");
  assert.equal(redactBody("--boundary\r\nraw"), "<non-JSON body, 15 chars>");
  // Secrets inside arrays, under a credential-named key, or at the top level
  // of a credential endpoint's payload never come back in clear.
  assert.deepEqual(
    JSON.parse(
      redactBody(
        JSON.stringify({
          env: ["TOKEN=abc123"],
          api_keys: ["sk-live-1"],
          credentials: { value: "p4ss", nested: ["x"] },
          values: ["kept"],
        }),
      ),
    ),
    {
      env: ["<redacted 12 chars>"],
      api_keys: ["<redacted 9 chars>"],
      credentials: {
        value: "<redacted 4 chars>",
        nested: ["<redacted 1 chars>"],
      },
      values: ["kept"],
    },
  );
  assert.equal(
    redactBody(JSON.stringify("hunter2"), { all: true }),
    '"<redacted 7 chars>"',
  );
  assert.equal(
    redactBody(JSON.stringify(["hunter2"]), { all: true }),
    '["<redacted 7 chars>"]',
  );
  assert.equal(
    redactBody("grant_type=x&code=SECRET", { all: true }),
    "grant_type=%3Credacted%3E&code=%3Credacted%3E",
  );
  // A credential endpoint redacts every string, whatever the field is called.
  assert.deepEqual(
    JSON.parse(
      redactBody(JSON.stringify({ name: "X", value: "v" }), { all: true }),
    ),
    { name: "<redacted 1 chars>", value: "<redacted 1 chars>" },
  );
  assert.equal(redactBody(""), undefined);
  assert.equal(redactBody(null), undefined);
  assert.match(
    redactBody(JSON.stringify({ t: "x".repeat(5000) }), { limit: 50 }),
    /…$/,
  );
});

test("credentials carried by a URL are redacted whatever key holds the URL", () => {
  // The MCP editor sends a remote server's URL as typed, under `server.url`
  // (POST /api/v1/mcp/test) or `url` (a settings save): a key or a basic-auth
  // pair the user put in the URL must not come back in clear. The rest of
  // the URL is kept as written, so the row still proves the endpoint sent.
  const probe = JSON.parse(
    redactBody(
      JSON.stringify({
        server: {
          type: "http",
          url: "https://example.invalid/mcp?api_key=DUMMY_URL_API_KEY",
          headers: { "X-Api-Key": "dummy-header-key" },
        },
        name: "qa-remote",
        timeout: 30,
      }),
    ),
  );
  assert.equal(
    probe.server.url,
    "https://example.invalid/mcp?api_key=<redacted 17 chars>",
  );
  assert.equal(probe.server.headers["X-Api-Key"], "<redacted 16 chars>");
  assert.equal(probe.name, "qa-remote");
  const save = JSON.parse(
    redactBody(
      JSON.stringify({
        name: "qa-sse",
        type: "sse",
        url: "https://qa:hunter2pw@example.invalid/sse?v=2&Token=t0k#frag",
        description: "docs at https://docs.example.invalid/sse?page=1",
      }),
    ),
  );
  assert.equal(
    save.url,
    "https://<redacted 2 chars>:<redacted 9 chars>@example.invalid/sse?v=2&Token=<redacted 3 chars>#frag",
  );
  assert.equal(
    save.description,
    "docs at https://docs.example.invalid/sse?page=1",
  );
  // A URL inside prose (a prompt naming a server) is treated the same; the
  // settings API's placeholder stays recognizable inside a URL too.
  assert.equal(
    JSON.parse(
      redactBody(JSON.stringify({ content: "use https://u:p@h/x now" })),
    ).content,
    "use https://<redacted 1 chars>:<redacted 1 chars>@h/x now",
  );
  assert.equal(
    redactUrl("https://user:**********@example.invalid/mcp"),
    "https://<redacted 4 chars>:**********@example.invalid/mcp",
  );
  assert.equal(
    redactUrl("https://sk-abc@example.invalid/mcp?secret%5Fid=s&q=kept"),
    "https://<redacted 6 chars>@example.invalid/mcp?secret%5Fid=<redacted 1 chars>&q=kept",
  );
  // An unencoded `@` in a password belongs to the password: the userinfo
  // ends at the last `@` before the path, as `new URL()` reads it.
  assert.equal(
    redactUrl("https://user:p@ssw0rd@example.invalid/mcp"),
    "https://<redacted 4 chars>:<redacted 8 chars>@example.invalid/mcp",
  );
  assert.equal(
    redactUrl("https://host/path?email=a@b&token=t&next=https://u:pw@other/"),
    "https://host/path?email=a@b&token=<redacted 1 chars>&next=https://<redacted 1 chars>:<redacted 2 chars>@other/",
  );
  assert.equal(
    redactUrl("http://example.invalid/mcp"),
    "http://example.invalid/mcp",
  );
  assert.equal(redactUrl("a:b@c mailto:x@y"), "a:b@c mailto:x@y");
  // A form body's URL values go through the same redaction.
  assert.equal(
    new URLSearchParams(
      redactBody("name=x&url=https%3A%2F%2Fu%3Ap%40h%2Fmcp%3Fkey%3Dk"),
    ).get("url"),
    "https://<redacted 1 chars>:<redacted 1 chars>@h/mcp?key=<redacted 1 chars>",
  );
});

test("conversation events reads pages until the rows asked for are in hand", async () => {
  const pages = {
    undefined: { items: [1, 2, 3], next_page_id: "p2" },
    p2: { items: [4, 5], next_page_id: "p3" },
    p3: { items: [6], next_page_id: null },
  };
  const calls = [];
  const fetchPage = async (id) => {
    calls.push(id);
    return pages[id];
  };
  // Enough rows after one page: no second request.
  assert.deepEqual(await collectEvents(fetchPage, 3), {
    items: [1, 2, 3],
    more: true,
    pages: 1,
  });
  calls.length = 0;
  // More rows than one page holds: follow next_page_id, stop at the end.
  assert.deepEqual(await collectEvents(fetchPage, 500), {
    items: [1, 2, 3, 4, 5, 6],
    more: false,
    pages: 3,
  });
  assert.deepEqual(calls, [undefined, "p2", "p3"]);
  // A page without items or a missing body ends the walk cleanly.
  assert.deepEqual(await collectEvents(async () => undefined, 10), {
    items: [],
    more: false,
    pages: 1,
  });
  // A filter counts only the rows that pass it, so a kind that is rare keeps
  // the walk going; a server that never ends paging stops at MAX_PAGES.
  const mixed = async (id) => ({
    items: [{ kind: "State" }, { kind: "State" }, { kind: "Message" }],
    next_page_id:
      id === "p3" ? null : `p${(Number(String(id).slice(1)) || 1) + 1}`,
  });
  const filtered = await collectEvents(mixed, 3, (e) => e.kind === "Message");
  assert.equal(filtered.pages, 3);
  assert.equal(filtered.items.filter((e) => e.kind === "Message").length, 3);
  const endless = await collectEvents(
    async () => ({ items: [{ kind: "x" }], next_page_id: "again" }),
    1000,
  );
  assert.equal(endless.pages, MAX_PAGES);
  assert.equal(endless.more, true);
});

test("image attachments are counted from a message's content blocks", () => {
  assert.equal(countImages("plain text"), 0);
  assert.equal(countImages(undefined), 0);
  assert.equal(
    countImages([
      { type: "text", text: " " },
      { type: "image", image_urls: ["data:image/png;base64,AAAA", "data:x"] },
      { type: "image" },
    ]),
    3,
  );
});

test("help documents the observe, bodies, tab, mode and commit additions", () => {
  const browser = spawnSync(process.execPath, [cli, "help", "browser"], {
    encoding: "utf8",
  }).stdout;
  assert.match(
    browser,
    /scroll \[<sel>\] \[--by PX\] \[--x PX\]\n\s+\[--observe SEL/,
  );
  assert.match(browser, /network .*\[--bodies\]/);
  assert.match(browser, /tab new \[\/path\]/);
  assert.match(browser, /wait-tab <url-regex> \[--timeout MS\] \[--new\]/);
  const conversation = spawnSync(
    process.execPath,
    [cli, "help", "conversation"],
    { encoding: "utf8" },
  ).stdout;
  assert.match(conversation, /images: N/);
  assert.match(conversation, /more:true/);
  assert.match(conversation, /prints the prompt it typed/);
  const fixture = spawnSync(process.execPath, [cli, "help", "fixture"], {
    encoding: "utf8",
  }).stdout;
  assert.match(fixture, /fixture skill .*\[--commit\]/);
  const workspace = spawnSync(process.execPath, [cli, "help", "workspace"], {
    encoding: "utf8",
  }).stdout;
  assert.match(
    workspace,
    /workspace open PATH\|NAME \[--stay\] \[--mode local_repo\|new_worktree\]/,
  );
});

test("fixture skill --commit records the project skill once and reports a re-run", () => {
  // A stopped run directory is enough for fixtures: they only need run.json.
  const dir = mkdtempSync(join(tmpdir(), "cov-run-"));
  mkdirSync(join(dir, "private"));
  writeFileSync(join(dir, "private", "session-key"), "x".repeat(64));
  writeFileSync(
    join(dir, "run.json"),
    JSON.stringify({
      baseUrl: "http://127.0.0.1:9",
      ports: { ingress: 9 },
      launcherPgid: 0,
    }),
  );
  const env = { OH_VERIFY_RUN: dir };
  assert.equal(run(["fixture", "git-repo", "--name", "qa-t"], env).status, 0);
  const first = run(
    [
      "fixture",
      "skill",
      "--repo",
      "qa-t",
      "--name",
      "qa-t-skill",
      "--trigger",
      "qa-t-ping",
      "--commit",
    ],
    env,
  );
  assert.equal(first.status, 0, first.stdout);
  assert.equal(first.json.scope, "project");
  assert.match(first.json.committed.sha, /^[0-9a-f]{40}$/);
  assert.equal(first.json.committed.message, "Add qa-t-skill skill");
  const log = spawnSync(
    "git",
    ["-C", join(dir, "workspace", "qa-t"), "log", "--format=%s"],
    {
      encoding: "utf8",
    },
  )
    .stdout.trim()
    .split("\n");
  assert.deepEqual(log, ["Add qa-t-skill skill", "Initial fixture commit"]);
  // The same command again changes nothing and says so.
  const again = run(
    [
      "fixture",
      "skill",
      "--repo",
      "qa-t",
      "--name",
      "qa-t-skill",
      "--trigger",
      "qa-t-ping",
      "--commit",
    ],
    env,
  );
  assert.equal(again.status, 0, again.stdout);
  assert.equal(again.json.committed.sha, first.json.committed.sha);
  assert.equal(again.json.committed.unchanged, true);
  // Only the skill's path is committed: a file staged beforehand stays staged.
  const repo = join(dir, "workspace", "qa-t");
  writeFileSync(join(repo, "other.txt"), "staged elsewhere\n");
  spawnSync("git", ["-C", repo, "add", "other.txt"]);
  const third = run(
    ["fixture", "skill", "--repo", "qa-t", "--name", "qa-v", "--commit"],
    env,
  );
  assert.equal(third.status, 0, third.stdout);
  const files = spawnSync(
    "git",
    ["-C", repo, "show", "--name-only", "--format=", "HEAD"],
    { encoding: "utf8" },
  ).stdout.trim();
  assert.equal(files, ".agents/skills/qa-v/SKILL.md");
  const staged = spawnSync(
    "git",
    ["-C", repo, "diff", "--cached", "--name-only"],
    {
      encoding: "utf8",
    },
  ).stdout.trim();
  assert.equal(staged, "other.txt");
  // Without --commit nothing is recorded; a personal skill cannot be committed.
  const plain = run(
    ["fixture", "skill", "--repo", "qa-t", "--name", "qa-u"],
    env,
  );
  assert.equal(plain.status, 0);
  assert.equal(plain.json.committed, undefined);
  const personal = run(["fixture", "skill", "--name", "qa-p", "--commit"], env);
  assert.equal(personal.status, 2);
  assert.match(personal.json.error, /needs --repo/);
});

test("llm preset repoints default only off another live LLM profile", () => {
  const seeded = {
    id: "a1",
    name: "default",
    revision: 3,
    schema_version: 1,
    agent_kind: "openhands",
    llm_profile_ref: "deepseek-chat",
    enable_sub_agents: true,
    mcp_server_refs: ["qa_mcp_a"],
  };
  const names = ["deepseek-chat", "deepseek-flash", "deepseek-pro"];
  // Onboarding left default on its own profile: move it, keep every other field.
  assert.deepEqual(agentProfileRepoint(seeded, names, "deepseek-flash"), {
    from: "deepseek-chat",
    body: {
      schema_version: 1,
      agent_kind: "openhands",
      llm_profile_ref: "deepseek-flash",
      enable_sub_agents: true,
      mcp_server_refs: ["qa_mcp_a"],
    },
  });
  // Already there, a fresh run's missing `default` ref, or no ref: unchanged.
  assert.equal(agentProfileRepoint(seeded, names, "deepseek-chat"), null);
  assert.equal(
    agentProfileRepoint(
      { ...seeded, llm_profile_ref: "default" },
      names,
      "deepseek-flash",
    ),
    null,
  );
  assert.equal(
    agentProfileRepoint(
      { ...seeded, llm_profile_ref: null },
      names,
      "deepseek-flash",
    ),
    null,
  );
  // An ACP default owns its own model; an older backend has no profile.
  assert.equal(
    agentProfileRepoint(
      { ...seeded, agent_kind: "acp" },
      names,
      "deepseek-flash",
    ),
    null,
  );
  assert.equal(agentProfileRepoint(undefined, names, "deepseek-flash"), null);
});

test("llm help says when preset repoints the default agent profile", () => {
  const help = spawnSync(process.execPath, [cli, "help", "llm"], {
    encoding: "utf8",
  });
  assert.equal(help.status, 0);
  assert.match(
    help.stdout,
    /'preset' also points the 'default' agent profile at deepseek-flash/,
  );
  assert.match(help.stdout, /and 'set' leave agent profiles as they are/);
  assert.match(help.stdout, /'repointed'/);
});

test("a recording's timeline cuts the lead-in and pauses, and holds the end", () => {
  // Changes at 0, 3, 3.2 and 10 s; stopped at 10.5 s.
  const frames = [{ t: 0 }, { t: 3000 }, { t: 3200 }, { t: 10000 }];
  assert.deepEqual(frameDurations(frames, 10500), [1, 0.2, 6.8, 1]);
  // Paused from 4 s to 9 s: the frame shown at 3.2 s lasts 1.8 s.
  const cut = withoutPauses(frames, 10500, [{ at: 4000, ms: 5000 }]);
  assert.deepEqual(
    cut.frames.map((f) => f.t),
    [0, 3000, 3200, 5000],
  );
  assert.equal(cut.endT, 5500);
  assert.deepEqual(frameDurations(cut.frames, cut.endT), [1, 0.2, 1.8, 1]);
  // One unchanging frame keeps its real length, and is shown for at least 1 s.
  assert.deepEqual(frameDurations([{ t: 0 }], 5000), [5]);
  assert.deepEqual(frameDurations([{ t: 0 }], 200), [1]);
  // Constant frame rate: ends rounded on the running total, at least one each.
  assert.deepEqual(frameRepeats([1, 0.2, 6.8, 1], 10), [10, 2, 68, 10]);
  assert.deepEqual(frameRepeats([0.15, 0.15, 0.15], 10), [2, 1, 2]);
  assert.deepEqual(frameRepeats([0.01, 0.01], 10), [1, 1]);
  // The canvas is the largest frame with even sides; smaller frames are padded.
  assert.deepEqual(
    canvasSize([
      { width: 1440, height: 1000 },
      { width: 391, height: 845 },
    ]),
    { width: 1440, height: 1000 },
  );
  assert.deepEqual(canvasSize([{ width: 391, height: 845 }]), {
    width: 392,
    height: 846,
  });
});

test("the recorder picks MP4 with libx264, else WebM, and finds Playwright's ffmpeg", () => {
  const system = [
    " V....D libx264              libx264 H.264 / AVC (codec h264)",
    " V....D libx264rgb           libx264 H.264 RGB (codec h264)",
    " V....D gif                  GIF (Graphics Interchange Format)",
  ].join("\n");
  assert.deepEqual(encoderSupport(system), { format: "mp4", gif: true });
  const bundled =
    " V....D libvpx               libvpx VP8 (codec vp8)\n A....D aac x";
  assert.deepEqual(encoderSupport(bundled), { format: "webm", gif: false });
  assert.equal(encoderSupport(" V....D libx264rgb  rgb only"), null);
  const root = mkdtempSync(join(tmpdir(), "pw-browsers-"));
  for (const dir of ["chromium-1194", "ffmpeg-1009", "ffmpeg-1011"])
    mkdirSync(join(root, dir));
  assert.deepEqual(
    playwrightFfmpegPaths({ PLAYWRIGHT_BROWSERS_PATH: root }, "darwin"),
    [
      join(root, "ffmpeg-1011", "ffmpeg-mac"),
      join(root, "ffmpeg-1009", "ffmpeg-mac"),
    ],
  );
  assert.deepEqual(
    playwrightFfmpegPaths({ XDG_CACHE_HOME: root }, "linux"),
    [],
  );
  const mp4 = ffmpegArgs("mp4", {
    fps: 10,
    width: 320,
    height: 700,
    out: "o.mp4",
  });
  assert.equal(mp4[mp4.indexOf("-i") + 1], "pipe:0");
  assert.ok(mp4.includes("libx264") && mp4.at(-1) === "o.mp4");
  assert.match(mp4[mp4.indexOf("-vf") + 1], /pad=320:700:.*format=yuv420p$/);
  assert.ok(
    ffmpegArgs("webm", {
      fps: 10,
      width: 2,
      height: 2,
      out: "o.webm",
    }).includes("vp8"),
  );
});

const RED_16X16_JPEG =
  "/9j/4AAQSkZJRgABAgAAAQABAAD//gAQTGF2YzYwLjMxLjEwMgD/2wBDAAgUFBcUFxsbGxsbGyAeICEhISAgICAhISEkJCQqKiokJCQhISQkKCgqKi4vLisrKisvLzIyMjw8OTlGRkhWVmf/xABMAAEBAAAAAAAAAAAAAAAAAAAABgEBAQAAAAAAAAAAAAAAAAAABgcQAQAAAAAAAAAAAAAAAAAAAAARAQAAAAAAAAAAAAAAAAAAAAD/wAARCAAQABADASIAAhEAAxEA/9oADAMBAAIRAxEAPwCLAFF/f//Z";
const BLUE_16X12_JPEG =
  "/9j/4AAQSkZJRgABAgAAAQABAAD//gAQTGF2YzYwLjMxLjEwMgD/2wBDAAgUFBcUFxsbGxsbGyAeICEhISAgICAhISEkJCQqKiokJCQhISQkKCgqKi4vLisrKisvLzIyMjw8OTlGRkhWVmf/xABMAAEBAAAAAAAAAAAAAAAAAAAABwEBAQAAAAAAAAAAAAAAAAAABQcQAQAAAAAAAAAAAAAAAAAAAAARAQAAAAAAAAAAAAAAAAAAAAD/wAARCAAMABADASIAAhEAAxEA/9oADAMBAAIRAxEAPwCOAL+Lf//Z";

test.skipIf(!findFfmpeg())(
  "recorded frames of two sizes encode at the real timing",
  async () => {
    const dir = mkdtempSync(join(tmpdir(), "record-"));
    const frames = [
      [RED_16X16_JPEG, 0, 16, 16],
      [BLUE_16X12_JPEG, 1500, 16, 12],
    ].map(([data, t, width, height], i) => {
      const file = join(dir, `frame-${i}.jpg`);
      writeFileSync(file, Buffer.from(data, "base64"));
      return { file, t, width, height };
    });
    const ffmpeg = findFfmpeg();
    const out = join(dir, `out.${ffmpeg.format}`);
    const written = await encodeRecording({
      ffmpeg,
      frames,
      durations: frameDurations(frames, 2000),
      fps: 10,
      ...canvasSize(frames),
      out,
    });
    // 1 s lead-in (cut from 1.5 s) + 1 s hold on the last frame.
    assert.equal(written, 20);
    assert.ok(readFileSync(out).length > 0);
  },
);

// A page whose keyboard records calls stands in for Playwright's; the real
// repeat flag is checked live (see the PR that added `browser key`).
function keyPage(name, calls, { closed = false } = {}) {
  return {
    keyboard: {
      async down(key) {
        calls.push(`${name} down ${key}`);
      },
      async up(key) {
        calls.push(`${name} up ${key}`);
        if (closed)
          throw new Error("Target page, context or browser has been closed");
      },
    },
  };
}

test("held keys stay down, repeat on request and release where they were pressed", async () => {
  const calls = [];
  const first = keyPage("tab0", calls);
  const second = keyPage("tab1", calls);
  const keys = new HeldKeys();
  assert.deepEqual(await keys.down(first, "Control"), {
    key: "Control",
    repeats: 0,
    held: ["Control"],
  });
  const enter = await keys.down(first, "Enter", { repeat: 3, intervalMs: 0 });
  assert.deepEqual(enter, {
    key: "Enter",
    repeats: 3,
    held: ["Control", "Enter"],
  });
  // Down again on a held key is a repeat, on the tab it went down on.
  await keys.down(second, "Enter", { intervalMs: 0 });
  await keys.down(second, "Shift");
  assert.deepEqual(await keys.up("Enter"), {
    key: "Enter",
    held: ["Control", "Shift"],
  });
  await assert.rejects(keys.up("Enter"), (error) => {
    assert.equal(error.message, "Enter is not held");
    assert.match(error.hint, /Held now: Control, Shift/);
    return true;
  });
  assert.deepEqual(await keys.releaseAll(), {
    released: ["Shift", "Control"],
    held: [],
  });
  assert.deepEqual(calls, [
    "tab0 down Control",
    "tab0 down Enter",
    "tab0 down Enter",
    "tab0 down Enter",
    "tab0 down Enter",
    "tab0 down Enter",
    "tab1 down Shift",
    "tab0 up Enter",
    "tab1 up Shift",
    "tab0 up Control",
  ]);
  await assert.rejects(keys.up("Control"), (error) => {
    assert.match(error.hint, /Nothing is held/);
    return true;
  });
});

test("releasing a key held on a closed tab still forgets it", async () => {
  const calls = [];
  const keys = new HeldKeys();
  await keys.down(keyPage("gone", calls, { closed: true }), "Shift");
  assert.deepEqual(await keys.releaseAll(), { released: ["Shift"], held: [] });
  assert.deepEqual(keys.held, []);
});

test("key down flags are validated before the daemon is contacted", () => {
  assert.deepEqual(keyDownArguments("Enter"), {
    key: "Enter",
    repeat: undefined,
    intervalMs: undefined,
  });
  assert.deepEqual(
    keyDownArguments("Enter", { repeat: "5", "interval-ms": "50" }),
    {
      key: "Enter",
      repeat: 5,
      intervalMs: 50,
    },
  );
  for (const flags of [
    { repeat: "-1" },
    { repeat: "1.5" },
    { repeat: "1001" },
    { repeat: "x" },
    { repeat: "2", "interval-ms": "-5" },
    { "interval-ms": "50" },
    { repeat: "1000", "interval-ms": "100" },
  ]) {
    assert.throws(
      () => keyDownArguments("Enter", flags),
      /--repeat|--interval-ms/,
    );
  }
});

test("browser help documents key, and bad key commands are usage errors", () => {
  const help = spawnSync(process.execPath, [cli, "help", "browser"], {
    encoding: "utf8",
  });
  assert.equal(help.status, 0);
  assert.match(help.stdout, /key down <Key> \[--repeat N/);
  assert.match(help.stdout, /key up <Key> \| key release-all/);
  // A run directory gets the command past run lookup to its own checks;
  // each case fails as a usage error before any browser is contacted.
  const runDir = mkdtempSync(join(tmpdir(), "cov-key-"));
  writeFileSync(join(runDir, "run.json"), "{}\n");
  for (const args of [
    ["key", "down"],
    ["key", "hold", "Enter"],
    ["key", "down", "Enter", "--repeat", "x"],
    ["key", "down", "Enter", "--interval-ms", "50"],
  ]) {
    const bad = spawnSync(
      process.execPath,
      [cli, "browser", ...args, "--run", runDir],
      { encoding: "utf8" },
    );
    assert.equal(
      bad.status,
      2,
      `${args.join(" ")}: ${bad.stdout}${bad.stderr}`,
    );
  }
});

test("browser help documents record", () => {
  const help = spawnSync(process.execPath, [cli, "help", "browser"], {
    encoding: "utf8",
  });
  assert.equal(help.status, 0);
  assert.match(help.stdout, /record start --feature ID --name N/);
  assert.match(help.stdout, /record pause \| record resume/);
  assert.match(help.stdout, /record stop \[--gif\]/);
  const bad = spawnSync(
    process.execPath,
    [cli, "browser", "record", "start", "--name", "x", "--run", tmpdir()],
    {
      encoding: "utf8",
    },
  );
  assert.notEqual(bad.status, 0);
});

test.skipIf(process.platform === "win32")(
  "service pause and resume affect only the selected run's descendants",
  async () => {
    const dir = mkdtempSync(join(tmpdir(), "cov-service-"));
    const serviceFile = join(dir, "static-server.mjs");
    writeFileSync(
      serviceFile,
      `import { writeFileSync } from "node:fs"; setInterval(() => writeFileSync(process.argv[2], String(Date.now())), 20);`,
    );
    const ownBeat = join(dir, "own-beat");
    const otherBeat = join(dir, "other-beat");
    const childPidFile = join(dir, "child-pid");
    const launcher = spawn(
      process.execPath,
      [
        "--input-type=module",
        "-e",
        `import { spawn } from "node:child_process"; import { writeFileSync } from "node:fs"; const child = spawn(process.execPath, ${JSON.stringify([serviceFile, ownBeat])}, { detached: true, stdio: "ignore" }); writeFileSync(${JSON.stringify(childPidFile)}, String(child.pid)); setInterval(() => {}, 1000);`,
      ],
      { detached: true, stdio: "ignore" },
    );
    const unrelated = spawn(process.execPath, [serviceFile, otherBeat], {
      detached: true,
      stdio: "ignore",
    });
    let childPid;
    try {
      for (
        let attempts = 0;
        attempts < 50 && !(existsSync(ownBeat) && existsSync(otherBeat));
        attempts++
      )
        await delay(20);
      childPid = Number(readFileSync(childPidFile, "utf8"));
      assert.ok(existsSync(ownBeat) && existsSync(otherBeat));
      writeFileSync(
        join(dir, "run.json"),
        JSON.stringify({
          launcherPid: launcher.pid,
          launcherPgid: launcher.pid,
        }),
      );
      const paused = run(["service", "pause", "frontend", "--run", dir]);
      assert.equal(paused.status, 0);
      assert.deepEqual(paused.json.signalled, [childPid]);
      assert.equal(paused.json.launcherAlive, true);
      const frozen = readFileSync(ownBeat, "utf8");
      const otherBefore = readFileSync(otherBeat, "utf8");
      await delay(100);
      assert.equal(readFileSync(ownBeat, "utf8"), frozen);
      assert.notEqual(readFileSync(otherBeat, "utf8"), otherBefore);
      const resumed = run(["service", "resume", "frontend", "--run", dir]);
      assert.equal(resumed.status, 0);
      assert.deepEqual(resumed.json.signalled, [childPid]);
      await delay(100);
      assert.notEqual(readFileSync(ownBeat, "utf8"), frozen);
    } finally {
      if (!childPid && existsSync(childPidFile))
        childPid = Number(readFileSync(childPidFile, "utf8"));
      for (const pid of [childPid, unrelated.pid, launcher.pid].filter(
        Boolean,
      )) {
        try {
          process.kill(-pid, "SIGCONT");
          process.kill(-pid, "SIGTERM");
        } catch {
          /* already gone */
        }
      }
    }
  },
);

// Stop signals whole process groups. A group answers EPERM when one member is
// outside the caller's sandbox (macOS browser helpers), and a group that passed
// its liveness check can exit before the signal (ESRCH). Neither may abort the
// stop; a group that ignores SIGTERM still gets the SIGKILL escalation.
const stopService = `
import { createServer } from "node:net";
import { writeFileSync } from "node:fs";
const [pidFile, port, mode] = process.argv.slice(2);
if (mode === "ignore-term") process.on("SIGTERM", () => {});
createServer((socket) => socket.end()).listen(Number(port), "127.0.0.1", () =>
  writeFileSync(pidFile, String(process.pid)),
);
setInterval(() => {}, 1000);
`;

// A launcher in its own process group with one service in a second group.
async function startStopRun({ ignoreTerm = false } = {}) {
  const root = mkdtempSync(join(tmpdir(), "cov-stop-groups-"));
  const runDir = join(root, "run");
  mkdirSync(runDir);
  const launcherFile = join(root, "agent-canvas.mjs");
  const serviceFile = join(root, "static-server.mjs");
  const pidFile = join(root, "service.pid");
  writeFileSync(serviceFile, stopService);
  writeFileSync(
    launcherFile,
    `
import { spawn } from "node:child_process";
const [port] = process.argv.slice(2);
const child = spawn(
  process.execPath,
  [${JSON.stringify(serviceFile)}, ${JSON.stringify(pidFile)}, port, ...process.argv.slice(3)],
  { detached: true, stdio: "ignore" },
);
child.unref();
process.on("SIGTERM", () => process.exit(0));
setInterval(() => {}, 1000);
`,
  );
  const reservation = createServer();
  await new Promise((resolve) => reservation.listen(0, "127.0.0.1", resolve));
  const port = reservation.address().port;
  await new Promise((resolve) => reservation.close(resolve));
  const launcher = spawn(
    process.execPath,
    [launcherFile, String(port), ...(ignoreTerm ? ["ignore-term"] : [])],
    { detached: true, stdio: "ignore" },
  );
  writeFileSync(
    join(runDir, "run.json"),
    JSON.stringify({
      launcherPid: launcher.pid,
      launcherPgid: launcher.pid,
      ports: { ingress: port },
    }),
  );
  const alive = (pid) => {
    try {
      process.kill(pid, 0);
      return true;
    } catch {
      return false;
    }
  };
  for (let i = 0; i < 100 && !existsSync(pidFile); i += 1) await delay(20);
  const servicePid = Number(readFileSync(pidFile, "utf8"));
  assert.ok(servicePid, "fixture service did not start");
  const cleanup = async () => {
    for (const pid of [servicePid, launcher.pid]) {
      try {
        process.kill(-pid, "SIGKILL");
      } catch {
        /* already gone */
      }
    }
    await delay(50);
    rmSync(root, { recursive: true, force: true });
  };
  return { runDir, port, servicePid, launcherPid: launcher.pid, alive, cleanup };
}

const preloadSignal = (source) => [
  "--import",
  `data:text/javascript,${encodeURIComponent(source)}`,
];

test.skipIf(process.platform === "win32")(
  "stop survives an EPERM group signal and still stops every signalled member",
  async () => {
    const f = await startStopRun();
    try {
      // The launcher group delivers the signal to its signalable members, then
      // reports EPERM, as macOS does for a sandboxed group member.
      const preload = `
        const kill = process.kill.bind(process);
        const group = Number(process.env.COV_SIGNAL_GROUP);
        process.kill = (pid, signal) => {
          if (pid === -group && signal !== 0) {
            kill(pid, signal);
            throw Object.assign(new Error("kill EPERM"), { code: "EPERM" });
          }
          return kill(pid, signal);
        };
      `;
      const result = await runAsync(
        ["stop", "--run", f.runDir],
        { COV_SIGNAL_GROUP: String(f.launcherPid) },
        preloadSignal(preload),
      );
      assert.equal(result.status, 0, result.stdout + result.stderr);
      assert.equal(result.json.ok, true);
      assert.equal(result.json.launcherStopped, true);
      assert.deepEqual(result.json.ports, { ingress: "closed" });
      assert.equal(result.json.forced, undefined);
      assert.equal(f.alive(f.servicePid), false);
    } finally {
      await f.cleanup();
    }
  },
  30_000,
);

test.skipIf(process.platform === "win32")(
  "stop survives a group that exits between its liveness check and its signal",
  async () => {
    const f = await startStopRun();
    const vanished = 4194303;
    try {
      // The recorded launcher group answers the first liveness check, then
      // ESRCH: it exited before the signal. The service group must still stop.
      writeFileSync(
        join(f.runDir, "run.json"),
        JSON.stringify({
          launcherPid: f.launcherPid,
          launcherPgid: vanished,
          ports: { ingress: f.port },
        }),
      );
      const preload = `
        const kill = process.kill.bind(process);
        const group = Number(process.env.COV_VANISHED_GROUP);
        let checks = 0;
        process.kill = (pid, signal) => {
          if (pid === -group) {
            if (signal === 0 && checks++ === 0) return;
            throw Object.assign(new Error("kill ESRCH"), { code: "ESRCH" });
          }
          return kill(pid, signal);
        };
      `;
      const result = run(
        ["stop", "--run", f.runDir],
        { COV_VANISHED_GROUP: String(vanished) },
        preloadSignal(preload),
      );
      assert.equal(result.status, 0, result.stdout + result.stderr);
      assert.equal(result.json.ok, true);
      assert.equal(result.json.launcherStopped, true);
      assert.deepEqual(result.json.ports, { ingress: "closed" });
      assert.equal(f.alive(f.servicePid), false);
      // Only the recorded group is signalled; this fixture's real launcher is
      // parented there for discovery but lives in another group.
      assert.equal(f.alive(f.launcherPid), true);
    } finally {
      await f.cleanup();
    }
  },
  30_000,
);

test.skipIf(process.platform === "win32")(
  "stop still escalates a service group that ignores SIGTERM to SIGKILL",
  async () => {
    const f = await startStopRun({ ignoreTerm: true });
    try {
      const result = await runAsync(["stop", "--run", f.runDir]);
      assert.equal(result.status, 0, result.stdout + result.stderr);
      assert.equal(result.json.forced, true);
      assert.equal(result.json.launcherStopped, true);
      assert.deepEqual(result.json.ports, { ingress: "closed" });
      assert.equal(f.alive(f.servicePid), false);
    } finally {
      await f.cleanup();
    }
  },
  30_000,
);

test("browser network-state restores connectivity and rejects invalid modes before dispatch", async () => {
  // Arrange a browser service. The CLI must route state changes without
  // confusing the observation-only network log with network availability.
  const runDir = mkdtempSync(join(tmpdir(), "cov-network-state-"));
  mkdirSync(join(runDir, "private"));
  writeFileSync(join(runDir, "run.json"), "{}\n");
  let offline = false;
  let requests = 0;
  const server = createHttpServer(async (req, res) => {
    requests += 1;
    let body = "";
    for await (const chunk of req) body += chunk;
    const { cmd, args } = JSON.parse(body);
    assert.equal(cmd, "network-state");
    if (args.state !== "status") offline = args.state === "offline";
    res.setHeader("content-type", "application/json");
    res.end(JSON.stringify({ ok: true, offline }));
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  writeFileSync(
    join(runDir, "private", "browser.json"),
    JSON.stringify({
      pid: process.pid,
      port: server.address().port,
      token: "dummy-control-token",
    }),
  );
  const invoke = (state) =>
    new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [
        cli,
        "browser",
        "network-state",
        ...state,
        "--run",
        runDir,
      ]);
      let output = "";
      child.stdout.on("data", (chunk) => {
        output += chunk;
      });
      child.on("error", reject);
      child.on("close", (code) => resolve({ code, ...JSON.parse(output) }));
    });
  try {
    // Act / Assert: status is read-only, and online restores the prior
    // offline browser. Bad input must not reach or mutate the service.
    assert.equal((await invoke(["offline"])).offline, true);
    assert.equal((await invoke(["status"])).offline, true);
    assert.equal((await invoke(["online"])).offline, false);
    const before = requests;
    for (const args of [[], ["sometimes"], ["offline", "extra"]]) {
      assert.equal((await invoke(args)).code, 2);
    }
    assert.equal(requests, before);
  } finally {
    await new Promise((resolve) => server.close(resolve));
    rmSync(runDir, { recursive: true, force: true });
  }
});

test("WebSocket subscription events preserve cursors and counts without secrets or frame content", () => {
  // Arrange the underlying Playwright socket event source; the real observer
  // must expose only metadata to browser-events.jsonl and browser events.
  const socket = new EventEmitter();
  socket.url = () =>
    "ws://user:SOCKET_PASSWORD@localhost:18800/sockets/events/qa?after_seq=7&session_api_key=SESSION_SECRET&unknown=OPAQUE_SECRET";
  const events = [];
  observeWebSocket(socket, (kind, detail) => events.push({ kind, ...detail }), {
    connectionId: "qa-connection",
    pageUrl: () =>
      "http://user:PAGE_PASSWORD@localhost:18800/conversations/qa?api_key=PAGE_SECRET#TOKEN_SECRET",
  });
  // Act: even authentication frames and error text must never be retained.
  socket.emit("framereceived", {
    payload: "RECEIVED_SECRET",
    headers: { authorization: "HEADER_SECRET" },
  });
  socket.emit("framesent", { payload: Buffer.from("SENT_SECRET") });
  socket.emit("socketerror", "ERROR_SECRET");
  socket.emit("close");
  // Assert the consumer contract, including healthy/error classification.
  assert.equal(events[0].afterSeq, "7");
  assert.equal(new URL(events[0].url).searchParams.get("after_seq"), "7");
  const opened = events.find((e) => e.kind === "websocket-open");
  assert.equal(opened.observed, "first-frame");
  assert.equal(opened.receivedFrames, 1);
  const closed = events.at(-1);
  assert.equal(closed.receivedFrames, 1);
  assert.equal(closed.sentFrames, 1);
  assert.equal(closed.connectionId, events[0].connectionId);
  assert.deepEqual(
    events.filter((e) => !isWebSocketObservation(e.kind)).map((e) => e.kind),
    ["websocket-error"],
  );
  const shown = JSON.stringify(events);
  for (const secret of [
    "SOCKET_PASSWORD",
    "SESSION_SECRET",
    "OPAQUE_SECRET",
    "PAGE_PASSWORD",
    "PAGE_SECRET",
    "TOKEN_SECRET",
    "RECEIVED_SECRET",
    "HEADER_SECRET",
    "SENT_SECRET",
    "ERROR_SECRET",
  ])
    assert.ok(!shown.includes(secret));
  assert.equal(
    webSocketMetadata("ws://localhost/x?after_seq=NOT_A_CURSOR_SECRET")
      .afterSeq,
    undefined,
  );
  assert.ok(
    !JSON.stringify(
      webSocketMetadata("ws://localhost/x?after_seq=NOT_A_CURSOR_SECRET"),
    ).includes("NOT_A_CURSOR_SECRET"),
  );
  assert.ok(
    !JSON.stringify(
      webSocketMetadata(
        "ws://localhost/x?after_seq=7&after_seq=DUPLICATE_SECRET",
      ),
    ).includes("DUPLICATE_SECRET"),
  );
  assert.equal(
    webSocketMetadata("ws://localhost/x?after_seq=7&after_seq=8").afterSeq,
    undefined,
  );
  assert.ok(
    !JSON.stringify(
      webSocketMetadata("ws://localhost/x?SECRET_NAME=ignored"),
    ).includes("SECRET_NAME"),
  );
  assert.deepEqual(webSocketMetadata("invalid SECRET"), {
    url: "<unavailable>",
  });
});

test("browser events delivers filtered WebSocket metadata to the CLI consumer", async () => {
  const runDir = mkdtempSync(join(tmpdir(), "cov-websocket-events-"));
  mkdirSync(join(runDir, "private"));
  writeFileSync(join(runDir, "run.json"), "{}\n");
  const socket = new EventEmitter();
  socket.url = () =>
    "ws://localhost:18800/sockets/events/qa?after_seq=42&session_api_key=PRIVATE_SECRET";
  const events = [];
  observeWebSocket(
    socket,
    (kind, detail) =>
      events.push({ ts: new Date().toISOString(), kind, ...detail }),
    {
      connectionId: "qa-reconnect",
      pageUrl: () => "http://localhost:18800/conversations/qa",
    },
  );
  socket.emit("framesent", { payload: "AUTH_SECRET" });
  socket.emit("close");
  const server = createHttpServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    const { cmd, args } = JSON.parse(body);
    assert.equal(cmd, "events");
    assert.equal(args.kinds, "websocket-open,websocket-close");
    assert.equal(args.last, "2");
    const wanted = args.kinds.split(",");
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        ok: true,
        events: events
          .filter((e) => wanted.includes(e.kind))
          .slice(-Number(args.last)),
      }),
    );
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  writeFileSync(
    join(runDir, "private", "browser.json"),
    JSON.stringify({
      pid: process.pid,
      port: server.address().port,
      token: "dummy-control-token",
    }),
  );
  try {
    const output = await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [
        cli,
        "browser",
        "events",
        "--kinds",
        "websocket-open,websocket-close",
        "--last",
        "2",
        "--run",
        runDir,
      ]);
      let stdout = "";
      child.stdout.on("data", (chunk) => {
        stdout += chunk;
      });
      child.on("error", reject);
      child.on("close", (code) => resolve({ code, stdout }));
    });
    assert.equal(output.code, 0);
    const result = JSON.parse(output.stdout);
    assert.equal(result.events.length, 2);
    assert.equal(result.events[0].afterSeq, "42");
    assert.equal(result.events[1].sentFrames, 1);
    assert.ok(result.events.every((e) => Number.isFinite(Date.parse(e.ts))));
    assert.ok(!output.stdout.includes("PRIVATE_SECRET"));
    assert.ok(!output.stdout.includes("AUTH_SECRET"));
  } finally {
    await new Promise((resolve) => server.close(resolve));
    rmSync(runDir, { recursive: true, force: true });
  }
});

// A run directory with no stack behind it: enough for evidence and bug runs
// whose recipes only call offline commands.
function fakeRun(revision = "abc") {
  const dir = mkdtempSync(join(tmpdir(), "bug-run-"));
  mkdirSync(join(dir, "private"));
  mkdirSync(join(dir, "evidence"));
  writeFileSync(
    join(dir, "run.json"),
    JSON.stringify({
      runId: `r-${revision}`,
      revision,
      mode: "local",
      baseUrl: "http://127.0.0.1:9",
      ports: { ingress: 9 },
      launcherPgid: 0,
      versions: { agentServer: "1.54.0" },
      pins: { automation: "1.19.3" },
    }),
  );
  return dir;
}

const block = (body, head = "```sh known-bug F14.create desktop") =>
  `# F14\n\n- Known failure (#1):\n\n  ${head}\n${body
    .split("\n")
    .map((l) => `  ${l}`)
    .join("\n")}\n  \`\`\`\n`;

test("known-bug blocks parse with their bug line, and malformed ones say why", () => {
  const [ok] = knownBugBlocks(
    block(
      "control-openhands browser goto /\ncontrol-openhands assert --field value --equals Local --bug-shows '' -- browser value 'testid=x'  # bug",
    ),
  );
  assert.equal(ok.id, "F14.create");
  assert.equal(ok.name, "desktop");
  assert.deepEqual(ok.bugLines, [2]);
  assert.deepEqual(ok.problems, []);
  assert.match(ok.script, /^control-openhands browser goto \/\n/);
  assert.match(ok.sha, /^[0-9a-f]{16}$/);
  const [unnamed] = knownBugBlocks(
    block(
      "control-openhands assert --field a --equals 1 --bug-shows 0 -- status  # bug",
      "```sh known-bug F14.create",
    ),
  );
  assert.equal(unnamed.name, "default");
  const problems = (body) => knownBugBlocks(block(body))[0].problems.join("; ");
  assert.match(
    problems("control-openhands browser goto /"),
    /exactly one line ending in `# bug` \(found 0\)/,
  );
  assert.match(
    problems("false  # bug"),
    /must be a `control-openhands assert`/,
  );
  assert.match(
    problems("control-openhands assert --field a --equals 1 -- status  # bug"),
    /must name what the bug shows with --bug-shows or --bug/,
  );
  assert.match(
    problems(
      "control-openhands assert --field a --equals 1 --bug 'a is 0' -- status  # bug",
    ),
    /--bug `a is 0` is not PATH OP \[VALUE\]/,
  );
  assert.match(
    problems(
      "control-openhands assert --field a --equals 1 --bug 'a eq' -- status  # bug",
    ),
    /needs a value/,
  );
  assert.deepEqual(
    knownBugBlocks(
      block(
        "control-openhands assert --field a --equals 1 --bug 'a eq 0 && b.c contains \"no such\"' -- status  # bug",
      ),
    )[0].problems,
    [],
  );
  // A command continued over several lines is one marked command.
  const [continued] = knownBugBlocks(
    block(
      "true\ncontrol-openhands assert --field a --equals 1 \\\n  --bug-shows 0 \\\n  -- status  # bug\ntrue",
    ),
  );
  assert.deepEqual(continued.problems, []);
  assert.deepEqual(continued.bugLines, [4]);
  assert.deepEqual(continued.bugRanges, [[2, 4]]);
  assert.match(
    knownBugBlocks(
      "```sh known-bug F14.create\ncontrol-openhands status\n",
    )[0].problems.join(),
    /never closed/,
  );
});

test("an assertion tells the bug's value from another value and from an error", () => {
  const json = { ok: true, value: "", viewport: { width: 390 } };
  const judge = (o) =>
    judgeAssertion({
      exitCode: 0,
      json,
      field: "value",
      equals: "Local",
      bugShows: "",
      ...o,
    });
  assert.equal(judge({}).kind, "mismatch");
  assert.equal(judge({ bugShows: "Remote" }).kind, "other-symptom");
  assert.equal(judge({ bugShows: undefined }).kind, "mismatch");
  assert.equal(judge({ equals: "" }).kind, "hold");
  assert.equal(judge({ field: "viewport.width", equals: "390" }).kind, "hold");
  assert.equal(judge({ field: "nope" }).kind, "error");
  assert.equal(judge({ exitCode: 1 }).kind, "error");
  assert.equal(judge({ equals: undefined, matches: "^$" }).kind, "hold");
  // --bug clauses name the symptom on any field; all must hold.
  const api = {
    status: 500,
    response: { body: { exception: "'int' object has no attribute 'pop'" } },
  };
  const bug = (predicate) =>
    judgeAssertion({
      exitCode: 0,
      json: api,
      field: "status",
      equals: "422",
      bug: predicate,
    });
  const reproduced = bug(
    "status eq 500 && response.body.exception contains 'has no attribute'",
  );
  assert.equal(reproduced.kind, "mismatch");
  assert.deepEqual(
    reproduced.bugChecks.map((c) => c.ok),
    [true, true],
  );
  assert.equal(
    bug("status eq 500 && response.body.exception contains timeout").kind,
    "other-symptom",
  );
  assert.equal(bug("status eq 503").kind, "other-symptom");
  assert.equal(bug("response.body.exception matches ^'int'").kind, "mismatch");
  assert.equal(bug("response.body.detail missing").kind, "mismatch");
  assert.equal(bug("status ne 500").kind, "other-symptom");
});

test("bug predicates parse PATH OP [VALUE] clauses joined by &&", () => {
  assert.deepEqual(
    parseBugPredicate(
      `status eq 500 && body.error contains "no such file" && body.x exists`,
    ).clauses,
    [
      { path: "status", op: "eq", value: "500" },
      { path: "body.error", op: "contains", value: "no such file" },
      { path: "body.x", op: "exists" },
    ],
  );
  assert.deepEqual(parseBugPredicate("value eq ''").clauses, [
    { path: "value", op: "eq", value: "" },
  ]);
  assert.match(parseBugPredicate("value matches (").problems[0], /Invalid/);
  assert.match(
    parseBugPredicate("value exists 1").problems[0],
    /takes no value/,
  );
});

test("only a mismatch at the bug line on a healthy stack counts as reproducing", () => {
  const base = {
    doctorBefore: true,
    doctorAfter: true,
    exitCode: 1,
    timedOut: false,
    failedLine: 4,
    bugLines: [4],
    assertion: { kind: "mismatch" },
  };
  const c = (o) => classifyAttempt({ ...base, ...o });
  assert.deepEqual(c({}), { status: "xfail" });
  assert.equal(c({ exitCode: 0, failedLine: null }).status, "xpass");
  // Negative cases: none of these is the bug.
  assert.match(
    c({ doctorBefore: false }).reason,
    /^setup: doctor failed before/,
  );
  assert.match(
    c({ doctorAfter: false }).reason,
    /^backend: doctor failed after/,
  );
  assert.equal(c({ timedOut: true, exitCode: null }).reason, "timeout");
  assert.match(c({ failedLine: 2 }).reason, /^setup: line 2 failed before/);
  assert.match(c({ failedLine: 5 }).reason, /after the `# bug` assertion held/);
  assert.match(
    c({ assertion: { kind: "error" } }).reason,
    /command itself failed/,
  );
  assert.match(
    c({ assertion: { kind: "other-symptom" } }).reason,
    /^wrong symptom/,
  );
  assert.match(c({ assertion: undefined }).reason, /no assertion result/);
  assert.match(c({ failedLine: null }).reason, /unknown/);
  // A continued marked command spans lines; bash reports its first one.
  const span = { bugLines: [6], bugRanges: [[4, 6]] };
  assert.deepEqual(c(span), { status: "xfail" });
  assert.match(c({ ...span, failedLine: 3 }).reason, /^setup: line 3/);
  assert.match(c({ ...span, failedLine: 7 }).reason, /after the `# bug`/);
  for (const o of [
    { doctorBefore: false },
    { doctorAfter: false },
    { timedOut: true },
    { failedLine: 2 },
    { assertion: { kind: "error" } },
    { assertion: { kind: "other-symptom" } },
  ])
    assert.equal(c(o).status, "fail", JSON.stringify(o));
});

test("a fix is verified only by two reproductions and two passes under the same inputs", () => {
  const row = (status, o = {}) => ({
    status,
    sha: "s1",
    revision: "base",
    viewport: "1440x1000",
    backend: "local agent-server 1.54.0 automation 1.19.3",
    ...o,
  });
  const fixRow = (status, o = {}) => row(status, { revision: "fix", ...o });
  const v = (baseline, fix) => proofVerdict({ baseline, fix, sha: "s1" });
  const good = v(
    [row("xfail"), row("xfail")],
    [fixRow("xpass"), fixRow("xpass")],
  );
  assert.equal(good.verdict, "verified", good.reasons.join());
  // A baseline that does not reproduce reliably is inconclusive, never fixed.
  assert.equal(
    v([row("xfail"), row("xpass")], [fixRow("xpass"), fixRow("xpass")]).verdict,
    "inconclusive",
  );
  assert.equal(
    v([row("xfail"), row("fail")], [fixRow("xpass"), fixRow("xpass")]).verdict,
    "inconclusive",
  );
  assert.equal(
    v([row("xfail")], [fixRow("xpass"), fixRow("xpass")]).verdict,
    "inconclusive",
  );
  assert.equal(
    v([row("xfail"), row("xfail")], [fixRow("xpass")]).verdict,
    "inconclusive",
  );
  assert.equal(
    v([row("xfail"), row("xfail")], [fixRow("xpass"), fixRow("xfail")]).verdict,
    "not-fixed",
  );
  assert.equal(
    v([row("xfail"), row("xfail")], [fixRow("xpass"), fixRow("fail")]).verdict,
    "inconclusive",
  );
  // Inputs must match.
  assert.match(
    v(
      [row("xfail"), row("xfail")],
      [fixRow("xpass"), fixRow("xpass", { viewport: "390x844" })],
    ).reasons.join(),
    /different viewports/,
  );
  assert.match(
    v(
      [row("xfail"), row("xfail")],
      [fixRow("xpass", { backend: "x" }), fixRow("xpass", { backend: "x" })],
    ).reasons.join(),
    /different backend/,
  );
  assert.match(
    v(
      [row("xfail"), row("xfail")],
      [row("xpass"), row("xpass")],
    ).reasons.join(),
    /same revision/,
  );
  // A backend fix: same revision, a different backend on each side.
  const vb = (baseline, fix) =>
    proofVerdict({ baseline, fix, sha: "s1", vary: "backend" });
  const newBackend = { backend: "local agent-server 1.58.1 automation 1.25.1" };
  assert.equal(
    vb(
      [row("xfail"), row("xfail")],
      [row("xpass", newBackend), row("xpass", newBackend)],
    ).verdict,
    "verified",
  );
  assert.match(
    vb(
      [row("xfail"), row("xfail")],
      [row("xpass"), row("xpass")],
    ).reasons.join(),
    /same backend versions/,
  );
  assert.match(
    vb(
      [row("xfail"), row("xfail")],
      [fixRow("xpass", newBackend), fixRow("xpass", newBackend)],
    ).reasons.join(),
    /different revisions/,
  );
  assert.match(
    vb(
      [row("xfail"), row("xfail")],
      [row("xpass", newBackend), row("xpass")],
    ).reasons.join(),
    /one side ran different backend/,
  );
  assert.equal(
    vb(
      [row("xfail"), row("xfail")],
      [row("xpass", newBackend), row("xfail", newBackend)],
    ).verdict,
    "not-fixed",
  );
  // Attempts of an older recipe do not count.
  const old = v(
    [row("xpass", { sha: "s0" }), row("xfail"), row("xfail")],
    [fixRow("xpass"), fixRow("xpass")],
  );
  assert.equal(old.verdict, "verified");
  assert.equal(old.ignored, 1);
});

test("bug run classifies live attempts and bug proof turns two runs into a verdict", () => {
  const dir = mkdtempSync(join(tmpdir(), "bug-map-"));
  const write = (name, body, timeout) => {
    const file = join(dir, `${name}.md`);
    writeFileSync(file, block(body));
    return file;
  };
  // `evidence list` on an empty ledger prints {"count": 0}: the "bug" is a
  // count of 0 where 1 is expected.
  const bugLine = (o = "--equals 1 --bug-shows 0") =>
    `control-openhands assert --field count ${o} -- evidence list --feature QA  # bug`;
  const cases = {
    reproduced: [`true\n${bugLine()}`, "xfail"],
    fixed: [`true\n${bugLine("--equals 0 --bug-shows 1")}`, "xpass"],
    setup: [`false\n${bugLine()}`, "fail", /^setup: line 1/],
    symptom: [
      `true\n${bugLine("--equals 1 --bug-shows 7")}`,
      "fail",
      /^wrong symptom/,
    ],
    broken: [
      "true\ncontrol-openhands assert --field count --equals 1 --bug-shows 0 -- evidence nope  # bug",
      "fail",
      /command itself failed/,
    ],
    later: [
      `${bugLine("--equals 0 --bug-shows 1")}\nfalse`,
      "fail",
      /after the `# bug` assertion held/,
    ],
    timeout: [`sleep 5\n${bugLine()}`, "fail", /^timeout$/, ["--timeout", "1"]],
    predicate: [`true\n${bugLine("--equals 1 --bug 'count eq 0'")}`, "xfail"],
    "predicate-symptom": [
      `true\n${bugLine("--equals 1 --bug 'count eq 0 && count ne 0'")}`,
      "fail",
      /^wrong symptom/,
    ],
    continued: [
      `true\ncontrol-openhands assert --field count \\\n  --equals 1 --bug-shows 0 \\\n  -- evidence list --feature QA  # bug`,
      "xfail",
    ],
    // A cleanup trap's later assertions, passing or failing, do not replace
    // the marked command's observation.
    cleanup: [
      `trap 'control-openhands assert --field count --equals 0 -- evidence list --feature QA; control-openhands assert --field count --equals 5 -- evidence list --feature QA; false' EXIT\ntrue\n${bugLine()}`,
      "xfail",
    ],
  };
  for (const [name, [body, status, reason, extra = []]] of Object.entries(
    cases,
  )) {
    const runDir = fakeRun();
    const r = run(
      [
        "bug",
        "run",
        "F14.create",
        "--file",
        write(name, body),
        "--no-doctor",
        ...extra,
      ],
      { OH_VERIFY_RUN: runDir },
    );
    const [attempt] = r.json.attempts;
    assert.equal(attempt.status, status, `${name}: ${r.stdout}`);
    if (reason) assert.match(attempt.reason, reason, name);
    assert.equal(r.status, status === "xfail" ? 0 : 1, name);
    // Every attempt lands in the ledger as its own result.
    const ledger = readFileSync(
      join(runDir, "evidence", "ledger.jsonl"),
      "utf8",
    );
    assert.match(ledger, new RegExp(`"result":"${status}"`), name);
    assert.ok(existsSync(join(runDir, attempt.transcript)), name);
  }
  // Two attempts on each side, then the verdict.
  const reproduced = write("proof-base", `true\n${bugLine()}`);
  const base = fakeRun("base");
  const fix = fakeRun("fix");
  const twice = (runDir, file, label) =>
    run(
      [
        "bug",
        "run",
        "F14.create",
        "--file",
        file,
        "--no-doctor",
        "--attempts",
        "2",
        "--label",
        label,
      ],
      {
        OH_VERIFY_RUN: runDir,
      },
    );
  assert.deepEqual(twice(base, reproduced, "baseline").json.summary, {
    xfail: 2,
    xpass: 0,
    fail: 0,
  });
  // The fix run sees the same recipe pass: a ledger row makes count 1.
  writeFileSync(
    join(fix, "evidence", "ledger.jsonl"),
    `${JSON.stringify({ feature: "QA", result: "pass", artifacts: [] })}\n`,
  );
  const fixed = twice(fix, reproduced, "fix");
  assert.equal(fixed.json.summary.xpass, 2, fixed.stdout);
  assert.match(fixed.json.hint, /bug proof/);
  const proof = run([
    "bug",
    "proof",
    "F14.create",
    "--file",
    reproduced,
    "--baseline",
    base,
    "--fix",
    fix,
  ]);
  assert.equal(proof.json.verdict, "verified", proof.stdout);
  assert.equal(proof.status, 0);
  // The same run on both sides proves nothing; a one-sided rerun is short.
  assert.equal(
    run([
      "bug",
      "proof",
      "F14.create",
      "--file",
      reproduced,
      "--baseline",
      base,
      "--fix",
      base,
    ]).json.verdict,
    "inconclusive",
  );
  // A negative attempt on the baseline makes it inconclusive unless set aside
  // by label.
  run(
    [
      "bug",
      "run",
      "F14.create",
      "--file",
      reproduced,
      "--no-doctor",
      "--timeout",
      "0",
      "--label",
      "negative",
    ],
    {
      OH_VERIFY_RUN: base,
    },
  );
  const args = [
    "bug",
    "proof",
    "F14.create",
    "--file",
    reproduced,
    "--baseline",
    base,
    "--fix",
    fix,
  ];
  assert.equal(run(args).json.verdict, "inconclusive");
  assert.equal(
    run([...args, "--baseline-label", "baseline", "--fix-label", "fix"]).json
      .verdict,
    "verified",
  );
  // The report keeps xfail and xpass apart from pass and fail.
  const report = run(["evidence", "report"], { OH_VERIFY_RUN: fix });
  assert.match(
    report.stdout,
    /\| Family \| pass \| fail \| blocked \| not-run \| xfail \| xpass \|/,
  );
  assert.match(report.stdout, /\| F14 \| 0 \| 0 \| 0 \| 0 \| 0 \| 1 \|/);
  assert.match(
    report.stdout,
    /\| xpass \| known bug no longer reproduces: review the map note; fix attempt 2 \|/,
  );
  // bug list reports malformed blocks.
  const bad = run(["bug", "list", "--file", write("bad", "true")]);
  assert.equal(bad.json.ok, false);
  assert.match(bad.json.blocks[0].problems[0], /exactly one line/);
});

test("help documents assert and bug", () => {
  const help = run(["--help"]).stdout;
  assert.match(help, /assert +--field/);
  assert.match(help, /bug +list \| run ID/);
  const bug = run(["help", "bug"]).stdout;
  for (const word of [
    "xfail",
    "xpass",
    "proof",
    "--bug-shows",
    "--attempts",
    "inconclusive",
  ])
    assert.ok(bug.includes(word), word);
});

test("network plugin projection survives display truncation without exposing other fields", () => {
  const request = JSON.stringify({
    system_prompt: "unrelated-system-prompt-".repeat(200),
    llm: { api_key: "never-project-me" },
    plugins: [
      {
        source: "qa-plugin",
        parameters: { greeting: "edited dummy value", count: 7, enabled: true },
      },
    ],
    unrelated: { plugins: ["not-top-level"] },
  });
  assert.throws(() => JSON.parse(redactBody(request))); // existing display cap
  const projection = redactBodyFields(request);
  assert.deepEqual(projection, {
    bodyFields: {
      plugins: [
        {
          source: "qa-plugin",
          parameters: {
            greeting: "edited dummy value",
            count: 7,
            enabled: true,
          },
        },
      ],
    },
  });
  const serialized = JSON.stringify(projection);
  assert.doesNotMatch(
    serialized,
    /system_prompt|unrelated|never-project-me|not-top-level/,
  );
  const entry = {
    path: "/api/conversations",
    body: redactBody(request),
    ...projection,
  };
  assert.deepEqual(networkEntryForOutput(entry, false), {
    path: "/api/conversations",
  });
  assert.deepEqual(
    networkEntryForOutput(entry, true).bodyFields,
    projection.bodyFields,
  );
});

test("network plugin projection recursively redacts credentials maps and credential URLs", () => {
  const projection = redactBodyFields(
    JSON.stringify({
      plugins: [
        {
          source: "https://user:pw@example.test/plugin?token=TOKEN&ref=main",
          parameters: {
            label: "dummy edited value",
            nested: [
              {
                secret: "sensitive",
                token: "tok",
                api_key: "api-value",
                password: "pass-value",
                normal: "shown",
              },
            ],
            credentials: { value: "hidden", list: ["nested-secret"] },
            env: { NAME: "env-value", KEEP: "**********" },
            headers: { Authorization: "Bearer actual-token" },
          },
        },
      ],
    }),
  );
  const plugin = projection.bodyFields.plugins[0];
  assert.equal(plugin.parameters.label, "dummy edited value");
  assert.deepEqual(plugin.parameters.nested, [
    {
      secret: "<redacted 9 chars>",
      token: "<redacted 3 chars>",
      api_key: "<redacted 9 chars>",
      password: "<redacted 10 chars>",
      normal: "shown",
    },
  ]);
  assert.deepEqual(plugin.parameters.credentials, {
    value: "<redacted 6 chars>",
    list: ["<redacted 13 chars>"],
  });
  assert.deepEqual(plugin.parameters.env, {
    NAME: "<redacted 9 chars>",
    KEEP: "**********",
  });
  assert.equal(plugin.parameters.headers.Authorization, "<redacted 19 chars>");
  assert.doesNotMatch(plugin.source, /user|pw|TOKEN/);
  assert.match(plugin.source, /ref=main/);
  const all = redactBodyFields(
    JSON.stringify({ plugins: [{ source: "private", parameters: ["value"] }] }),
    { all: true },
  );
  assert.deepEqual(all.bodyFields.plugins, [
    { source: "<redacted 7 chars>", parameters: ["<redacted 5 chars>"] },
  ]);
});

test("network plugin projection bounds complete UTF-8 JSON and omits non-JSON or non-top-level fields", () => {
  for (const input of [
    undefined,
    null,
    "",
    "not-json",
    "a=1&plugins=raw",
    '[{"plugins":[]}]',
    '{"nested":{"plugins":[]}}',
  ]) {
    assert.deepEqual(redactBodyFields(input), {});
  }
  assert.deepEqual(redactBodyFields('{"plugins":null}'), {
    bodyFields: { plugins: null },
  });
  const near = { plugins: [{ parameters: { value: "😀".repeat(2000) } }] };
  const fitting = redactBodyFields(JSON.stringify(near));
  assert.ok(
    Buffer.byteLength(JSON.stringify(fitting.bodyFields), "utf8") <=
      BODY_FIELDS_LIMIT_BYTES,
  );
  const oversized = redactBodyFields(
    JSON.stringify({ plugins: [{ parameters: { value: "😀".repeat(5000) } }] }),
  );
  assert.equal(oversized.bodyFields, undefined);
  assert.equal(
    oversized.bodyFieldsOmitted.plugins,
    "redacted projection exceeds 16384 UTF-8 bytes",
  );
  assert.doesNotMatch(JSON.stringify(oversized), /😀/);
  assert.deepEqual(
    networkEntryForOutput({ path: "/api/conversations", ...oversized }, false),
    { path: "/api/conversations" },
  );
  // The bound applies after redaction: a long credential never creates a huge projection.
  const redacted = redactBodyFields(
    JSON.stringify({ plugins: [{ api_key: "s".repeat(20000) }] }),
  );
  assert.equal(
    redacted.bodyFields.plugins[0].api_key,
    "<redacted 20000 chars>",
  );
});

test("network body projection keeps the start request's runtime choice past the display cap", () => {
  const request = JSON.stringify({
    agent_launch_additions: { system_message_suffix_append: "x".repeat(4000) },
    llm: { api_key: "never-project-me" },
    worktree: true,
    worktree_options: { base: "current_head", branch_prefix: "qa/" },
    conversation_runtime: "local",
    container: { memory: "2g", cpus: 1 },
  });
  assert.deepEqual(redactBodyFields(request), {
    bodyFields: {
      conversation_runtime: "local",
      worktree: true,
      worktree_options: { base: "current_head", branch_prefix: "qa/" },
      container: { memory: "2g", cpus: 1 },
    },
  });
  assert.doesNotMatch(
    JSON.stringify(redactBodyFields(request)),
    /never-project-me|system_message/,
  );
});

test("browser media validates options, preserves playback and requests Voice observation explicitly", async () => {
  const runDir = mkdtempSync(join(tmpdir(), "cov-media-motion-"));
  mkdirSync(join(runDir, "private"));
  writeFileSync(join(runDir, "run.json"), "{}\n");
  const calls = [];
  let legacy = false;
  const server = createHttpServer(async (req, res) => {
    let body = "";
    for await (const chunk of req) body += chunk;
    const call = JSON.parse(body);
    calls.push(call);
    res.setHeader("content-type", "application/json");
    res.end(
      JSON.stringify({
        ok: true,
        plays: [],
        ...(call.args.voice && !legacy ? { voice: { supported: true } } : {}),
      }),
    );
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  writeFileSync(
    join(runDir, "private", "browser.json"),
    JSON.stringify({
      pid: process.pid,
      port: server.address().port,
      token: "dummy-control-token",
    }),
  );
  const invoke = (args) =>
    new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [
        cli,
        "browser",
        "media",
        ...args,
        "--run",
        runDir,
      ]);
      let output = "";
      child.stdout.on("data", (chunk) => {
        output += chunk;
      });
      child.on("error", reject);
      child.on("close", (code) => resolve({ code, ...JSON.parse(output) }));
    });
  try {
    for (const mode of ["reduce", "no-preference"]) {
      assert.equal((await invoke(["--reduced-motion", mode])).code, 0);
      assert.equal(calls.at(-1).cmd, "media");
      assert.equal(calls.at(-1).args.reducedMotion, mode);
    }
    assert.equal((await invoke(["--clear"])).code, 0);
    assert.deepEqual(calls.at(-1).args, { clear: true });
    assert.equal((await invoke([])).code, 0);
    const voice = await invoke(["--voice"]);
    assert.equal(voice.code, 0);
    assert.equal(voice.voice.supported, true);
    assert.equal(calls.at(-1).args.voice, true);
    assert.equal((await invoke(["--voice", "--clear"])).code, 0);
    assert.deepEqual(calls.at(-1).args, { clear: true, voice: true });
    const before = calls.length;
    for (const args of [
      ["--reduced-motion"],
      ["--reduced-motion", "sometimes"],
      ["reduce"],
      ["extra", "--reduced-motion", "reduce"],
      ["--voice", "false"],
    ])
      assert.equal((await invoke(args)).code, 2);
    assert.equal(
      calls.length,
      before,
      "invalid media input must not mutate the browser",
    );
    legacy = true;
    const unavailable = await invoke(["--voice"]);
    assert.equal(unavailable.code, 3);
    assert.match(unavailable.hint, /End the current call/);
  } finally {
    await new Promise((resolve) => server.close(resolve));
    rmSync(runDir, { recursive: true, force: true });
  }
});

test("browser network times responses and can list them in completion order", () => {
  let clock = 1_000;
  const timing = networkTiming(() => clock);
  // Two schema requests leave together; the second one answers first.
  const agent = { ts: "t0", path: "/api/settings/agent-schema" };
  const conversation = { ts: "t0", path: "/api/settings/conversation-schema" };
  const pending = { ts: "t0", path: "/sockets/events" };
  for (const entry of [agent, conversation, pending]) timing.start(entry);
  clock = 1_040;
  timing.response(conversation);
  clock = 1_050;
  timing.complete(conversation, "finished");
  clock = 1_120;
  timing.response(agent);
  timing.response(agent); // a second call does not move the first answer
  clock = 1_130;
  timing.complete(agent, "finished");
  timing.complete(agent, "failed"); // nor does a late failure
  assert.deepEqual(networkEntryForOutput(conversation, false), {
    ts: "t0",
    path: "/api/settings/conversation-schema",
    responseMs: 40,
    outcome: "finished",
    durationMs: 50,
    completedTs: new Date(1_050).toISOString(),
    completedSeq: 1,
  });
  assert.equal(agent.responseMs, 120);
  assert.equal(agent.outcome, "finished");
  assert.equal(agent.completedSeq, 2);
  const list = [agent, conversation, pending];
  assert.deepEqual(orderNetworkEntries(list), list);
  assert.deepEqual(
    orderNetworkEntries(list, "completion").map((e) => e.path),
    [
      "/api/settings/conversation-schema",
      "/api/settings/agent-schema",
      "/sockets/events",
    ],
  );
  assert.throws(
    () => orderNetworkEntries(list, "size"),
    /request or completion/,
  );
  // --last windows completed and pending rows separately: 15 open sockets
  // must not push the two completions out of a --last 15 listing.
  const sockets = Array.from({ length: 15 }, (_, i) => ({ path: `/ws/${i}` }));
  const busy = orderNetworkEntries([...list, ...sockets], "completion", 15);
  assert.deepEqual(
    busy.slice(0, 2).map((e) => e.path),
    ["/api/settings/conversation-schema", "/api/settings/agent-schema"],
  );
  assert.equal(busy.length, 17);
  assert.deepEqual(
    orderNetworkEntries([...list, ...sockets], "request", 2).map((e) => e.path),
    ["/ws/13", "/ws/14"],
  );
  const help = spawnSync(process.execPath, [cli, "help", "browser"], {
    encoding: "utf8",
  });
  assert.match(help.stdout, /--order request\|completion/);
});

test("bug run puts back the viewport a block changed", () => {
  const desktop = { width: 1440, height: 1000 };
  const phone = { width: 390, height: 844 };
  // F07.overview-toggle phone-overview switches to phone: back to desktop.
  assert.equal(viewportToRestore(desktop, phone), "1440x1000");
  assert.equal(viewportToRestore(phone, desktop), "390x844");
  // Unchanged, or nothing known before the block: nothing to restore.
  assert.equal(viewportToRestore(desktop, { ...desktop }), null);
  assert.equal(viewportToRestore(undefined, phone), null);
  const help = spawnSync(process.execPath, [cli, "help", "bug"], {
    encoding: "utf8",
  });
  assert.match(help.stdout, /viewportRestored/);
});

test("every run names a non-loopback plain-HTTP origin on its ingress port", () => {
  // A run saved before lanUrl existed still gets one, from its baseUrl.
  const dir = mkdtempSync(join(tmpdir(), "lan-run-"));
  mkdirSync(join(dir, "private"));
  writeFileSync(
    join(dir, "run.json"),
    JSON.stringify({
      baseUrl: "http://127.0.0.1:18800",
      ports: { ingress: 18800 },
      launcherPgid: 0,
    }),
  );
  const res = spawnSync(process.execPath, [cli, "env"], {
    encoding: "utf8",
    env: { ...process.env, OH_VERIFY_RUN: dir },
  });
  assert.equal(res.status, 0, res.stderr);
  assert.match(
    res.stdout,
    /^export OH_VERIFY_LAN_URL=http:\/\/lan\.openhands\.test:18800$/m,
  );
  const env = { OH_VERIFY_RUN: dir };
  assert.equal(
    run(["status"], env).json.lanUrl,
    "http://lan.openhands.test:18800",
  );
  // No daemon that resolves the name: goto says how to get one.
  const goto = run(
    ["browser", "goto", "http://lan.openhands.test:18800/"],
    env,
  );
  assert.equal(goto.status, 3, JSON.stringify(goto.json));
  assert.match(goto.json.hint, /browser stop/);
  const launch = spawnSync(process.execPath, [cli, "help", "launch"], {
    encoding: "utf8",
  });
  assert.match(launch.stdout, /lanUrl/);
  assert.match(launch.stdout, /isSecureContext/);
  const onboard = spawnSync(process.execPath, [cli, "help", "onboard"], {
    encoding: "utf8",
  });
  assert.match(onboard.stdout, /--stay/);
});
