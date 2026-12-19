// @vitest-environment node
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterEach, test } from "vitest";

const FIXTURE = fileURLToPath(
  new URL("./sign-in-standin.mjs", import.meta.url),
);
const REPO = fileURLToPath(new URL("../../../../../", import.meta.url));

const cleanups = [];
afterEach(async () => {
  while (cleanups.length) await cleanups.pop()();
});

function fakeRun({ mode = "members" } = {}) {
  const run = mkdtempSync(join(tmpdir(), "sign-in-standin-"));
  mkdirSync(join(run, "private"));
  writeFileSync(
    join(run, "run.json"),
    JSON.stringify({ repo: REPO, baseUrl: "http://127.0.0.1:9", mode }),
  );
  writeFileSync(
    join(run, "private", "launcher-env.json"),
    JSON.stringify({ KEEP: "1" }),
  );
  return run;
}

const readEnv = (run) =>
  JSON.parse(readFileSync(join(run, "private", "launcher-env.json"), "utf8"));

const testKeyring = new URL(
  "../../../../../__tests__/scripts/test-keyring.mjs",
  import.meta.url,
);

/**
 * Start the fixture with the product tests' test keyring (a stand-in
 * secret-tool on PATH), never a real one.
 */
async function start(run, extra = []) {
  const { createTestKeyring } = await import(testKeyring.href);
  const keyring = createTestKeyring();
  const env = { ...process.env, ...keyring.env };
  const args = [FIXTURE, "--run", run, ...extra, "--keyring", "session"];
  const child = spawn(process.execPath, args, {
    stdio: ["ignore", "pipe", "pipe"],
    env,
  });
  const exited = new Promise((resolve) => child.on("exit", resolve));
  cleanups.push(async () => {
    child.kill("SIGTERM");
    await exited;
  });
  const ready = new Promise((resolve, reject) => {
    let out = "";
    child.stdout.on("data", (chunk) => {
      out += chunk;
      if (out.includes("\n")) resolve(JSON.parse(out.split("\n")[0]));
    });
    child.on("exit", (code) => reject(new Error(`exited ${code}`)));
  });
  return { child, ready, exited, keyring };
}

test("turns member sign-in on for the run and restores the environment on exit", async () => {
  const run = fakeRun();
  const { child, ready, exited } = await start(run);
  const line = await ready;
  assert.equal(line.ok, true);

  const env = readEnv(run);
  assert.equal(env.OH_CANVAS_FIRST_MEMBER, "github:910001");
  assert.equal(env.OH_CANVAS_AUTH_GITHUB_BASE_URL, `${line.baseUrl}/github`);
  assert.equal(env.KEEP, "1");

  // A chosen person is who the provider's authorize step answers with.
  const chosen = spawnSync(
    process.execPath,
    [FIXTURE, "as", "--run", run, "qa-writer"],
    { encoding: "utf8" },
  );
  assert.equal(chosen.status, 0, chosen.stderr);
  const authorize = await fetch(
    `${line.baseUrl}/github/login/oauth/authorize?redirect_uri=${encodeURIComponent("http://127.0.0.1:9/auth/github/callback")}&state=s`,
    { redirect: "manual" },
  );
  assert.match(authorize.headers.get("location"), /[?&]code=/);
  const lookup = await fetch(`${line.baseUrl}/github/api/users/qa-invitee`);
  assert.equal((await lookup.json()).id, 910003);

  child.kill("SIGTERM");
  await exited;
  assert.deepEqual(readEnv(run), { KEEP: "1" });
});

test("an unknown person is refused", async () => {
  const run = fakeRun();
  const { ready } = await start(run);
  await ready;
  const chosen = spawnSync(
    process.execPath,
    [FIXTURE, "as", "--run", run, "qa-nobody"],
    { encoding: "utf8" },
  );
  assert.equal(chosen.status, 1);
  assert.match(chosen.stderr, /Unknown person qa-nobody/);
});

test("refuses a run launched without member sign-in", async () => {
  const run = fakeRun({ mode: "local" });
  const result = spawnSync(process.execPath, [FIXTURE, "--run", run], {
    encoding: "utf8",
  });
  assert.equal(result.status, 1);
  assert.match(result.stderr, /launch --new --members/);
  assert.deepEqual(readEnv(run), { KEEP: "1" });
});

test.skipIf(process.platform !== "linux")(
  "a keyring-only checkout gets the secret in the keyring, not the environment",
  async () => {
    const run = fakeRun();
    const { child, ready, exited, keyring } = await start(run);
    const line = await ready;
    assert.equal(line.keyring, "session");
    const saved = readEnv(run);
    assert.equal(
      saved.DBUS_SESSION_BUS_ADDRESS,
      keyring.env.DBUS_SESSION_BUS_ADDRESS,
    );
    assert.equal(saved.OH_CANVAS_GITHUB_CLIENT_SECRET, undefined);
    assert.equal(saved.OH_CANVAS_GOOGLE_CLIENT_SECRET, undefined);
    for (const account of [
      "canvas-auth-github-client-secret",
      "canvas-auth-google-client-secret",
    ])
      assert.equal(keyring.keyring.read(account), "stand-in-secret");

    // Stopping takes its entries out of the shared keyring again.
    child.kill("SIGTERM");
    await exited;
    assert.equal(
      keyring.keyring.read("canvas-auth-github-client-secret"),
      null,
    );
  },
);

test.skipIf(process.platform !== "linux")(
  "a shared keyring that already holds a client secret is left alone",
  async () => {
    const { createTestKeyring } = await import(testKeyring.href);
    const shared = createTestKeyring();
    shared.keyring.write("canvas-auth-google-client-secret", "real-secret");
    const run = fakeRun();
    const result = spawnSync(
      process.execPath,
      [FIXTURE, "--run", run, "--keyring", "session"],
      { encoding: "utf8", env: { ...process.env, ...shared.env } },
    );
    assert.equal(result.status, 1);
    assert.match(result.stderr, /will not overwrite/);
    assert.equal(
      shared.keyring.read("canvas-auth-google-client-secret"),
      "real-secret",
    );
    assert.deepEqual(readEnv(run), { KEEP: "1" });
  },
);
