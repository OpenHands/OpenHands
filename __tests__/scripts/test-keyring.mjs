/**
 * A test keyring for the canvas-auth tests: the real Secret Service store
 * from scripts/mars-secret-store.mjs, driving a stand-in `secret-tool` that
 * keeps entries in a JSON file instead of a desktop keyring. Product code has
 * no switch for it; tests either pass `keyring` in or put the stand-in tool
 * first on PATH (with a D-Bus address set) for a spawned process.
 */

import { execFileSync } from "node:child_process";
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

import { createSecretServiceStore } from "../../scripts/mars-secret-store.mjs";

const SECRET_TOOL = `#!/usr/bin/env node
const fs = require("node:fs");
const file = process.env.TEST_KEYRING_FILE;
const load = () => (fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : {});
const [command, ...rest] = process.argv.slice(2);
// Which sign-in secrets the caller let this tool inherit, for the tests.
const inherited = Object.keys(process.env).filter((n) => /SECRET|SIGNING_KEY/.test(n) && n.startsWith("OH_CANVAS_"));
if (inherited.length) fs.appendFileSync(file + ".inherited", inherited.join("\\n") + "\\n");
if (command === "--version") { console.log("secret-tool 0.0 (test keyring)"); process.exit(0); }
const args = rest.filter((a) => !a.startsWith("--label="));
const attrs = {};
for (let i = 0; i + 1 < args.length; i += 2) attrs[args[i]] = args[i + 1];
const key = attrs.service + "/" + attrs.account;
const entries = load();
if (command === "lookup") {
  if (!(key in entries)) process.exit(1);
  process.stdout.write(entries[key]);
} else if (command === "store") {
  entries[key] = fs.readFileSync(0, "utf8");
  fs.writeFileSync(file, JSON.stringify(entries));
} else if (command === "clear") {
  delete entries[key];
  fs.writeFileSync(file, JSON.stringify(entries));
} else {
  process.exit(2);
}
`;

/** A fresh, empty test keyring. */
export function createTestKeyring() {
  const dir = mkdtempSync(path.join(tmpdir(), "test-keyring-"));
  const bin = path.join(dir, "bin");
  const tool = path.join(bin, "secret-tool");
  const file = path.join(dir, "entries.json");
  mkdirSync(bin, { recursive: true });
  writeFileSync(tool, SECRET_TOOL);
  chmodSync(tool, 0o755);
  const env = { TEST_KEYRING_FILE: file };
  const run = (command, args, { input } = {}) =>
    // Through node, not the shebang, so this works on every platform.
    execFileSync(
      command === "secret-tool" ? process.execPath : command,
      command === "secret-tool" ? [tool, ...args] : args,
      {
        input,
        encoding: "utf8",
        env: { ...process.env, ...env },
        stdio: ["pipe", "pipe", "pipe"],
      },
    );
  return {
    /** Sign-in secret variable names any call of the tool inherited. */
    inherited: () =>
      existsSync(`${file}.inherited`)
        ? readFileSync(`${file}.inherited`, "utf8").split("\n").filter(Boolean)
        : [],
    /** The store the host reads, as the real Secret Service code drives it. */
    keyring: createSecretServiceStore({ run }),
    /**
     * Environment for a spawned process to find this keyring through PATH:
     * Linux only, where the host looks the Secret Service tool up by name.
     */
    env: {
      ...env,
      DBUS_SESSION_BUS_ADDRESS: "unix:path=/nonexistent/test-keyring",
      PATH: `${bin}${path.delimiter}${process.env.PATH}`,
    },
  };
}
