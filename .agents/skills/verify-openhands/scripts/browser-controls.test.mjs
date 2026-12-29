import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { chromium } from "playwright";
import { test } from "vitest";

const cli = join(
  dirname(fileURLToPath(import.meta.url)),
  "control-openhands.mjs",
);
// The unit-test job has system Chrome. Local runs can use the same override
// as the daemon or install Playwright's Chromium.
const executable =
  process.env.CONTROL_OPENHANDS_BROWSER ||
  process.env.QA_BROWSER_EXECUTABLE ||
  [chromium.executablePath(), "/usr/bin/google-chrome"].find(existsSync);

function checkPage(html, check) {
  const dir = mkdtempSync(join(tmpdir(), "oh-controls-"));
  const page = join(dir, "page.html");
  mkdirSync(join(dir, "private"));
  writeFileSync(
    join(dir, "run.json"),
    JSON.stringify({ baseUrl: "http://127.0.0.1:9" }),
  );
  writeFileSync(page, html);
  const browser = (...args) => {
    const result = spawnSync(
      process.execPath,
      [cli, "browser", ...args, "--run", dir],
      {
        encoding: "utf8",
        env: { ...process.env, CONTROL_OPENHANDS_BROWSER: executable },
      },
    );
    assert.equal(result.status, 0, result.stdout + result.stderr);
    return JSON.parse(result.stdout);
  };
  try {
    browser("start");
    browser("goto", pathToFileURL(page).href, "--allow-external");
    check(browser);
  } finally {
    try {
      browser("stop");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }
}

const browserTest = test.skipIf(!executable);

browserTest(
  "discover dialog controls without moving focus and operate same-name buttons",
  () => {
    checkPage(
      `
    <button onclick="document.querySelector('dialog').showModal();
      window.focusChanges = 0;
      document.addEventListener('focusin', () => window.focusChanges++)">Open chooser</button>
    <dialog aria-labelledby="heading">
      <h2 id="heading">Choose a command</h2>
      <label for="query">Find [command]</label>
      <input id="query" autofocus role="combobox" aria-controls="choices"
             aria-expanded="true" aria-activedescendant="active">
      <div id="choices" role="listbox">
        <div id="active" role="option" aria-selected="true">First command</div>
      </div>
      <label><input type="checkbox" checked disabled>Remember secret-fixture-value</label>
      <label>Access key <input type="password" value="secret-fixture-value"></label>
      <button onclick="this.dataset.used='first'"><span role="img" aria-label="Run">▷</span></button>
      <button onclick="this.dataset.used='second'">Run</button>
      <button hidden>Hidden action</button>
    </dialog>
  `,
      (browser) => {
        const initial = browser("controls");
        assert.equal(initial.dialog, null);
        browser(
          "click",
          initial.controls.find((row) => row.name === "Open chooser").selector,
        );

        const { dialog, focus, controls } = browser("controls");
        assert.equal(browser("eval", "window.focusChanges").value, 0);
        assert.equal(dialog.name, "Choose a command");
        assert.equal(focus.name, "Find [command]");
        assert.equal(focus.role, "combobox");
        assert.equal(
          controls.find((row) => row.name === focus.name).expanded,
          true,
        );
        assert.equal(
          controls.find((row) => row.name === "First command").selected,
          true,
        );
        const checkbox = controls.find((row) => row.role === "checkbox");
        assert.equal(checkbox.checked, true);
        assert.equal(checkbox.disabled, true);
        assert.ok(
          controls.every(
            (row) => !["Open chooser", "Hidden action"].includes(row.name),
          ),
        );
        const password = controls.find((row) => row.name === "Access key");
        assert.equal(browser("value", password.selector).masked, true);
        assert.doesNotMatch(
          JSON.stringify({ dialog, focus, controls }),
          /secret-fixture-value/,
        );

        // A real, untargeted keypress must still land in the input. The option
        // advertised by aria-activedescendant does not receive keyboard focus.
        browser("press", "x");
        assert.equal(browser("value", focus.selector).value, "x");
        const buttons = controls.filter((row) => row.name === "Run");
        assert.equal(buttons.length, 2);
        for (const button of buttons) {
          assert.equal(button.sameRoleAndName, 2);
          browser("click", button.selector);
        }
        assert.deepEqual(
          browser(
            "eval",
            "Array.from(document.querySelectorAll('[data-used]'), el => el.dataset.used)",
          ).value,
          ["first", "second"],
        );
      },
    );
  },
);

browserTest(
  "a foreground dialog can cover the dialog that retains keyboard focus",
  () => {
    checkPage(
      `
        <style>[role=dialog] { position: fixed; inset: 0; background: white }</style>
        <section role="dialog" aria-label="Command menu" id="menu" hidden style="z-index: 2">
          <label><input type="checkbox">Pin command</label>
        </section>
        <section role="dialog" aria-label="Drawer">
          <label>Filter settings <input autofocus onkeydown="if (event.key === 'F2') menu.hidden = false"></label>
        </section>
  `,
      (browser) => {
        browser("press", "F2");
        const overlay = browser("controls");
        assert.equal(overlay.dialog.name, "Command menu");
        assert.equal(overlay.focus.name, "Filter settings");
        assert.deepEqual(
          overlay.controls.map((row) => row.name),
          ["Pin command"],
        );
        assert.equal(overlay.controls[0].checked, false);
      },
    );
  },
);
