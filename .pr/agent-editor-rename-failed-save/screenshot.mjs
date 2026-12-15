// Drives the running app (a control-openhands run) through #20743 with the
// save after the rename dropped once, like a lost connection, and saves
// <label>-editor.png. Uses the run's own browser profile, so it is signed in.
// Usage: node screenshot.mjs <run dir> <label> <out dir>
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "../../node_modules/playwright/index.mjs";

const [runDir, label, outDir] = process.argv.slice(2);
const { baseUrl } = JSON.parse(readFileSync(join(runDir, "run.json"), "utf8"));
const context = await chromium.launchPersistentContext(
  join(runDir, "private", "browser-profile"),
  { headless: true, viewport: { width: 1440, height: 1000 } },
);
const page = await context.newPage();
let dropped = false;
await page.route("**/api/agent-profiles/my-agent-renamed", (route) => {
  if (dropped || route.request().method() !== "POST") return route.continue();
  dropped = true;
  return route.abort("connectionreset");
});

await page.goto(`${baseUrl}/agents`);
await page
  .getByTestId("agent-profile-row")
  .filter({ has: page.locator('[title="my-agent"]') })
  .getByTestId("agent-profile-edit")
  .click();
const name = page.getByTestId("agent-profile-name-input");
await name.fill("my-agent-renamed");
await page.getByTestId("agent-profile-available-llm-B").check({ force: true });
const save = page.getByTestId("save-agent-profile-btn");
await save.click();
await page.waitForFunction(() => {
  const button = document.querySelector(
    '[data-testid="save-agent-profile-btn"]',
  );
  return button?.getAttribute("aria-busy") === "false";
});
await page.waitForTimeout(500);

console.log(
  `after rename + dropped save: name field aria-invalid=${await name.getAttribute("aria-invalid")}, ` +
    `Save enabled=${await save.isEnabled()}`,
);
await page.screenshot({ path: join(outDir, `${label}-editor.png`) });
await context.close();
