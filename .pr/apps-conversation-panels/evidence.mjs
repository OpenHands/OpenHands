// Screenshots a conversation with the demo App's panel open beside the chat.
//
//   npm run make-i18n
//   VITE_MOCK_API=true npx react-router dev --port 5198 --strictPort
//   node .pr/apps-conversation-panels/evidence.mjs <out.png> [--before]
//
// PLAYWRIGHT_CHROMIUM may point at a cached headless shell when the build
// Playwright pins is not installed.
import { createRequire } from "node:module";

const require = createRequire(`${process.cwd()}/package.json`);
const { chromium } = require("playwright");

const [out = "after.png"] = process.argv.slice(2);
const CANVAS = "http://127.0.0.1:5198";

const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
});
const page = await browser.newPage({
  viewport: { width: 1600, height: 860 },
  deviceScaleFactor: 2,
});
await page.addInitScript((origin) => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-sidebar-onboarding-checklist-dismissed",
    "true",
  );
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      { id: "local", name: "Local", host: origin, apiKey: "", kind: "local" },
    ]),
  );
  const selection = JSON.stringify({ backendId: "local", orgId: null });
  localStorage.setItem("openhands-active-backend", selection);
  sessionStorage.setItem("openhands-active-backend", selection);
}, CANVAS);

// Install and enable the demo App through the mocked Agent Server API.
await page.goto(`${CANVAS}/apps`);
await page.waitForFunction(() => navigator.serviceWorker?.controller);
const installed = await page.evaluate(async () => {
  const install = await fetch("/api/canvas-extensions/install", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      source: "src/fixtures/canvas-extensions/demo-page",
    }),
  });
  const enable = await fetch("/api/canvas-extensions/installed/demo-page", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: true }),
  });
  return [install.status, enable.status];
});
if (process.env.DEBUG_EVIDENCE) console.log("install/enable", installed);

await page.goto(`${CANVAS}/conversations/1`);
await page.getByTestId("chat-interface").waitFor({ timeout: 60_000 });
const confirm = page.getByRole("button", { name: "Confirm preferences" });
await confirm.waitFor({ state: "visible", timeout: 30_000 }).catch(() => {});
if (await confirm.isVisible().catch(() => false)) await confirm.click();
await confirm.waitFor({ state: "hidden", timeout: 10_000 });
await page.getByTestId("right-panel-toggle").click();

if (process.env.DEBUG_EVIDENCE) {
  await page.screenshot({ path: `${out}.debug.png` });
  console.log(
    await page.evaluate(() =>
      [...document.querySelectorAll("[data-testid]")]
        .map((element) => element.getAttribute("data-testid"))
        .filter((id) => id.includes("tab"))
        .join(" "),
    ),
  );
}
const appTab = page.getByTestId("conversation-tab-app:demo-page:hello");
await page.getByTestId("conversation-tab-files").waitFor({ timeout: 15_000 });
if (await appTab.isVisible().catch(() => false)) {
  await appTab.click();
} else {
  // A narrow drawer moves the App's tab into the overflow menu.
  await page.getByRole("button", { name: "Customize tabs" }).click();
  const menuItem = page.getByTestId(
    "conversation-tabs-menu-open-app:demo-page:hello",
  );
  // Before conversation panels, the open menu lists only built-in tabs.
  if (await menuItem.isVisible({ timeout: 5_000 }).catch(() => false)) {
    await menuItem.click();
  }
}
if (!process.argv.includes("--before")) {
  await page
    .getByTestId("demo-extension-conversation-panel")
    .waitFor({ timeout: 15_000 });
}
await page.waitForTimeout(1000);
await page.screenshot({ path: out });
await browser.close();
