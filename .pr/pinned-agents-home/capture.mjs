import { chromium } from "@playwright/test";
import { mkdirSync } from "node:fs";

const OUT = ".pr/pinned-agents-home";
const BASE = "http://127.0.0.1:3001";
const PIN_KEY = "oh:pinned-home-route:default-local:-";
mkdirSync(OUT, { recursive: true });

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });

await page.addInitScript(() => {
  localStorage.setItem("analytics-consent", "false");
  localStorage.setItem("openhands-telemetry-consent", "denied");
  localStorage.setItem("openhands-telemetry-first-use", "true");
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      { id: "default-local", name: "Local QA", host: location.origin, apiKey: "", kind: "local" },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "default-local", orgId: null }),
  );
});

async function dismissConsent() {
  const dialog = page.getByRole("dialog", { name: "Help improve OpenHands" });
  if (await dialog.isVisible().catch(() => false)) {
    const checkbox = dialog.getByRole("checkbox");
    if (await checkbox.isChecked().catch(() => false)) await checkbox.uncheck();
    await dialog.getByRole("button", { name: "Confirm preferences" }).click();
    await dialog.waitFor({ state: "hidden", timeout: 15000 }).catch(() => {});
  }
}

async function waitForContent() {
  for (let i = 0; i < 15; i += 1) {
    const text = await page.evaluate(() => document.body.innerText.trim());
    if (text) break;
    await page.waitForTimeout(2000);
  }
  await page.waitForTimeout(1200);
  await dismissConsent();
  await page.evaluate(() => {
    document.querySelectorAll(".fixed.inset-0.bg-black").forEach((node) => node.remove());
  });
  await page.waitForTimeout(600);
}

async function open(route) {
  await page.goto(BASE + route, { waitUntil: "domcontentloaded" });
  await waitForContent();
}

const pin = () => page.getByTestId("sidebar-pin-home-toggle-agents");
const SIDEBAR = { x: 0, y: 0, width: 300, height: 230 };
const report = {};

await open("/conversations");
await page.getByTestId("sidebar-agents-link").hover({ force: true });
await page.waitForTimeout(600);
report.beforePressed = await pin().getAttribute("aria-pressed");
report.beforeLabel = await pin().getAttribute("aria-label");
report.beforeStored = await page.evaluate((k) => localStorage.getItem(k), PIN_KEY);
await page.screenshot({ path: OUT + "/1-before-pin.png" });
await page.screenshot({ path: OUT + "/1-before-pin-sidebar.png", clip: SIDEBAR });

await pin().evaluate((node) => node.click());
await page.waitForTimeout(900);
report.afterPressed = await pin().getAttribute("aria-pressed");
report.afterLabel = await pin().getAttribute("aria-label");
report.afterStored = await page.evaluate((k) => localStorage.getItem(k), PIN_KEY);
await page.getByTestId("sidebar-agents-link").hover({ force: true });
await page.waitForTimeout(400);
await page.screenshot({ path: OUT + "/2-pinned.png" });
await page.screenshot({ path: OUT + "/2-pinned-sidebar.png", clip: SIDEBAR });

await open("/");
report.urlAfterRoot = page.url();
await page.screenshot({ path: OUT + "/3-home-redirects-to-agents.png" });

await open("/conversations");
await page.getByTestId("sidebar-agents-link").hover({ force: true });
await page.waitForTimeout(600);
await pin().evaluate((node) => node.click());
await page.waitForTimeout(900);
report.unpinPressed = await pin().getAttribute("aria-pressed");
report.unpinStored = await page.evaluate((k) => localStorage.getItem(k), PIN_KEY);
await page.getByTestId("sidebar-agents-link").hover({ force: true });
await page.waitForTimeout(400);
await page.screenshot({ path: OUT + "/4-unpinned.png" });
await page.screenshot({ path: OUT + "/4-unpinned-sidebar.png", clip: SIDEBAR });

await open("/");
report.urlAfterRootUnpinned = page.url();
await page.screenshot({ path: OUT + "/5-home-after-unpin.png" });

console.log(JSON.stringify(report, null, 2));
await browser.close();
