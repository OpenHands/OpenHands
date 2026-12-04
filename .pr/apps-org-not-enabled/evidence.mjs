// Screenshots the Apps page on a Cloud backend whose instance has Apps on
// but refuses this organization's Apps list with 403.
//
//   VITE_MOCK_API=false npx react-router dev --port 5199 --strictPort
//   node .pr/apps-org-not-enabled/evidence.mjs <out.png> [listStatus=403]
import { createRequire } from "node:module";

const require = createRequire(`${process.cwd()}/package.json`);
const { chromium } = require("playwright");

const [out = "after.png", listStatus = "403"] = process.argv.slice(2);
const CANVAS = "http://127.0.0.1:5199";
const CLOUD = "https://app.example.test";
const backend = {
  id: "cloud",
  name: "OpenHands Cloud",
  host: CLOUD,
  apiKey: "test-key",
  kind: "cloud",
};

const json = (body, status = 200) => ({
  status,
  contentType: "application/json",
  headers: {
    "access-control-allow-origin": "*",
    "access-control-allow-headers": "*",
    "access-control-allow-methods": "*",
  },
  body: JSON.stringify(body),
});

// PLAYWRIGHT_CHROMIUM: a cached headless shell when the pinned one is absent.
const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
});
const page = await browser.newPage({
  viewport: { width: 1280, height: 760 },
  deviceScaleFactor: 2,
});
if (process.env.DEBUG_EVIDENCE) {
  page.on("pageerror", (error) => console.log("PAGEERROR", error.stack));
  page.on("console", (message) => {
    if (message.type() === "error") console.log("CONSOLE", message.text());
  });
}
await page.addInitScript((seed) => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem("openhands-sidebar-onboarding-checklist-dismissed", "true");
  localStorage.setItem("openhands-backends", JSON.stringify([seed]));
  const selection = JSON.stringify({ backendId: seed.id, orgId: "org-1" });
  localStorage.setItem("openhands-active-backend", selection);
  sessionStorage.setItem("openhands-active-backend", selection);
}, backend);

await page.route(`${CLOUD}/**`, (route) => {
  const request = route.request();
  if (request.method() === "OPTIONS") return route.fulfill(json({}));
  const { pathname } = new URL(request.url());
  if (process.env.DEBUG_EVIDENCE) console.log(request.method(), pathname);
  if (pathname === "/api/v1/web-client/config") {
    return route.fulfill(
      json({
        app_mode: "saas",
        providers_configured: [],
        feature_flags: { enable_canvas_apps: true },
      }),
    );
  }
  if (pathname === "/api/organizations/org-1/me") {
    return route.fulfill(
      json({
        org_id: "org-1",
        user_id: "user-1",
        role: "member",
        permissions: ["view_org_settings"],
      }),
    );
  }
  if (pathname === "/api/organizations/org-1/canvas-extensions/installed") {
    return route.fulfill(
      json(
        { detail: "Agent Canvas Apps are not turned on for this organization." },
        Number(listStatus),
      ),
    );
  }
  if (pathname === "/api/organizations") {
    return route.fulfill(
      json({ items: [{ id: "org-1", name: "Acme" }], current_org_id: "org-1" }),
    );
  }
  if (pathname.endsWith("/search")) {
    return route.fulfill(json({ items: [], next_page_id: null }));
  }
  if (pathname.endsWith("profiles")) {
    return route.fulfill(json({ profiles: [], items: [] }));
  }
  return route.fulfill(json({}));
});

await page.goto(`${CANVAS}/apps`);
await page
  .getByTestId("canvas-extensions-screen")
  .waitFor({ timeout: 60_000 })
  .catch(async (error) => {
    await page.screenshot({ path: `${out}.debug.png` });
    throw error;
  });
await page.waitForTimeout(4000);
const confirm = page.getByRole("button", { name: "Confirm preferences" });
if (await confirm.isVisible().catch(() => false)) {
  await confirm.click();
  await page.waitForTimeout(500);
}
await page.screenshot({ path: out });
await browser.close();
