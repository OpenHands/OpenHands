// Opens the Model Router "…" menu on /settings/meta-llm, then checks focus,
// Escape and a second click on the same button. The page only exists on a Cloud
// organization, so the script serves one with a single router itself. Run it on `main`
// and on this branch; the screenshot is taken after the second click.
//
//   npm run make-i18n
//   VITE_MOCK_API=true npx react-router dev --port 5199 --strictPort
//   node .pr/settings-actions-menu/capture.mjs <out.png> [baseUrl]
//
// PLAYWRIGHT_CHROMIUM may point at a cached headless shell when the build
// Playwright pins is not installed.
import { createServer } from "node:http";
import { createRequire } from "node:module";

const require = createRequire(`${process.cwd()}/package.json`);
const { chromium } = require("playwright");
const [out = "after.png", base = "http://localhost:5199"] =
  process.argv.slice(2);

const cloud = createServer((req, res) => {
  const cors = {
    "Access-Control-Allow-Origin": req.headers.origin ?? "*",
    "Access-Control-Allow-Headers":
      req.headers["access-control-request-headers"] ?? "*",
    "Access-Control-Allow-Methods": "*",
    "Access-Control-Allow-Credentials": "true",
  };
  if (req.method === "OPTIONS") return res.writeHead(204, cors).end();
  const body = req.url.endsWith("/meta-profiles")
    ? {
        meta_profiles: [
          { name: "balanced", classifier_model: "Fast", num_classes: 2 },
        ],
        active_meta_profile: "balanced",
      }
    : req.url.startsWith("/api/organizations?") ||
        req.url === "/api/organizations"
      ? { items: [{ id: "org-1", name: "Acme" }], current_org_id: "org-1" }
      : null;
  return res
    .writeHead(body ? 200 : 404, {
      ...cors,
      "Content-Type": "application/json",
    })
    .end(JSON.stringify(body ?? { detail: "not stubbed" }));
});
await new Promise((resolve) => cloud.listen(0, "127.0.0.1", resolve));
const cloudHost = `http://127.0.0.1:${cloud.address().port}`;

const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
});
const context = await browser.newContext({
  viewport: { width: 1000, height: 620 },
  reducedMotion: "reduce",
});
await context.addInitScript((host) => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      { id: "mock-cloud", name: "Acme", host, apiKey: "mock", kind: "cloud" },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "mock-cloud", orgId: "org-1" }),
  );
}, cloudHost);

const page = await context.newPage();
await page.goto(`${base}/settings/meta-llm`, { waitUntil: "domcontentloaded" });

const trigger = page.getByTestId("meta-profile-menu-trigger-balanced");
const menu = page.getByTestId("meta-profile-actions-menu");
const focused = () =>
  page.evaluate(
    () => document.activeElement?.getAttribute("data-testid") ?? "body",
  );
await trigger.scrollIntoViewIfNeeded();

await trigger.click();
await menu.waitFor();
console.log("first click:  menu open, focus on", await focused());
const box = await menu.boundingBox();
console.log("geometry:    ", JSON.stringify(box));
await page.screenshot({ path: out.replace(".png", "-open.png") });

await page.keyboard.press("Escape");
await menu.waitFor({ state: "hidden" });
console.log("Escape:       menu closed, focus on", await focused());

await trigger.click();
await menu.waitFor();
await trigger.click();
await page.waitForTimeout(500);
console.log(
  "second click: menu",
  (await menu.isVisible()) ? "still open" : "closed",
);
await page.screenshot({ path: out });
await browser.close();
cloud.close();
