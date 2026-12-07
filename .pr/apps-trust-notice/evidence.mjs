// Screenshots the trust notice on the Apps page (mock API).
//
//   VITE_MOCK_API=true npx react-router dev --port 5199 --strictPort
//   node .pr/apps-trust-notice/evidence.mjs <out.png>
import { createRequire } from "node:module";

const require = createRequire(`${process.cwd()}/package.json`);
const { chromium } = require("playwright");

const [out = "after.png"] = process.argv.slice(2);
const CANVAS = "http://127.0.0.1:5199";

const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
});
const page = await browser.newPage({
  viewport: { width: 1280, height: 640 },
  deviceScaleFactor: 2,
});
await page.addInitScript((origin) => {
  const backend = { id: "local", name: "Local", host: origin, apiKey: "test", kind: "local" };
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem("openhands-sidebar-onboarding-checklist-dismissed", "true");
  localStorage.setItem("openhands-backends", JSON.stringify([backend]));
  const selection = JSON.stringify({ backendId: "local" });
  localStorage.setItem("openhands-active-backend", selection);
  sessionStorage.setItem("openhands-active-backend", selection);
}, CANVAS);

await page.goto(`${CANVAS}/apps`);
const notice = page.locator("div.border-warning\\/40");
await notice.waitFor({ timeout: 60_000 });
console.log(await notice.innerText());
await page.screenshot({ path: out, fullPage: false });
await browser.close();
