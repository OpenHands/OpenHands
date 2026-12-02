// Evidence capture for issue #17108: stale repository search results after
// the input is cleared. Run against `npm run dev:mock` (or any dev server).
//
// Usage:
//   node .pr/repo-search-stale-results/capture.mjs [outPrefix]
//
// Prerequisite: `npm run dev:mock` on port 4399 AND `node stub-backend.mjs`
// on port 8000 (the vite proxy forwards unmocked /api/v1 calls there; the
// stub delays the repository search by SEARCH_DELAY_MS so the race is
// observable). It seeds a cloud backend, opens the "Open Repository" dialog
// on the home page, types a GitHub URL, clears the field while the search
// request is still in flight, then reopens the dropdown and prints the
// visible options. On unfixed code the stale "owner/repo" result is listed;
// on fixed code the dropdown shows its empty state instead.

import { chromium } from "playwright";

const OUT = process.argv[2] || "capture";
const SEARCH_DELAY_MS = 4000;
const REPO_URL = "https://github.com/owner/repo";

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });


await page.addInitScript(() => {
  localStorage.setItem("analytics-consent", "false");
  localStorage.setItem("openhands-telemetry-consent", "denied");
  localStorage.setItem("openhands-telemetry-first-use", "true");
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      {
        id: "cloud-evidence",
        name: "Cloud Evidence",
        host: window.location.origin,
        apiKey: "evidence-key",
        kind: "cloud",
      },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "cloud-evidence", orgId: "test-org" }),
  );
});

await page.goto("http://127.0.0.1:4399/", {
  waitUntil: "domcontentloaded",
  timeout: 120000,
});

await page
  .getByTestId("open-repository-button")
  .waitFor({ state: "visible", timeout: 120000 });
const confirm = page.getByTestId("confirm-telemetry-preferences");
if (await confirm.isVisible({ timeout: 3000 }).catch(() => false)) {
  await confirm.click();
  await page.waitForTimeout(400);
}

await page.getByTestId("open-repository-button").click();
const repoInput = page.getByTestId("git-repo-dropdown");
await repoInput.waitFor({ state: "visible", timeout: 30000 });

await repoInput.click();
await repoInput.fill(REPO_URL);
await page.waitForTimeout(700); // request in flight (SEARCH_DELAY_MS)
await repoInput.fill(""); // clear while the request is pending
await page.waitForTimeout(SEARCH_DELAY_MS + 2500); // stale response lands

await repoInput.click();
await page.waitForTimeout(800);
const items = await page
  .locator("[data-testid=git-repo-dropdown-menu]")
  .locator("[role=option], li")
  .allInnerTexts()
  .catch(() => []);
console.log("OPTIONS:", JSON.stringify(items));
await page.screenshot({ path: `${OUT}.png` });
await browser.close();
