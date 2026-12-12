// Measure the pinned automation card's latest-run summary on a real Canvas
// page. The page, components, CSS and layout engine are this checkout's real
// code (Vite dev build behind the launcher); only the automation run and its
// conversation are supplied as fixtures so the card renders the exact state
// the bug needs: a run with BOTH a task summary and a conversation link.
//
// Usage: node measure.mjs <baseUrl> <outDir> <label>
import { chromium } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";

const [baseUrl, outDir, label] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });

const SUMMARY =
  "Blocked: no incident data sources were reachable; the digest needs credentials for the platform incident API before it can report on the error budget.";
const CONVERSATION_TITLE =
  "Weekly reliability digest for the platform team (prompt automation run)";
const now = new Date().toISOString();

const automation = {
  id: "auto-1",
  name: "Weekly reliability digest",
  prompt: "Summarize the weekly reliability digest for the platform team.",
  trigger: { type: "cron", schedule: "0 9 * * 1", timezone: "UTC" },
  enabled: true,
  created_at: now,
  updated_at: now,
};
const run = {
  id: "run-1",
  automation_id: "auto-1",
  status: "FAILED",
  created_at: now,
  started_at: now,
  completed_at: now,
  conversation_id: "conv-1",
  error_detail: SUMMARY,
};
const conversation = {
  id: "conv-1",
  title: CONVERSATION_TITLE,
  created_at: now,
  updated_at: now,
  execution_status: "finished",
  agent: {},
  workspace: {},
  selected_repository: null,
};

const browser = await chromium.launch();
const results = [];

for (const [width, height] of [
  [1440, 1000],
  [390, 844],
]) {
  const context = await browser.newContext({
    viewport: { width, height },
    deviceScaleFactor: 1,
  });
  await context.addInitScript(() => {
    window.localStorage.setItem("openhands-onboarded", "true");
    window.localStorage.setItem("analytics-consent", "false");
  });
  const page = await context.newPage();
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(e.message.slice(0, 300)));

  const json = (route, body, status = 200) =>
    route.fulfill({
      status,
      contentType: "application/json",
      body: JSON.stringify(body),
    });

  await page.route("**/api/automation/v1/telemetry/consent", (r) => json(r, {}));
  await page.route("**/api/automation/v1/capabilities", (r) => json(r, {}));
  await page.route("**/api/automation/v1?**", (r) =>
    json(r, { automations: [automation], total: 1 }),
  );
  await page.route("**/api/automation/v1/auto-1/runs**", (r) =>
    json(r, { runs: [run], total: 1 }),
  );
  await page.route("**/api/conversations?ids=**", (r) =>
    json(r, [conversation]),
  );
  await page.route("**/api/settings", async (r) => {
    if (r.request().method() === "GET") return r.continue();
    return r.fulfill({ status: 204, body: "" });
  });

  await page.goto(`${baseUrl}/`, { waitUntil: "domcontentloaded" });
  await page
    .getByTestId("running-automations-list")
    .waitFor({ timeout: 120_000 });
  await page.getByTestId("running-automation-menu-auto-1").click();
  await page.getByTestId("running-automation-pin-auto-1").click();

  const card = page.getByTestId("pinned-automations-dashboard");
  await card.waitFor({ timeout: 60_000 });
  const summary = card.getByText(/Blocked: no incident data sources/i).last();
  // `attached`, not `visible`: on the unfixed build the zero-basis summary has
  // no layout box, so Playwright reports it hidden even though it is in the DOM.
  await summary.waitFor({ state: "attached", timeout: 60_000 });
  await page.waitForTimeout(500);

  const measured = await summary.evaluate((el) => {
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    return {
      text: el.textContent,
      className: el.getAttribute("class"),
      width: Math.round(r.width * 100) / 100,
      maxWidth: cs.maxWidth,
      flexBasis: cs.flexBasis,
      truncated: el.scrollWidth > el.clientWidth,
    };
  });
  const link = card.locator('a[href^="/conversations/"]').first();
  const linkInfo =
    (await link.count()) > 0
      ? await link.evaluate((el) => {
          const r = el.getBoundingClientRect();
          return {
            href: el.getAttribute("href"),
            width: Math.round(r.width * 100) / 100,
            label: el.getAttribute("aria-label"),
          };
        })
      : null;

  await card.screenshot({
    path: `${outDir}/${label}-card-${width}x${height}.png`,
  });
  await page.screenshot({
    path: `${outDir}/${label}-page-${width}x${height}.png`,
  });

  results.push({
    viewport: `${width}x${height}`,
    summary: measured,
    conversationLink: linkInfo,
    pageErrors,
  });
  await context.close();
}

writeFileSync(
  `${outDir}/${label}-measurements.json`,
  JSON.stringify(results, null, 2),
);
console.log(JSON.stringify(results, null, 2));
await browser.close();
