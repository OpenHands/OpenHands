/**
 * Evidence script for #17948 item 3: the automation detail route must issue
 * exactly one GET for a missing automation (404) instead of React Query's
 * default four attempts.
 *
 * Usage:
 *   node .pr/automation-404-evidence.mjs <baseURL> <label>
 * Example:
 *   node .pr/automation-404-evidence.mjs http://localhost:5173 after
 *
 * Outputs (next to this script):
 *   automation-404-<label>.png  — running Canvas not-found state
 *   automation-404-<label>.json — every detail request with timing/status
 *
 * The app runs against its MSW mock API (`npm run dev:mock`); the unknown
 * id below is answered 404 by src/mocks/automation-handlers.ts.
 */
import { chromium } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const [baseURL, label = "run"] = process.argv.slice(2);
if (!baseURL) {
  console.error("usage: node automation-404-evidence.mjs <baseURL> [label]");
  process.exit(2);
}

const HERE = dirname(fileURLToPath(import.meta.url));
mkdirSync(HERE, { recursive: true });

// Any uuid that is not in the mock's in-memory store yields a 404 detail.
const MISSING_ID = "00000000-0000-0000-0000-000000000404";
const DETAIL_PATH = `/api/automation/v1/${MISSING_ID}`;

const INIT = () => {
  const backend = {
    id: "local-1",
    name: "Local",
    host: "http://localhost:8000",
    apiKey: "session-key",
    kind: "local",
  };
  const selection = { backendId: "local-1", orgId: null };
  window.localStorage.setItem("openhands-onboarded", "1");
  window.localStorage.setItem("openhands-backends", JSON.stringify([backend]));
  window.localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify(selection),
  );
  window.sessionStorage.setItem(
    "openhands-active-backend",
    JSON.stringify(selection),
  );
  window.localStorage.setItem("openhands-telemetry-consent", "denied");
};

const browser = await chromium.launch({
  executablePath: "/usr/local/bin/chromium",
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const context = await browser.newContext({
  viewport: { width: 1440, height: 900 },
});
await context.addInitScript(INIT);
const page = await context.newPage();

/** @type {{t:number, status:number|null}[]} */
const calls = [];
const t0 = Date.now();

page.on("response", (res) => {
  const url = new URL(res.url());
  if (url.pathname.endsWith(DETAIL_PATH) && res.request().method() === "GET") {
    calls.push({ t: Date.now() - t0, status: res.status() });
  }
});

const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));

const target = `${baseURL.replace(/\/$/, "")}/automations/${MISSING_ID}`;
await page.goto(target, { waitUntil: "domcontentloaded", timeout: 60_000 });

const titleStart = Date.now();
await page
  .getByText("Automation not found", { exact: false })
  .first()
  .waitFor({ state: "visible", timeout: 45_000 });
const titleVisibleAt = Date.now() - t0;
const first404At = calls.find((c) => c.status === 404)?.t ?? null;
const latency = first404At === null ? null : titleVisibleAt - first404At;

// Render the recorded network summary as an in-page HUD so the before/after
// screenshots show the request count, not just the identical final state.
await page.evaluate(
  ({ label, calls, latency, titleVisibleAt }) => {
    const rows = calls
      .map(
        (c, i) =>
          `<div>#${i + 1}&nbsp;&nbsp;+${c.t}ms&nbsp;&nbsp;` +
          `<b style="color:${c.status === 404 ? "#ff8080" : "#8fd18f"}">` +
          `${c.status}</b></div>`,
      )
      .join("");
    const el = document.createElement("div");
    el.setAttribute("data-evidence-hud", "");
    el.style.cssText = [
      "position:fixed",
      "top:16px",
      "right:16px",
      "z-index:99999",
      "background:rgba(15,15,15,.94)",
      "border:1px solid #3a3a3a",
      "border-radius:10px",
      "padding:12px 14px",
      "font:12px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace",
      "color:#e8e8e8",
      "box-shadow:0 8px 28px rgba(0,0,0,.45)",
      "min-width:230px",
    ].join(";");
    el.innerHTML =
      `<div style="font-weight:700;margin-bottom:6px">` +
      `GET /automation/v1/&lt;missing id&gt; — ${label}</div>` +
      rows +
      `<div style="margin-top:8px;color:#bdbdbd">` +
      `not-found shown ${latency}ms after first 404</div>` +
      `<div style="color:#777">title at ${titleVisibleAt}ms (incl. compile)</div>`;
    document.body.appendChild(el);
  },
  { label, calls, latency, titleVisibleAt },
);

// Let any default retries fire (main backs off ~1s/2s/4s).
await page.waitForTimeout(8_000);

// The consent card is scoped to the seeded backend and ignores the global
// key on first run; opt out and dismiss it so the artifact shows the page.
const confirm = page.getByRole("button", { name: "Confirm preferences" });
if (await confirm.isVisible().catch(() => false)) {
  const checkbox = page.getByRole("checkbox").first();
  if (await checkbox.isChecked().catch(() => false)) {
    await checkbox.uncheck();
  }
  await confirm.click();
  await page.waitForTimeout(600);
}

const screenshot = join(HERE, `automation-404-${label}.png`);
await page.screenshot({ path: screenshot, fullPage: true });

const result = {
  label,
  target,
  first404AtMs: first404At,
  notFoundVisibleAtMs: titleVisibleAt,
  firstResponseToTitleMs:
    first404At === null ? null : titleVisibleAt - first404At,
  detailRequestCount: calls.length,
  calls,
  finalUrl: page.url(),
  pageErrors: errors,
  screenshot,
};
writeFileSync(
  join(HERE, `automation-404-${label}.json`),
  JSON.stringify(result, null, 2),
);

console.log(
  `[${label}] detail GETs=${calls.length} statuses=[${calls
    .map((c) => c.status)
    .join(",")}] titleAt=${titleVisibleAt}ms ` +
    `first404→title=${result.firstResponseToTitleMs}ms`,
);
if (errors.length) console.log("page errors:", errors.slice(0, 3));

await browser.close();

// Non-zero exit if the assertion for a fixed run is violated; the "before"
// run is expected to show 4 and is recorded without asserting.
if (process.env.EXPECT_REQUEST_COUNT) {
  const expected = Number(process.env.EXPECT_REQUEST_COUNT);
  if (calls.length !== expected) {
    console.error(`expected ${expected} requests, saw ${calls.length}`);
    process.exit(1);
  }
}
