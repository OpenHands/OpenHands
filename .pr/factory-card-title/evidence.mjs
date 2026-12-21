// Renames the "Runs" card on the mock factory's Overview, picks its "as of"
// footer, saves, and takes a screenshot of the saved page. Run against
// `VITE_MOCK_API=true npx react-router dev --port 5199 --strictPort`:
//   node .pr/factory-card-title/evidence.mjs <out.png>
import { chromium } from "playwright";

const BASE = "http://127.0.0.1:5199";
const FACTORY = "f1000000-0000-0000-0000-000000000001";
const out = process.argv[2];

// CHROMIUM_PATH: a cached headless shell when Playwright's own build is missing.
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || undefined,
});
const page = await browser.newPage({
  viewport: { width: 1280, height: 760 },
  deviceScaleFactor: 2,
});
await page.addInitScript(() => {
  const backend = { backendId: "mock", orgId: null };
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      { id: "mock", name: "Mock", host: location.origin, apiKey: "", kind: "local" },
    ]),
  );
  localStorage.setItem("openhands-active-backend", JSON.stringify(backend));
  sessionStorage.setItem("openhands-active-backend", JSON.stringify(backend));
});

await page.goto(`${BASE}/factories/${FACTORY}/overview`);
const confirm = page.getByRole("button", { name: "Confirm preferences" });
await confirm
  .waitFor({ state: "visible", timeout: 8000 })
  .then(() => confirm.click())
  .catch(() => {});

await page.getByRole("button", { name: "Edit layout" }).click();
await page.getByTestId("factory-card-options-platform:runs").click();
await page.getByTestId("factory-card-option-title").fill("All runs");
await page.getByTestId("factory-card-option-footer").selectOption("as_of");
await page.keyboard.press("Escape");
await page.getByRole("button", { name: "Save" }).click();
await page.getByRole("button", { name: "Edit layout" }).waitFor();

const saved = await page.evaluate(async (factory) => {
  const response = await fetch(
    `/api/automation/v1/factories/${factory}/pages/default`,
  );
  return (await response.json()).cards;
}, FACTORY);
console.log("saved page:", JSON.stringify(saved));
console.log(
  "runs card shows:",
  await page.getByTestId("factory-card-platform:runs").innerText(),
);
await page.getByTestId("factory-overview-grid").screenshot({ path: out });
await browser.close();
