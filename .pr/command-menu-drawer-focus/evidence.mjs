// Phone-width repro for #20033 against the mock-API Canvas:
//   VITE_MOCK_API=true npx react-router dev --port 5199 --strictPort
//   node .pr/command-menu-drawer-focus/evidence.mjs <before|after>
import { chromium } from "playwright";

const name = process.argv[2] ?? "after";
const out = new URL(`./${name}.png`, import.meta.url).pathname;
const base = process.env.CANVAS_URL ?? "http://localhost:5199";

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || undefined,
});
const context = await browser.newContext({
  viewport: { width: 390, height: 844 },
  deviceScaleFactor: 2,
});
await context.addInitScript(() => {
  const backend = {
    id: "local",
    name: "Local",
    host: location.origin,
    apiKey: "",
    kind: "local",
  };
  const selection = JSON.stringify({ backendId: "local", orgId: null });
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem("openhands-backends", JSON.stringify([backend]));
  localStorage.setItem("openhands-active-backend", selection);
  sessionStorage.setItem("openhands-active-backend", selection);
  localStorage.setItem(
    "openhands-sidebar-onboarding-checklist-dismissed",
    "true",
  );
});
const page = await context.newPage();
await page.goto(`${base}/conversations`);

const consent = page.getByRole("button", { name: "Confirm preferences" });
await consent
  .waitFor({ state: "visible", timeout: 15_000 })
  .then(() => consent.click())
  .catch(() => {});

await page.getByTestId("sidebar-mobile-menu-toggle").click();
const drawer = page.getByTestId("sidebar-mobile-drawer");
await drawer.getByTestId("command-menu-trigger").click();
const search = page.getByTestId("command-menu").getByRole("combobox");
await search.waitFor();
await page.waitForTimeout(300);
await page.keyboard.type("secrets");
await page.waitForTimeout(300);

console.log(
  JSON.stringify({
    value: await search.inputValue(),
    activeElement: await page.evaluate(() =>
      document.activeElement?.outerHTML.slice(0, 80),
    ),
  }),
);
await page.screenshot({ path: out });

await page.keyboard.press("Enter");
await page.waitForURL("**/settings/secrets", { timeout: 10_000 }).catch(() => {});
console.log(
  JSON.stringify({
    urlAfterEnter: new URL(page.url()).pathname,
    menuOpenAfterEnter: await page.getByTestId("command-menu").isVisible(),
  }),
);
await browser.close();
