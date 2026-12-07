// Usage: node shot.mjs <repo root> <url> <out.png>
// Opens the page in the repo's Playwright Chromium, declines the first-run
// usage-data prompt if it appears, and saves a screenshot of what follows.
import { createRequire } from "node:module";
import { join } from "node:path";

const [repo, url, out] = process.argv.slice(2);
const { chromium } = createRequire(join(repo, "package.json"))("playwright");

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
const failed = new Set();
page.on("response", (response) => {
  if (response.status() >= 500) {
    failed.add(`${response.status()} ${new URL(response.url()).pathname}`);
  }
});
await page.goto(url, { waitUntil: "domcontentloaded" });
await page.waitForTimeout(12_000);
const confirm = page.getByRole("button", { name: "Confirm preferences" });
if (await confirm.isVisible().catch(() => false)) {
  await page.getByRole("checkbox").first().uncheck();
  await confirm.click();
  await page.waitForTimeout(8_000);
}
await page.screenshot({ path: out, fullPage: false });
console.log(`browser saw ${failed.size} failing endpoints`, [...failed].slice(0, 4));
console.log(`saved ${out}`);
await browser.close();
