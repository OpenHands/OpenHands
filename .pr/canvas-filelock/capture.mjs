// Screenshot of the running Canvas image, used for running-canvas.png.
// Usage: node .pr/canvas-filelock/capture.mjs <base-url> <out.png>
// The image must already run, e.g.
//   docker run -d -p 127.0.0.1:18878:8000 -e AGENT_CANVAS_ALLOW_LAN_SESSION_KEY=true <image>
import { chromium } from "playwright";

const [base = "http://127.0.0.1:18878", out = "running-canvas.png"] =
  process.argv.slice(2);

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
await page.goto(`${base}/canvas/`, { waitUntil: "networkidle" });

// Wait for the app to replace the loading spinner, then dismiss the telemetry
// consent and onboarding screens as they appear.
await page.getByRole("button").first().waitFor({ timeout: 60_000 });
for (let step = 0; step < 6; step++) {
  await page.waitForTimeout(1500);
  const button = page
    .getByRole("button", { name: /skip for now|decline|no thanks|confirm/i })
    .first();
  if (!(await button.isVisible().catch(() => false))) break;
  console.log(`dismiss: ${(await button.innerText()).trim()}`);
  await button.click();
}
await page.waitForTimeout(2000);

await page.screenshot({ path: out, fullPage: false });
console.log(`saved ${out} from ${page.url()}`);
await browser.close();
