// Screenshots of the factory Overview page on a running Canvas.
// node .pr/factory-overview/screenshots.mjs <origin> <api key> <factory id> <out dir> [section]
import { chromium } from "playwright";

const [origin, apiKey, factoryId, out, section = "overview"] =
  process.argv.slice(2);
const browser = await chromium.launch();
for (const [name, width, height] of [
  ["1440", 1440, 640],
  ["1280", 1280, 640],
  ["390", 390, 900],
]) {
  const context = await browser.newContext({ viewport: { width, height } });
  await context.addInitScript(
    ([host, key]) => {
      const backend = {
        id: "demo",
        name: "Local",
        host,
        apiKey: key,
        kind: "local",
      };
      localStorage.setItem("openhands-onboarded", "true");
      localStorage.setItem("openhands-backends", JSON.stringify([backend]));
      localStorage.setItem(
        "openhands-active-backend",
        JSON.stringify({ backendId: "demo" }),
      );
    },
    [origin, apiKey],
  );
  const page = await context.newPage();
  page.on("pageerror", (error) => console.log("pageerror", error.message));
  await page.goto(`${origin}/factories/${factoryId}`);
  if (section === "overview") {
    await page
      .locator('[data-testid="factory-navigation-overview"]:visible')
      .click();
    await page.waitForFunction(() =>
      [...document.querySelectorAll('[data-testid^="factory-overview-"]')].some(
        (value) => value.textContent !== "…",
      ),
    );
  } else {
    await page.waitForTimeout(4000);
  }
  const cards = await page.evaluate(() =>
    [...document.querySelectorAll('[data-testid^="factory-overview-"]')].map(
      (value) => {
        const { x, y, width, height } =
          value.parentElement.getBoundingClientRect();
        return `${value.dataset.testid.slice(17)}=${value.textContent} @${Math.round(x)},${Math.round(y)} ${Math.round(width)}x${Math.round(height)}`;
      },
    ),
  );
  console.log(name, new URL(page.url()).pathname, cards);
  await page.screenshot({ path: `${out}/${section}-${name}.png` });
  await context.close();
}
await browser.close();
