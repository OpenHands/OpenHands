// DRAFT 2: see ../factory-metrics/DRAFTS.md for how the drafts differ.
import { chromium } from "playwright";
const [url, out, width = "1440"] = process.argv.slice(2);
const b = await chromium.launch({ executablePath: "/usr/bin/chromium" });
const p = await b.newPage({ viewport: { width: Number(width), height: 1100 }, colorScheme: "dark" });
await p.addInitScript(() => {
  for (const [k, v] of [["analytics-consent","false"],["openhands-telemetry-consent","denied"],["openhands-telemetry-first-use","true"],["openhands-onboarded","1"]]) localStorage.setItem(k, v);
  localStorage.setItem("openhands-backends", JSON.stringify([{ id: "default-local", name: "Local", host: location.origin, apiKey: "x", kind: "local" }]));
});
p.on("console", (m) => m.type() === "error" && console.log("console:", m.text().slice(0, 300)));
p.on("pageerror", (e) => console.log("pageerror:", e.message.slice(0, 300)));
await p.goto(url, { waitUntil: "networkidle", timeout: 90000 });
for (let i = 0; i < 24 && (await p.locator("[data-testid^=metric-card-], [data-testid=not-found-screen], nav").count()) === 0; i++) await p.waitForTimeout(5000);
console.log("cards:", await p.locator("[data-testid^=metric-card-]").count());
console.log("text:", (await p.locator("body").innerText()).slice(0, 400).replace(/\n/g, " | "));
const confirm = p.getByRole("button", { name: "Confirm preferences" });
if (await confirm.count()) { await confirm.click(); await p.waitForTimeout(1000); }
const main = p.locator("[data-testid=metric-card-grid]").locator("xpath=..");
await (await main.count() ? main.first() : p.locator("body")).screenshot({ path: out });
await b.close();
