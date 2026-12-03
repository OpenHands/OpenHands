// Screenshots of added marketplaces against a real agent-server that serves
// /api/marketplaces (software-agent-sdk #7225), no LLM involved.
// Usage: node .pr/marketplace-added-repos/evidence.mjs <canvasUrl> <agentServerUrl> <apiKey> <outDir>
import { createRequire } from "node:module";
import { existsSync, mkdirSync, readdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const require = createRequire(join(process.cwd(), "package.json"));
const { chromium } = require("playwright");

const [canvasUrl, serverUrl, apiKey, outDir] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });

const cache = join(homedir(), "Library/Caches/ms-playwright");
const shell = existsSync(cache)
  ? readdirSync(cache)
      .filter((name) => name.startsWith("chromium_headless_shell-"))
      .sort()
      .map((name) =>
        join(cache, name, "chrome-headless-shell-mac-arm64/chrome-headless-shell"),
      )
      .filter((path) => existsSync(path))
      .pop()
  : undefined;
const browser = await chromium.launch(shell ? { executablePath: shell } : {});
const page = await browser.newPage({ viewport: { width: 1440, height: 960 } });
await page.addInitScript(
  ([host, key]) => {
    const backend = { id: "e2e", name: "PR #7225 agent-server", host, apiKey: key, kind: "local" };
    localStorage.setItem("openhands-onboarded", "1");
    localStorage.setItem("openhands-backends", JSON.stringify([backend]));
    const selection = JSON.stringify({ backendId: backend.id, orgId: null });
    localStorage.setItem("openhands-active-backend", selection);
    sessionStorage.setItem("openhands-active-backend", selection);
    localStorage.setItem("openhands-sidebar-onboarding-checklist-dismissed", "true");
  },
  [serverUrl, apiKey],
);

const shot = async (name) => {
  await page.screenshot({ path: join(outDir, `${name}.png`) });
  console.log(`shot ${name}`);
};
const summary = () => page.getByTestId("marketplace-result-summary").textContent();

await page.goto(`${canvasUrl}/marketplace`, { waitUntil: "networkidle" });
try {
  const consent = page.getByTestId("confirm-telemetry-preferences");
  await consent.waitFor({ state: "visible", timeout: 8000 });
  await consent.click();
} catch {
  // No consent dialog.
}
await page.getByTestId("marketplace-picker-bar").waitFor({ timeout: 120000 });
await page.getByTestId("catalog-entry-mcp-github").waitFor({ timeout: 120000 });
console.log("all:", await summary());
await shot("01-all-marketplaces");

await page.getByTestId("marketplace-add-button").click();
await page.getByTestId("add-marketplace-source-input").fill("github:obra/superpowers");
await page.getByTestId("add-marketplace-submit").click();
await page.getByTestId("add-marketplace-modal").waitFor({ state: "detached", timeout: 120000 });
await page.getByTestId("catalog-entry-plugin-superpowers").waitFor({ timeout: 120000 });
console.log("superpowers selected:", await summary());
console.log(
  "blocked note:",
  await page.getByTestId("catalog-entry-blocked-plugin-superpowers").textContent(),
);
await shot("02-added-untrusted");

await page.getByTestId("marketplace-trust-control").getByRole("switch").click();
await page
  .getByTestId("catalog-entry-blocked-plugin-superpowers")
  .waitFor({ state: "detached", timeout: 30000 });
await shot("03-trusted");

await page.getByTestId("catalog-entry-action-plugin-superpowers").click();
await page
  .getByTestId("catalog-entry-installed-plugin-superpowers")
  .first()
  .waitFor({ timeout: 120000 });
console.log("installed pill shown");
await shot("04-installed");

await browser.close();
