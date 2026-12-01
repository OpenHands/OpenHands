// Screenshots of Customize in Canvas mock mode (no backend, no LLM).
// Usage: node .pr/unified-marketplace/evidence.mjs <baseUrl> <outDir> <before|after>
import { createRequire } from "node:module";
import { existsSync, mkdirSync, readdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const require = createRequire(join(process.cwd(), "package.json"));
const { chromium } = require("playwright");

const [baseUrl, outDir, phase] = process.argv.slice(2);
mkdirSync(outDir, { recursive: true });

// Use a cached headless shell when the pinned one is not downloaded.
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
const page = await browser.newPage({
  viewport: { width: 1440, height: 960 },
  deviceScaleFactor: 1,
});
await page.addInitScript(() => {
  const backend = {
    id: "mock-local",
    name: "Mock local",
    host: location.origin,
    apiKey: "marketplace-dev",
    kind: "local",
  };
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem("openhands-backends", JSON.stringify([backend]));
  const selection = JSON.stringify({ backendId: backend.id, orgId: null });
  localStorage.setItem("openhands-active-backend", selection);
  sessionStorage.setItem("openhands-active-backend", selection);
  localStorage.setItem(
    "openhands-sidebar-onboarding-checklist-dismissed",
    "true",
  );
});

const dismissConsent = async () => {
  const consent = page.getByTestId("confirm-telemetry-preferences");
  try {
    await consent.waitFor({ state: "visible", timeout: 8000 });
    await consent.click();
  } catch {
    // The dialog did not appear.
  }
};
const shot = async (name) => {
  await page.screenshot({ path: join(outDir, `${name}.png`) });
  console.log(`shot ${name}`);
};

await page.goto(`${baseUrl}/customize`, { waitUntil: "networkidle" });
await dismissConsent();
await page.waitForTimeout(1500);
console.log(`${phase}: /customize lands on ${new URL(page.url()).pathname}`);

if (phase === "before") {
  await shot("before");
} else {
  await page.getByTestId("marketplace-kind-tabs").waitFor({ timeout: 60000 });
  console.log(
    "tabs:",
    await page.locator('[data-testid^="marketplace-tab-"]').allTextContents(),
  );
  console.log(
    "results:",
    await page.getByTestId("marketplace-result-summary").textContent(),
  );
  await shot("after");

  await page.getByTestId("marketplace-search-input").fill("github");
  await page.waitForTimeout(500);
  console.log(
    "search github:",
    await page.getByTestId("marketplace-result-summary").textContent(),
  );
  await shot("after-search");

  await page.getByTestId("marketplace-search-input").fill("linear");
  await page.getByTestId("catalog-entry-action-mcp-linear").click();
  await page.getByTestId("mcp-install-modal").waitFor();
  await shot("after-mcp-install");
}

await browser.close();
