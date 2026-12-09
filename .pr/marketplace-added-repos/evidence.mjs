// Evidence for added marketplaces against a real agent-server that serves
// /api/marketplaces (software-agent-sdk 1.67.0), no LLM involved.
//
// Usage: node .pr/marketplace-added-repos/evidence.mjs <canvasUrl> <agentServerUrl> <apiKey> <outDir>
//
// Before running, on the agent-server:
// - turn on the `marketplace` experimental feature
//   (PATCH /api/settings/experimental/marketplace {"enabled": true});
// - copy demo/ to /tmp/oh-pr-demo and add demo/upstream as the trusted
//   marketplace `upstream-tools` and demo/team-tools as `team-tools`
//   (POST /api/marketplaces {"name", "source", "trusted": true});
// - install city-weather from upstream-tools
//   (POST /api/marketplaces/upstream-tools/install {"kind": "plugin", "name": "city-weather"}),
//   so the team-tools copy reads as installed from another source.
//
// Stills: the card grid, the Tavily panel and its credentials form, and the
// Replace panel. Video: add github:obra/superpowers, see the untrusted note in
// the panel, trust the marketplace, install from the panel.
import { createRequire } from "node:module";
import { existsSync, mkdirSync, readdirSync, renameSync } from "node:fs";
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
const viewport = { width: 1440, height: 960 };

async function openMarketplace(context) {
  await context.addInitScript(
    ([host, key]) => {
      const backend = { id: "e2e", name: "agent-server 1.67.0", host, apiKey: key, kind: "local" };
      localStorage.setItem("openhands-onboarded", "1");
      localStorage.setItem("openhands-backends", JSON.stringify([backend]));
      const selection = JSON.stringify({ backendId: backend.id, orgId: null });
      localStorage.setItem("openhands-active-backend", selection);
      sessionStorage.setItem("openhands-active-backend", selection);
      localStorage.setItem("openhands-sidebar-onboarding-checklist-dismissed", "true");
    },
    [serverUrl, apiKey],
  );
  const page = await context.newPage();
  await page.goto(`${canvasUrl}/marketplace`, { waitUntil: "networkidle" });
  try {
    const consent = page.getByTestId("confirm-telemetry-preferences");
    await consent.waitFor({ state: "visible", timeout: 8000 });
    await consent.click();
  } catch {
    // No consent dialog.
  }
  await page.getByTestId("marketplace-picker-bar").waitFor({ timeout: 120000 });
  return page;
}

const shot = async (page, name) => {
  await page.screenshot({ path: join(outDir, `${name}.png`) });
  console.log(`shot ${name}`);
};
const panel = (page) => page.getByTestId("marketplace-entry-panel");
const pick = async (page, name) => {
  await page.getByTestId("marketplace-picker").click();
  await page.getByRole("option", { name: new RegExp(`^${name} `) }).click();
  await page.getByRole("listbox").waitFor({ state: "detached" });
  await page.waitForTimeout(500);
};

// Stills.
{
  const context = await browser.newContext({ viewport });
  const page = await openMarketplace(context);
  await pick(page, "team-tools");
  await page.getByTestId("catalog-entry-mcp-tavily").waitFor({ timeout: 120000 });
  await shot(page, "01-card-grid");

  await page.getByTestId("catalog-entry-action-mcp-tavily").click();
  await panel(page).waitFor();
  await shot(page, "02-mcp-panel");
  await page.getByTestId("marketplace-entry-panel-action").click();
  await page.getByTestId("mcp-install-modal").waitFor({ timeout: 30000 });
  await page.getByTestId("mcp-install-field-TAVILY_API_KEY").waitFor({ timeout: 30000 });
  await shot(page, "03-mcp-credentials");
  await page.getByTestId("mcp-install-modal-close").click();

  await page.getByTestId("catalog-entry-action-plugin-city-weather").click();
  await page.getByTestId("marketplace-panel-other-source").waitFor();
  console.log("replace:", await page.getByTestId("marketplace-entry-panel-action").textContent());
  await shot(page, "04-replace-panel");
  await context.close();
}

// Video: add, blocked, trust, install.
{
  const context = await browser.newContext({
    viewport,
    recordVideo: { dir: outDir, size: viewport },
  });
  const page = await openMarketplace(context);
  await page.waitForTimeout(800);
  await page.getByTestId("marketplace-add-button").click();
  await page
    .getByTestId("add-marketplace-source-input")
    .pressSequentially("github:obra/superpowers", { delay: 40 });
  await page.waitForTimeout(600);
  await page.getByTestId("add-marketplace-submit").click();
  await page.getByTestId("add-marketplace-modal").waitFor({ state: "detached", timeout: 120000 });
  await page.getByTestId("catalog-entry-plugin-superpowers").waitFor({ timeout: 120000 });
  await page.waitForTimeout(1000);

  await page.getByTestId("catalog-entry-action-plugin-superpowers").click();
  await page.getByTestId("marketplace-panel-blocked").waitFor();
  console.log("blocked:", await page.getByTestId("marketplace-panel-blocked").textContent());
  await page.waitForTimeout(1500);
  await shot(page, "05-untrusted-panel");
  await page.getByTestId("marketplace-entry-panel-close").click();

  await page.getByTestId("marketplace-trust-control").getByRole("switch").click();
  await page.getByTestId("confirmation-modal").waitFor();
  await page.waitForTimeout(1500);
  await shot(page, "06-trust-confirmation");
  await page.getByTestId("confirm-button").click();
  await page.getByTestId("confirmation-modal").waitFor({ state: "detached" });
  await page.waitForTimeout(1000);

  await page.getByTestId("catalog-entry-action-plugin-superpowers").click();
  await panel(page).waitFor();
  await page.getByTestId("marketplace-panel-blocked").waitFor({ state: "detached" });
  await page.waitForTimeout(1000);
  await page.getByTestId("marketplace-entry-panel-action").click();
  await panel(page).waitFor({ state: "detached", timeout: 120000 });
  await page
    .getByTestId("catalog-entry-installed-plugin-superpowers")
    .first()
    .waitFor({ timeout: 120000 });
  await page.waitForTimeout(2000);
  await shot(page, "07-installed");

  const video = page.video();
  await context.close();
  renameSync(await video.path(), join(outDir, "add-trust-install.webm"));
  console.log("video add-trust-install.webm");
}

await browser.close();
