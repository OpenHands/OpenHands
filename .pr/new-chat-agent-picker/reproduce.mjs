// Reproduction for #20509: New Chat loses the agent profile picker after
// visiting a conversation.
//
// Run from the repository root against a running local stack:
//   node .pr/new-chat-agent-picker/reproduce.mjs <out-dir> <tag> <canvas-url>
// e.g. node .pr/new-chat-agent-picker/reproduce.mjs out before http://127.0.0.1:3001
//
// The backend needs one saved LLM profile so the composer shows its pill.
import fs from "node:fs";
import { chromium } from "@playwright/test";

const [outDir, tag, baseUrl] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch({ channel: "chrome" });
const context = await browser.newContext({
  viewport: { width: 1280, height: 800 },
  recordVideo: {
    dir: `${outDir}/${tag}-video`,
    size: { width: 1280, height: 800 },
  },
});
await context.addInitScript(() => {
  localStorage.setItem("openhands-onboarded", "true");
});
const page = await context.newPage();

async function reportPicker(label) {
  const pill = page.getByTestId("chat-input-llm-profile").first();
  await pill.waitFor({ timeout: 45000 });
  await page.waitForTimeout(1500);
  const hasAgentIcon =
    (await page.getByTestId("chat-input-home-agent-icon").count()) > 0;
  await pill.click();
  await page.waitForTimeout(1200);
  const agentOptions = await page
    .locator('[data-testid^="chat-input-home-agent-profile-option-"]')
    .count();
  console.log(
    `${label} | path: ${new URL(page.url()).pathname} | agent icon: ${hasAgentIcon} | agent profile options: ${agentOptions}`,
  );
  await page.screenshot({ path: `${outDir}/${tag}-${label}.png` });
  await page.waitForTimeout(1500);
  await page.keyboard.press("Escape");
  await page.waitForTimeout(600);
}

await page.goto(`${baseUrl}/conversations`);
// A backend that has not recorded a telemetry choice asks first; decline it.
const confirmConsent = page.getByRole("button", {
  name: "Confirm preferences",
});
try {
  await confirmConsent.waitFor({ timeout: 15000 });
  const checkbox = page.getByRole("checkbox").first();
  if (await checkbox.isChecked()) await checkbox.uncheck();
  await confirmConsent.click();
  await page.waitForTimeout(1000);
} catch {
  // No consent dialog: the choice is already stored.
}

await reportPicker("1-fresh-new-chat");

await page.getByTestId("chat-input").first().click();
await page.keyboard.type("Say hello");
await page.keyboard.press("Enter");
await page.waitForURL(/\/conversations\/[^/]+/, { timeout: 60000 });
await page.waitForTimeout(6000);

await page.getByTestId("sidebar-conversations-link").click();
await page.waitForURL(/\/conversations$/);
await reportPicker("3-back-on-new-chat");

await context.close();
await browser.close();
