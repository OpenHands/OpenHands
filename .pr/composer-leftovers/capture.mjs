// Screenshots the composer's agent/model picker, its + menu and Home's
// workspace chip on the mock API, with two LLM profiles saved. Run it on `main` and on this branch: the two
// images should match.
//
//   npm run make-i18n
//   VITE_MOCK_API=true npx react-router dev --port 5199 --strictPort
//   node .pr/composer-leftovers/capture.mjs <out.png> [baseUrl]
//
// PLAYWRIGHT_CHROMIUM may point at a cached headless shell when the build
// Playwright pins is not installed.
import { createRequire } from "node:module";

const require = createRequire(`${process.cwd()}/package.json`);
const { chromium } = require("playwright");
const [out = "after.png", base = "http://127.0.0.1:5199"] =
  process.argv.slice(2);

const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
});
const context = await browser.newContext({
  viewport: { width: 1000, height: 620 },
  reducedMotion: "reduce",
});
await context.addInitScript(() => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      {
        id: "mock-local",
        name: "Mock backend",
        host: location.origin,
        apiKey: "mock",
        kind: "local",
      },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "mock-local" }),
  );
});

const shots = [];
for (const [label, trigger, menu] of [
  [
    "agent/model picker",
    "chat-input-agent-model-picker",
    "chat-input-agent-model-popover",
  ],
  ["+ menu", "chat-plus-button", "tools-context-menu"],
  ["workspace chip", "open-workspace-button", null],
]) {
  const page = await context.newPage();
  await page.goto(base, { waitUntil: "domcontentloaded" });
  const launcher = page.getByTestId("home-chat-launcher");
  await launcher.getByTestId("chat-input-agent-model-picker").waitFor();
  // The mock settings start with no telemetry choice: decline.
  const consent = page.getByTestId("telemetry-consent-form");
  await consent.waitFor();
  await consent.getByRole("checkbox").uncheck({ force: true });
  await page.getByTestId("confirm-telemetry-preferences").click();
  await consent.waitFor({ state: "hidden" });
  // Save two LLM profiles and refresh the app's queries so Home reads them.
  await page.evaluate(async () => {
    const post = (path, body) =>
      fetch(`/api/profiles/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    for (const [name, model] of [
      ["Fast", "openai/gpt-4o-mini"],
      ["Smart", "anthropic/claude-opus-4-5"],
    ])
      await post(name, { llm: { model, api_key: "mock" } });
    await post("Fast/activate", {});
    const { queryClient } = await import("/src/query-client-config.ts");
    await queryClient.invalidateQueries();
  });
  await launcher
    .getByTestId("chat-input-agent-model-picker")
    .filter({ hasText: "Fast" })
    .waitFor();
  await page.waitForLoadState("networkidle");
  await launcher.getByTestId(trigger).click();
  if (menu) {
    await page.getByTestId(menu).waitFor();
    const ids = await page
      .getByTestId(menu)
      .locator("[data-testid]")
      .evaluateAll((nodes) => nodes.map((node) => node.dataset.testid));
    console.log(`${label}: ${ids.join(", ")}`);
  }
  await page.waitForTimeout(800);
  shots.push([label, (await page.screenshot()).toString("base64")]);
  await page.close();
}

// One image: the three shots stacked, each under its name.
const sheet = await context.newPage();
await sheet.setContent(
  `<body style="margin:0;background:#fff;font:600 18px system-ui;width:1000px">${shots
    .map(
      ([label, data]) =>
        `<p style="margin:12px">${label}</p><img style="display:block" src="data:image/png;base64,${data}">`,
    )
    .join("")}</body>`,
);
await sheet.screenshot({ path: out, fullPage: true });
await browser.close();
