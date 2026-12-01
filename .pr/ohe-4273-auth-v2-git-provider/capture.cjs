// Captures the Templates page of a self-hosted instance whose GitHub provider
// is defined under Super Admin > Auth Providers (OAuth v2 login) and connected.
//
// Start Canvas in mock API mode, then run this from the repo root:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3273
//   node .pr/ohe-4273-auth-v2-git-provider/capture.cjs <before|after>
//
// The mock API serves no such instance, so the script registers the mock
// server as a cloud backend and answers these requests itself: the web-client
// config (self-hosted, OAuth v2 login on, no provider from the environment),
// the git providers the instance defines, the connected providers in the
// settings, and the saved secrets, the GitHub installations and repositories
// and the conversations (none of any).
const { createRequire } = require("module");
const path = require("path");

const req = createRequire(path.resolve(__dirname, "../../package.json"));
const { chromium } = req("@playwright/test");

const BASE = process.env.CANVAS_URL ?? "http://localhost:3273";
const label = process.argv[2] ?? "after";
const card =
  '[data-testid="recommended-automation-card-cve-remediation-factory"]';
const pills =
  '[data-testid="recommended-automation-pills-cve-remediation-factory-wrap"]';
const notice = '[data-testid="provider-setup-notice"]';

function seedInstance() {
  localStorage.setItem("analytics-consent", "false");
  localStorage.setItem("openhands-telemetry-consent", "denied");
  localStorage.setItem("openhands-telemetry-first-use", "true");
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      {
        id: "ohe-mock",
        name: "OHE",
        host: window.location.origin,
        apiKey: "cloud-test-api-key",
        kind: "cloud",
      },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "ohe-mock", orgId: "test-org" }),
  );

  const json = (body) =>
    new Response(JSON.stringify(body), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  const realFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const url = typeof input === "string" ? input : input.url;
    const isRead = !init?.method || init.method === "GET";
    if (url.includes("/api/v1/web-client/config")) {
      const config = await (await realFetch(input, init)).json();
      return json({
        ...config,
        providers_configured: [],
        feature_flags: {
          ...config.feature_flags,
          deployment_mode: "self_hosted",
          enable_oauth_v2_login: true,
        },
      });
    }
    if (url.includes("/oauth/git-providers")) {
      return json([
        {
          id: 2,
          title: "Log in with GitHub",
          provider_type: "github",
          connected: true,
          needs_reconnect: false,
        },
      ]);
    }
    if (
      url.includes("/api/v1/secrets/search") ||
      url.includes("/api/v1/git/installations/search") ||
      url.includes("/api/v1/git/repositories/search") ||
      url.includes("/api/v1/app-conversations/search")
    ) {
      return json({ items: [], next_page_id: null });
    }
    if (url.endsWith("/api/v1/settings") && isRead) {
      const settings = await (await realFetch(input, init)).json();
      return json({ ...settings, provider_tokens_set: { github: null } });
    }
    return realFetch(input, init);
  };
}

(async () => {
  const browser = await chromium.launch({ channel: "chrome" });
  const context = await browser.newContext({
    viewport: { width: 1400, height: 900 },
  });
  await context.addInitScript(seedInstance);
  const page = await context.newPage();
  page.on("pageerror", (error) => console.log("PAGEERROR:", error.message));
  page.on("response", (response) => {
    if (response.status() >= 400) {
      console.log(
        "HTTP",
        response.status(),
        response.request().method(),
        response.url().replace(BASE, ""),
      );
    }
  });

  await page.goto(`${BASE}/automations/templates`);
  const consent = page.getByTestId("confirm-telemetry-preferences");
  if (await consent.isVisible({ timeout: 3000 }).catch(() => false)) {
    await consent.click();
  }
  await page.waitForSelector(card, { timeout: 60000 });
  await page.waitForTimeout(2000);
  console.log(
    `${label}: card pills ->`,
    (await page.locator(pills).innerText()).replace(/\s+/g, " "),
  );
  await page.screenshot({
    path: path.join(__dirname, `${label}-templates.png`),
  });

  await page.click(card);
  await page.waitForTimeout(3000);
  console.log(
    `${label}: after selecting the template -> notice shown:`,
    (await page.locator(notice).count()) > 0,
    "| path:",
    page.url().replace(BASE, ""),
  );
  await page.screenshot({
    path: path.join(__dirname, `${label}-selected.png`),
  });

  await browser.close();
})().catch((error) => {
  console.error("CAPTURE FAILED:", error);
  process.exit(1);
});
