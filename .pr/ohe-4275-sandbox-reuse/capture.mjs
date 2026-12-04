// Evidence capture for OHE-4275: the sandbox policy of an automation, the
// Reset sandbox action, and the sandbox a run used.
//
// All three need a cloud backend whose automation service advertises
// `sandboxReuse`. The mock API has neither, so this script registers the mock
// server as a cloud backend and answers these requests the way such a
// deployment would:
//   - GET  /api/organizations/org-1/me            a member who manages automations
//   - GET  /api/automation/v1/capabilities        the mock's, plus `sandboxReuse`
//   - an automation the form created              returned with the policy it sent
//   - GET  /api/automation/v1/{id}/runs           two runs that used one sandbox
//   - POST /api/automation/v1/{id}/reset-sandbox  204
//   - GET  /api/keys/current, /api/organizations  the key's organization
//   - the conversation, secret, skill and profile lists, empty
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3197
// Usage: node .pr/ohe-4275-sandbox-reuse/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3197";
const output = process.argv[3] ?? ".pr/ohe-4275-sandbox-reuse";
await mkdir(output, { recursive: true });

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 960 } });
page.setDefaultTimeout(20000);

await page.addInitScript(() => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      {
        id: "mock-team",
        name: "Mock team organization",
        host: location.origin,
        apiKey: "mock-api-key",
        kind: "cloud",
      },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "mock-team", orgId: "org-1" }),
  );
  localStorage.setItem("analytics-consent", "false");
  localStorage.setItem("openhands-telemetry-consent", "denied");
  localStorage.setItem("openhands-telemetry-first-use", "true");

  const SANDBOX_ID = "4Yq2mPz7Kc1RtXv9Bn3Ld8";
  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  const run = (id, startedAt, completedAt) => ({
    id,
    status: "COMPLETED",
    conversation_id: null,
    bash_command_id: `cmd-${id}`,
    sandbox_id: SANDBOX_ID,
    error_detail: null,
    started_at: startedAt,
    completed_at: completedAt,
  });
  const policyById = new Map();
  const mockFetch = window.fetch.bind(window);
  window.captured = [];

  window.fetch = async (input, init) => {
    const request = new Request(input, init);
    const { pathname } = new URL(request.url);

    if (pathname === "/api/organizations/org-1/me") {
      return json({
        org_id: "org-1",
        user_id: "user-1",
        role: "admin",
        permissions: ["view_automations", "manage_automations"],
      });
    }
    // Cloud requests the mock API does not serve directly. Answering them
    // keeps error toasts out of the pictures.
    if (pathname === "/api/keys/current") {
      return json({
        id: "mock-key",
        name: "Mock key",
        org_id: "org-1",
        user_id: "user-1",
        auth_type: "api_key",
      });
    }
    if (pathname === "/api/organizations") {
      return json({
        items: [
          { id: "org-1", name: "Mock team organization", is_personal: false },
        ],
        current_org_id: "org-1",
      });
    }
    if (pathname === "/api/automation/sdk-version") {
      return json({ version: "1.0.0" });
    }
    if (
      pathname === "/api/v1/app-conversations/search" ||
      pathname === "/api/v1/secrets/search" ||
      pathname === "/api/v1/skills/search"
    ) {
      return json({ items: [], next_page_id: null });
    }
    if (/^\/api\/organizations\/org-1\/(meta-)?profiles$/.test(pathname)) {
      return json({ profiles: [], active_profile: null });
    }
    if (pathname === "/api/automation/v1/capabilities") {
      const capabilities = await (await mockFetch(request)).json();
      return json({
        ...capabilities,
        features: [...(capabilities.features ?? []), "sandboxReuse"],
      });
    }
    if (
      /^\/api\/automation\/v1\/[0-9a-f-]{36}\/reset-sandbox$/.test(pathname)
    ) {
      window.captured.push(`${request.method} ${pathname}`);
      return new Response(null, { status: 204 });
    }
    const runsOf = pathname.match(
      /^\/api\/automation\/v1\/([0-9a-f-]{36})\/runs$/,
    )?.[1];
    if (runsOf && policyById.get(runsOf) === "reuse") {
      return json({
        runs: [
          run("run-2", "2026-12-04T02:00:04.000Z", "2026-12-04T02:03:41.000Z"),
          run("run-1", "2026-12-03T02:00:05.000Z", "2026-12-03T02:09:12.000Z"),
        ],
        total: 2,
        status_counts: { COMPLETED: 2 },
      });
    }

    // An automation the form creates comes back as the service stores it.
    const created =
      request.method === "POST" &&
      /^\/api\/automation\/v1(\/preset\/(prompt|plugin))?$/.test(pathname);
    const requested = created ? await request.clone().json() : null;
    const response = await mockFetch(request);
    const automationId = pathname.match(
      /^\/api\/automation\/v1\/([0-9a-f-]{36})$/,
    )?.[1];
    if (!response.ok || !(created || automationId)) return response;

    const automation = await response.clone().json();
    if (created) {
      window.captured.push(`POST ${pathname} ${JSON.stringify(requested)}`);
      policyById.set(automation.id, requested.sandbox_policy ?? "new");
    }
    if (!policyById.has(automation.id)) return response;
    return json(
      {
        ...automation,
        sandbox_policy: policyById.get(automation.id),
        keep_alive: null,
      },
      response.status,
    );
  };
});

// Toasts sit over the header, where the actions menu is.
const waitForToastsToClear = () =>
  page.waitForFunction(
    () => !document.querySelector("[data-rht-toaster]")?.textContent?.trim(),
    undefined,
    { timeout: 15000 },
  );

const dismissConsent = async () => {
  const consent = page.getByRole("button", { name: /Confirm preferences/ });
  if (await consent.isVisible().catch(() => false)) {
    await consent.click();
    await page.waitForTimeout(500);
  }
};

try {
  // 1. The policy in the setup form.
  await page.goto(`${baseUrl}/automations/setup`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByTestId("automation-setup-name").waitFor();
  await page.waitForTimeout(2000);
  await dismissConsent();

  await page.getByTestId("automation-setup-name").fill("Nightly build");
  await page
    .getByTestId("automation-setup-prompt")
    .fill("Build the project and report what broke since the last build.");

  const policy = page.getByTestId("automation-setup-sandbox-policy");
  await policy.scrollIntoViewIfNeeded();
  console.log("default policy:", await policy.inputValue());
  console.log("options:", await policy.locator("option").allInnerTexts());
  await policy.selectOption("reuse");
  await page.screenshot({ path: `${output}/01-setup-sandbox-policy.png` });

  await page.getByTestId("automation-setup-create").click({ force: true });
  await page.waitForURL(/\/automations\/[0-9a-f-]{36}/, { timeout: 15000 });
  await page.getByTestId("automation-settings-section").waitFor();
  await page.waitForTimeout(1000);
  console.log("create request:", await page.evaluate(() => window.captured[0]));

  // 2. The detail page: the policy, and the action that discards the sandbox.
  await page
    .getByTestId("automation-settings-section")
    .scrollIntoViewIfNeeded();
  console.log(
    "detail settings:",
    (await page.getByTestId("automation-settings-section").innerText())
      .split("\n")
      .filter(Boolean)
      .join(" | "),
  );
  await page.screenshot({ path: `${output}/02-detail-sandbox-policy.png` });

  await waitForToastsToClear();
  await page.getByLabel("Automation actions").click();
  await page.getByRole("button", { name: "Reset sandbox" }).waitFor();
  console.log(
    "keep-alive offered:",
    await page.getByRole("button", { name: /sandbox alive/i }).count(),
  );
  await page.screenshot({ path: `${output}/03-reset-sandbox-action.png` });

  await page.getByRole("button", { name: "Reset sandbox" }).click();
  await page.getByTestId("automation-reset-sandbox-confirm").waitFor();
  await page.waitForTimeout(300);
  await page.screenshot({ path: `${output}/04-reset-sandbox-confirm.png` });

  await page.getByTestId("automation-reset-sandbox-confirm").click();
  await page.getByText("Sandbox reset.").waitFor();
  console.log(
    "reset request:",
    await page.evaluate(() => window.captured.at(-1)),
  );
  await page.screenshot({ path: `${output}/05-reset-sandbox-done.png` });

  // 3. The sandbox a run used.
  await waitForToastsToClear();
  await page
    .getByRole("button", { name: /View logs for run/ })
    .first()
    .click();
  await page.getByTestId("automation-run-sandbox-id").waitFor();
  await page.waitForTimeout(500);
  console.log(
    "run sandbox:",
    await page.getByTestId("automation-run-sandbox-id").innerText(),
  );
  await page.screenshot({ path: `${output}/06-run-sandbox-id.png` });
} finally {
  await browser.close();
}
