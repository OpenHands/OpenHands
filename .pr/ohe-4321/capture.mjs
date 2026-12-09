// Evidence capture for OHE-4321: the notice a conversation shows when its
// Agent Profile asked for a workspace in an existing sandbox and none could be
// reused, and the sandbox an automation run used.
//
// Both need a cloud backend. The mock API is not one, so this script registers
// the mock server as a cloud backend and answers these requests the way such a
// deployment would:
//   - GET  /api/v1/app-conversations/start-tasks  a start task that reports
//     `sandbox_reuse_fallback: true`, first waiting for its sandbox, then
//     preparing the workspace
//   - GET  /api/organizations/org-1/me            a member who manages automations
//   - GET  /api/automation/v1/{id}/runs           two runs that used one sandbox
//   - GET  /api/keys/current, /api/organizations  the key's organization
//   - the conversation, secret, skill and profile lists, empty
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3321
// Usage: node .pr/ohe-4321/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3321";
const output = process.argv[3] ?? ".pr/ohe-4321";
await mkdir(output, { recursive: true });

const TASK_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
page.setDefaultTimeout(20000);

await page.addInitScript((taskId) => {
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
  // The start task as the backend reports it for a profile set to "New
  // workspace in an existing sandbox" when no sandbox could be reused. The
  // script moves it on by setting `window.startTaskStatus`.
  const startTask = () => ({
    id: taskId,
    created_by_user_id: "user-1",
    status: window.startTaskStatus ?? "WAITING_FOR_SANDBOX",
    detail: null,
    app_conversation_id: null,
    sandbox_id: SANDBOX_ID,
    sandbox_from_warm_pool: false,
    sandbox_reuse_fallback: true,
    agent_server_url: null,
    request: {},
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  });
  const mockFetch = window.fetch.bind(window);

  window.fetch = async (input, init) => {
    const request = new Request(input, init);
    const { pathname } = new URL(request.url);

    if (pathname === "/api/v1/app-conversations/start-tasks") {
      return json([startTask()]);
    }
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
    if (/^\/api\/automation\/v1\/[0-9a-f-]{36}\/runs$/.test(pathname)) {
      return json({
        runs: [
          run("run-2", "2026-12-09T02:00:04.000Z", "2026-12-09T02:03:41.000Z"),
          run("run-1", "2026-12-08T02:00:05.000Z", "2026-12-08T02:09:12.000Z"),
        ],
        total: 2,
        status_counts: { COMPLETED: 2 },
      });
    }
    return mockFetch(request);
  };
}, TASK_ID);

// Toasts sit over the header.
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
  // 1. A conversation that had no sandbox to reuse says so while it starts.
  await page.goto(`${baseUrl}/conversations/task-${TASK_ID}`, {
    waitUntil: "domcontentloaded",
  });
  const notice = page.getByText("No sandbox to reuse, starting a new one");
  await notice.first().waitFor();
  await dismissConsent();
  await page.waitForTimeout(500);
  console.log(
    "while waiting for the sandbox:",
    await page.getByTestId("event-group-toggle").first().innerText(),
  );
  await page.screenshot({ path: `${output}/01-no-sandbox-to-reuse.png` });

  // 2. Once the sandbox is up, the startup details keep the reason.
  await page.evaluate(() => {
    window.startTaskStatus = "PREPARING_REPOSITORY";
  });
  await page.getByText("Preparing workspace").first().waitFor();
  const details = page.getByTestId("session-activity-details").first();
  if (!(await details.isVisible().catch(() => false))) {
    await page.getByTestId("event-group-toggle").first().click();
  }
  await details.waitFor();
  const expand = details.getByRole("button").first();
  if (
    (await expand.count()) > 0 &&
    (await expand.getAttribute("aria-expanded")) === "false"
  ) {
    await expand.click();
  }
  await page
    .getByText("New sandbox startup (none to reuse)")
    .first()
    .waitFor();
  await page.waitForTimeout(300);
  console.log(
    "startup details:",
    (await details.innerText()).split("\n").filter(Boolean).join(" | "),
  );
  await page.screenshot({ path: `${output}/02-startup-details.png` });

  // 3. The sandbox an automation run used.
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
  await page.getByTestId("automation-setup-create").click({ force: true });
  await page.waitForURL(/\/automations\/[0-9a-f-]{36}/, { timeout: 15000 });
  await page.getByTestId("automation-settings-section").waitFor();
  // The "created" toast opens under the pointer, which keeps it up.
  await page.mouse.move(640, 400);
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
  await page.screenshot({ path: `${output}/03-run-sandbox-id.png` });
} finally {
  await browser.close();
}
