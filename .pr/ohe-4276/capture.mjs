// Evidence capture for OHE-4276: Agent Canvas offers All Hands Mode only while
// the organization has it on.
//
// That needs a team organization on a cloud backend with service accounts, an
// automation service that advertises `allHandsMode`, and an Enterprise server
// that reports the Super Admin flag and the organization's setting. The mock
// API has none of those, so this script registers the mock server as a cloud
// backend and answers these requests the way such a deployment would:
//   - GET /api/organizations/org-1/me                an admin of a team org
//   - GET /api/v1/web-client/config                  service accounts on, and the Super Admin flag
//   - GET /api/organizations                         the org, with its All Hands Mode setting
//   - GET /api/organizations/org-1/service-accounts  one service account
//   - GET /api/automation/v1/capabilities            the mock's, plus the features
//   - GET /api/automation/v1/{id}                    a seeded automation, returned as one that
//                                                    runs as the service account with the mode on
// Everything else is the unmodified mock API.
//
// Each page load picks its state with `?allHands=`:
//   instance-off  the Super Admin flag is off
//   org-off       the flag is on, the organization has the mode off
//   on            both are on
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3198
// Usage: node .pr/ohe-4276/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3198";
const output = process.argv[3] ?? ".pr/ohe-4276";
await mkdir(output, { recursive: true });

// "Nightly Security Pass" in the mock API's seed data.
const AUTOMATION_ID = "a1000000-0000-0000-0000-000000000002";

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 960 } });
page.setDefaultTimeout(20000);

await page.addInitScript((automationId) => {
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

  // The state survives the app's own navigation within a page load.
  const requested = new URL(location.href).searchParams.get("allHands");
  if (requested) sessionStorage.setItem("allHands", requested);
  const state = () => sessionStorage.getItem("allHands") ?? "instance-off";

  const SERVICE_ACCOUNT_ID = "9c1b7d52-6e3a-4f08-8a41-2d5e7f9b0c63";
  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  const mockFetch = window.fetch.bind(window);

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
    if (pathname === "/api/v1/web-client/config") {
      const response = await mockFetch(request);
      const config = response.ok ? await response.json() : {};
      return json({
        ...config,
        feature_flags: {
          ...config.feature_flags,
          enable_service_accounts: true,
          enable_all_hands_mode: state() !== "instance-off",
        },
      });
    }
    if (pathname === "/api/organizations") {
      return json({
        items: [
          {
            id: "org-1",
            name: "Acme Corp",
            is_personal: false,
            enable_all_hands_mode: state() === "on",
          },
        ],
        current_org_id: "org-1",
      });
    }
    if (pathname === "/api/organizations/org-1/service-accounts") {
      return json({
        items: [
          {
            id: SERVICE_ACCOUNT_ID,
            org_id: "org-1",
            name: "nightly-triage",
            is_disabled: false,
          },
        ],
        next_page_id: null,
      });
    }
    if (pathname === "/api/automation/v1/capabilities") {
      const capabilities = await (await mockFetch(request)).json();
      return json({
        ...capabilities,
        features: [
          ...(capabilities.features ?? []),
          "serviceAccountRunAs",
          "allHandsMode",
        ],
      });
    }
    if (
      request.method === "GET" &&
      pathname === `/api/automation/v1/${automationId}`
    ) {
      const response = await mockFetch(request);
      if (!response.ok) return response;
      return json({
        ...(await response.json()),
        user_id: SERVICE_ACCOUNT_ID,
        run_as_kind: "service",
        created_by_user_id: "user-1",
        all_hands_mode: true,
        keep_alive: true,
      });
    }
    return mockFetch(request);
  };
}, AUTOMATION_ID);

const dismissConsent = async () => {
  const consent = page.getByRole("button", { name: /Confirm preferences/ });
  if (await consent.isVisible().catch(() => false)) {
    await consent.click();
    await page.waitForTimeout(500);
  }
};

/** Opens the setup form in `state` and picks the service account. */
const openSetupForm = async (state) => {
  await page.goto(`${baseUrl}/automations/setup?allHands=${state}`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByTestId("automation-setup-name").waitFor();
  await page.waitForTimeout(2000);
  await dismissConsent();
  await page.getByTestId("automation-setup-name").fill("Nightly issue triage");
  await page
    .getByTestId("automation-setup-prompt")
    .fill("Triage the issues opened in the last 24 hours and post a summary.");
  const runAs = page.getByTestId("automation-setup-run-as");
  await runAs.scrollIntoViewIfNeeded();
  await runAs.selectOption({ label: "nightly-triage" });
  // Long enough for the config and the org list to answer.
  await page.waitForTimeout(2000);
  return page.getByTestId("automation-setup-all-hands-mode");
};

/** Opens the seeded automation's detail page in `state`. */
const openDetailPage = async (state) => {
  await page.goto(`${baseUrl}/automations/${AUTOMATION_ID}?allHands=${state}`, {
    waitUntil: "domcontentloaded",
  });
  const settings = page.getByTestId("automation-settings-section");
  await settings.waitFor();
  await page.waitForTimeout(2000);
  await dismissConsent();
  await settings.scrollIntoViewIfNeeded();
  return (await settings.innerText()).split("\n").filter(Boolean).join(" | ");
};

try {
  // 1. The setup form of an automation that runs as a service account.
  let toggle = await openSetupForm("instance-off");
  console.log("Super Admin flag off: toggles offered", await toggle.count());
  await page.screenshot({ path: `${output}/01-setup-instance-flag-off.png` });

  toggle = await openSetupForm("org-off");
  console.log("organization off: toggles offered", await toggle.count());
  await page.screenshot({ path: `${output}/02-setup-organization-off.png` });

  toggle = await openSetupForm("on");
  await toggle.waitFor({ state: "attached" });
  console.log(
    "organization on: toggles offered",
    await toggle.count(),
    "| off by default",
    !(await toggle.isChecked()),
  );
  await toggle.locator("xpath=ancestor::label").scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${output}/03-setup-organization-on.png` });

  // 2. The detail page of an automation whose own setting is on.
  console.log("detail, organization on:", await openDetailPage("on"));
  await page.screenshot({ path: `${output}/04-detail-organization-on.png` });

  console.log("detail, organization off:", await openDetailPage("org-off"));
  await page.screenshot({ path: `${output}/05-detail-organization-off.png` });
} finally {
  await browser.close();
}
