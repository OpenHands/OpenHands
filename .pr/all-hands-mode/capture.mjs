// Evidence capture for OHE-3843: All Hands Mode on an automation that runs as
// a service account, and following up on its conversation from the shared
// view.
//
// Both need a team organization on a cloud backend with service accounts, an
// automation service that advertises `allHandsMode`, and an Enterprise server
// with the All Hands routes. The mock API has none of those, so this script
// registers the mock server as a cloud backend and answers these requests the
// way such a deployment would:
//   - GET  /api/organizations/org-1/me                  an admin of a team org
//   - GET  /api/v1/web-client/config                    service accounts on
//   - GET  /api/organizations/org-1/service-accounts    one service account
//   - GET  /api/automation/v1/capabilities              the mock's, plus the features
//   - an automation the form created                    returned as the service stores it
//   - GET  /api/shared-conversations, /api/shared-events/search
//   - POST /api/all-hands/conversations/{id}/heartbeat  viewers and follow-ups
//   - POST /api/all-hands/conversations/{id}/messages   queues the follow-up
//   - GET  /api/all-hands/conversations/{id}/audit      the audit log
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3198
// Usage: node .pr/all-hands-mode/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3198";
const output = process.argv[3] ?? ".pr/all-hands-mode";
await mkdir(output, { recursive: true });

const CONVERSATION_ID = "4f6d1c9e-2a5b-4c1d-9e7f-0b3a8d5c6e21";

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 960 } });
page.setDefaultTimeout(20000);

await page.addInitScript((conversationId) => {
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

  const SERVICE_ACCOUNT_ID = "9c1b7d52-6e3a-4f08-8a41-2d5e7f9b0c63";
  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  const message = (id, source, text, timestamp) => ({
    id,
    kind: "MessageEvent",
    timestamp,
    source,
    llm_message: {
      role: source === "user" ? "user" : "assistant",
      content: [{ type: "text", text }],
    },
    activated_skills: [],
    extended_content: [],
  });
  const events = [
    message(
      "event-prompt",
      "user",
      "Triage the issues opened in the last 24 hours and post a summary.",
      "2026-11-30T02:00:00.000Z",
    ),
    message(
      "event-summary",
      "agent",
      "I triaged 14 new issues. Three are duplicates of #1820, and two need a maintainer's decision before they can be scheduled.",
      "2026-11-30T02:06:00.000Z",
    ),
    message(
      "event-follow-up",
      "user",
      "Open a PR that closes the three duplicates and links them to #1820.",
      "2026-11-30T09:14:00.000Z",
    ),
    message(
      "event-pr",
      "agent",
      "Opened #1842, which closes #1836, #1838 and #1839 as duplicates of #1820.",
      "2026-11-30T09:17:00.000Z",
    ),
  ];
  // The follow-ups members sent, as the heartbeat reports them.
  const followUps = [
    {
      id: "0d0f6a51-55d0-4d0e-9b7e-6f1f2a3b4c5d",
      user_id: "user-1",
      email: "dev@example.com",
      status: "started",
      content: null,
      created_at: "2026-11-30T09:14:00.000Z",
      started_at: "2026-11-30T09:14:01.000Z",
      event_id: "event-follow-up",
    },
  ];
  const allHandsById = new Map();
  const mockFetch = window.fetch.bind(window);
  window.captured = [];

  window.fetch = async (input, init) => {
    const request = new Request(input, init);
    const { pathname } = new URL(request.url);
    const allHands = `/api/all-hands/conversations/${conversationId}`;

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
        },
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

    // The shared conversation and what members do in it.
    if (pathname === "/api/shared-conversations") {
      return json([
        {
          id: conversationId,
          created_by_user_id: SERVICE_ACCOUNT_ID,
          selected_repository: "acme/storefront",
          selected_branch: "main",
          git_provider: "github",
          title: "Nightly issue triage",
          pr_number: [],
          llm_model: "openhands/claude-sonnet-4-5",
          metrics: null,
          parent_conversation_id: null,
          sub_conversation_ids: [],
          created_at: "2026-11-30T02:00:00.000Z",
          updated_at: "2026-11-30T09:17:00.000Z",
        },
      ]);
    }
    if (pathname === "/api/shared-events/search") {
      return json({ items: events, next_page_id: null });
    }
    if (pathname === `${allHands}/heartbeat`) {
      return json({
        enabled: true,
        can_send: true,
        blocked_reason: null,
        can_view_audit: true,
        viewers: [
          { user_id: "user-1", email: "dev@example.com" },
          { user_id: "user-2", email: "lead@example.com" },
        ],
        messages: followUps,
      });
    }
    if (pathname === `${allHands}/messages`) {
      const body = await request.clone().json();
      window.captured.push(`POST ${pathname} ${JSON.stringify(body)}`);
      const queued = {
        id: "7a2c4e68-9b1d-4f3a-8c5e-1d2f3a4b5c6d",
        user_id: "user-1",
        email: "dev@example.com",
        status: "queued",
        content: body.text,
        created_at: new Date().toISOString(),
        started_at: null,
        event_id: null,
      };
      followUps.push(queued);
      return json(queued, 201);
    }
    if (pathname === `${allHands}/audit`) {
      const row = (id, type, email, at, messageId = null, eventId = null) => ({
        id,
        type,
        user_id: email === "dev@example.com" ? "user-1" : "user-2",
        email,
        message_id: messageId,
        event_id: eventId,
        created_at: at,
      });
      const first = followUps[0];
      return json({
        items: [
          row(1, "opened", "lead@example.com", "2026-11-30T08:55:12.000Z"),
          row(2, "opened", "dev@example.com", "2026-11-30T09:12:40.000Z"),
          row(3, "message_sent", "dev@example.com", first.created_at, first.id),
          row(
            4,
            "message_started",
            "dev@example.com",
            first.started_at,
            first.id,
            first.event_id,
          ),
        ],
        next_page_id: null,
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
      allHandsById.set(automation.id, requested.all_hands_mode === true);
    }
    if (!allHandsById.has(automation.id)) return response;
    return json(
      {
        ...automation,
        user_id: SERVICE_ACCOUNT_ID,
        run_as_kind: "service",
        all_hands_mode: allHandsById.get(automation.id),
        keep_alive: true,
      },
      response.status,
    );
  };
}, CONVERSATION_ID);

const dismissConsent = async () => {
  const consent = page.getByRole("button", { name: /Confirm preferences/ });
  if (await consent.isVisible().catch(() => false)) {
    await consent.click();
    await page.waitForTimeout(500);
  }
};

try {
  // 1. The setting on an automation that runs as a service account.
  await page.goto(`${baseUrl}/automations/setup`, {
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
  console.log(
    "offered while it runs as the caller:",
    await page.getByTestId("automation-setup-all-hands-mode").count(),
  );
  await runAs.selectOption({ label: "nightly-triage" });

  const allHands = page.getByTestId("automation-setup-all-hands-mode");
  await allHands.waitFor({ state: "attached" });
  const allHandsLabel = allHands.locator("xpath=ancestor::label");
  console.log("off by default:", !(await allHands.isChecked()));
  await allHandsLabel.click();
  await allHandsLabel.scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${output}/01-setup-all-hands-mode-on.png` });

  await page.getByTestId("automation-setup-create").click({ force: true });
  await page.waitForURL(/\/automations\/[0-9a-f-]{36}/, { timeout: 15000 });
  await page.getByTestId("automation-settings-section").waitFor();
  await page.waitForTimeout(1000);
  console.log("create request:", await page.evaluate(() => window.captured[0]));
  await page
    .getByTestId("automation-settings-section")
    .scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${output}/02-detail-all-hands-mode.png` });
  console.log(
    "detail settings:",
    (await page.getByTestId("automation-settings-section").innerText())
      .split("\n")
      .filter(Boolean)
      .join(" | "),
  );

  // 2. A member follows up on the conversation the automation started.
  await page.goto(`${baseUrl}/shared/conversations/${CONVERSATION_ID}`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByTestId("all-hands-composer").waitFor();
  await page.getByTestId("all-hands-viewers").waitFor();
  await page.waitForTimeout(1000);
  await dismissConsent();
  console.log(
    "viewers:",
    await page.getByTestId("all-hands-viewers").innerText(),
  );
  console.log(
    "authors:",
    await page.getByTestId("all-hands-author").allInnerTexts(),
  );
  await page.screenshot({ path: `${output}/03-shared-conversation.png` });

  await page
    .getByTestId("all-hands-message-input")
    .fill("Also label the three issues as duplicate.");
  await page.getByTestId("submit-button").click();
  await page.getByTestId("all-hands-pending-message").waitFor();
  await page.getByTestId("all-hands-pending-message").scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);
  console.log(
    "message request:",
    await page.evaluate(() => window.captured.at(-1)),
  );
  console.log(
    "pending:",
    (await page.getByTestId("all-hands-pending-message").innerText())
      .split("\n")
      .filter(Boolean)
      .join(" | "),
  );
  await page.screenshot({ path: `${output}/04-follow-up-queued.png` });

  // 3. An admin reads the audit log.
  await page.getByTestId("all-hands-audit-toggle").click();
  await page.getByTestId("all-hands-audit-event").first().waitFor();
  await page.waitForTimeout(500);
  console.log(
    "audit log:",
    (await page.getByTestId("all-hands-audit-event").allInnerTexts()).map(
      (text) => text.split("\n").filter(Boolean).join(" | "),
    ),
  );
  await page.screenshot({ path: `${output}/05-audit-log.png` });
} finally {
  await browser.close();
}
