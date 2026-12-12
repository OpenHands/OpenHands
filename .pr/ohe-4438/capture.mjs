// Evidence capture for OHE-4438: a conversation that another member shared
// with the organization opens inside the app shell, on the regular chat
// layout, with a read-only notice where the message input would be.
//
// Shared conversations exist only in a team organization on a cloud backend.
// The mock API has neither, so this script registers the mock server as a
// cloud backend and answers these requests the way such a deployment would:
//   - GET /api/organizations                      the team organization
//   - GET /api/organizations/org-1/me             a member of that organization
//   - GET /api/organizations/org-1/members/{id}   the member who shared a conversation
//   - GET /api/v1/app-conversations/search        the member's own conversations
//   - GET /api/v1/app-conversations?ids=          the owner lookup (misses for a shared one)
//   - GET /api/shared-conversations/search        what members shared with the org
//   - GET /api/shared-conversations?ids=          the shared conversation
//   - GET /api/shared-events/search               its events
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3438
// Usage: node .pr/ohe-4438/capture.mjs [baseUrl] [outputDir] [label]
// Run it once against `main` (label "before") and once against this branch
// (label "after").
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3438";
const output = process.argv[3] ?? ".pr/ohe-4438";
const label = process.argv[4] ?? "after";
await mkdir(output, { recursive: true });

const SHARED_ID = "33333333-3333-4333-8333-333333333333";
const SHARED_TITLE = "Fix Laminar IPv6 localhost connection";

function registerTeamOrganization() {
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

  const json = (body, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });
  const minutesAgo = (minutes) =>
    new Date(Date.now() - minutes * 60_000).toISOString();
  const conversation = (id, title, createdBy, updatedMinutesAgo, extra) => ({
    id,
    title,
    created_by_user_id: createdBy,
    sandbox_id: `sandbox-${id}`,
    selected_repository: null,
    selected_branch: null,
    git_provider: null,
    pr_number: [],
    llm_model: null,
    metrics: null,
    parent_conversation_id: null,
    sub_conversation_ids: [],
    created_at: minutesAgo(updatedMinutesAgo),
    updated_at: minutesAgo(updatedMinutesAgo),
    ...extra,
  });
  const emails = {
    "user-1": "dana.kim@acme.com",
    "user-2": "emma.chen@acme.com",
    "user-3": "liam.patel@acme.com",
  };

  const own = {
    ...conversation(
      "11111111-1111-4111-8111-111111111111",
      "Fix flaky checkout test",
      "user-1",
      12,
    ),
    execution_status: "finished",
    sandbox_status: "PAUSED",
    trigger: "gui",
  };
  const shared = [
    conversation(
      "33333333-3333-4333-8333-333333333333",
      "Fix Laminar IPv6 localhost connection",
      "user-2",
      60,
      {
        selected_repository: "acme/platform",
        selected_branch: "fix/laminar-ipv6",
        git_provider: "github",
        llm_model: "openhands/claude-sonnet-5",
      },
    ),
    conversation(
      "44444444-4444-4444-8444-444444444444",
      "API design review",
      "user-3",
      300,
    ),
  ];

  const message = (id, minute, source, text) => ({
    id,
    timestamp: minutesAgo(60 - minute),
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
      "event-1",
      0,
      "user",
      "Analytics fails to connect when localhost resolves to IPv6. Clone the repositories and share what you find before changing anything.",
    ),
    message(
      "event-2",
      1,
      "agent",
      "Cloning both repositories. While that runs, I will look for where the analytics host is configured.",
    ),
    {
      id: "event-3",
      timestamp: minutesAgo(58),
      source: "agent",
      thought: [{ type: "text", text: "Find the analytics host setting" }],
      thinking_blocks: [],
      action: {
        kind: "ExecuteBashAction",
        command: "grep -rn LMNR_BASE_URL charts/",
        is_input: false,
        timeout: null,
        reset: false,
      },
      tool_name: "execute_bash",
      tool_call_id: "call-1",
      tool_call: {
        id: "call-1",
        type: "function",
        function: {
          name: "execute_bash",
          arguments: JSON.stringify({
            command: "grep -rn LMNR_BASE_URL charts/",
          }),
        },
      },
      llm_response_id: "response-1",
      security_risk: "UNKNOWN",
    },
    {
      id: "event-4",
      timestamp: minutesAgo(57),
      source: "environment",
      tool_name: "execute_bash",
      tool_call_id: "call-1",
      observation: {
        kind: "ExecuteBashObservation",
        content: [
          {
            type: "text",
            text: "charts/openhands/values.yaml:412:  LMNR_BASE_URL: http://localhost\n",
          },
        ],
        command: "grep -rn LMNR_BASE_URL charts/",
        exit_code: 0,
        error: false,
        timeout: false,
        metadata: {
          exit_code: 0,
          pid: 1,
          username: "openhands",
          hostname: "sandbox",
          working_dir: "/workspace/project",
          py_interpreter_path: null,
          prefix: "",
          suffix: "",
        },
      },
      action_id: "event-3",
    },
    message(
      "event-5",
      5,
      "agent",
      "The chart points the client at http://localhost. On hosts that resolve localhost to ::1 first, the client connects over IPv6 while the service listens on 127.0.0.1 only, so the connection is refused.",
    ),
    message(
      "event-6",
      8,
      "user",
      "Which fix is the smallest: bind the service to both stacks, or pin the client?",
    ),
    message(
      "event-7",
      9,
      "agent",
      "Pinning the client to http://127.0.0.1 is a one-line change in values.yaml and needs no change to the service. Binding the service to both stacks also works, but it touches the deployment template and its probes.",
    ),
    message(
      "event-8",
      12,
      "agent",
      "Recommendation: change LMNR_BASE_URL to http://127.0.0.1 in the chart defaults, and note in the release notes that an override using localhost should be updated the same way.",
    ),
  ];

  window.answeredRequests = [];
  const mockFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const request = new Request(input, init);
    const { pathname, searchParams } = new URL(request.url);
    if (request.method !== "GET") return mockFetch(request);

    const answer = (body, status) => {
      window.answeredRequests.push(`GET ${pathname}`);
      return json(body, status);
    };
    const member = pathname.match(
      /^\/api\/organizations\/org-1\/members\/([^/]+)$/,
    );
    if (member) {
      const email = emails[member[1]];
      return email
        ? answer({
            org_id: "org-1",
            user_id: member[1],
            email,
            role: "member",
            status: "active",
          })
        : answer({ detail: "Member not found in this organization" }, 404);
    }
    switch (pathname) {
      case "/api/organizations":
        return answer({
          items: [
            {
              id: "org-1",
              name: "Mock team organization",
              is_personal: false,
              enable_shared_conversation_discovery: true,
            },
          ],
          current_org_id: "org-1",
        });
      case "/api/organizations/org-1/me":
        return answer({
          org_id: "org-1",
          user_id: "user-1",
          role: "member",
          permissions: ["view_automations"],
        });
      case "/api/v1/app-conversations/search":
        return answer({ items: [own], next_page_id: null });
      case "/api/v1/app-conversations":
        // The owner lookup only sees the member's own conversations.
        return answer(
          searchParams.getAll("ids").map((id) => (id === own.id ? own : null)),
        );
      case "/api/shared-conversations/search":
        return answer({ items: shared, next_page_id: null });
      case "/api/shared-conversations":
        return answer(
          searchParams
            .getAll("ids")
            .map((id) => shared.find((item) => item.id === id) ?? null),
        );
      case "/api/shared-events/search":
        return answer({
          items:
            searchParams.get("conversation_id") === shared[0].id ? events : [],
          next_page_id: null,
        });
      default:
        return mockFetch(request);
    }
  };
}

/** Dismiss the analytics consent dialog when it covers the page. */
async function dismissConsent(page) {
  const confirm = page.getByRole("button", { name: /Confirm preferences/ });
  try {
    await confirm.waitFor({ state: "visible", timeout: 4000 });
  } catch {
    return;
  }
  await confirm.click();
  await confirm.waitFor({ state: "hidden" });
}

/** What a viewer can see and do on the read-only view. */
function describeView(page) {
  return page.evaluate(() => ({
    path: location.pathname,
    appShell: document.querySelector('[data-testid="root-layout"]') !== null,
    title: document.querySelector("h1")?.textContent ?? null,
    links: [...document.querySelectorAll("a[href]")].length,
    messageInputs: document.querySelectorAll(
      '[contenteditable="true"], textarea, input[type="text"]',
    ).length,
  }));
}

const browser = await chromium.launch({ headless: true });

try {
  // Desktop: open the conversation from the Shared tab, as a member would.
  const page = await browser.newPage({
    viewport: { width: 1280, height: 800 },
  });
  page.setDefaultTimeout(20000);
  await page.addInitScript(registerTeamOrganization);

  await page.goto(`${baseUrl}/conversations`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByText("Fix flaky checkout test").first().waitFor();
  // The organization list decides whether the Shared tab is offered.
  await page.waitForFunction(() =>
    window.answeredRequests.includes("GET /api/organizations"),
  );
  await dismissConsent(page);
  // Fold the onboarding checklist, which otherwise covers most of the list.
  const checklist = page.getByTestId("sidebar-onboarding-checklist-toggle");
  if (await checklist.isVisible().catch(() => false)) {
    await checklist.click();
    await page.waitForTimeout(500);
  }

  await page
    .getByTestId("conversation-list-scope-option-shared")
    .first()
    .click();
  const sharedList = page.getByTestId("shared-conversation-list").first();
  await sharedList.getByText("emma.chen@acme.com").first().waitFor();
  await sharedList.getByText(SHARED_TITLE).first().click();

  await page.waitForURL(`**/shared/conversations/${SHARED_ID}`);
  await page.getByRole("heading", { name: SHARED_TITLE }).waitFor();
  await page.getByText("Recommendation:", { exact: false }).waitFor();
  await dismissConsent(page);
  await page.waitForTimeout(500);
  await page.screenshot({ path: `${output}/${label}-desktop.png` });
  console.log(`${label}, opened from the Shared tab:`, {
    ...(await describeView(page)),
    sharedListStillVisible: await page
      .getByTestId("shared-conversation-list")
      .first()
      .isVisible()
      .catch(() => false),
  });
  await page.close();

  // Phone width: open the share link directly.
  const phone = await browser.newPage({
    viewport: { width: 390, height: 844 },
  });
  phone.setDefaultTimeout(20000);
  await phone.addInitScript(registerTeamOrganization);
  await phone.goto(`${baseUrl}/shared/conversations/${SHARED_ID}`, {
    waitUntil: "domcontentloaded",
  });
  await phone.getByRole("heading", { name: SHARED_TITLE }).waitFor();
  await phone.getByText("Recommendation:", { exact: false }).waitFor();
  await dismissConsent(phone);
  await phone.waitForTimeout(500);
  await phone.screenshot({ path: `${output}/${label}-phone.png` });
  console.log(`${label}, share link at phone width:`, {
    ...(await describeView(phone)),
    navigationMenuButton: await phone
      .getByTestId("sidebar-mobile-menu-toggle")
      .first()
      .isVisible()
      .catch(() => false),
  });
  await phone.close();
} finally {
  await browser.close();
}
