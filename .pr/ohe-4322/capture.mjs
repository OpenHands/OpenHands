// Evidence capture for OHE-4322: a conversation row's menu offers
// "New Conversation" with two options, "New workspace in this sandbox" and
// "Same workspace", and each one starts a conversation from that row.
//
// The item is offered only for a conversation that has a sandbox, which only a
// cloud backend reports. The mock API has no such conversation, so this script
// registers the mock server as a cloud backend and answers these requests the
// way such a deployment would:
//   - GET  /api/organizations                 the organization
//   - GET  /api/organizations/org-1/me        a member of that organization
//   - GET  /api/v1/app-conversations/search   two conversations with a sandbox
//   - POST /api/v1/app-conversations          the start task; the body is kept
//   - GET  /api/v1/app-conversations/start-tasks   that task, still starting
//   - GET  /api/keys/current, /api/automation/sdk-version, the secret and skill
//     searches and the organization's (meta-)profiles, with nothing in them
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3322
// Usage: node .pr/ohe-4322/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3322";
const output = process.argv[3] ?? ".pr/ohe-4322";
await mkdir(output, { recursive: true });

const SOURCE_ID = "11111111-1111-4111-8111-111111111111";

const mockCloudBackend = () => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      {
        id: "mock-cloud",
        name: "Mock cloud backend",
        host: location.origin,
        apiKey: "mock-api-key",
        kind: "cloud",
      },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "mock-cloud", orgId: "org-1" }),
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
  const conversation = (id, title, updatedMinutesAgo) => ({
    id,
    title,
    created_by_user_id: "user-1",
    sandbox_id: "sandbox-shared",
    sandbox_status: "RUNNING",
    execution_status: "finished",
    selected_repository: "acme/web",
    selected_branch: "main",
    git_provider: "github",
    trigger: "gui",
    pr_number: [],
    llm_model: null,
    metrics: null,
    parent_conversation_id: null,
    sub_conversation_ids: [],
    created_at: minutesAgo(updatedMinutesAgo),
    updated_at: minutesAgo(updatedMinutesAgo),
  });

  const answers = {
    "/api/organizations": () => ({
      items: [{ id: "org-1", name: "Mock organization", is_personal: false }],
      current_org_id: "org-1",
    }),
    "/api/organizations/org-1/me": () => ({
      org_id: "org-1",
      user_id: "user-1",
      role: "member",
      permissions: [],
    }),
    "/api/v1/app-conversations/search": () => ({
      items: [
        conversation(
          "11111111-1111-4111-8111-111111111111",
          "Fix flaky checkout test",
          12,
        ),
        conversation(
          "22222222-2222-4222-8222-222222222222",
          "Release checklist",
          90,
        ),
      ],
      next_page_id: null,
    }),
  };

  // The start task the new conversation waits on, as the backend reports it
  // while it prepares the workspace in the existing sandbox.
  const startTask = {
    id: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
    created_by_user_id: "user-1",
    status: "PREPARING_REPOSITORY",
    detail: null,
    app_conversation_id: null,
    sandbox_id: "sandbox-shared",
    agent_server_url: null,
    request: {},
    created_at: new Date().toISOString(),
    updated_at: new Date().toISOString(),
  };
  answers["/api/v1/app-conversations/start-tasks"] = () => [startTask];

  // Cloud requests the mock API does not serve. Answering them keeps error
  // toasts out of the pictures.
  const noItems = () => ({ items: [], next_page_id: null });
  const noProfiles = () => ({ profiles: [], active_profile: null });
  answers["/api/keys/current"] = () => ({
    id: "mock-key",
    name: "Mock key",
    org_id: "org-1",
    user_id: "user-1",
    auth_type: "api_key",
  });
  answers["/api/automation/sdk-version"] = () => ({ version: "1.0.0" });
  answers["/api/v1/secrets/search"] = noItems;
  answers["/api/v1/skills/search"] = noItems;
  answers["/api/organizations/org-1/profiles"] = noProfiles;
  answers["/api/organizations/org-1/meta-profiles"] = noProfiles;

  window.startRequests = [];
  const mockFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const request = new Request(input, init);
    const { pathname } = new URL(request.url);
    if (request.method === "POST" && pathname === "/api/v1/app-conversations") {
      window.startRequests.push(await request.clone().json());
      return json(startTask);
    }
    const answer = request.method === "GET" ? answers[pathname] : undefined;
    return answer ? json(answer()) : mockFetch(request);
  };
};

/** Open the conversation list and the menu of the first row. */
async function openRowMenu(page, { phone }) {
  await page.goto(`${baseUrl}/conversations`, {
    waitUntil: "domcontentloaded",
  });
  if (phone) await page.getByTestId("sidebar-mobile-menu-toggle").click();
  const list = phone ? page.getByTestId("sidebar-mobile-drawer") : page;
  await list.getByText("Fix flaky checkout test").first().waitFor();
  await page.waitForTimeout(1000);

  // Dismiss the analytics consent dialog when it covers the page.
  const consent = page.getByRole("button", { name: /Confirm preferences/ });
  if (await consent.isVisible().catch(() => false)) {
    await consent.click();
    await page.waitForTimeout(500);
  }
  // Fold the onboarding checklist, which otherwise covers most of the list.
  const checklist = list.getByTestId("sidebar-onboarding-checklist-toggle");
  if (
    await checklist
      .first()
      .isVisible()
      .catch(() => false)
  ) {
    await checklist.first().click();
    await page.waitForTimeout(500);
  }

  const row = list
    .getByTestId("conversation-card")
    .filter({ hasText: "Fix flaky checkout test" })
    .first();
  await row.hover();
  await row.getByTestId("ellipsis-button").click();
  await page.getByTestId("context-menu").waitFor();
}

const browser = await chromium.launch({ headless: true });

try {
  // Desktop: the options open beside the menu.
  const page = await browser.newPage({
    viewport: { width: 1280, height: 800 },
  });
  page.setDefaultTimeout(20000);
  await page.addInitScript(mockCloudBackend);

  await openRowMenu(page, { phone: false });
  console.log(
    "row menu:",
    await page
      .getByTestId("context-menu")
      .locator(":scope > button, :scope > div > button")
      .allInnerTexts(),
  );
  await page.screenshot({ path: `${output}/01-row-menu.png` });

  await page.getByTestId("new-conversation-button").hover();
  const submenu = page.getByTestId("new-conversation-submenu");
  await submenu.waitFor({ state: "visible" });
  await page.waitForTimeout(400);
  console.log(
    "options:",
    (await submenu.getByRole("button").allInnerTexts()).map((text) =>
      text.replace(/\s*\n\s*/g, " | "),
    ),
  );
  await page.screenshot({ path: `${output}/02-new-conversation-options.png` });

  for (const [option, file] of [
    ["new-conversation-same-workspace-button", "03-same-workspace-started.png"],
    ["new-conversation-new-workspace-button", "04-new-workspace-started.png"],
  ]) {
    await openRowMenu(page, { phone: false });
    await page.getByTestId("new-conversation-button").click();
    await page.getByTestId(option).click();
    await page.waitForFunction(() => window.startRequests.length > 0);
    const [body] = await page.evaluate(() => window.startRequests);
    console.log(`${option} sends:`, {
      sandbox_id: body.sandbox_id,
      source_conversation_id: body.source_conversation_id,
      sandbox_workspace: body.sandbox_workspace,
      selected_repository: body.selected_repository,
      parent_conversation_id: body.parent_conversation_id,
    });
    if (
      body.sandbox_id !== "sandbox-shared" ||
      body.source_conversation_id !== SOURCE_ID
    ) {
      throw new Error(`${option} did not start from the row's conversation`);
    }
    await page.waitForURL(/\/conversations\/task-/);
    console.log(`${option} opens:`, new URL(page.url()).pathname);
    await page.waitForTimeout(1500);
    await page.screenshot({ path: `${output}/${file}` });
  }
  await page.close();

  // Phone: the options open below the row, as wide as the menu.
  const phone = await browser.newPage({
    viewport: { width: 390, height: 844 },
  });
  phone.setDefaultTimeout(20000);
  await phone.addInitScript(mockCloudBackend);
  await openRowMenu(phone, { phone: true });
  await phone.getByTestId("new-conversation-button").click();
  const phoneSubmenu = phone.getByTestId("new-conversation-submenu");
  await phoneSubmenu.waitFor({ state: "visible" });
  await phone.waitForTimeout(400);
  const box = await phoneSubmenu.boundingBox();
  console.log("phone options box:", box);
  if (!box || box.x < 0 || box.x + box.width > 390) {
    throw new Error("the options do not fit the phone screen");
  }
  await phone.screenshot({ path: `${output}/05-phone-options.png` });
  await phone.close();
} finally {
  await browser.close();
}
