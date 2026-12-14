// Evidence capture for OHE-4439: the "…" menu of a conversation in the
// sidebar's Private list has a "Share with Org users" switch in a team
// organization, and has none in a personal workspace.
//
// Sharing with an organization needs a cloud backend and a team organization.
// The mock API has neither, so this script registers the mock server as a
// cloud backend and answers these requests the way such a deployment would:
//   - GET   /api/organizations                      the organization
//   - GET   /api/organizations/{org}/me             the signed-in member
//   - GET   /api/organizations/{org}/members/{id}   the member who shared a conversation
//   - GET   /api/v1/app-conversations/search        the member's own conversations, with `public`
//   - PATCH /api/v1/app-conversations/{id}          `{ public }`: share or stop sharing
//   - GET   /api/shared-conversations/search        what members shared with the org
// The answers keep state: a PATCH changes what both listings return next.
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3439
// Usage: node .pr/ohe-4439/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3439";
const output = process.argv[3] ?? ".pr/ohe-4439";
await mkdir(output, { recursive: true });

const OWN_TITLE = "Fix flaky checkout test";

// Runs in the page before the app: registers the cloud backend and answers
// the organization and conversation requests.
const mockDeployment = ({ orgId, personal }) => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-backends",
    JSON.stringify([
      {
        id: "mock-cloud",
        name: personal ? "Mock personal workspace" : "Mock team organization",
        host: location.origin,
        apiKey: "mock-api-key",
        kind: "cloud",
      },
    ]),
  );
  localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify({ backendId: "mock-cloud", orgId }),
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
  const own = (id, title, updatedMinutesAgo) => ({
    ...conversation(id, title, "user-1", updatedMinutesAgo),
    public: false,
    execution_status: "finished",
    sandbox_status: "RUNNING",
    trigger: "gui",
  });
  const emails = {
    "user-1": "dana.kim@acme.com",
    "user-2": "emma.chen@acme.com",
  };

  // The signed-in member's conversations, and one a teammate shared.
  const mine = [
    own("11111111-1111-4111-8111-111111111111", "Fix flaky checkout test", 12),
    own("22222222-2222-4222-8222-222222222222", "Release checklist", 45),
    own("33333333-3333-4333-8333-333333333333", "Q4 planning doc", 180),
  ];
  const fromTeammates = [
    conversation(
      "44444444-4444-4444-8444-444444444444",
      "API design review",
      "user-2",
      300,
    ),
  ];

  const answers = {
    "/api/organizations": () => ({
      items: [
        {
          id: orgId,
          name: personal ? "Personal workspace" : "Mock team organization",
          is_personal: personal,
          enable_shared_conversation_discovery: true,
        },
      ],
      current_org_id: orgId,
    }),
    [`/api/organizations/${orgId}/me`]: () => ({
      org_id: orgId,
      user_id: "user-1",
      role: personal ? "owner" : "member",
      permissions: ["view_automations"],
    }),
    "/api/v1/app-conversations/search": () => ({
      items: mine,
      next_page_id: null,
    }),
    "/api/shared-conversations/search": () => ({
      items: [...mine.filter((item) => item.public), ...fromTeammates],
      next_page_id: null,
    }),
  };

  window.answeredRequests = [];
  const mockFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const request = new Request(input, init);
    const { pathname } = new URL(request.url);

    const update = pathname.match(/^\/api\/v1\/app-conversations\/([^/]+)$/);
    if (request.method === "PATCH" && update) {
      const body = await request.clone().json();
      const target = mine.find((item) => item.id === update[1]);
      if (target && typeof body.public === "boolean") {
        window.answeredRequests.push(
          `PATCH ${pathname} ${JSON.stringify(body)}`,
        );
        target.public = body.public;
        return json(target);
      }
    }
    if (request.method !== "GET") return mockFetch(request);

    const member = pathname.match(
      new RegExp(`^/api/organizations/${orgId}/members/([^/]+)$`),
    );
    if (member) {
      const email = emails[member[1]];
      return email
        ? json({
            org_id: orgId,
            user_id: member[1],
            email,
            role: "member",
            status: "active",
          })
        : json({ detail: "Member not found in this organization" }, 404);
    }
    const answer = answers[pathname];
    if (!answer) return mockFetch(request);
    window.answeredRequests.push(`GET ${pathname}`);
    return json(answer());
  };
};

const openConversations = async (browser, deployment) => {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 800 },
  });
  page.setDefaultTimeout(20000);
  await page.addInitScript(mockDeployment, deployment);
  await page.goto(`${baseUrl}/conversations`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByText(OWN_TITLE).first().waitFor();
  // The member lookup decides whether the workspace is a team organization.
  await page.waitForFunction(
    (path) => window.answeredRequests.includes(`GET ${path}`),
    `/api/organizations/${deployment.orgId}/me`,
  );
  await page.waitForTimeout(1000);

  // Dismiss the analytics consent dialog when it covers the page.
  const consent = page.getByRole("button", { name: /Confirm preferences/ });
  if (await consent.isVisible().catch(() => false)) {
    await consent.click();
    await page.waitForTimeout(500);
  }
  // Fold the onboarding checklist, which otherwise covers most of the list.
  const checklist = page.getByTestId("sidebar-onboarding-checklist-toggle");
  if (await checklist.isVisible().catch(() => false)) {
    await checklist.click();
    await page.waitForTimeout(500);
  }
  return page;
};

// Opens the "…" menu of the member's own conversation in the Private list.
const openOwnRowMenu = async (page) => {
  const row = page
    .getByTestId("conversation-panel-list-scroll")
    .getByTestId("conversation-card")
    .filter({ hasText: OWN_TITLE })
    .first();
  await row.hover();
  await row.getByTestId("ellipsis-button").click();
  const menu = page.getByTestId("context-menu");
  await menu.getByTestId("delete-button").waitFor();
  return menu;
};

const menuItems = (menu) =>
  menu.locator("> button, > div > button").allInnerTexts();

// The switch has no accessible state of its own (the row is the control), so
// read it the way it is drawn: its track is filled while it is on.
const switchIsOn = (page) =>
  page.evaluate(() => {
    const parts = document.querySelectorAll(
      '[data-testid="toggle-shared-button"] span[aria-hidden="true"]',
    );
    return parts[parts.length - 1]?.className.includes("bg-contrast") ?? false;
  });

const sharedRows = (page) =>
  page
    .getByTestId("shared-conversation-list")
    .first()
    .locator("a")
    .evaluateAll((links) =>
      links.map(
        (link) =>
          `${link.querySelector("p")?.textContent} (${link.querySelector('[data-testid="conversation-card-created-by"]')?.textContent})`,
      ),
    );

// Hover and tab changes fade in; capture once they have settled.
const capture = async (page, name) => {
  await page.waitForTimeout(600);
  await page.screenshot({ path: `${output}/${name}` });
};

const shareRequests = (page) =>
  page.evaluate(() =>
    window.answeredRequests.filter((request) => request.startsWith("PATCH")),
  );

const browser = await chromium.launch({ headless: true });

try {
  // A team organization: the member's user id is not the organization id.
  const page = await openConversations(browser, {
    orgId: "org-1",
    personal: false,
  });
  const sharedTab = page.getByTestId("conversation-list-scope-option-shared");
  const privateTab = page.getByTestId("conversation-list-scope-option-private");
  const sharedList = page.getByTestId("shared-conversation-list").first();

  await sharedTab.first().click();
  await sharedList.getByText("emma.chen@acme.com").waitFor();
  console.log("Shared before:", await sharedRows(page));
  await privateTab.first().click();

  // The menu of a private conversation offers the switch, turned off.
  let menu = await openOwnRowMenu(page);
  await menu.getByTestId("toggle-shared-button").waitFor();
  console.log("team org, private row menu:", await menuItems(menu));
  console.log("switch on before sharing:", await switchIsOn(page));
  await capture(page, "01-private-row-menu.png");

  // Turning it on shares the conversation: it shows under Shared.
  await menu.getByTestId("toggle-shared-button").click();
  await menu.waitFor({ state: "detached" });
  await sharedTab.first().click();
  await sharedList.getByText(OWN_TITLE).waitFor();
  await sharedList.getByText("dana.kim@acme.com").waitFor();
  console.log("requests after sharing:", await shareRequests(page));
  console.log("Shared after sharing:", await sharedRows(page));
  await capture(page, "02-shared-after-sharing.png");

  // Back on Private, the same menu shows the switch turned on.
  await privateTab.first().click();
  menu = await openOwnRowMenu(page);
  await menu.getByTestId("toggle-shared-button").waitFor();
  console.log("switch on after sharing:", await switchIsOn(page));
  await capture(page, "03-private-row-menu-shared.png");

  // Turning it off stops sharing: the conversation leaves Shared.
  await menu.getByTestId("toggle-shared-button").click();
  await menu.waitFor({ state: "detached" });
  await sharedTab.first().click();
  await sharedList.getByText(OWN_TITLE).waitFor({ state: "detached" });
  console.log("requests after unsharing:", await shareRequests(page));
  console.log("Shared after unsharing:", await sharedRows(page));
  await capture(page, "04-shared-after-unsharing.png");
  await page.close();

  // A personal workspace: the organization id is the member's user id, and a
  // share from it is public to anyone, so the menu has no such switch.
  const personalPage = await openConversations(browser, {
    orgId: "user-1",
    personal: true,
  });
  const personalMenu = await openOwnRowMenu(personalPage);
  console.log("personal workspace, row menu:", await menuItems(personalMenu));
  console.log(
    "switch offered in a personal workspace:",
    await personalMenu.getByTestId("toggle-shared-button").count(),
  );
  await capture(personalPage, "05-personal-workspace-menu.png");
} finally {
  await browser.close();
}
