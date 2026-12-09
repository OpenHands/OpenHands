// Evidence capture for OHE-4254: the Shared tab of the sidebar's conversation
// list follows the View menu (folders, tag filter) and names who shared each
// conversation.
//
// The Shared tab is offered only in a team organization on a cloud backend,
// and it needs a backend that serves `GET /api/shared-conversations/search`
// with each conversation's tags. The mock API has neither, so this script
// registers the mock server as a cloud backend and answers these requests the
// way such a deployment would:
//   - GET /api/organizations                        the team organization
//   - GET /api/organizations/org-1/me               a member of that organization
//   - GET /api/organizations/org-1/members/{id}     the member who shared a conversation
//   - GET /api/v1/app-conversations/search          the member's own conversations
//   - GET /api/shared-conversations/search          what members shared with the org
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3254
// Usage: node .pr/ohe-4254/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3254";
const output = process.argv[3] ?? ".pr/ohe-4254";
await mkdir(output, { recursive: true });

const browser = await chromium.launch({ headless: true });

try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 800 },
  });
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
      "user-4": "noah.kim@acme.com",
    };
    const repository = (name) => ({
      selected_repository: name,
      selected_branch: "main",
      git_provider: "github",
    });

    const answers = {
      "/api/organizations": () => ({
        items: [
          {
            id: "org-1",
            name: "Mock team organization",
            is_personal: false,
            enable_shared_conversation_discovery: true,
          },
        ],
        current_org_id: "org-1",
      }),
      "/api/organizations/org-1/me": () => ({
        org_id: "org-1",
        user_id: "user-1",
        role: "member",
        permissions: ["view_automations"],
      }),
      "/api/v1/app-conversations/search": () => ({
        items: [
          {
            ...conversation(
              "11111111-1111-4111-8111-111111111111",
              "Fix flaky checkout test",
              "user-1",
              12,
            ),
            execution_status: "finished",
            sandbox_status: "PAUSED",
            trigger: "gui",
          },
        ],
        next_page_id: null,
      }),
      "/api/shared-conversations/search": () => ({
        items: [
          conversation(
            "22222222-2222-4222-8222-222222222222",
            "Release checklist",
            "user-1",
            30,
            { ...repository("acme/web"), tags: { team: "web" } },
          ),
          conversation(
            "33333333-3333-4333-8333-333333333333",
            "Fix Laminar IPv6 localhost connection",
            "user-2",
            60,
            { ...repository("acme/platform"), tags: { team: "platform" } },
          ),
          conversation(
            "44444444-4444-4444-8444-444444444444",
            "API design review",
            "user-3",
            300,
            { ...repository("acme/api"), tags: { team: "platform" } },
          ),
          conversation(
            "55555555-5555-4555-8555-555555555555",
            "AWS permissions for the deploy role",
            "user-4",
            2880,
            repository("acme/platform"),
          ),
          conversation(
            "66666666-6666-4666-8666-666666666666",
            "Q4 planning doc",
            "user-2",
            7200,
          ),
        ],
        next_page_id: null,
      }),
    };

    window.answeredRequests = [];
    const mockFetch = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const request = new Request(input, init);
      const { pathname, search } = new URL(request.url);
      if (request.method !== "GET") return mockFetch(request);
      const member = pathname.match(
        /^\/api\/organizations\/org-1\/members\/([^/]+)$/,
      );
      if (member) {
        window.answeredRequests.push(`GET ${pathname}`);
        const email = emails[member[1]];
        return email
          ? json({
              org_id: "org-1",
              user_id: member[1],
              email,
              role: "member",
              status: "active",
            })
          : json({ detail: "Member not found in this organization" }, 404);
      }
      const answer = answers[pathname];
      if (!answer) return mockFetch(request);
      window.answeredRequests.push(`GET ${pathname}${search}`);
      return json(answer());
    };
  });

  await page.goto(`${baseUrl}/conversations`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByText("Fix flaky checkout test").first().waitFor();
  // The organization list decides whether the toggle is offered.
  await page.waitForFunction(() =>
    window.answeredRequests.includes("GET /api/organizations"),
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

  await page
    .getByTestId("conversation-list-scope-option-shared")
    .first()
    .click();
  const sharedList = page.getByTestId("shared-conversation-list").first();
  await sharedList.getByText("emma.chen@acme.com").first().waitFor();
  await sharedList.getByText("noah.kim@acme.com").waitFor();
  await page.screenshot({ path: `${output}/01-shared-list-authors.png` });

  const rows = () =>
    sharedList
      .locator("a")
      .evaluateAll((links) =>
        links.map(
          (link) =>
            `${link.querySelector("p")?.textContent} (${link.querySelector('[data-testid="conversation-card-created-by"]')?.textContent})`,
        ),
      );
  console.log("shared rows:", await rows());
  console.log(
    "member lookups:",
    await page.evaluate(() =>
      window.answeredRequests.filter((request) =>
        request.includes("/members/"),
      ),
    ),
  );

  // The View menu is offered on Shared, with the shared list's tags and
  // without "Delete all".
  const layoutsToggle = page.getByTestId("conversation-layouts-toggle").first();
  await layoutsToggle.click();
  const menu = page.getByTestId("conversation-layouts-menu");
  await menu.waitFor();
  await page.getByTestId("tag-filters-section").click();
  await page.getByTestId("tag-facet-row-team=platform").waitFor();
  console.log(
    "View menu rows on Shared:",
    await menu
      .getByRole("menuitem")
      .or(menu.getByRole("menuitemradio"))
      .or(menu.getByRole("menuitemcheckbox"))
      .allInnerTexts(),
  );
  console.log(
    "Delete all offered on Shared:",
    await page.getByTestId("delete-all-conversations").count(),
  );
  await page.screenshot({ path: `${output}/02-view-menu-on-shared.png` });

  // Filter by a tag: the list narrows and the active filter shows above it.
  await page.getByTestId("tag-facet-row-team=platform").click();
  await page.keyboard.press("Escape");
  await sharedList
    .getByText("Release checklist")
    .waitFor({ state: "detached" });
  await page.getByTestId("active-tag-filter-team=platform").waitFor();
  await page.screenshot({ path: `${output}/03-filtered-by-tag.png` });
  console.log("rows filtered by team=platform:", await rows());
  await page.getByTestId("clear-tag-filters").click();
  await sharedList.getByText("Release checklist").waitFor();

  // By repository: one folder for each repository.
  await layoutsToggle.click();
  await page.getByTestId("layout-preset-by-workspace").click();
  await sharedList.getByTestId("thread-folder-repo-acme-platform").waitFor();
  await page.screenshot({ path: `${output}/04-by-repository.png` });
  console.log(
    "folders by repository:",
    await sharedList
      .locator("section")
      .evaluateAll((folders) =>
        folders.map(
          (folder) =>
            `${folder.querySelector("button")?.textContent}: ${[...folder.querySelectorAll("a")].map((link) => link.querySelector("p")?.textContent).join(", ")}`,
        ),
      ),
  );
  console.log(
    "new-conversation buttons on shared folders:",
    await sharedList
      .locator('[data-testid^="add-conversation-to-group-"]')
      .count(),
  );

  // By tag: one folder for each tag, and one for conversations without tags.
  await layoutsToggle.click();
  await page.getByTestId("layout-preset-by-tag").click();
  await sharedList.getByTestId("thread-folder-tag-team-platform").waitFor();
  await page.screenshot({ path: `${output}/05-by-tag.png` });
  console.log(
    "folders by tag:",
    await sharedList
      .locator("section")
      .evaluateAll((folders) =>
        folders.map(
          (folder) =>
            `${folder.querySelector("button")?.textContent}: ${[...folder.querySelectorAll("a")].map((link) => link.querySelector("p")?.textContent).join(", ")}`,
        ),
      ),
  );

  // The private list keeps "Delete all".
  await page
    .getByTestId("conversation-list-scope-option-private")
    .first()
    .click();
  await layoutsToggle.click();
  console.log(
    "Delete all offered on Private:",
    await page.getByTestId("delete-all-conversations").count(),
  );
} finally {
  await browser.close();
}
