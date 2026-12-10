// Evidence capture for OHE-4352: once a cloud conversation has started, the
// model pill in the composer names the LLM profile of the agent profile the
// conversation was launched from, also when another LLM profile uses the same
// model.
//
// Only a cloud backend launches a conversation from an agent profile and keeps
// a profile list per sandbox. The mock API has neither, so this script
// registers the mock server as a cloud backend and answers these requests the
// way such a deployment would:
//   - GET /api/organizations, /api/organizations/org-1/me   the organization
//   - GET /api/organizations/org-1/profiles    two LLM profiles on one model,
//                                              in the order they were saved
//   - GET /api/agent-profiles                  an agent profile that runs the
//                                              LLM profile "team-default"
//   - GET /api/v1/app-conversations            a conversation launched from
//                                              that agent profile
//   - GET /sandbox/api/profiles                the sandbox's copy of the LLM
//                                              profiles, sorted by name
//   - GET /sandbox/api/conversations/<id>/model_router   no model router
//   - GET /api/keys/current, /api/automation/sdk-version, the conversation,
//     secret and skill searches and the organization's meta-profiles, with
//     nothing in them
// Everything else is the unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3352
// Usage: node .pr/ohe-4352/capture.mjs <before|after> [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const label = process.argv[2];
if (label !== "before" && label !== "after") {
  throw new Error("Usage: capture.mjs <before|after> [baseUrl] [outputDir]");
}
const baseUrl = process.argv[3] ?? "http://127.0.0.1:3352";
const output = process.argv[4] ?? ".pr/ohe-4352";
await mkdir(output, { recursive: true });

const CONVERSATION_ID = "33333333-3333-4333-8333-333333333333";

const mockCloudBackend = (conversationId) => {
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

  const AGENT_PROFILE_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
  const MODEL = "openhands/example-model";
  const llmProfile = (name) => ({
    name,
    model: MODEL,
    base_url: null,
    api_key_set: true,
  });
  const teamDefault = llmProfile("team-default");
  const botReviewer = llmProfile("bot-reviewer");

  const conversation = {
    id: conversationId,
    title: "Repository overview",
    created_by_user_id: "user-1",
    sandbox_id: "sandbox-1",
    sandbox_status: "RUNNING",
    execution_status: "finished",
    conversation_url: `${location.origin}/sandbox/api/conversations/${conversationId}`,
    session_api_key: "mock-session-key",
    selected_repository: null,
    selected_branch: null,
    git_provider: null,
    trigger: "gui",
    pr_number: [],
    agent_kind: "openhands",
    llm_model: MODEL,
    // The server records the agent profile a conversation was launched from.
    launched_agent_profile: { agent_profile_id: AGENT_PROFILE_ID, revision: 1 },
    tags: {},
    metrics: null,
    parent_conversation_id: null,
    sub_conversation_ids: [],
    created_at: new Date(Date.now() - 60_000).toISOString(),
    updated_at: new Date().toISOString(),
  };

  const noItems = () => ({ items: [], next_page_id: null });
  const answers = {
    "/api/organizations": () => ({
      items: [{ id: "org-1", name: "Mock organization", is_personal: false }],
      current_org_id: "org-1",
    }),
    "/api/organizations/org-1/me": () => ({
      org_id: "org-1",
      user_id: "user-1",
      role: "admin",
      permissions: ["edit_org_settings"],
    }),
    // Saved order: the profile the agent profile runs was saved first.
    "/api/organizations/org-1/profiles": () => ({
      profiles: [teamDefault, botReviewer],
      active_profile: teamDefault.name,
    }),
    "/api/organizations/org-1/meta-profiles": () => ({
      profiles: [],
      active_profile: null,
    }),
    "/api/agent-profiles": () => ({
      profiles: [
        {
          id: AGENT_PROFILE_ID,
          name: "team-agent",
          agent_kind: "openhands",
          revision: 1,
          llm_profile_ref: teamDefault.name,
          mcp_server_refs: null,
        },
      ],
      active_agent_profile_id: AGENT_PROFILE_ID,
    }),
    "/api/v1/app-conversations": () => [conversation],
    "/api/v1/app-conversations/search": () => ({
      items: [conversation],
      next_page_id: null,
    }),
    // A sandbox lists its copy of the LLM profiles sorted by name.
    "/sandbox/api/profiles": () => ({
      profiles: [botReviewer, teamDefault],
      active_profile: null,
    }),
    [`/sandbox/api/conversations/${conversationId}/model_router`]: () => ({
      enabled: false,
      routes: [],
      selection: null,
      last_route_name: null,
    }),
    // The conversation itself: its first message, and nothing else to load.
    [`/api/v1/conversation/${conversationId}/events/search`]: () => ({
      items: [
        {
          id: "event-1",
          kind: "MessageEvent",
          timestamp: conversation.created_at,
          source: "user",
          llm_message: {
            role: "user",
            content: [{ type: "text", text: "Tell me about this repository" }],
          },
          activated_skills: [],
          extended_content: [],
        },
      ],
      next_page_id: null,
    }),
    [`/api/v1/app-conversations/${conversationId}/skills`]: () => ({
      skills: [],
    }),
    [`/api/v1/app-conversations/${conversationId}/files`]: () => [],
    [`/sandbox/api/conversations/${conversationId}`]: () => ({
      id: conversationId,
      title: conversation.title,
      execution_status: "finished",
      agent: { kind: "Agent", llm: { model: MODEL } },
      tags: {},
      created_at: conversation.created_at,
      updated_at: conversation.updated_at,
    }),
    // The deployment's model catalog lists the model both profiles use.
    "/api/v1/config/models/search": () => ({
      items: [
        {
          provider: "openhands",
          name: "example-model",
          verified: true,
          free: false,
          default: true,
        },
      ],
      next_page_id: null,
    }),
    "/api/keys/current": () => ({
      id: "mock-key",
      name: "Mock key",
      org_id: "org-1",
      user_id: "user-1",
      auth_type: "api_key",
    }),
    "/api/automation/sdk-version": () => ({ version: "1.0.0" }),
    "/api/v1/secrets/search": noItems,
    "/api/v1/skills/search": noItems,
  };

  const mockFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const request = new Request(input, init);
    const { pathname } = new URL(request.url);
    const answer = request.method === "GET" ? answers[pathname] : undefined;
    return answer ? json(answer()) : mockFetch(request);
  };
};

const browser = await chromium.launch({ headless: true });

try {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 800 },
  });
  page.setDefaultTimeout(30000);
  await page.addInitScript(mockCloudBackend, CONVERSATION_ID);

  /** Open a page, read the model pill and capture it with its menu open. */
  const capture = async (path, name) => {
    await page.goto(`${baseUrl}${path}`, { waitUntil: "domcontentloaded" });
    const pill = page.getByTestId("chat-input-llm-profile");
    await pill.waitFor();
    // Let the profile lists and the agent profile list arrive.
    await page.waitForTimeout(3000);

    // Dismiss the analytics consent dialog when it covers the page.
    const consent = page.getByRole("button", { name: /Confirm preferences/ });
    if (await consent.isVisible().catch(() => false)) {
      await consent.click();
      await page.waitForTimeout(500);
    }
    // Fold the onboarding checklist, which otherwise covers the sidebar.
    const checklist = page.getByTestId("sidebar-onboarding-checklist-toggle");
    const expanded = page.getByText("Configure a subscription agent");
    if (
      await expanded
        .first()
        .isVisible()
        .catch(() => false)
    ) {
      await checklist.first().click();
      await page.waitForTimeout(500);
    }

    console.log(
      `${label}, ${name}: the pill reads`,
      JSON.stringify(await pill.innerText()),
    );
    await pill.click();
    const menu = page.getByTestId("chat-input-llm-profile-popover");
    await menu.waitFor();
    await page.waitForTimeout(400);
    console.log(
      `${label}, ${name}: its menu lists`,
      (await menu.getByRole("button").allInnerTexts()).map((text) =>
        text.replace(/\s*\n\s*/g, " | "),
      ),
    );
    await page.screenshot({ path: `${output}/${label}-${name}.png` });
  };

  // Before the first message: the agent profile's own LLM profile.
  await capture("/", "home");
  // The same conversation once it has started.
  await capture(`/conversations/${CONVERSATION_ID}`, "conversation");
} finally {
  await browser.close();
}
