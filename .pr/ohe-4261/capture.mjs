// Evidence capture for OHE-4261: Canvas says whether the sandbox of a starting
// conversation is a warm one or a new one.
//
// The mock API has no conversation start tasks, so this script registers the
// mock server as a cloud backend and answers the one request Canvas polls
// while a conversation starts:
//   GET /api/v1/app-conversations/start-tasks?ids=<task id>
// The answer is a start task whose `status` and `sandbox_from_warm_pool` the
// script sets, as the app server reports them. Everything else is the
// unmodified mock API.
//
// Requires the mock dev server:
//   VITE_DO_NOT_TRACK=1 VITE_MOCK_API=true npx react-router dev --port 3261
// Usage:
//   node .pr/ohe-4261/capture.mjs [baseUrl] [outputDir]
import { chromium } from "@playwright/test";
import { mkdir } from "node:fs/promises";

const baseUrl = process.argv[2] ?? "http://127.0.0.1:3261";
const output = process.argv[3] ?? ".pr/ohe-4261";
await mkdir(output, { recursive: true });

const browser = await chromium.launch({ headless: true });

/** Opens a conversation that is starting, with `task` as its start task. */
async function openStartingConversation(task) {
  const context = await browser.newContext({
    viewport: { width: 1280, height: 720 },
  });
  const page = await context.newPage();
  page.setDefaultTimeout(30000);
  await page.exposeFunction("startTask", () => task);
  await page.addInitScript(() => {
    localStorage.setItem("openhands-onboarded", "1");
    localStorage.setItem(
      "openhands-backends",
      JSON.stringify([
        {
          id: "mock-cloud",
          name: "Mock cloud",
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

    const mockFetch = window.fetch.bind(window);
    window.fetch = async (input, init) => {
      const request = new Request(input, init);
      const { pathname } = new URL(request.url);
      if (pathname === "/api/v1/app-conversations/start-tasks") {
        return new Response(JSON.stringify([await window.startTask()]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return mockFetch(request);
    };
  });
  await page.goto(`${baseUrl}/conversations/task-${task.id}`, {
    waitUntil: "domcontentloaded",
  });
  await page.getByTestId("conversation-startup-progress").waitFor();
  // Let the sidebar finish loading so every capture shows the same page.
  await page.waitForTimeout(2500);

  // Dismiss the analytics consent dialog when it covers the page.
  const consent = page.getByRole("button", { name: /Confirm preferences/ });
  if (await consent.isVisible().catch(() => false)) {
    await consent.click();
    await page.waitForTimeout(500);
  }
  return page;
}

const startTask = (id, sandboxFromWarmPool) => ({
  id,
  created_by_user_id: "user-1",
  status: "WAITING_FOR_SANDBOX",
  detail: null,
  app_conversation_id: null,
  agent_server_url: null,
  ...(sandboxFromWarmPool === undefined
    ? {}
    : { sandbox_from_warm_pool: sandboxFromWarmPool }),
  request: {},
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
});

const scenarios = [
  {
    name: "warm",
    task: startTask("0e426100-0000-4000-8000-000000000001", true),
    live: "Allocating warm sandbox",
    detail: "Warm sandbox allocation",
  },
  {
    name: "new",
    task: startTask("0e426100-0000-4000-8000-000000000002", false),
    live: "Starting new sandbox",
    detail: "New sandbox startup",
  },
  {
    // An app server that does not report it: the message is unchanged.
    name: "unknown",
    task: startTask("0e426100-0000-4000-8000-000000000003", undefined),
    live: "Waiting for sandbox",
    detail: "Sandbox connection",
  },
];

try {
  for (const [index, { name, task, live, detail }] of scenarios.entries()) {
    const page = await openStartingConversation(task);
    const title = page.getByTestId("event-group-toggle");

    // 1. Waiting for the sandbox: the title names what is happening.
    await title.filter({ hasText: live }).waitFor();
    console.log(`[${name}] while waiting: ${await title.innerText()}`);
    await page.screenshot({
      path: `${output}/0${index * 2 + 1}-${name}-waiting.png`,
    });

    // 2. The start moves on: the opened group keeps what happened.
    task.status = "PREPARING_REPOSITORY";
    await title.filter({ hasText: "Preparing workspace" }).waitFor();
    await title.click();
    const details = page.getByTestId("session-activity-details");
    await details.getByText(detail).waitFor();
    console.log(
      `[${name}] details: ${(await details.innerText()).replace(/\n/g, " | ")}`,
    );
    await page.screenshot({
      path: `${output}/0${index * 2 + 2}-${name}-details.png`,
    });
    await page.context().close();
  }
} finally {
  await browser.close();
}
