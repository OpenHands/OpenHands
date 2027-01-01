// Captures the "Add MCP" and "Add secret" dialogs of a cloud conversation
// against the Canvas mock dev server (OHE-4473).
//
// Seeds a cloud backend that points at the dev server and answers, from inside
// the page, the cloud calls the conversation page and the dialogs make: a
// running conversation, the member's own MCP server and secrets, and the
// organization's MCP servers and secrets. It opens each dialog from the
// composer's + menu, saves `<label>-add-mcp.png` and `<label>-add-secret.png`,
// then adds the organization's "jira" server when the dialog offers it and
// saves `<label>-add-mcp-added.png`. It prints the rows of each dialog and the
// request the add sent.
//
// Usage (with `VITE_MOCK_API=true npx react-router dev --port 3047` running):
//   node .pr/ohe-4473/capture.cjs <base url> <label> [output dir]
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("@playwright/test");

const [, , baseUrl = "http://localhost:3047", label = "run", outDir] =
  process.argv;
const captureDir = outDir || __dirname;
fs.mkdirSync(captureDir, { recursive: true });

const CONVERSATION_ID = "11111111-1111-4111-8111-111111111111";

(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const context = await browser.newContext({
    viewport: { width: 1280, height: 1100 },
    colorScheme: "dark",
  });
  // Lives on the Node side, so it survives Vite's first-load page reload.
  const writes = [];
  await context.exposeFunction("__recordWrite", (entry) => writes.push(entry));
  await context.addInitScript(
    ({ origin, conversationId }) => {
      localStorage.setItem("openhands-onboarded", "1");
      localStorage.setItem(
        "openhands-backends",
        JSON.stringify([
          {
            id: "ohe",
            name: "OHE",
            host: origin,
            apiKey: "cloud-test-api-key",
            kind: "cloud",
          },
        ]),
      );
      localStorage.setItem(
        "openhands-active-backend",
        JSON.stringify({ backendId: "ohe", orgId: "test-org" }),
      );
      localStorage.setItem("analytics-consent", "false");
      localStorage.setItem("openhands-telemetry-consent", "denied");
      localStorage.setItem("openhands-telemetry-first-use", "true");

      const reply = (status, body) =>
        new Response(JSON.stringify(body), {
          status,
          headers: { "content-type": "application/json" },
        });
      const now = new Date().toISOString();
      const conversation = {
        id: conversationId,
        created_by_user_id: "user-1",
        selected_repository: null,
        selected_branch: null,
        git_provider: null,
        title: "Org vs. personal configuration",
        trigger: null,
        pr_number: [],
        llm_model: "openhands/claude-haiku-4-5-20251001",
        metrics: null,
        created_at: now,
        updated_at: now,
        execution_status: "idle",
        sandbox_status: "RUNNING",
        conversation_url: `${origin}/api/conversations/${conversationId}`,
        session_api_key: "runtime-session-key",
        sandbox_id: "sandbox-1",
        workspace: { working_dir: "/workspace/project" },
        public: false,
        sub_conversation_ids: [],
      };
      const capabilities = [
        "conversation_configuration_additions_v1",
        "conversation_mcp_install_v1",
        "conversation_model_router_routes_v1",
      ];
      const originalFetch = window.fetch.bind(window);
      window.fetch = async (input, init) => {
        let url = input;
        if (input instanceof URL) url = input.href;
        else if (typeof input !== "string") url = input.url;
        const method = (
          (init && init.method) ||
          (typeof input === "object" && input.method) ||
          "GET"
        ).toUpperCase();
        const { pathname, searchParams, origin: target } = new URL(
          url,
          window.location.origin,
        );
        if (target !== window.location.origin) return originalFetch(input, init);

        if (pathname === "/api/v1/web-client/config") {
          return reply(200, {
            feature_flags: {
              deployment_mode: "self_hosted",
              enable_org_mcp_servers: true,
            },
          });
        }
        if (pathname === "/server_info") {
          return reply(200, { version: "1.73.1", capabilities });
        }
        if (pathname === "/api/organizations/test-org/me") {
          return reply(200, {
            org_id: "test-org",
            user_id: "user-1",
            role: "member",
            permissions: ["view_org_settings"],
          });
        }
        if (pathname === "/api/v1/app-conversations" && method === "GET") {
          const ids = searchParams.getAll("ids");
          return reply(
            200,
            ids.map((id) => (id === conversationId ? conversation : null)),
          );
        }
        if (
          pathname === "/api/v1/app-conversations/search" ||
          pathname === "/api/v1/skills/search"
        ) {
          return reply(200, { items: [], next_page_id: null });
        }
        if (pathname === `/api/conversations/${conversationId}`) {
          return reply(200, {
            id: conversationId,
            title: conversation.title,
            created_at: now,
            updated_at: now,
            execution_status: "idle",
            agent: {
              kind: "Agent",
              llm: { model: "openhands/claude-haiku-4-5-20251001" },
            },
            secret_registry: {
              secret_sources: { GITHUB_TOKEN: { kind: "LookupSecret" } },
            },
          });
        }
        if (pathname === "/api/v1/settings" && method === "GET") {
          return reply(200, {
            llm_model: "openhands/claude-haiku-4-5-20251001",
            language: "en",
            agent_settings: {
              mcp_config: {
                granola: { url: "https://mcp.granola.ai/mcp", transport: "http" },
              },
            },
          });
        }
        if (pathname === "/api/agent-profiles/launch-options") {
          return reply(200, {
            llm_profiles: [],
            mcp_servers: [
              {
                id: "personal:granola",
                name: "granola",
                scope: "personal",
                editable: true,
                type: "http",
                managed_by: "user",
              },
              {
                id: "org:datadog",
                name: "datadog",
                scope: "org",
                editable: false,
                type: "http",
                managed_by: "org",
                connected: null,
              },
              {
                id: "org:jira",
                name: "jira",
                scope: "org",
                editable: false,
                type: "http",
                managed_by: "user",
                connected: true,
              },
            ],
            secrets: [],
          });
        }
        if (pathname === "/api/v1/secrets/search") {
          return reply(200, {
            items: [
              {
                name: "GITHUB_TOKEN",
                description: "My GitHub token",
                scope: "personal",
              },
              {
                name: "HAPPYFOX_API_KEY",
                description: "My HappyFox key",
                scope: "personal",
              },
              {
                name: "NOTION_TOKEN",
                description: "My Notion workspace",
                scope: "personal",
              },
              {
                name: "CUSTOMER_CENTER_API_KEY",
                description: "Customer Center key (read only)",
                scope: "organization",
              },
              {
                name: "DATADOG_API_KEY",
                description: "Shared Datadog service key",
                scope: "organization",
              },
              {
                name: "SENTRY_AUTH_TOKEN",
                description: "Shared Sentry token",
                scope: "organization",
              },
            ],
            next_page_id: null,
          });
        }
        if (
          pathname === `/api/v1/app-conversations/${conversationId}/mcp` &&
          method === "POST"
        ) {
          window.__recordWrite({
            request: `${method} ${pathname}`,
            body: JSON.parse(init.body),
          });
          return reply(200, { success: true });
        }
        // The mock API does not serve this cloud list; left unanswered, its
        // error raises an unrelated toast.
        if (
          pathname === `/api/v1/conversation/${conversationId}/events/search`
        ) {
          return reply(200, { items: [], next_page_id: null });
        }
        return originalFetch(input, init);
      };
    },
    { origin: baseUrl, conversationId: CONVERSATION_ID },
  );

  const page = await context.newPage();
  await page.goto(`${baseUrl}/conversations/${CONVERSATION_ID}`, {
    waitUntil: "domcontentloaded",
  });
  // Vite optimises deps on the first request and reloads once.
  await page.waitForTimeout(8000);
  await page.reload({ waitUntil: "domcontentloaded" });
  const consent = page.getByTestId("confirm-telemetry-preferences");
  if (await consent.isVisible({ timeout: 5000 }).catch(() => false)) {
    await consent.click();
  }
  await page.getByTestId("chat-plus-button").first().waitFor({ timeout: 30000 });
  // Let the conversation, its capabilities and the instance config settle.
  await page.waitForTimeout(6000);

  const modal = page.getByTestId("conversation-configuration-modal");
  const openDialog = async (menuItem) => {
    await page.getByTestId("chat-plus-button").first().click();
    await page.getByTestId(menuItem).click();
    await modal.waitFor({ timeout: 10000 });
    await page.waitForTimeout(2500);
  };
  const rows = async (prefix) =>
    modal
      .locator(`[data-testid^="${prefix}"]`)
      .evaluateAll((items) =>
        items.map((item) => item.innerText.replace(/\n+/g, " | ")),
      );

  await openDialog("conversation-add-mcp-button");
  const mcpRows = await rows("conversation-mcp-");
  await page.screenshot({ path: path.join(captureDir, `${label}-add-mcp.png`) });

  const jira = modal.getByTestId("conversation-mcp-jira");
  if (await jira.isVisible().catch(() => false)) {
    await jira.getByRole("checkbox").check();
    await modal.getByTestId("conversation-mcp-add-selected").click();
    await modal.getByRole("status").waitFor({ timeout: 10000 });
    await page.screenshot({
      path: path.join(captureDir, `${label}-add-mcp-added.png`),
    });
  }
  await page.keyboard.press("Escape");
  await modal.waitFor({ state: "detached", timeout: 10000 });

  await openDialog("conversation-add-secret-button");
  const secretRows = await rows("conversation-secret-");
  await page.screenshot({
    path: path.join(captureDir, `${label}-add-secret.png`),
  });

  console.log(
    JSON.stringify({ label, mcpRows, secretRows, addRequests: writes }, null, 2),
  );
  await browser.close();
})();
