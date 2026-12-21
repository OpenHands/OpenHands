// Runtime check for OHE-3455 against the Canvas mock dev server.
//
// Seeds a cloud backend on a self-hosted instance with Agent Profiles off,
// with the caller as org owner and two org LLM profiles: "Fast" (the org
// default) and "Smart". The cloud endpoints the picker and the launch touch
// are answered from inside the page. The script picks the profile the pill is
// not showing, sends a first message, and reports the requests each step made
// and the org default after the pick. It saves a capture of the home page as
// `<label>-pick.png`.
//
// Usage (with `VITE_MOCK_API=true npx react-router dev --port 3031` running):
//   node .pr/ohe-3455/smoke.cjs <base url> <label> [output dir]
const path = require("node:path");
const fs = require("node:fs");
const { chromium } = require("@playwright/test");

const [, , baseUrl = "http://localhost:3031", label = "run", outDir] =
  process.argv;
const captureDir = outDir || __dirname;
fs.mkdirSync(captureDir, { recursive: true });

(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const context = await browser.newContext({
    viewport: { width: 1280, height: 800 },
    colorScheme: "dark",
  });
  // Lives on the Node side, so it survives Vite's first-load page reload.
  const writes = [];
  await context.exposeFunction("__recordWrite", (entry) => writes.push(entry));
  await context.addInitScript(
    ({ origin }) => {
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
      const orgDefault = () =>
        sessionStorage.getItem("org-default-llm-profile") || "Fast";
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
        const { pathname } = new URL(url, window.location.origin);
        const readBody = async () => {
          if (init && typeof init.body === "string") return init.body;
          if (typeof input === "object" && typeof input.clone === "function") {
            return input.clone().text();
          }
          return "";
        };

        if (pathname === "/api/v1/web-client/config") {
          return reply(200, {
            feature_flags: {
              deployment_mode: "self_hosted",
              enable_agent_profiles_page: false,
            },
          });
        }
        // The mock API does not serve these cloud lists; left unanswered,
        // their errors raise an unrelated toast.
        if (
          pathname === "/api/v1/app-conversations/search" ||
          pathname === "/api/v1/skills/search"
        ) {
          return reply(200, { items: [], next_page_id: null });
        }
        if (pathname === "/api/organizations/test-org/me") {
          return reply(200, {
            org_id: "test-org",
            user_id: "user-1",
            role: "owner",
            permissions: ["view_org_settings", "edit_org_settings"],
          });
        }
        if (pathname === "/api/organizations/test-org/profiles") {
          return reply(200, {
            profiles: [
              {
                name: "Fast",
                model: "openai/gpt-4o-mini",
                base_url: null,
                api_key_set: true,
              },
              {
                name: "Smart",
                model: "anthropic/claude-opus",
                base_url: null,
                api_key_set: true,
              },
            ],
            active_profile: orgDefault(),
          });
        }
        const activate = pathname.match(
          /^\/api\/organizations\/test-org\/profiles\/([^/]+)\/activate$/,
        );
        if (activate && method === "POST") {
          window.__recordWrite({ request: `${method} ${pathname}` });
          sessionStorage.setItem("org-default-llm-profile", activate[1]);
          return reply(200, {
            name: activate[1],
            message: `Profile '${activate[1]}' activated`,
            llm: { model: "stub" },
          });
        }
        if (pathname === "/api/agent-profiles" && method === "GET") {
          return reply(200, { profiles: [], active_agent_profile_id: null });
        }
        if (pathname === "/api/v1/app-conversations" && method === "POST") {
          let body = {};
          try {
            body = JSON.parse(await readBody());
          } catch {
            // Reported below as a start request with no readable body.
          }
          window.__recordWrite({
            request: `${method} ${pathname}`,
            llm_profile: body.llm_profile ?? null,
            agent_profile_id: body.agent_profile_id ?? null,
          });
          return reply(200, {
            id: "0123456789abcdef0123456789abcdef",
            status: "WORKING",
            app_conversation_id: null,
            sandbox_id: null,
            agent_server_url: null,
            request: body,
          });
        }
        return originalFetch(input, init);
      };
    },
    { origin: baseUrl },
  );

  const page = await context.newPage();
  await page.goto(`${baseUrl}/`, { waitUntil: "domcontentloaded" });
  // Vite optimises deps on the first request and reloads once.
  await page.waitForTimeout(8000);
  await page.reload({ waitUntil: "domcontentloaded" });
  const consent = page.getByTestId("confirm-telemetry-preferences");
  if (await consent.isVisible({ timeout: 5000 }).catch(() => false)) {
    await consent.click();
  }
  const pill = page.getByTestId("chat-input-agent-model-picker");
  await pill.waitFor({ timeout: 30000 });
  // Let the profile list, the membership and the instance config settle.
  await page.waitForTimeout(4000);

  const pillBeforePick = (await pill.innerText()).trim();
  const picked = pillBeforePick.includes("Smart") ? "Fast" : "Smart";
  const orgDefaultBeforePick = await page.evaluate(
    () => sessionStorage.getItem("org-default-llm-profile") || "Fast",
  );
  writes.length = 0;
  await pill.click();
  await page.getByTestId(`chat-input-llm-profile-option-${picked}`).click();
  await page.waitForTimeout(1500);
  const pillAfterPick = (await pill.innerText()).trim();
  const requestsAfterPick = writes.slice();
  const orgDefaultAfterPick = await page.evaluate(
    () => sessionStorage.getItem("org-default-llm-profile") || "Fast",
  );
  await page.screenshot({ path: path.join(captureDir, `${label}-pick.png`) });

  writes.length = 0;
  const input = page.getByTestId("chat-input");
  await input.click();
  await page.keyboard.type("flip a coin");
  await page.getByTestId("submit-button").click();
  const startDeadline = Date.now() + 20000;
  while (
    Date.now() < startDeadline &&
    !writes.some((w) => w.request === "POST /api/v1/app-conversations")
  ) {
    await page.waitForTimeout(250);
  }
  const requestsAfterSend = writes.slice();

  console.log(
    JSON.stringify(
      {
        label,
        pillBeforePick,
        orgDefaultBeforePick,
        picked,
        requestsAfterPick,
        pillAfterPick,
        orgDefaultAfterPick,
        requestsAfterSend,
      },
      null,
      2,
    ),
  );
  await browser.close();
})();
