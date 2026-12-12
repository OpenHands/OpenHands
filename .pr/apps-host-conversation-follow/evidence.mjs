// Screenshots an App page that calls host.conversation.start and
// host.conversation.watch on a Cloud backend faked with Playwright routes
// (REST) and routeWebSocket (the runtime's session socket).
//
//   npm run make-i18n
//   VITE_MOCK_API=false npx react-router dev --port 5197 --strictPort
//   node .pr/apps-host-conversation-follow/evidence.mjs <out.png>
//
// PLAYWRIGHT_CHROMIUM may point at a cached headless shell when the build
// Playwright pins is not installed.
import { createRequire } from "node:module";

const require = createRequire(`${process.cwd()}/package.json`);
const { chromium } = require("playwright");

const [out = "after.png"] = process.argv.slice(2);
const CANVAS = "http://127.0.0.1:5197";
const CLOUD = "https://app.example.test";
const ORG = "/api/organizations/org-1";
const APPS = `${ORG}/canvas-extensions/installed`;
const backend = {
  id: "cloud",
  name: "OpenHands Cloud",
  host: CLOUD,
  apiKey: "test-key",
  kind: "cloud",
};

// The App under test: a prompt that starts a conversation and a list that
// shows what watch() delivers.
const bundle = `
export function activate(host) {
  return host.registerPage("studio", ({ container }) => {
    const root = document.createElement("section");
    root.style.cssText = "padding:2rem;max-width:760px;display:grid;gap:1rem;font:14px system-ui,sans-serif;color:var(--oh-text-primary,#fff)";
    const form = document.createElement("form");
    form.style.cssText = "display:flex;gap:0.5rem";
    const input = document.createElement("input");
    input.value = "Make a space shooter";
    input.style.cssText = "flex:1;padding:0.5rem 0.75rem;border-radius:8px;border:1px solid #444;background:#1b1b1f;color:inherit";
    const button = document.createElement("button");
    button.textContent = "Start";
    button.style.cssText = "padding:0.5rem 1rem;border-radius:8px;background:#e5e7eb;color:#111;font-weight:600";
    form.append(input, button);
    const meta = document.createElement("p");
    meta.style.cssText = "opacity:0.7;font-family:ui-monospace,monospace";
    meta.textContent = "start: " + typeof host.conversation?.start + " · watch: " + typeof host.conversation?.watch;
    const list = document.createElement("ol");
    list.style.cssText = "display:grid;gap:0.5rem;list-style:none;padding:0";
    root.append(form, meta, list);
    container.append(root);

    let stopWatching = () => {};
    const row = (html) => {
      const item = document.createElement("li");
      item.style.cssText = "padding:0.5rem 0.75rem;border-radius:8px;background:#1b1b1f;font-family:ui-monospace,monospace;white-space:pre-wrap";
      item.textContent = html;
      list.append(item);
      return item;
    };
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      meta.textContent = "start({ message }) …";
      try {
        const { conversationId } = await host.conversation.start({ message: input.value });
        meta.textContent = "start resolved: { conversationId: " + JSON.stringify(conversationId) + " } → /conversations/" + conversationId;
        stopWatching = host.conversation.watch(conversationId, (item) => {
          if (item.type === "status") {
            row("status  " + item.status).style.color = item.status === "error" ? "#f87171" : "#93c5fd";
          } else if (item.type === "message") {
            row(item.role.padEnd(6) + "  " + item.text);
          } else {
            const line = row("step    " + item.summary + (item.paths.length ? "\\n        paths " + JSON.stringify(item.paths) : ""));
            line.style.color = item.paths.length ? "#86efac" : "#d4d4d8";
          }
        });
      } catch (error) {
        meta.textContent = "start rejected: " + error.message;
        meta.style.color = "#f87171";
      }
    });
    return () => { stopWatching(); root.remove(); };
  });
}
`;

const app = {
  name: "studio-probe",
  version: "0.1.0",
  enabled: true,
  source: "https://github.com/example/studio-probe",
  installed_at: "2026-12-03T00:00:00Z",
  install_path: "",
  manifest: {
    schema_version: 1,
    name: "studio-probe",
    display_name: "Studio probe",
    version: "0.1.0",
    entrypoint: "extension.js",
    contributes: {
      pages: [
        {
          id: "studio",
          title: "Studio probe",
          path: "/studio",
          nav_label: "Studio",
        },
      ],
    },
  },
};

const RUNTIME = "https://runtime.example.test";
const conversation = {
  id: "conv-1",
  title: "Space shooter",
  sandbox_id: "sandbox-1",
  sandbox_status: "RUNNING",
  execution_status: "running",
  conversation_url: `${RUNTIME}/api/conversations/conv-1`,
  session_api_key: "session-key",
  selected_repository: null,
  workspace: { working_dir: "/workspace/project" },
};
const startTask = (status) => ({
  id: "task-1",
  status,
  detail: null,
  app_conversation_id: status === "READY" ? conversation.id : null,
  request: {},
  created_at: "2026-12-03T12:00:00Z",
  updated_at: "2026-12-03T12:00:00Z",
});
let startTaskPolls = 0;
let createRequest = null;

let second = 0;
const event = (id, source, body) => ({
  id,
  source,
  timestamp: `2026-12-03T12:00:${String((second += 1)).padStart(2, "0")}Z`,
  ...body,
});
const action = (id, kind, fields) =>
  event(id, "agent", {
    thought: [],
    action: { kind, ...fields },
    tool_name: kind === "TerminalAction" ? "terminal" : "file_editor",
    tool_call_id: `call-${id}`,
    llm_response_id: "response-1",
    security_risk: "LOW",
  });
const status = (id, value) =>
  event(id, "environment", {
    kind: "ConversationStateUpdateEvent",
    key: "execution_status",
    value,
  });
// Already in the conversation when the App starts watching.
const history = [
  event("system", "agent", { system_prompt: {}, tools: [] }),
  event("u1", "user", {
    llm_message: {
      role: "user",
      content: [{ type: "text", text: "Make a space shooter" }],
    },
  }),
  event("a1", "agent", {
    llm_message: {
      role: "assistant",
      content: [
        { type: "text", text: "I'll build it with a canvas and Phaser." },
      ],
    },
  }),
];
// Arrives on the session socket afterwards.
const live = [
  action("edit-1", "FileEditorAction", {
    command: "create",
    path: "/workspace/project/game/index.html",
  }),
  event("obs-1", "environment", {
    action_id: "edit-1",
    tool_name: "file_editor",
    tool_call_id: "call-edit-1",
    observation: { kind: "FileEditorObservation", content: [] },
  }),
  action("edit-2", "FileEditorAction", {
    command: "str_replace",
    path: "/workspace/project/game/main.js",
  }),
  action("run-1", "TerminalAction", {
    command: "npx http-server game -p 12000",
  }),
  action("finish", "FinishAction", {
    message: "Your space shooter runs on port 12000. Arrow keys move, space fires.",
  }),
  status("s-idle", "finished"),
];

const headers = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "*",
  "access-control-allow-methods": "*",
};
const json = (body, code = 200) => ({
  status: code,
  contentType: "application/json",
  headers,
  body: JSON.stringify(body),
});

const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
});
const page = await browser.newPage({
  viewport: { width: 1280, height: 860 },
  deviceScaleFactor: 2,
});
await page.addInitScript((seed) => {
  localStorage.setItem("openhands-onboarded", "1");
  localStorage.setItem(
    "openhands-sidebar-onboarding-checklist-dismissed",
    "true",
  );
  localStorage.setItem("openhands-backends", JSON.stringify([seed]));
  const selection = JSON.stringify({ backendId: seed.id, orgId: "org-1" });
  localStorage.setItem("openhands-active-backend", selection);
  sessionStorage.setItem("openhands-active-backend", selection);
}, backend);

const route = (handler) => (request) => {
  if (request.request().method() === "OPTIONS")
    return request.fulfill(json({}));
  return handler(request);
};

await page.route(
  `${RUNTIME}/**`,
  route((request) => {
    const { pathname } = new URL(request.request().url());
    if (process.env.DEBUG_EVIDENCE)
      console.log("runtime", request.request().method(), pathname);
    if (pathname.endsWith("/events/count"))
      return request.fulfill(json(history.length));
    return request.fulfill(json({}));
  }),
);

await page.routeWebSocket(/\/sockets\/session\/conv-1/, (ws) => {
  if (process.env.DEBUG_EVIDENCE) console.log("socket", ws.url());
  ws.onMessage(() => {
    // The first message is the session key; then the agent works.
    ws.send(JSON.stringify({ type: "transient", event: status("s-run", "running") }));
    live.forEach((frame, index) => {
      setTimeout(() => {
        ws.send(
          JSON.stringify({
            type: "durable",
            seq: history.length + index,
            event: frame,
          }),
        );
      }, 150 * (index + 1));
    });
  });
});

await page.route(
  `${CLOUD}/**`,
  route((request) => {
    const url = new URL(request.request().url());
    const { pathname } = url;
    const method = request.request().method();
    if (process.env.DEBUG_EVIDENCE) console.log(method, url.href);
    switch (pathname) {
      case "/api/v1/web-client/config":
        return request.fulfill(
          json({
            app_mode: "saas",
            feature_flags: { enable_canvas_apps: true },
          }),
        );
      case `${ORG}/me`:
        return request.fulfill(
          json({ org_id: "org-1", role: "member", permissions: [] }),
        );
      case "/api/organizations":
        return request.fulfill(
          json({
            items: [{ id: "org-1", name: "Acme" }],
            current_org_id: "org-1",
          }),
        );
      case APPS:
        return request.fulfill(json({ canvas_extensions: [app] }));
      case `${APPS}/${app.name}/bundle`:
        return request.fulfill({
          status: 200,
          contentType: "text/javascript",
          headers,
          body: bundle,
        });
      case "/api/v1/app-conversations": {
        if (method === "POST") {
          createRequest = request.request().postDataJSON();
          return request.fulfill(json(startTask("WORKING")));
        }
        const ids = url.searchParams.getAll("ids");
        return request.fulfill(
          json(
            ids.map((id) => (id === conversation.id ? conversation : null)),
          ),
        );
      }
      case "/api/v1/app-conversations/start-tasks":
        startTaskPolls += 1;
        return request.fulfill(
          json([startTask(startTaskPolls > 1 ? "READY" : "WAITING_FOR_SANDBOX")]),
        );
      case "/api/v1/conversation/conv-1/events/search":
        return request.fulfill(
          json({ items: [...history].reverse(), next_page_id: null }),
        );
      default:
        if (pathname.endsWith("profiles")) {
          return request.fulfill(json({ profiles: [], items: [] }));
        }
        return request.fulfill(json({}));
    }
  }),
);

await page.goto(`${CANVAS}/extensions/${app.name}/studio`);
const start = page.getByRole("button", { name: "Start", exact: true });
await start.waitFor({ timeout: 60_000 }).catch(async (error) => {
  await page.screenshot({ path: `${out}.debug.png` });
  throw error;
});
const confirm = page.getByRole("button", { name: "Confirm preferences" });
await confirm.waitFor({ state: "visible", timeout: 5_000 }).catch(() => {});
if (await confirm.isVisible().catch(() => false)) await confirm.click();
await start.click();
await page
  .getByText("status  idle")
  .last()
  .waitFor({ timeout: 30_000 })
  .catch(async (error) => {
    await page.screenshot({ path: `${out}.debug.png` });
    throw error;
  });
await page.waitForTimeout(500);
await page.screenshot({ path: out });
console.log(
  "create request:",
  JSON.stringify({
    initial_message: createRequest?.initial_message,
    trigger: createRequest?.trigger,
  }),
);
console.log("start-task polls:", startTaskPolls);
await browser.close();
