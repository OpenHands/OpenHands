// Screenshots an App page that calls host.workspace and host.conversation on
// a Cloud backend faked with Playwright routes.
//
//   npm run make-i18n
//   VITE_MOCK_API=false npx react-router dev --port 5197 --strictPort
//   node .pr/apps-host-conversation-workspace/evidence.mjs <out.png>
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

// The App under test: one page that reports what each host member returns.
const bundle = `
export function activate(host) {
  return host.registerPage("probe", ({ container }) => {
    const list = document.createElement("dl");
    list.style.cssText = "padding:2rem;display:grid;grid-template-columns:max-content 1fr;gap:0.75rem 1.5rem;font:14px ui-monospace,monospace;color:var(--oh-text-primary,#fff)";
    container.append(list);
    const show = (label, run) => {
      const term = document.createElement("dt");
      term.textContent = label;
      term.style.opacity = "0.7";
      const value = document.createElement("dd");
      value.textContent = "…";
      value.style.whiteSpace = "pre-wrap";
      list.append(term, value);
      Promise.resolve()
        .then(run)
        .then(
          (result) => { value.textContent = JSON.stringify(result, null, 1); },
          (error) => { value.textContent = "rejected: " + error.message; value.style.color = "#f87171"; },
        );
    };
    if (!host.workspace || !host.conversation) {
      show("host.workspace", () => typeof host.workspace);
      show("host.conversation", () => typeof host.conversation);
      return () => list.remove();
    }
    show('workspace.list("conv-1")', () =>
      host.workspace.list("conv-1").then((entries) =>
        entries.map((entry) => entry.path + (entry.isDirectory ? "/" : ""))));
    show('workspace.list("conv-1", "src")', () =>
      host.workspace.list("conv-1", "src").then((entries) => entries.map((entry) => entry.path)));
    show('workspace.readText("conv-1", "README.md")', () => host.workspace.readText("conv-1", "README.md"));
    show('workspace.list("conv-1", "../etc")', () => host.workspace.list("conv-1", "../etc"));
    show('conversation.getPreviewUrls("conv-1")', () => host.conversation.getPreviewUrls("conv-1"));
    show('conversation.getPreviewUrls("missing")', () => host.conversation.getPreviewUrls("missing"));
    return () => list.remove();
  });
}
`;

const app = {
  name: "workspace-probe",
  version: "0.1.0",
  enabled: true,
  source: "https://github.com/example/workspace-probe",
  installed_at: "2026-12-03T00:00:00Z",
  install_path: "",
  manifest: {
    schema_version: 1,
    name: "workspace-probe",
    display_name: "Workspace probe",
    version: "0.1.0",
    entrypoint: "extension.js",
    contributes: {
      pages: [
        {
          id: "probe",
          title: "Workspace probe",
          path: "/probe",
          nav_label: "Probe",
        },
      ],
    },
  },
};

const conversation = {
  id: "conv-1",
  title: "Build a snake game",
  sandbox_id: "sandbox-1",
  sandbox_status: "RUNNING",
  execution_status: "idle",
  conversation_url: `${CLOUD}/runtime/conv-1`,
  session_api_key: "session-key",
  selected_repository: null,
  workspace: { working_dir: "/workspace/project" },
};

const headers = {
  "access-control-allow-origin": "*",
  "access-control-allow-headers": "*",
  "access-control-allow-methods": "*",
};
const json = (body, status = 200) => ({
  status,
  contentType: "application/json",
  headers,
  body: JSON.stringify(body),
});

const browser = await chromium.launch({
  executablePath: process.env.PLAYWRIGHT_CHROMIUM || undefined,
});
const page = await browser.newPage({
  viewport: { width: 1280, height: 760 },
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

await page.route(`${CLOUD}/**`, (route) => {
  const request = route.request();
  if (request.method() === "OPTIONS") return route.fulfill(json({}));
  const url = new URL(request.url());
  const { pathname } = url;
  if (process.env.DEBUG_EVIDENCE) console.log(request.method(), url.href);
  switch (pathname) {
    case "/api/v1/web-client/config":
      return route.fulfill(
        json({ app_mode: "saas", feature_flags: { enable_canvas_apps: true } }),
      );
    case `${ORG}/me`:
      return route.fulfill(
        json({ org_id: "org-1", role: "member", permissions: [] }),
      );
    case "/api/organizations":
      return route.fulfill(
        json({
          items: [{ id: "org-1", name: "Acme" }],
          current_org_id: "org-1",
        }),
      );
    case APPS:
      return route.fulfill(json({ canvas_extensions: [app] }));
    case `${APPS}/${app.name}/bundle`:
      return route.fulfill({
        status: 200,
        contentType: "text/javascript",
        headers,
        body: bundle,
      });
    case "/api/v1/app-conversations": {
      const ids = url.searchParams.getAll("ids");
      return route.fulfill(
        json(ids.map((id) => (id === conversation.id ? conversation : null))),
      );
    }
    case "/api/v1/app-conversations/conv-1/files":
      // Paths come back relative to the requested directory.
      return route.fulfill(
        json(
          url.searchParams.get("path")?.endsWith("/src")
            ? ["./game.js", "./style.css"]
            : [
                "./README.md",
                "./index.html",
                "./src/game.js",
                "./src/style.css",
              ],
        ),
      );
    case "/api/v1/app-conversations/conv-1/file":
      return route.fulfill(json("# Snake\n\nArrow keys to move.\n"));
    case "/api/v1/sandboxes":
      return route.fulfill(
        json([
          {
            id: "sandbox-1",
            status: "RUNNING",
            exposed_urls: [
              { name: "AGENT_SERVER", url: `${CLOUD}/runtime/conv-1` },
              { name: "VSCODE", url: "https://vscode.example.test" },
              { name: "WORKER_1", url: "https://work-1.example.test" },
              { name: "WORKER_2", url: "https://work-2.example.test" },
            ],
          },
        ]),
      );
    default:
      if (pathname.endsWith("/search")) {
        return route.fulfill(json({ items: [], next_page_id: null }));
      }
      if (pathname.endsWith("profiles")) {
        return route.fulfill(json({ profiles: [], items: [] }));
      }
      return route.fulfill(json({}));
  }
});

await page.goto(`${CANVAS}/extensions/${app.name}/probe`);
await page
  .getByText("workspace.list", { exact: false })
  .first()
  .or(page.getByText("host.workspace"))
  .first()
  .waitFor({ timeout: 60_000 })
  .catch(async (error) => {
    await page.screenshot({ path: `${out}.debug.png` });
    throw error;
  });
const confirm = page.getByRole("button", { name: "Confirm preferences" });
await confirm.waitFor({ state: "visible", timeout: 10_000 }).catch(() => {});
if (await confirm.isVisible().catch(() => false)) await confirm.click();
await page.waitForTimeout(2000);
await page.screenshot({ path: out });
await browser.close();
