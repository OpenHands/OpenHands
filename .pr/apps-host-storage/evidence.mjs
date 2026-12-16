// Screenshots an App page that uses host.storage on a Cloud backend faked
// with Playwright routes. The page counts its visits; the script loads it
// twice, so the count only reaches 2 if the first visit was stored.
//
//   npm run make-i18n
//   VITE_MOCK_API=false npx react-router dev --port 5196 --strictPort
//   node .pr/apps-host-storage/evidence.mjs <out.png>
//
// PLAYWRIGHT_CHROMIUM may point at a cached headless shell when the build
// Playwright pins is not installed.
import { createRequire } from "node:module";

const require = createRequire(`${process.cwd()}/package.json`);
const { chromium } = require("playwright");

const [out = "after.png"] = process.argv.slice(2);
const CANVAS = "http://127.0.0.1:5196";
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

const bundle = `
export function activate(host) {
  return host.registerPage("probe", ({ container }) => {
    const list = document.createElement("dl");
    list.style.cssText = "padding:2rem;display:grid;grid-template-columns:max-content 1fr;gap:0.75rem 1.5rem;font:14px ui-monospace,monospace;color:var(--oh-text-primary,#fff)";
    container.append(list);
    const row = (label, text, failed) => {
      const term = document.createElement("dt");
      term.textContent = label;
      term.style.opacity = "0.7";
      const value = document.createElement("dd");
      value.textContent = text;
      if (failed) value.style.color = "#f87171";
      list.append(term, value);
    };
    const attempt = async (label, run) => {
      try {
        row(label, JSON.stringify(await run()));
      } catch (error) {
        row(label, "rejected: " + error.message, true);
      }
    };
    (async () => {
      if (!host.storage) {
        row("host.storage", typeof host.storage);
        return;
      }
      const visits = ((await host.storage.get("visits")) ?? 0) + 1;
      await host.storage.set("visits", visits);
      await host.storage.set("boards/roadmap", { columns: ["Todo", "Done"] }, { scope: "org" });
      await attempt('get("visits")', () => host.storage.get("visits"));
      await attempt('get("boards/roadmap", { scope: "org" })', () => host.storage.get("boards/roadmap", { scope: "org" }));
      await attempt('list("boards/", { scope: "org" })', () => host.storage.list("boards/", { scope: "org" }));
      await attempt('get("never-set")', () => host.storage.get("never-set"));
      await attempt('set("../escape", 1)', () => host.storage.set("../escape", 1));
      await attempt('set("big", "x".repeat(1048577))', () => host.storage.set("big", "x".repeat(1048577)));
    })();
    return () => list.remove();
  });
}
`;

const app = {
  name: "storage-probe",
  version: "0.1.0",
  enabled: true,
  source: "https://github.com/example/storage-probe",
  installed_at: "2026-12-03T00:00:00Z",
  install_path: "",
  manifest: {
    schema_version: 1,
    name: "storage-probe",
    display_name: "Storage probe",
    version: "0.1.0",
    entrypoint: "extension.js",
    contributes: {
      pages: [
        {
          id: "probe",
          title: "Storage probe",
          path: "/probe",
          nav_label: "Probe",
        },
      ],
    },
  },
};

// The organization's App storage, as the enterprise routes keep it.
const stored = new Map();
const STORAGE = `${APPS}/${app.name}/storage`;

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
  if (pathname === STORAGE || pathname.startsWith(`${STORAGE}/`)) {
    const scope = url.searchParams.get("scope");
    if (pathname === STORAGE) {
      const prefix = `${scope}:${url.searchParams.get("prefix") ?? ""}`;
      const keys = [...stored.keys()]
        .filter((key) => key.startsWith(prefix))
        .map((key) => key.slice(scope.length + 1))
        .sort();
      return route.fulfill(json({ keys }));
    }
    const key = `${scope}:${decodeURIComponent(pathname.slice(STORAGE.length + 1))}`;
    if (request.method() === "PUT") {
      stored.set(key, request.postDataJSON().value);
      return route.fulfill(json({}));
    }
    if (request.method() === "DELETE") {
      stored.delete(key);
      return route.fulfill(json({}));
    }
    return stored.has(key)
      ? route.fulfill(json({ value: stored.get(key) }))
      : route.fulfill(json({ detail: "Not found" }, 404));
  }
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

const settled = () =>
  page
    .getByText('set("big"')
    .or(page.getByText("host.storage"))
    .first()
    .waitFor({ timeout: 60_000 })
    .catch(async (error) => {
      await page.screenshot({ path: `${out}.debug.png` });
      throw error;
    });

// First visit, then a fresh page load of the same App.
await page.goto(`${CANVAS}/extensions/${app.name}/probe`);
await settled();
await page.reload();
await settled();
const confirm = page.getByRole("button", { name: "Confirm preferences" });
await confirm.waitFor({ state: "visible", timeout: 10_000 }).catch(() => {});
if (await confirm.isVisible().catch(() => false)) await confirm.click();
await page.waitForTimeout(1500);
await page.screenshot({ path: out });
await browser.close();
