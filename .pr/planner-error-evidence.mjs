/**
 * Evidence script for #20045: planner errors must not share the code agent's
 * single error banner.
 *
 * Usage:
 *   node .pr/planner-error-evidence.mjs <baseURL> <label>
 * Example:
 *   node .pr/planner-error-evidence.mjs http://127.0.0.1:3001 after
 *
 * Outputs (next to this script):
 *   planner-error-<label>.png — composer area with the error banner(s)
 *
 * The app runs against its MSW mock API (`npm run dev:mock`). The two errors
 * below are the same kind of failure (ACPAuthRequired) for the two roles, which
 * is the case that used to collapse into one banner. They are injected through
 * the real store module the app itself imports, so React re-renders the real
 * composer; on the pre-fix store there is no planner slot and the planner write
 * goes to the shared slot, exactly like the old planning-socket handler did.
 */
import { chromium } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const [baseURL, label = "run"] = process.argv.slice(2);
if (!baseURL) {
  console.error("usage: node planner-error-evidence.mjs <baseURL> [label]");
  process.exit(2);
}

const HERE = dirname(fileURLToPath(import.meta.url));
mkdirSync(HERE, { recursive: true });

const INIT = () => {
  const backend = {
    id: "local-1",
    name: "Local",
    host: "http://localhost:8000",
    apiKey: "session-key",
    kind: "local",
  };
  const selection = { backendId: "local-1", orgId: null };
  window.localStorage.setItem("openhands-onboarded", "1");
  window.localStorage.setItem("openhands-backends", JSON.stringify([backend]));
  window.localStorage.setItem(
    "openhands-active-backend",
    JSON.stringify(selection),
  );
  window.sessionStorage.setItem(
    "openhands-active-backend",
    JSON.stringify(selection),
  );
  window.localStorage.setItem("openhands-telemetry-consent", "denied");
};

const browser = await chromium.launch({
  executablePath: "/usr/local/bin/chromium",
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const context = await browser.newContext({
  viewport: { width: 1280, height: 800 },
});
await context.addInitScript(INIT);
const page = await context.newPage();

const errors = [];
page.on("pageerror", (e) => errors.push(String(e)));

const target = `${baseURL.replace(/\/$/, "")}/conversations/canvas-demo`;
await page.goto(target, { waitUntil: "domcontentloaded", timeout: 60_000 });
await page
  .getByTestId("chat-input")
  .waitFor({ state: "visible", timeout: 60_000 });

// The mock backend ships no stored consent preference, so the app asks once.
// Answer it so the composer (and the banners we are capturing) is visible.
const consentForm = page.getByTestId("telemetry-consent-form");
for (let attempt = 0; attempt < 5; attempt += 1) {
  const visible = await consentForm
    .waitFor({ state: "visible", timeout: 5_000 })
    .then(() => true)
    .catch(() => false);
  if (!visible) break;
  await page.getByTestId("confirm-telemetry-preferences").click();
  await consentForm
    .waitFor({ state: "hidden", timeout: 15_000 })
    .catch(() => undefined);
}
await consentForm.waitFor({ state: "hidden", timeout: 15_000 }).catch(() => undefined);

const applied = await page.evaluate(async () => {
  const mod = await import("/src/stores/error-message-store.ts");
  const store = mod.useErrorMessageStore;
  const state = store.getState();
  if (typeof state.removeAllErrorMessages === "function") {
    state.removeAllErrorMessages();
  } else {
    state.removeErrorMessage();
  }

  const classification = {
    kind: "auth",
    retryable: false,
    user_action: "settings",
  };
  const mainMessage = "Code agent: ACP credentials rejected";
  const plannerMessage = "Planner: ACP credentials rejected";

  const hasPlannerSlot = typeof state.setPlannerErrorMessage === "function";
  store
    .getState()
    .setErrorMessage(mainMessage, "conversation", "ACPAuthRequired", classification);
  if (hasPlannerSlot) {
    store
      .getState()
      .setPlannerErrorMessage(
        plannerMessage,
        "conversation",
        "ACPAuthRequired",
        classification,
      );
  } else {
    // Pre-fix: the planning socket's handler called setErrorMessage on the
    // same single slot, so the planner error replaced the code agent's.
    store
      .getState()
      .setErrorMessage(
        plannerMessage,
        "conversation",
        "ACPAuthRequired",
        classification,
      );
  }

  return {
    hasPlannerSlot,
    main: store.getState().errorMessage,
    planner: store.getState().plannerErrorMessage ?? null,
  };
});

// Let React commit the new store state before capturing.
await page.waitForTimeout(500);

const banners = await page.getByTestId("error-message-banner").count();
const labels = await page.getByTestId("error-message-banner-label").allTextContents();
const contents = await page
  .getByTestId("error-message-banner-content")
  .allTextContents();

const caption =
  banners > 1
    ? `after: ${banners} independent banners — planner labelled "${labels[0] ?? ""}"`
    : `before: planner error replaced the code agent's banner (${banners} banner)`;

await page.evaluate((text) => {
  const el = document.createElement("div");
  el.setAttribute("data-evidence-caption", "");
  el.textContent = text;
  el.style.cssText = [
    "position:fixed",
    "left:16px",
    "bottom:16px",
    "z-index:2147483647",
    "padding:8px 12px",
    "border-radius:8px",
    "background:#111",
    "color:#fff",
    "font:600 13px/1.4 system-ui,sans-serif",
    "box-shadow:0 2px 12px rgba(0,0,0,.4)",
  ].join(";");
  document.body.appendChild(el);
}, caption);

const shot = join(HERE, `planner-error-${label}.png`);
await page.screenshot({ path: shot, fullPage: false });

console.log(
  JSON.stringify(
    {
      label,
      url: target,
      hasPlannerSlot: applied.hasPlannerSlot,
      store: { main: applied.main, planner: applied.planner },
      banners,
      labels,
      contents,
      pageErrors: errors,
      screenshot: shot,
    },
    null,
    2,
  ),
);

await browser.close();