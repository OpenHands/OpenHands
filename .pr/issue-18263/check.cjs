// Run against a built Canvas from the repository root. No backend, account,
// or model is needed. Playwright serves the built app and intercepts HTTP.
// node .pr/issue-18263/check.cjs before 390 COMPLETED /path/to/base/build
// node .pr/issue-18263/check.cjs after 1440 FAILED
// Use Chrome by default, or set CONTROL_OPENHANDS_BROWSER to a Chromium binary.
const fs = require("node:fs"),
  path = require("node:path"),
  assert = require("node:assert/strict");
const { chromium } = require("@playwright/test");
const [
  phase = "after",
  phone = "1440",
  outcome = "COMPLETED",
  source = "build",
] = process.argv.slice(2);
assert(["before", "after"].includes(phase));
assert(["COMPLETED", "FAILED"].includes(outcome));
assert(["1440", "390"].includes(phone));
const build = path.resolve(source);
assert(
  fs.existsSync(path.join(build, "index.html")),
  "Build Canvas before running the browser check",
);
const root = "http://127.0.0.1:39263";
const caps =
  require("@openhands/extensions/testing/automations/capabilities.json")
    .responses.supported.body;
caps.features = [...(caps.features || []), "automationDrafts"];
const width = Number(phone),
  prefix = phase + "-" + width + "-" + outcome,
  dir = process.env.CAPTURE_DIR || __dirname;
fs.mkdirSync(dir, { recursive: true });
const automation = "0238c80e-03ca-49ad-933b-468938805324",
  draft = "3238c80e-03ca-49ad-933b-468938805324";
let browser, page;
let current,
  run,
  dispatchedAt,
  sends = 0,
  reads = 0,
  readsAtTerminal = null;
const now = () => new Date().toISOString();
async function fixture(route) {
  const req = route.request(),
    url = new URL(req.url());
  if (url.origin !== root) return route.abort();
  const p = url.pathname,
    method = req.method(),
    file = path.resolve(build, "." + decodeURIComponent(p));
  if (
    file.startsWith(build + path.sep) &&
    fs.existsSync(file) &&
    fs.statSync(file).isFile()
  )
    return route.fulfill({ path: file });
  if (req.resourceType() === "document")
    return route.fulfill({ path: path.join(build, "index.html") });
  const json = (body, status = 200) => route.fulfill({ json: body, status });

  if (p === "/server_info")
    return json({
      version: "1.73.1",
      capabilities: [],
      usable_tools: ["terminal", "file_editor"],
      agents: ["CodeActAgent"],
      default_agent: "CodeActAgent",
      models: ["test/fixture"],
      security_analyzers: ["none"],
    });
  if (p.includes("capabilities")) return json(caps);
  if (p.endsWith("/dispatch")) {
    sends++;
    dispatchedAt = Date.now();
    run = {
      id: "89af46ee-23dd-4efb-9010-9735f89b6612",
      automation_id: automation,
      status: "PENDING",
      created_at: now(),
      started_at: now(),
      completed_at: null,
      conversation_id: null,
      bash_command_id: null,
      error_detail: null,
    };
    current.materializedAutomationId = automation;
    current.lastTestRunId = run.id;
    return json(run, 201);
  }
  if (p.endsWith("/runs")) {
    assert.equal(p, "/api/automation/v1/" + automation + "/runs");
    reads++;
    if (!run) return json({ runs: [], total: 0 });
    const age = Date.now() - dispatchedAt;
    const status = age >= 1200 ? outcome : "PENDING";
    console.log("READ +" + age, status);
    if (status === outcome && readsAtTerminal === null) readsAtTerminal = reads;
    return json({
      runs: [
        {
          ...run,
          status,
          completed_at: age >= 1200 ? now() : null,
          error_detail:
            status === "FAILED" ? "Script returned exit code 2" : null,
        },
      ],
      total: 1,
    });
  }
  if (p.includes("/v1/drafts")) {
    if (method === "POST" || method === "PATCH") {
      const b = req.postDataJSON();
      current = {
        id: draft,
        endpoint: b.endpoint,
        name: b.name,
        draft: b.draft,
        dispatchable: true,
        validationErrors: null,
        sourceAutomationId: null,
        materializedAutomationId: null,
        lastTestRunId: null,
        createdAt: now(),
        updatedAt: now(),
      };
      return json(current, method === "POST" ? 201 : 200);
    }
    if (p.endsWith("/drafts"))
      return json({ drafts: current ? [current] : [], total: current ? 1 : 0 });
    return json(current);
  }
  if (p.endsWith("agent-profiles"))
    return json({ profiles: [], active_agent_profile_id: null });
  if (p.endsWith("llm/profiles")) return json({ profiles: [] });
  if (p.endsWith("llm/models")) return json({ models: [] });
  if (p.endsWith("/settings/secrets")) return json({ secrets: [] });
  if (p.includes("experimental")) return json([]);
  if (p.includes("settings"))
    return json({
      agent_settings: {},
      conversation_settings: {},
      misc_settings: {
        app_preferences: {
          language: "en",
          user_consents_to_analytics: false,
          disabled_skills: [],
        },
      },
      llm_api_key_is_set: true,
      provider_tokens_set: {},
      language: "en",
    });
  if (p === "/api/profiles")
    return json({ profiles: [], active_profile: null });
  if (p === "/api/meta-profiles")
    return json({ profiles: [], meta_profiles: [] });
  if (p === "/api/workspaces")
    return json({ items: [], next_page_id: null, workspaces: [] });
  if (p.includes("/canvas-extensions/")) return json({ canvas_extensions: [] });
  if (p.includes("conversations"))
    return json({ items: [], next_page_id: null });
  if (p.includes("automation")) return json({ automations: [], total: 0 });
  return json({});
}
async function shot(label) {
  await page.screenshot({
    path: path.join(dir, prefix + "-" + label + ".png"),
  });
}
(async () => {
  const executablePath = process.env.CONTROL_OPENHANDS_BROWSER;
  browser = await chromium.launch(
    executablePath ? { executablePath } : { channel: "chrome" },
  );
  page = await browser.newPage({
    viewport: { width, height: width === 390 ? 844 : 1000 },
    locale: "en-US",
    serviceWorkers: "block",
    reducedMotion: "reduce",
  });
  page.setDefaultTimeout(5000);
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));
  await page.route("**/*", fixture);
  await page.addInitScript(() => {
    localStorage.setItem("analytics-consent", "false");
    localStorage.setItem("openhands-telemetry-consent", "denied");
    localStorage.setItem("openhands-telemetry-first-use", "true");
    localStorage.setItem("openhands-onboarded", "1");
    localStorage.setItem(
      "openhands-backends",
      JSON.stringify([
        {
          id: "default-local",
          name: "Local",
          host: location.origin,
          apiKey: "",
          kind: "local",
        },
      ]),
    );
    localStorage.setItem(
      "openhands-active-backend",
      JSON.stringify({ backendId: "default-local", orgId: null }),
    );
  });
  const test = (s) => page.getByTestId("automation-setup-" + s);
  await page.goto(root + "/automations/setup");
  const confirm = page.getByTestId("confirm-telemetry-preferences");
  if (
    await confirm.waitFor({ state: "visible", timeout: 1300 }).then(
      () => true,
      () => false,
    )
  ) {
    await page
      .getByRole("checkbox", { name: /Send anonymous usage data/ })
      .uncheck();
    await confirm.click();
  }
  await test("name").fill("Daily build check");
  await test("prompt").fill("Check the latest build status.");
  await test("save-draft").click();
  await test("test").click();
  const row = test("draft-run");
  await row.waitFor();
  await row.scrollIntoViewIfNeeded();
  console.log("START", await row.innerText());
  assert((await row.innerText()).includes("Pending"));
  // Same observation window for both revisions. The run has finished at +1.2s.
  await page.waitForTimeout(4100);
  const result = await row.innerText();
  console.log(
    "AFTER",
    result,
    JSON.stringify({ sends, reads, readsAtTerminal }),
  );
  await shot("result");
  if (phase === "after" && outcome === "FAILED")
    assert(result.includes("Script returned exit code 2"));
  assert(
    result
      .toLowerCase()
      .includes(
        phase === "before"
          ? "pending"
          : outcome === "FAILED"
            ? "failed"
            : "successful",
      ),
  );
  if (phase !== "before") {
    await test("draft-runs-back").click();
    await test("view-test-runs").click();
    // Wait through a second polling interval to detect extra history reads.
    await page.waitForTimeout(3400);
    assert.equal(await row.innerText(), result);
    assert.equal(reads, readsAtTerminal);
    assert(reads >= 1);
  }
  assert.equal(sends, 1);
  assert.deepEqual(errors, []);
  console.log("PASS", prefix);
})()
  .catch(async (e) => {
    console.error(e);
    if (page) {
      console.log((await page.locator("body").innerText()).slice(0, 930));
      await shot("error");
    }
    process.exitCode = 1;
  })
  .finally(async () => {
    await browser?.close();
  });
