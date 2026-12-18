// Two browsers on one factory Overview, against a running Canvas and automation service.
// node .pr/factory-shared-layout/evidence.mjs <origin> <api key> <out dir> <before|after>
//
// "before" is the parent branch: the layout is saved in the browser.
// "after" is this branch: the layout is saved by the automation service.
import { chromium } from "playwright";

const [origin, apiKey, out, mode] = process.argv.slice(2);
const browser = await chromium.launch();

async function openBrowser() {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
  });
  await context.addInitScript(
    ([host, key]) => {
      const backend = {
        id: "demo",
        name: "Local",
        host,
        apiKey: key,
        kind: "local",
      };
      localStorage.setItem("openhands-onboarded", "true");
      // No usage data from a test run, and no dialog that asks about it.
      localStorage.setItem("openhands-telemetry-consent", "denied");
      localStorage.setItem(
        "openhands-sidebar-onboarding-checklist-dismissed",
        "true",
      );
      localStorage.setItem("openhands-backends", JSON.stringify([backend]));
      localStorage.setItem(
        "openhands-active-backend",
        JSON.stringify({ backendId: "demo" }),
      );
    },
    [origin, apiKey],
  );
  const page = await context.newPage();
  page.on("pageerror", (error) => console.log("pageerror", error.message));
  return page;
}

/** Turns Factories on and makes one factory, through the app's own API modules. */
async function prepareFactory(page) {
  await page.goto(`${origin}/factories`);
  // A new local backend asks once about usage data: say no, so the dialog is gone.
  const usageData = page.getByRole("checkbox", {
    name: "Send anonymous usage data",
  });
  try {
    await usageData.waitFor({ timeout: 10_000 });
    await usageData.uncheck();
    await page.getByRole("button", { name: "Confirm preferences" }).click();
    await usageData.waitFor({ state: "detached" });
  } catch {
    // Already answered on an earlier run.
  }
  return page.evaluate(
    async ([host, key]) => {
      const { experimentalFeaturesService } =
        await import("/src/api/experimental-features-service/experimental-features-service.api.ts");
      await experimentalFeaturesService.updateExperimentalFeature({
        backend: {
          id: "demo",
          name: "Local",
          host,
          apiKey: key,
          kind: "local",
        },
        key: "factories",
        enabled: true,
      });
      const { default: service } =
        await import("/src/api/automation-service/automation-service.api.ts");
      const { factories } = await service.listFactories();
      const found = factories.find(({ name }) => name === "Core SDLC");
      return (found ?? (await service.createFactory("Core SDLC"))).id;
    },
    [origin, apiKey],
  );
}

async function openOverview(page, factoryId) {
  await page.goto(`${origin}/factories/${factoryId}/overview`);
  await page.waitForSelector('[data-testid="factory-overview-grid"]');
  await page.waitForFunction(() =>
    [...document.querySelectorAll('[data-testid^="factory-overview-"]')].every(
      (value) => value.textContent !== "…",
    ),
  );
}

const shownCards = (page) =>
  page.evaluate(() =>
    [...document.querySelectorAll("[data-card]")].map(
      (card) => `${card.dataset.card}:${card.dataset.size}`,
    ),
  );

const card = (page, name) => page.locator(`[data-card$=":${name}"]`);

/** Makes Runs tall, takes Success rate off the page and puts Failed first. */
async function changeLayout(page) {
  await page.getByRole("button", { name: "Edit layout" }).click();
  await card(page, "runs").getByTitle("Tall").click();
  await card(page, "success-rate")
    .getByRole("button", { name: /^Remove/ })
    .click();
  const handle = card(page, "failed").locator("[data-card-handle]");
  await handle.focus();
  for (let step = 0; step < 2; step += 1) await handle.press("ArrowLeft");
}

const save = (page) => page.getByRole("button", { name: "Save" }).click();

const first = await openBrowser();
const factoryId = await prepareFactory(first);
const second = await openBrowser();

await openOverview(first, factoryId);
console.log(mode, "first browser, as loaded:", await shownCards(first));
await changeLayout(first);
await first.screenshot({ path: `${out}/${mode}-1-first-browser-editing.png` });
await save(first);
await first.getByRole("button", { name: "Edit layout" }).waitFor();
console.log(mode, "first browser, saved:", await shownCards(first));
await first.screenshot({ path: `${out}/${mode}-2-first-browser-saved.png` });

await openOverview(second, factoryId);
console.log(mode, "second browser:", await shownCards(second));
await second.screenshot({ path: `${out}/${mode}-3-second-browser.png` });

if (mode === "after") {
  // Both browsers start editing the same version. The first one saves first.
  await second.getByRole("button", { name: "Edit layout" }).click();
  await card(second, "failed").getByTitle("Large").click();
  await first.getByRole("button", { name: "Edit layout" }).click();
  await card(first, "completed").getByTitle("Tall").click();
  await save(first);
  await first.getByRole("button", { name: "Edit layout" }).waitFor();
  await save(second);
  await second.locator('[data-testid="factory-layout-conflict"]').waitFor();
  console.log(mode, "second browser, save refused:", await shownCards(second));
  await second.screenshot({
    path: `${out}/${mode}-4-second-browser-conflict.png`,
  });
  await second.getByRole("button", { name: "Load latest" }).click();
  await second.getByRole("button", { name: "Edit layout" }).waitFor();
  await second.waitForFunction(
    () =>
      document.querySelector('[data-card$=":completed"]')?.dataset.size ===
      "tall",
  );
  console.log(mode, "second browser, latest loaded:", await shownCards(second));
  await second.screenshot({
    path: `${out}/${mode}-5-second-browser-latest.png`,
  });

  // Back to the default layout, so the script can run again.
  await second.getByRole("button", { name: "Edit layout" }).click();
  await second.getByRole("button", { name: "Reset to default" }).click();
  await save(second);
  await second.getByRole("button", { name: "Edit layout" }).waitFor();
  console.log(mode, "second browser, reset:", await shownCards(second));
}

await browser.close();
