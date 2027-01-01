import { expect, test, type Locator, type Page } from "@playwright/test";

// The help card docks over the foot of the setup form. At phone width it
// stacks its button under its text, and the form must still leave room for
// every control above it once scrolled to the end.
test.use({ viewport: { width: 390, height: 844 } });
// The first visit waits for the mock dev server to compile the app.
test.setTimeout(90_000);

test.beforeEach(async ({ page }) => {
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
});

async function openSetupPage(page: Page, route: string) {
  await page.goto(route);
  const consent = page.getByTestId("telemetry-consent-form");
  await expect(consent).toBeVisible({ timeout: 60_000 });
  await page
    .getByRole("checkbox", { name: /Send anonymous usage data/ })
    .uncheck();
  await page.getByTestId("confirm-telemetry-preferences").click();
  await expect(consent).toHaveCount(0);
  await expect(page.getByTestId("agent-call-to-action")).toBeVisible();
}

async function scrollFormToEnd(page: Page) {
  await page.evaluate(() => {
    const scroller = document.querySelector<HTMLElement>(
      ".automation-setup-scroll-gutter.overflow-y-auto",
    );
    if (scroller) scroller.scrollTop = scroller.scrollHeight;
  });
}

/** The control itself, not the docked card, is under its centre. */
async function expectReachable(control: Locator) {
  const box = await control.boundingBox();
  expect(box).not.toBeNull();
  const isOnTop = await control.evaluate(
    (element, point) => {
      const hit = document.elementFromPoint(point.x, point.y);
      return !!hit && (element === hit || element.contains(hit));
    },
    { x: box!.x + box!.width / 2, y: box!.y + box!.height / 2 },
  );
  expect(isOnTop).toBe(true);
}

test("keeps the card's text readable at phone width", async ({ page }) => {
  await openSetupPage(page, "/automations/setup");

  const card = await page.getByTestId("agent-call-to-action").boundingBox();
  const body = await page
    .getByTestId("agent-call-to-action-body")
    .boundingBox();
  const button = await page
    .getByTestId("agent-call-to-action-start")
    .boundingBox();

  expect(body!.width).toBeGreaterThan(card!.width / 2);
  expect(button!.y).toBeGreaterThanOrEqual(body!.y + body!.height);
});

test("leaves Name and Add Timeout above the card at the end of the form", async ({
  page,
}) => {
  await openSetupPage(page, "/automations/setup");

  await scrollFormToEnd(page);

  await expectReachable(page.getByTestId("automation-setup-name"));
  await expectReachable(page.getByTestId("automation-setup-add-timeout"));
});

test("leaves Timeout seconds and Name above the card once a timeout is added", async ({
  page,
}) => {
  await openSetupPage(page, "/automations/setup");
  await page.getByTestId("automation-setup-add-timeout").click();

  await scrollFormToEnd(page);

  await expectReachable(page.getByTestId("automation-setup-timeout"));
  await expectReachable(page.getByTestId("automation-setup-name"));
});

test("leaves a template's last control above the card", async ({ page }) => {
  await openSetupPage(page, "/automations/new/news-digest");
  const review = page.getByTestId("setup-review");
  await expect(review).toBeVisible();

  await scrollFormToEnd(page);

  await expectReachable(
    review.locator("input, textarea, select, button").last(),
  );
});
