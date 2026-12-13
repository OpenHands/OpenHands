import { expect, test, type Page } from "@playwright/test";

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
          name: "Local QA",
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

async function openHomeChooser(page: Page, width: number) {
  await page.setViewportSize({ width: 1024, height: 844 });
  await page.clock.install();
  // Mock mode starts without LLM profiles. Seed the one the mocked default
  // agent profile references before Home loads its profile queries.
  await page.goto("/customize");
  const consent = page.getByRole("dialog", { name: "Help improve OpenHands" });
  await expect(consent).toBeVisible({ timeout: 30000 });
  await consent.getByRole("checkbox").uncheck();
  await consent.getByRole("button", { name: "Confirm preferences" }).click();
  await expect(consent).toBeHidden();
  await page.evaluate(async () => {
    await fetch("/api/profiles/default", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        llm: { model: "openai/gpt-4o-mini", api_key: "test-key" },
      }),
    });
    await fetch("/api/profiles/default/activate", { method: "POST" });
  });
  // Age out the cached settings and profiles so Home refetches them.
  await page.clock.fastForward("06:00");
  await page.getByRole("link", { name: "New Chat" }).click();
  await page.setViewportSize({ width, height: 844 });
  await page.getByTestId("chat-input-llm-profile").click();
  const popover = page.getByTestId("chat-input-llm-profile-popover");
  await expect(popover).toBeVisible();
  return popover;
}

async function expectInsideViewport(page: Page, width: number) {
  const popover = page.getByTestId("chat-input-llm-profile-popover");
  await expect
    .poll(async () => {
      const box = (await popover.boundingBox())!;
      return box.x >= 0 && box.x + box.width <= width;
    })
    .toBe(true);
  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth <=
        document.documentElement.clientWidth,
    ),
  ).toBe(true);
}

for (const width of [320, 390]) {
  test(`home profile chooser stays inside a ${width}px viewport`, async ({
    page,
  }) => {
    const popover = await openHomeChooser(page, width);
    await expectInsideViewport(page, width);
    await expect(
      popover.getByTestId(/^chat-input-home-agent-profile-option-/).first(),
    ).toBeInViewport();
    await expect(
      popover.getByTestId(/^chat-input-llm-profile-option-/).first(),
    ).toBeInViewport();
  });
}

test("home profile chooser keeps two columns and re-clamps on resize", async ({
  page,
}) => {
  const popover = await openHomeChooser(page, 1024);
  const columns = await popover.evaluate((menu) => {
    const grid = [menu, ...menu.querySelectorAll("*")].find(
      (el) => getComputedStyle(el).display === "grid",
    )!;
    return getComputedStyle(grid).gridTemplateColumns.split(" ");
  });
  expect(columns).toHaveLength(2);
  await expectInsideViewport(page, 1024);

  for (const width of [390, 320, 1024]) {
    await page.setViewportSize({ width, height: 844 });
    await expectInsideViewport(page, width);
  }
});
