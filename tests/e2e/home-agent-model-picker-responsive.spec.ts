import { expect, test, type Locator, type Page } from "@playwright/test";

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

/** Opens New Chat at a viewport size, then the agent and model picker. */
async function openPicker(page: Page, width: number) {
  await page.setViewportSize({ width, height: 844 });
  await page.goto("/conversations");
  // Mock settings have no analytics choice yet, so the local consent prompt
  // covers the page until it is answered.
  await page.getByTestId("confirm-telemetry-preferences").click();
  await page.getByTestId("chat-input-agent-model-picker").click();
  const popover = page.getByTestId("chat-input-agent-model-popover");
  await expect(popover).toBeVisible();
  return popover;
}

/** Retried: the picker moves in the frame after a resize. */
async function expectInsideViewport(page: Page, element: Locator) {
  await expect(async () => {
    const box = (await element.boundingBox())!;
    const { width, height } = page.viewportSize()!;
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(width);
    expect(box.y).toBeGreaterThanOrEqual(0);
    expect(box.y + box.height).toBeLessThanOrEqual(height);
  }).toPass({ timeout: 5000 });
}

const scrollsSideways = (element: Locator) =>
  element.evaluate((node) => node.scrollWidth > node.clientWidth);

for (const width of [320, 390]) {
  test(`keeps every choice reachable in a ${width}px viewport, wherever the page is scrolled`, async ({
    page,
  }) => {
    const popover = await openPicker(page, width);
    const pill = page.getByTestId("chat-input-agent-model-picker");
    await expect(popover).toHaveAttribute("data-layout", "compact");

    // The composer low on the page, then near its top.
    for (const block of ["end", "start"] as const) {
      await pill.evaluate(
        (node, position) => node.scrollIntoView({ block: position }),
        block,
      );
      await expectInsideViewport(page, popover);
      expect(await scrollsSideways(popover)).toBe(false);
      expect(await scrollsSideways(page.locator("html"))).toBe(false);
      for (const choice of [
        ...(await popover
          .locator('[data-testid^="chat-input-agent-profile-option-"]')
          .all()),
        popover.getByRole("link", { name: "Manage agent profiles" }),
      ]) {
        await expectInsideViewport(page, choice);
      }
    }

    await popover
      .getByTestId("chat-input-agent-profile-option-research")
      .click();
    await expect(pill).toContainText("research");
  });
}

test("follows a resize between phone and desktop widths, wide and at the pill where it fits", async ({
  page,
}) => {
  const popover = await openPicker(page, 1440);
  const pill = page.getByTestId("chat-input-agent-model-picker");

  for (const width of [1440, 390, 320, 1024]) {
    await page.setViewportSize({ width, height: 844 });
    await expect(popover).toHaveAttribute(
      "data-layout",
      width < 640 ? "compact" : "wide",
    );
    await expectInsideViewport(page, popover);
  }
  expect((await popover.boundingBox())!.x).toBeCloseTo(
    (await pill.boundingBox())!.x,
    0,
  );
});
