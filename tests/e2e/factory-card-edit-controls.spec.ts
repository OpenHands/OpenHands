import { expect, test, type Locator, type Page } from "@playwright/test";

// The merged-prs-qa factory in the mock API: its installed cards and their
// values come from src/mocks (MOCK_MERGED_PRS_PER_DAY, MOCK_OPEN_PRS_ROWS).
const FACTORY_ID = "f1000000-0000-0000-0000-000000000002";

/** Opens the mock metrics factory's Overview as an onboarded local user. */
async function openMockFactoryOverview(page: Page) {
  await page.addInitScript(() => {
    window.localStorage.setItem("analytics-consent", "false");
    window.localStorage.setItem("openhands-telemetry-consent", "denied");
    window.localStorage.setItem("openhands-telemetry-first-use", "true");
    window.localStorage.setItem("openhands-onboarded", "1");
    window.localStorage.setItem(
      "openhands-backends",
      JSON.stringify([
        {
          id: "default-local",
          name: "Local",
          host: window.location.origin,
          apiKey: "",
          kind: "local",
        },
      ]),
    );
    window.localStorage.setItem(
      "openhands-active-backend",
      JSON.stringify({ backendId: "default-local", orgId: null }),
    );
  });
  await page.goto(`/factories/${FACTORY_ID}/overview`);
  // Mock settings have no analytics choice yet, so the local consent prompt
  // covers the page until it is answered.
  await page.getByTestId("confirm-telemetry-preferences").click();
}

/** The edit controls of a card that are not wholly inside it. */
async function controlsOutside(card: Locator) {
  const frame = await card.boundingBox();
  if (!frame) throw new Error("card is not visible");
  const outside: string[] = [];
  for (const control of await card
    .locator("[data-card-handle], button[aria-label]")
    .all()) {
    const box = await control.boundingBox();
    if (
      !box ||
      box.x < frame.x ||
      box.y < frame.y ||
      box.x + box.width > frame.x + frame.width ||
      box.y + box.height > frame.y + frame.height
    ) {
      outside.push((await control.getAttribute("aria-label")) ?? "");
    }
  }
  return outside;
}

/** The distinct rows the card's edit controls sit on. */
async function controlRows(card: Locator) {
  const tops = new Set<number>();
  for (const control of await card
    .locator("[data-card-handle], button[aria-label]")
    .all()) {
    tops.add(Math.round((await control.boundingBox())!.y));
  }
  return tops.size;
}

test("keeps every edit control inside a narrow table card", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await openMockFactoryOverview(page);
  await page.getByRole("button", { name: "Edit layout" }).click();
  const addOpenPrs = page.getByRole("button", { name: "Add Open PRs" });
  if (await addOpenPrs.isVisible()) await addOpenPrs.click();

  const table = page.getByTestId("factory-card-open-prs");
  const scalar = page.getByTestId("factory-card-merged-prs");
  await expect(table).toBeVisible();

  for (const size of ["Small", "Tall"]) {
    await table.getByRole("button", { name: `Open PRs: ${size}` }).click();
    await expect(table).toHaveAttribute("data-size", size.toLowerCase());
    // Move, four sizes, Options and Remove.
    await expect(
      table.locator("[data-card-handle], button[aria-label]"),
    ).toHaveCount(7);
    expect(await controlsOutside(table)).toEqual([]);
  }

  // A scalar card at the same width still fits its controls on one row.
  await expect(scalar).toHaveAttribute("data-size", "small");
  expect(await controlsOutside(scalar)).toEqual([]);
  expect(await controlRows(scalar)).toBe(1);
});
