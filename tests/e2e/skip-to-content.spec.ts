import { expect, test } from "@playwright/test";

test.describe("Skip-to-content link", () => {
  test("Tab reveals the link and Enter moves focus to main", async ({
    page,
  }) => {
    await page.goto("/");

    const skipLink = page.getByRole("link", { name: "Skip to main content" });

    await expect(skipLink).toBeAttached();
    await expect(skipLink).not.toBeInViewport();

    await page.keyboard.press("Tab");

    await expect(skipLink).toBeFocused();
    await expect(skipLink).toBeInViewport();

    await page.keyboard.press("Enter");

    const main = page.locator("main").first();
    await expect(main).toBeFocused();
    await expect(main).toHaveAttribute("tabindex", "-1");
  });
});
