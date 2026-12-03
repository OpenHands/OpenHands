import { expect, test } from "@playwright/test";

test.describe("Skip-to-content link", () => {
  test.beforeEach(async ({ page }) => {
    await page.addInitScript(() => {
      localStorage.setItem("analytics-consent", "false");
      localStorage.setItem("openhands-onboarded", "1");
      localStorage.setItem("openhands-telemetry-consent", "denied");
      localStorage.setItem("openhands-telemetry-first-use", "true");
      localStorage.setItem(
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
      localStorage.setItem(
        "openhands-active-backend",
        JSON.stringify({ backendId: "default-local", orgId: null }),
      );
    });
    await page.route(/posthog|z\.openhands\.dev/, (route) => route.abort());
  });

  test("Tab reveals the link and Enter moves focus to main", async ({
    page,
  }) => {
    await page.goto("/settings/app");
    await page.waitForLoadState("networkidle");

    const consent = page.getByTestId("telemetry-consent-form");
    const hasConsentPrompt = await consent
      .waitFor({ state: "visible", timeout: 3_000 })
      .then(
        () => true,
        () => false,
      );
    if (hasConsentPrompt) {
      await consent.getByRole("checkbox").uncheck();
      await consent.getByTestId("confirm-telemetry-preferences").click();
      await expect(consent).toBeHidden();
    }

    const skipLink = page.getByRole("link", { name: "Skip to main content" });
    await expect(skipLink).toBeAttached();

    await page.evaluate(() => {
      document.body.tabIndex = -1;
      document.body.focus();
      document.body.removeAttribute("tabindex");
    });

    await page.keyboard.press("Tab");
    await expect(skipLink).toBeFocused();

    await page.keyboard.press("Enter");

    const main = page.locator("main").first();
    await expect(main).toHaveAttribute("tabindex", "-1");
  });
});
