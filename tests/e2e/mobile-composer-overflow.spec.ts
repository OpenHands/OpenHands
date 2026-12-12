import { expect, test } from "@playwright/test";

test.use({ viewport: { width: 320, height: 700 }, hasTouch: true });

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
  await page.goto("/conversations");
  const consent = page.getByRole("dialog", { name: "Help improve OpenHands" });
  await expect(consent).toBeVisible({ timeout: 30000 });
  await consent.getByRole("checkbox").uncheck();
  await consent.getByRole("button", { name: "Confirm preferences" }).click();
  await expect(consent).toBeHidden();
});

test("the overflow Model menu can be tapped on a 320px New Chat", async ({
  page,
}) => {
  await page.getByRole("button", { name: "More input actions" }).tap();
  await page.getByTestId("overflow-model-button").tap();

  const submenu = page.getByTestId("overflow-model-submenu");
  await expect(submenu).toBeInViewport({ ratio: 1 });
  await submenu.getByRole("link", { name: "LLM Profiles" }).tap();

  await expect(page).toHaveURL(/\/settings/);
});
