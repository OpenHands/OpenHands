import { expect, test, type Page } from "@playwright/test";

// maven-2 factory in src/mocks/automations.mock.ts: owns the two automations
// whose ids tag the mock factory conversations in src/mocks/conversation-handlers.ts.
const FACTORY_WITH_CONVERSATIONS_ID = "f1000000-0000-0000-0000-000000000001";
// merged-prs-qa factory in src/mocks/automations.mock.ts: owns no automations,
// so the conversations card renders its empty state.
const FACTORY_WITHOUT_CONVERSATIONS_ID = "f1000000-0000-0000-0000-000000000002";

async function openMockFactoryOverview(page: Page, factoryId: string) {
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
  await page.goto(`/factories/${factoryId}/overview`);
  await page.getByTestId("confirm-telemetry-preferences").click();
}

async function addConversationsCard(page: Page) {
  await page.getByRole("button", { name: "Edit layout" }).click();
  const builtinGroup = page.getByTestId("factory-card-group-builtin");
  if ((await builtinGroup.getAttribute("aria-expanded")) !== "true") {
    await builtinGroup.click();
  }
  await page.getByRole("button", { name: "Add Conversations" }).click();
  await page.getByRole("button", { name: "Save", exact: true }).click();
}

test("adds a built-in conversations card on a factory Overview, resizes it, and opens a conversation", async ({
  page,
}) => {
  await openMockFactoryOverview(page, FACTORY_WITH_CONVERSATIONS_ID);

  await addConversationsCard(page);

  const card = page.getByTestId("factory-card-platform:conversations");
  await expect(card).toBeVisible();

  const rows = card
    .getByTestId("conversations-card-list")
    .getByRole("listitem");
  await expect(rows).toHaveCount(2);

  // Ordered most recently updated first, with sidebar status dots and relative times.
  await expect(rows.nth(0)).toContainText("PR Triage Digest — #412");
  await expect(
    rows.nth(0).getByTestId("conversation-status-working"),
  ).toBeVisible();
  await expect(rows.nth(1)).toContainText("PR Review on Open — #409");
  await expect(
    rows.nth(1).getByTestId("conversation-status-check"),
  ).toBeVisible();

  // Small size shows count only; large shows the list again.
  await page.getByRole("button", { name: "Edit layout" }).click();
  await card.getByRole("button", { name: "Conversations: Small" }).click();
  await page.getByRole("button", { name: "Save", exact: true }).click();

  await expect(card.getByTestId("conversations-card-count")).toHaveText("2");
  await expect(card.getByTestId("conversations-card-list")).toHaveCount(0);

  await page.getByRole("button", { name: "Edit layout" }).click();
  await card.getByRole("button", { name: "Conversations: Large" }).click();
  await page.getByRole("button", { name: "Save", exact: true }).click();

  // Clicking a row opens /conversations/:id.
  await card.getByRole("link", { name: /PR Triage Digest — #412/ }).click();
  await expect(page).toHaveURL(/\/conversations\/factory-conv-running(\?|$)/);
});

test("shows the centered empty state when a factory has no matching conversations", async ({
  page,
}) => {
  await openMockFactoryOverview(page, FACTORY_WITHOUT_CONVERSATIONS_ID);

  await addConversationsCard(page);

  const card = page.getByTestId("factory-card-platform:conversations");
  await expect(card.getByTestId("conversations-card-empty")).toHaveText(
    "No conversations match the filter criteria.",
  );
});
