import { expect, test } from "@playwright/test";

// The merged-prs-qa factory in the mock API: its installed cards and their
// values come from src/mocks (MOCK_MERGED_PRS_PER_DAY).
const FACTORY_ID = "f1000000-0000-0000-0000-000000000002";

test("draws an installed time series card on a factory Overview", async ({
  page,
}) => {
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

  // The default layout has the first installed card: a scalar.
  await expect(page.getByTestId("factory-card-value-merged-prs")).toHaveText(
    "27",
  );

  await page.getByRole("button", { name: "Edit layout" }).click();
  await page.getByRole("button", { name: "Add Merged PRs over time" }).click();
  await page.getByRole("button", { name: "Save", exact: true }).click();

  const series = page.getByTestId("factory-card-merged-prs-over-time");
  await expect(
    series.getByTestId("factory-card-value-merged-prs-over-time"),
  ).toHaveText("27");
  const chart = series.getByRole("img", { name: /^Merged PRs over time:/ });
  await expect(chart).toBeVisible();
  const label = (await chart.getAttribute("aria-label")) ?? "";
  const buckets = label.slice(label.indexOf(":") + 1).split("; ");
  expect(buckets.map((bucket) => bucket.split(" · ")[1])).toEqual([
    "0",
    "5",
    "3",
    "0",
    "4",
    "6",
    "2",
    expect.stringMatching(/^7, in progress, as of \d\d:\d\d$/),
  ]);
  await expect(series.getByTestId("metric-sparkline-open")).toHaveCount(1);
});
