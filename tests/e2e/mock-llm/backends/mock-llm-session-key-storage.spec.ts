/**
 * Mock-LLM E2E test for tab-scoped non-loopback backend session keys.
 *
 * Verifies the persistence policy from #19958:
 *   1. Connecting a non-loopback backend through the UI stores the backend
 *      record in `localStorage["openhands-backends"]` with a blanked
 *      `apiKey: ""`, while the real key lives in
 *      `sessionStorage["openhands-session-keys"]`.
 *   2. Reloading the tab re-hydrates the key from `sessionStorage` so the
 *      session stays connected without re-entering the API key.
 */

import {
  test,
  expect,
  type Page,
  type APIRequestContext,
} from "@playwright/test";
import {
  BACKEND_URL,
  SESSION_API_KEY,
  seedLocalStorage,
  routeSessionApiKey,
  waitForTestId,
} from "../utils/mock-llm-helpers";

const REMOTE_BACKEND_HOST = "http://remote-backend.example:18300";
const REMOTE_BACKEND_NAME = "Remote Backend";

async function proxyRemoteBackend(
  page: Page,
  request: APIRequestContext,
): Promise<void> {
  const allowedOrigin = new URL(BACKEND_URL).origin;

  await page.route(`${REMOTE_BACKEND_HOST}/**`, async (route) => {
    const req = route.request();
    if (req.method() === "OPTIONS") {
      await route.fulfill({
        status: 204,
        headers: {
          "access-control-allow-origin": allowedOrigin,
          "access-control-allow-methods":
            "GET, POST, PUT, PATCH, DELETE, OPTIONS",
          "access-control-allow-headers": "*",
          "access-control-allow-credentials": "true",
        },
      });
      return;
    }

    const parsed = new URL(req.url());
    const targetUrl = `${BACKEND_URL}${parsed.pathname}${parsed.search}`;
    const headers = { ...req.headers() };
    delete headers["host"];
    headers["origin"] = allowedOrigin;

    const resp = await request.fetch(targetUrl, {
      method: req.method(),
      headers,
      data: req.postDataBuffer() ?? undefined,
    });

    await route.fulfill({
      status: resp.status(),
      headers: {
        ...resp.headers(),
        "access-control-allow-origin": allowedOrigin,
        "access-control-allow-credentials": "true",
      },
      body: await resp.body(),
    });
  });
}

test.describe("session key storage: non-loopback backend", () => {
  test("blanks apiKey in localStorage, keeps it in sessionStorage, and stays connected across reload", async ({
    page,
    request,
  }) => {
    await seedLocalStorage(page);
    await routeSessionApiKey(page);
    await proxyRemoteBackend(page, request);

    await page.goto("/", { waitUntil: "domcontentloaded" });
    await waitForTestId(page, "home-chat-launcher");

    // Connect a non-loopback backend via the sidebar backend selector.
    await page.getByTestId("backend-selector").click();
    await page.getByTestId("add-backend-menu-item").click();
    await expect(page.getByTestId("add-backend-modal")).toBeVisible({
      timeout: 5_000,
    });

    await page.getByTestId("add-backend-option-agent-server").click();
    await expect(
      page.getByTestId("add-backend-agent-server-panel"),
    ).toBeVisible({ timeout: 5_000 });

    const nameInput = page.getByTestId("add-backend-name");
    await nameInput.click();
    await nameInput.fill(REMOTE_BACKEND_NAME);

    const hostInput = page.getByTestId("add-backend-host");
    await hostInput.click();
    await hostInput.fill(REMOTE_BACKEND_HOST);

    const keyInput = page.getByTestId("add-backend-api-key");
    await keyInput.click();
    await keyInput.fill(SESSION_API_KEY);

    await page.getByTestId("add-backend-submit").click();
    await expect(page.getByTestId("add-backend-modal")).not.toBeVisible({
      timeout: 15_000,
    });

    // Verify the persisted record is blanked and the key lives in sessionStorage.
    const storageBeforeReload = await page.evaluate((targetHost) => {
      const backendsRaw = window.localStorage.getItem("openhands-backends");
      const sessionKeysRaw = window.sessionStorage.getItem(
        "openhands-session-keys",
      );
      const backends = backendsRaw
        ? (JSON.parse(backendsRaw) as Array<{
            id: string;
            host: string;
            apiKey: string;
          }>)
        : [];
      const sessionKeys = sessionKeysRaw
        ? (JSON.parse(sessionKeysRaw) as Record<string, string>)
        : {};
      const remote = backends.find((b) => b.host === targetHost);
      return { remote, sessionKeys };
    }, REMOTE_BACKEND_HOST);

    expect(storageBeforeReload.remote).toBeDefined();
    expect(storageBeforeReload.remote?.apiKey).toBe("");
    expect(
      storageBeforeReload.sessionKeys[storageBeforeReload.remote!.id],
    ).toBe(SESSION_API_KEY);

    // Reload the tab and verify the session remains connected without re-entering the key.
    await page.reload({ waitUntil: "domcontentloaded" });
    await waitForTestId(page, "home-chat-launcher");
    await expect(page.getByTestId("api-key-entry-screen")).not.toBeVisible({
      timeout: 5_000,
    });

    const storageAfterReload = await page.evaluate((remoteId) => {
      const backendsRaw = window.localStorage.getItem("openhands-backends");
      const sessionKeysRaw = window.sessionStorage.getItem(
        "openhands-session-keys",
      );
      const backends = backendsRaw
        ? (JSON.parse(backendsRaw) as Array<{
            id: string;
            apiKey: string;
          }>)
        : [];
      const sessionKeys = sessionKeysRaw
        ? (JSON.parse(sessionKeysRaw) as Record<string, string>)
        : {};
      return {
        remote: backends.find((b) => b.id === remoteId),
        sessionKey: sessionKeys[remoteId],
      };
    }, storageBeforeReload.remote!.id);

    expect(storageAfterReload.remote?.apiKey).toBe("");
    expect(storageAfterReload.sessionKey).toBe(SESSION_API_KEY);
  });
});
