/**
 * Shared helpers for mock-LLM E2E tests.
 *
 * These mirror the live E2E helpers but are tuned for the mock-LLM setup:
 * shorter timeouts (responses are instant), no real credential handling.
 */

import { resolve } from "node:path";
import { expect, type APIRequestContext, type Page } from "@playwright/test";

// Tokens that the mock LLM server uses — must match mock-llm-server.py.
export const BASH_TOKEN = "MOCK_LLM_E2E_BASH_OK";
export const REPLY_TOKEN = "MOCK_LLM_E2E_REPLY_OK";
export const BASH_COMMAND = `echo ${BASH_TOKEN}`;

/** Reply token used by the image-upload test trajectory. */
export const IMAGE_REPLY_TOKEN = "MOCK_LLM_IMAGE_OK";

/**
 * A minimal valid 1×1 white pixel PNG, base64-encoded.
 * Used as a lightweight test fixture for image-upload E2E tests — small
 * enough to keep request bodies manageable while still being a real PNG that
 * the browser's FileReader can process.
 */
export const MINIMAL_PNG_BASE64 =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVQI12NgAAIABQAABjE+ibYAAAAASUVORK5CYII=";

// Ports / URLs — set via env or defaults matching playwright.mock-llm.config.ts.
// The agent-canvas binary exposes a single ingress port; API calls are proxied
// through it, so BACKEND_URL = ingress URL (no separate backend port).
export const MOCK_LLM_PORT = process.env.MOCK_LLM_PORT ?? "9999";

// URL tests use to hit the mock LLM admin API (always on the host).
export const MOCK_LLM_BASE_URL = `http://127.0.0.1:${MOCK_LLM_PORT}`;

// URL the agent-server uses to reach the mock LLM for inference calls.
// In the npm path both run on the host, so this equals MOCK_LLM_BASE_URL.
// In Docker with --network host on Linux this also works as-is.
// For Docker on macOS (bridge networking), set MOCK_LLM_AGENT_URL to
// http://host.docker.internal:<port> so the container can reach the host.
export const MOCK_LLM_AGENT_URL =
  process.env.MOCK_LLM_AGENT_URL ?? MOCK_LLM_BASE_URL;
export const BACKEND_URL =
  process.env.MOCK_LLM_BACKEND_URL ?? "http://localhost:18300";
// Public-mode static server (--auth-required, no session key injected).
export const PUBLIC_MODE_URL =
  process.env.MOCK_LLM_PUBLIC_MODE_URL ?? "http://localhost:18301";
export const SESSION_API_KEY = (() => {
  const key =
    process.env.MOCK_LLM_SESSION_API_KEY ??
    process.env.LOCAL_BACKEND_API_KEY ??
    process.env.LIVE_E2E_SESSION_API_KEY ??
    "";
  if (!key) throw new Error("Session API key is required for mock-LLM E2E.");
  return key;
})();

/** Seed localStorage with flags that skip onboarding / analytics modals
 *  and a default local backend so the app boots straight into the home
 *  page. The backend registry is seeded explicitly for two reasons:
 *
 *    1. It guarantees a deterministic backend entry across tests even
 *       when key rotation or stale-state scenarios are exercised.
 *    2. It avoids depending on the runtime injection ordering between
 *       `page.addInitScript` and the static-server's `<head>` script.
 *
 *  As of the published-binary session-key fix, the static-server also
 *  exposes the runtime key via `window.__AGENT_CANVAS_SESSION_API_KEY__`,
 *  which `getBakedSessionApiKey()` reads — so a real user with an empty
 *  localStorage no longer needs this seeding to reach onboarding.  See
 *  `auth mode: fresh install with runtime-injected key` in
 *  `mock-llm-auth-modes.spec.ts` for the test that covers that path. */
export async function seedBackendAnalyticsConsent(
  backendUrl = BACKEND_URL,
  apiKey = SESSION_API_KEY,
) {
  const response = await fetch(`${backendUrl}/api/settings`, {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      "X-Session-API-Key": apiKey,
    },
    body: JSON.stringify({
      misc_settings_diff: {
        app_preferences: { user_consents_to_analytics: false },
      },
    }),
  });

  expect(
    response.ok,
    `failed to seed analytics consent on ${backendUrl}: ${response.status}`,
  ).toBe(true);
}

export async function seedLocalStorage(page: Page) {
  await seedBackendAnalyticsConsent();
  await page.addInitScript(
    ({ apiKey }) => {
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
            apiKey,
            kind: "local",
          },
        ]),
      );
    },
    { apiKey: SESSION_API_KEY },
  );
}

const pagesWithSessionApiKeyRoute = new WeakSet<Page>();

/** Inject session API key header into requests targeting the backend. */
export async function routeSessionApiKey(page: Page) {
  // Register once per page. Playwright runs the newest matching route first
  // and this one `continue()`s every backend request, so a repeat call from a
  // helper would shadow an endpoint the spec has stubbed in between.
  if (pagesWithSessionApiKeyRoute.has(page)) return;
  pagesWithSessionApiKeyRoute.add(page);
  const origin = new URL(BACKEND_URL).origin;
  const escaped = origin.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  await page.route(new RegExp(`^${escaped}(?:/|$)`), async (route) => {
    await route.continue({
      headers: {
        ...route.request().headers(),
        "X-Session-API-Key": SESSION_API_KEY,
      },
    });
  });
}

/** Wait until the URL matches a pattern. */
export async function waitForPath(
  page: Page,
  pattern: RegExp,
  timeout = 30_000,
) {
  await expect
    .poll(() => page.evaluate(() => window.location.pathname).catch(() => ""), {
      timeout,
    })
    .toMatch(pattern);
}

/** Wait for a data-testid element to exist in the DOM. */
export async function waitForTestId(
  page: Page,
  testId: string,
  timeout = 30_000,
) {
  await expect(page.getByTestId(testId)).toBeVisible({ timeout });
}

/** Dismiss the analytics consent modal if it appears. */
export async function dismissAnalyticsModal(page: Page) {
  await page.waitForLoadState("domcontentloaded");
  // The analytics consent modal is lazy-loaded via React.Suspense and may
  // appear several seconds after DOM-content-loaded.  Wait for the form's
  // test ID (more specific than the generic ModalBackdrop) or give up after
  // a generous window so tests that have already dismissed the modal don't
  // stall.  Also dismiss any other ModalBackdrop dialog that may block
  // pointer events (e.g. the delete-profile confirmation left by a prior
  // test).
  try {
    const form = page.getByTestId("telemetry-consent-form");
    await form.waitFor({ state: "visible", timeout: 5_000 });
    await form.getByRole("button", { name: "Confirm preferences" }).click();
    // Wait for the modal to fully close so the backdrop no longer
    // intercepts pointer events.
    await form.waitFor({ state: "hidden", timeout: 5_000 });
  } catch {
    // Modal didn't appear — that's fine
  }
}

/** Extract conversation ID from the current URL. Throws if not on a conversation page. */
export function getConversationIdFromURL(page: Page): string {
  const match = page.url().match(/\/conversations\/([^/?#]+)/);
  expect(match?.[1], `No conversation ID in ${page.url()}`).toBeTruthy();
  return decodeURIComponent(match![1]);
}

/**
 * Wait for text to appear in the chat, but only inside agent/environment output.
 *
 * ChatMessage renders `data-testid="${type}-message"` where type is one of
 * "user" | "agent" | "environment" | "hook". We strip user-message elements
 * and search the rest, so tokens that only exist in the user's own prompt
 * never cause a false positive.
 *
 * The check also scans `[data-testid="model-messages"]` (the wrapper for
 * agent model output) and `[data-testid="event-group"]` (collapsed action
 * groups) to catch output rendered through non-ChatMessage paths.
 */
export async function waitForNonUserMessageText(
  page: Page,
  text: string,
  timeout = 30_000,
) {
  await expect
    .poll(
      () =>
        page
          .evaluate((searchText) => {
            // Strategy: check specific agent-output containers rather than
            // cloning the whole body. This avoids false positives from user
            // input, sidebar text, nav elements, etc.
            const selectors = [
              '[data-testid="agent-message"]',
              '[data-testid="environment-message"]',
              '[data-testid="model-messages"]',
              '[data-testid="event-group"]',
            ];
            for (const sel of selectors) {
              const elements = document.querySelectorAll(sel);
              for (const el of elements) {
                if (el.textContent?.includes(searchText)) return true;
              }
            }
            return false;
          }, text)
          .catch(() => false),
      { timeout },
    )
    .toBe(true);
}

/**
 * Poll the conversation events API for the agent's terminal observation
 * containing BASH_TOKEN.
 *
 * The agent's terminal tool reports its result as an ObservationEvent in the
 * conversation's own event stream. The agent-server's `/api/bash` event
 * stream only records commands sent to that endpoint directly (such as the
 * git commands Canvas runs), so it cannot show that the agent's call ran.
 */
export async function waitForSuccessfulBashObservation(
  request: APIRequestContext,
  conversationId: string,
  timeout = 30_000,
) {
  let lastDiag = "no polls yet";
  await expect
    .poll(
      async () => {
        const resp = await request.get(
          `${BACKEND_URL}/api/conversations/${encodeURIComponent(conversationId)}/events/search`,
          {
            headers: { "X-Session-API-Key": SESSION_API_KEY },
            params: { limit: "100", sort_order: "TIMESTAMP_DESC" },
          },
        );
        if (!resp.ok()) {
          lastDiag = `events API returned ${resp.status()}`;
          return false;
        }
        const body = (await resp.json()) as { items?: unknown[] };
        const kinds = (body.items ?? []).map(
          (e: any) => `${e.kind}${e.tool_name ? `:${e.tool_name}` : ""}`,
        );
        const terminal = (body.items ?? []).filter(
          (e: any) => e.kind === "ObservationEvent" && e.tool_name === "terminal",
        );
        const texts = terminal.map((e: any) =>
          (e.observation?.content ?? [])
            .map((c: any) => (typeof c.text === "string" ? c.text : ""))
            .join(""),
        );
        lastDiag = `${terminal.length} terminal observations: ${JSON.stringify(texts).slice(0, 500)}; events: ${kinds.join(", ")}`;
        return terminal.some(
          (e: any, i) => !e.observation?.is_error && texts[i].includes(BASH_TOKEN),
        );
      },
      { timeout },
    )
    .toBe(true)
    .catch((err) => {
      throw new Error(
        `No successful terminal observation containing ${BASH_TOKEN} after ${timeout}ms. ${lastDiag}`,
        { cause: err },
      );
    });
}

/**
 * Poll the conversation events API for a MessageEvent containing the given token.
 *
 * The agent-server emits tool calls and text replies as MessageEvents with
 * `llm_message.content[].text`. This checks that the agent's response text
 * includes the expected token.
 */
export async function waitForAgentMessageContaining(
  request: APIRequestContext,
  conversationId: string,
  token: string,
  timeout = 30_000,
) {
  let lastDiag = "no polls yet";
  await expect
    .poll(
      async () => {
        const resp = await request.get(
          `${BACKEND_URL}/api/conversations/${encodeURIComponent(conversationId)}/events/search`,
          {
            headers: { "X-Session-API-Key": SESSION_API_KEY },
            params: { limit: "100", sort_order: "TIMESTAMP_DESC" },
          },
        );
        if (!resp.ok()) {
          lastDiag = `events API returned ${resp.status()}`;
          return false;
        }
        const body = (await resp.json()) as { items?: unknown[] };
        const items = body.items ?? [];
        lastDiag = `${items.length} events, looking for "${token}" in agent MessageEvents`;
        return items.some((e: any) => {
          if (e.kind !== "MessageEvent" || e.source !== "agent") return false;
          const content = e.llm_message?.content;
          if (!Array.isArray(content)) return false;
          return content.some(
            (c: any) => typeof c.text === "string" && c.text.includes(token),
          );
        });
      },
      { timeout },
    )
    .toBe(true)
    .catch((err) => {
      throw new Error(
        `No agent MessageEvent containing "${token}" after ${timeout}ms.\n${lastDiag}`,
        { cause: err },
      );
    });
}

/** Delete a conversation via the API. */
export async function deleteConversation(
  request: APIRequestContext,
  conversationId: string,
) {
  const resp = await request.delete(
    `${BACKEND_URL}/api/conversations/${encodeURIComponent(conversationId)}`,
    { headers: { "X-Session-API-Key": SESSION_API_KEY } },
  );
  if (!resp.ok() && resp.status() !== 404) {
    throw new Error(
      `Failed to delete conversation ${conversationId}: ${resp.status()}`,
    );
  }
}

/**
 * Retry an HTTP request on transient failures (socket hang up, ECONNRESET,
 * 502, 503).
 */
async function retryOnTransient(
  request: APIRequestContext,
  method: "GET" | "PATCH" | "POST" | "DELETE",
  url: string,
  options: Parameters<APIRequestContext["get"]>[1],
  retries = 5,
  delayMs = 1_000,
): Promise<import("@playwright/test").APIResponse> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      const resp =
        method === "GET"
          ? await request.get(url, options)
          : method === "PATCH"
            ? await request.patch(url, options)
            : method === "POST"
              ? await request.post(url, options)
              : await request.delete(url, options);
      if (
        (resp.status() === 502 || resp.status() === 503) &&
        attempt < retries
      ) {
        await new Promise((r) => setTimeout(r, delayMs));
        continue;
      }
      return resp;
    } catch (err: unknown) {
      lastError = err;
      const msg = err instanceof Error ? err.message : String(err);
      const isTransient = /socket hang up|ECONNRESET|ECONNREFUSED/i.test(msg);
      if (isTransient && attempt < retries) {
        await new Promise((r) => setTimeout(r, delayMs));
        continue;
      }
      throw err;
    }
  }
  throw (
    lastError ??
    new Error(
      `retryOnTransient: exhausted ${retries} attempts for ${method} ${url}`,
    )
  );
}

/**
 * Ensure the currently-active LLM profile is configured to point at the mock
 * LLM server, using direct API calls instead of the Settings UI.
 *
 * Useful for tests that receive only `request` (no `page`) or need to
 * avoid the overhead of navigating the settings UI.
 */
export async function ensureMockLLMProfileViaAPI(
  request: APIRequestContext,
  model = "openai/mock-test-model",
) {
  const settingsResp = await retryOnTransient(
    request,
    "GET",
    `${BACKEND_URL}/api/settings`,
    {
      headers: {
        "X-Session-API-Key": SESSION_API_KEY,
        "X-Expose-Secrets": "encrypted",
      },
    },
  );

  if (settingsResp.ok()) {
    const settings = await settingsResp.json();
    const llm = settings?.agent_settings?.llm;
    if (llm?.model === model && llm?.base_url === MOCK_LLM_AGENT_URL) {
      return; // Already configured
    }
  }

  const patchResp = await retryOnTransient(
    request,
    "PATCH",
    `${BACKEND_URL}/api/settings`,
    {
      headers: {
        "X-Session-API-Key": SESSION_API_KEY,
        "Content-Type": "application/json",
      },
      data: {
        agent_settings_diff: {
          llm: {
            model,
            api_key: "mock-api-key-for-testing",
            base_url: MOCK_LLM_AGENT_URL,
          },
        },
      },
    },
  );
  expect(
    patchResp.ok(),
    `PATCH /api/settings failed: ${patchResp.status()}`,
  ).toBe(true);
}

// ═══════════════════════════════════════════════════════════════════════
// LLM profile setup via the Agents page
// ═══════════════════════════════════════════════════════════════════════
//
// LLM profiles are managed inside an agent profile's editor on /agents
// (#19129): the editor lists every saved LLM profile with edit and delete
// buttons, "Add LLM Profile" opens the profile form in a dialog, and saving
// the `default` agent makes the LLM profile it uses the active one.

/** The saved LLM profile names and the active one, read from the API. */
export async function listLlmProfiles(
  request: APIRequestContext,
): Promise<{ names: string[]; active: string | null }> {
  const resp = await retryOnTransient(
    request,
    "GET",
    `${BACKEND_URL}/api/profiles`,
    { headers: { "X-Session-API-Key": SESSION_API_KEY } },
  );
  expect(resp.ok(), `GET /api/profiles: ${resp.status()}`).toBe(true);
  const body = (await resp.json()) as {
    profiles?: { name: string }[];
    active_profile?: string | null;
  };
  return {
    names: (body.profiles ?? []).map((profile) => profile.name),
    active: body.active_profile ?? null,
  };
}

/**
 * Create (or overwrite) an LLM profile and activate it through the Agents
 * page — the same flow a real user follows.
 *
 * Exercises the full frontend save path (including `include_secrets`) so the
 * api_key is persisted correctly. Leaves the page on the Agents list.
 */
export async function ensureMockLLMProfile(
  page: Page,
  {
    profileName = "mock-llm",
    model = "openai/mock-test-model",
    apiKey = "mock-api-key-for-testing",
    baseUrl = MOCK_LLM_AGENT_URL,
  }: {
    profileName?: string;
    model?: string;
    apiKey?: string;
    baseUrl?: string;
  } = {},
) {
  await routeSessionApiKey(page);
  // Keep `default` an OpenHands agent on the active LLM profile, as the app
  // itself does. An ACP `default` (left by the ACP specs) hides the LLM
  // profile list, and a `default` that names another LLM profile than the
  // active one makes its editor treat picking that profile as "no change",
  // so the activation below would have nothing to save.
  const { names: savedNames, active } = await listLlmProfiles(page.request);
  if (active && savedNames.includes(active)) {
    await ensureMockLLMAgentProfile(page.request, active);
  }
  // With no active LLM profile (clean state) the default agent is already
  // OpenHands, so its editor offers "Add LLM Profile".
  await openAgentProfileEditor(page, "default");

  // ── Create the profile, or edit it in place if it already exists ────
  // Edit rather than delete-and-recreate: once the active agent profile
  // references this LLM profile (wired below via ensureMockLLMAgentProfile,
  // #1571), the LLMProfile FK guard rejects deletion and the delete-confirm
  // modal silently stays open, its backdrop blocking every later click.
  // Editing in place never deletes the profile (id/name stay stable), so it
  // sidesteps the FK guard while still converging onto the caller's
  // requested model/apiKey/baseUrl every time — a prior test in the same run
  // may have left a same-named profile configured for a *different* model
  // (e.g. image-upload's vision-capable override), so skipping the write
  // whenever the profile already exists silently keeps the wrong config.
  // Whether it exists comes from the API list read above: the editor can open
  // before its own LLM profile list has loaded.
  if (savedNames.includes(profileName)) {
    await editProfileViaUI(page, { profileName, model, apiKey, baseUrl });
  } else {
    await createProfileViaUI(page, { profileName, model, apiKey, baseUrl });
  }

  // ── Activate the profile ────────────────────────────────────────────
  await activateProfileViaUI(page, profileName);

  // ── Point the active agent profile at this LLM profile ──────────────
  // Conversations launch from the active AGENT profile (#1571), and the home
  // composer's "LLM ready" gate follows that profile's `llm_profile_ref` — not
  // the active LLM profile. Saving the "default" agent above already wires it
  // to this key; write it once more through the API so it also carries the
  // harness's own fields (see ensureMockLLMAgentProfile): no secret refs, and
  // no list of LLM profiles the agent may switch between.
  await ensureMockLLMAgentProfile(page.request, profileName);
}

/**
 * Upsert + activate the well-known "default" agent profile so it references the
 * given LLM profile — the same thing onboarding does for a real user (#1571).
 *
 * Reusing the "default" name upserts the seeded profile (its id is preserved on
 * overwrite) rather than spawning a parallel one.
 */
export async function ensureMockLLMAgentProfile(
  request: APIRequestContext,
  llmProfileRef = "mock-llm",
) {
  const name = "default";
  const headers = {
    "X-Session-API-Key": SESSION_API_KEY,
    "Content-Type": "application/json",
  };

  const saveResp = await retryOnTransient(
    request,
    "POST",
    `${BACKEND_URL}/api/agent-profiles/${encodeURIComponent(name)}`,
    {
      headers,
      // disabled_skills omitted: an OpenHands profile launches with all
      // discovered skills by default (an empty deny-list) — software-agent-sdk#4017.
      data: {
        agent_kind: "openhands",
        llm_profile_ref: llmProfileRef,
        // Keep the deterministic mock harness from resolving CI ambient secrets.
        secret_refs: [],
      },
    },
  );
  expect(
    saveResp.ok(),
    `save agent profile "${name}": ${saveResp.status()}`,
  ).toBe(true);

  // Activate needs the stable id; the save response only echoes the name.
  const detailResp = await retryOnTransient(
    request,
    "GET",
    `${BACKEND_URL}/api/agent-profiles/${encodeURIComponent(name)}`,
    { headers },
  );
  expect(
    detailResp.ok(),
    `get agent profile "${name}": ${detailResp.status()}`,
  ).toBe(true);
  const id = (await detailResp.json())?.profile?.id as string | undefined;
  expect(id, `agent profile "${name}" id`).toBeTruthy();

  const activateResp = await retryOnTransient(
    request,
    "POST",
    `${BACKEND_URL}/api/agent-profiles/${encodeURIComponent(id!)}/activate`,
    { headers, data: {} },
  );
  expect(
    activateResp.ok(),
    `activate agent profile "${name}": ${activateResp.status()}`,
  ).toBe(true);
}

/**
 * Fill the LLM profile dialog's fields and save. Shared by the create flow
 * ("Add LLM Profile") and the edit flow (the pencil on an LLM profile's row)
 * — both open the same form/testids in the agent editor's dialog.
 */
async function fillLlmProfileEditorAndSave(
  page: Page,
  {
    profileName,
    model,
    apiKey = "mock-api-key-for-testing",
    baseUrl = MOCK_LLM_AGENT_URL,
  }: {
    profileName: string;
    model: string;
    apiKey?: string;
    baseUrl?: string;
  },
) {
  const editor = page.getByTestId("agent-inline-llm-editor");
  const nameInput = editor.getByTestId("profile-name-input");
  await expect(nameInput).toBeVisible({ timeout: 30_000 });
  await nameInput.click();
  await nameInput.fill(profileName);

  // Switch to "All" view so base_url is visible
  await editor.getByTestId("sdk-section-all-toggle").click();
  await waitForTestId(page, "llm-settings-form-advanced");

  const modelInput = editor.getByTestId("llm-custom-model-input");
  await modelInput.click();
  await modelInput.fill(model);

  const baseUrlInput = editor.getByTestId("base-url-input");
  await baseUrlInput.click();
  await baseUrlInput.fill(baseUrl);

  const apiKeyInput = editor.getByTestId("llm-api-key-input");
  await apiKeyInput.click();
  await apiKeyInput.fill(apiKey);

  const saveButton = editor.getByTestId("save-profile-btn");
  if (await saveButton.isEnabled()) {
    await saveButton.click();
  } else {
    await editor.getByTestId("cancel-profile-btn").click();
  }
  // A save validates the profile with a completion before the dialog closes.
  await expect(editor).toBeHidden({ timeout: 45_000 });
  await expect(llmProfileEditButton(page, profileName)).toBeVisible({
    timeout: 15_000,
  });
}

/** The pencil on an LLM profile's row in the agent editor. */
function llmProfileEditButton(page: Page, profileName: string) {
  return page.getByTestId(`agent-profile-llm-choices-edit-${profileName}`);
}

/**
 * Create a new LLM profile through the agent editor's "Add LLM Profile"
 * dialog. Assumes an agent profile's editor is open (see
 * `openAgentProfileEditor`). The profile is saved when the dialog closes; the
 * agent's own form is left unsaved — call `activateProfileViaUI` to make the
 * profile the active one.
 */
export async function createProfileViaUI(
  page: Page,
  options: {
    profileName: string;
    model: string;
    apiKey?: string;
    baseUrl?: string;
  },
) {
  await page.getByTestId("agent-profile-add-llm").click();
  await fillLlmProfileEditorAndSave(page, options);
}

/**
 * Edit an existing LLM profile's config (model/apiKey/baseUrl) through the
 * agent editor. Assumes an agent profile's editor is open and a profile named
 * `options.profileName` exists.
 */
export async function editProfileViaUI(
  page: Page,
  options: {
    profileName: string;
    model: string;
    apiKey?: string;
    baseUrl?: string;
  },
) {
  await llmProfileEditButton(page, options.profileName).click();
  await fillLlmProfileEditorAndSave(page, options);
}

/**
 * Delete an LLM profile by name through the agent editor if it exists.
 * Assumes an agent profile's editor is open.
 */
export async function deleteProfileIfExists(page: Page, profileName: string) {
  // Ask the API: the editor can open before its LLM profile list has loaded.
  const { names } = await listLlmProfiles(page.request);
  if (!names.includes(profileName)) return;

  // The test id carries the whole name, so "mock-llm" never matches
  // "mock-llm-e2e".
  const deleteBtn = page.getByTestId(
    `agent-profile-llm-choices-delete-${profileName}`,
  );
  await deleteBtn.click();
  // Confirm the deletion dialog (test ID: delete-profile-confirm)
  const confirmBtn = page.getByTestId("delete-profile-confirm");
  await confirmBtn.waitFor({ state: "visible", timeout: 5_000 });
  await confirmBtn.click();
  // Wait for both the modal and the profile's row to disappear before a
  // caller tries to delete or create another profile.
  await expect(confirmBtn).toBeHidden({ timeout: 30_000 });
  await expect(deleteBtn).toHaveCount(0, { timeout: 30_000 });
}

/**
 * Activate an LLM profile by name: make it the `default` agent's LLM profile
 * and save that agent, which is what makes an LLM profile the active one.
 * Assumes the `default` agent's editor is open; leaves the page on the Agents
 * list.
 */
export async function activateProfileViaUI(page: Page, profileName: string) {
  // Picking a default also switches that LLM profile on for the agent.
  await expect(
    page.getByTestId(`agent-profile-available-llm-${profileName}`),
  ).toBeAttached({ timeout: 15_000 });
  const defaultLlm = page.getByTestId("agent-profile-default-llm");
  if (!(await defaultLlm.inputValue()).startsWith(`${profileName} (`)) {
    // The list closes when the page scrolls, which clicking may cause.
    await expect(async () => {
      await defaultLlm.click();
      await page
        .getByRole("option")
        .filter({ hasText: `${profileName} (` })
        .click({ timeout: 2_000 });
    }).toPass({ timeout: 20_000 });
    await expect
      .poll(() => defaultLlm.inputValue())
      .toContain(`${profileName} (`);
  }

  // There is nothing to save when this already was the agent's LLM profile.
  const saveButton = page.getByTestId("save-agent-profile-btn");
  if (await saveButton.isVisible()) {
    await saveButton.click();
    // A successful save keeps the editor open, with nothing left to save.
    await expect(saveButton).toBeHidden({ timeout: 15_000 });
  }
  await page.getByTestId("back-to-agent-profiles").click();
  await waitForTestId(page, "add-agent-profile");

  await expect
    .poll(async () => (await listLlmProfiles(page.request)).active, {
      message: `LLM profile "${profileName}" should be the active one`,
      timeout: 15_000,
    })
    .toBe(profileName);
}

/**
 * Select an option from a HeroUI Autocomplete dropdown (SettingsDropdownInput).
 *
 * HeroUI Autocomplete does NOT forward `data-testid` to the underlying
 * `<input>`, so we locate the combobox by its `aria-label` (which the
 * component sets to the label prop or the name prop). We then click to
 * open the listbox and click the matching option.
 */
export async function selectDropdownOption(
  page: Page,
  comboboxLabel: string | RegExp,
  optionText: string | RegExp,
) {
  const combobox = page.getByRole("combobox", { name: comboboxLabel });
  await expect(combobox).toBeVisible({ timeout: 10_000 });
  await combobox.click();
  await combobox.fill("");
  const option = page.getByRole("option", { name: optionText });
  await expect(option).toBeVisible({ timeout: 5_000 });
  await option.click();
}

/**
 * Open the Agents page editor for a named agent profile.
 * Assumes the page can navigate freely (not already mid-flow elsewhere).
 *
 * The Agents page (`/agents`, #19129) is the agent profile library and the
 * home of everything an agent is set up with: its editor holds the embedded
 * `agent-settings-screen` form, one collapsible row per section. Opens the
 * "Name and type" and "Model" sections, which most callers need. Locates the row by the profile-name
 * span's `title` attribute to avoid substring collisions between profile
 * names.
 */
export async function openAgentProfileEditor(page: Page, profileName: string) {
  await routeSessionApiKey(page);
  await page.goto("/agents", { waitUntil: "domcontentloaded" });
  await dismissAnalyticsModal(page);

  const row = page
    .getByTestId("agent-profile-row")
    .filter({ has: page.locator(`span[title="${profileName}"]`) })
    .first();
  await expect(row).toBeVisible({ timeout: 30_000 });
  await row.getByTestId("agent-profile-edit").click();
  await waitForTestId(page, "agent-settings-screen");
  await openAgentSection(page, "agent-identity-section");
  await openAgentSection(page, "agent-model-section");
}

/** Expand one section of the open agent editor. */
export async function openAgentSection(page: Page, sectionTestId: string) {
  const toggle = page.getByTestId(`${sectionTestId}-toggle`);
  await expect(toggle).toBeVisible();
  if ((await toggle.getAttribute("aria-expanded")) !== "true")
    await toggle.click();
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
}

/**
 * Open the MCP servers section of the `default` agent's editor, which lists
 * the installed servers.
 */
export async function openAgentMcpSection(page: Page) {
  await openAgentProfileEditor(page, "default");
  await openAgentSection(page, "agent-mcp-section");
  await waitForTestId(page, "agent-mcp-setup");
}

/** Open the MCP marketplace popup from the `default` agent's editor. */
export async function openAgentMcpLibrary(page: Page) {
  await openAgentMcpSection(page);
  await page.getByTestId("agent-mcp-browse").click();
  await waitForTestId(page, "mcp-marketplace-grid");
}

/**
 * Reset agent type back to OpenHands through the Agents page.
 * Used in afterAll cleanup to restore the default agent for subsequent tests.
 */
export async function resetToOpenHandsAgentViaUI(page: Page) {
  await openAgentProfileEditor(page, "default");

  await page.getByTestId("agent-type-selector-option-openhands").click();

  const saveBtn = page.getByTestId("save-agent-profile-btn");
  await expect(saveBtn).toBeEnabled({ timeout: 5_000 });
  await saveBtn.click();
  // A successful save keeps the editor open, with nothing left to save.
  await expect(saveBtn).toBeHidden({ timeout: 10_000 });
}

/**
 * Register a named trajectory on the mock LLM server.
 * Each turn is: { tool_call: { name, arguments } } or { text: "..." }
 */
export async function registerTrajectory(
  request: APIRequestContext,
  name: string,
  turns: Array<
    | {
        tool_call: {
          name: string;
          arguments: Record<string, unknown> | string;
        };
      }
    | { text: string }
  >,
) {
  const resp = await request.post(
    `${MOCK_LLM_BASE_URL}/admin/trajectory/register`,
    {
      data: { name, turns },
      headers: { "Content-Type": "application/json" },
    },
  );
  expect(resp.ok(), `Register trajectory "${name}": ${resp.status()}`).toBe(
    true,
  );
}

/**
 * Activate a previously registered named trajectory on the mock LLM server.
 */
export async function activateTrajectory(
  request: APIRequestContext,
  name: string,
) {
  const resp = await request.post(
    `${MOCK_LLM_BASE_URL}/admin/trajectory/activate`,
    {
      data: { name },
      headers: { "Content-Type": "application/json" },
    },
  );
  expect(resp.ok(), `Activate trajectory "${name}": ${resp.status()}`).toBe(
    true,
  );
}

/**
 * Reset the mock LLM server to its default trajectory.
 * Also clears the stored completion-request history.
 */
export async function resetMockLLM(request: APIRequestContext) {
  const resp = await request.post(`${MOCK_LLM_BASE_URL}/admin/reset`);
  expect(resp.ok(), `Reset mock LLM: ${resp.status()}`).toBe(true);
}

/**
 * Fetch all chat-completion request bodies captured by the mock LLM server
 * since the last /admin/reset.
 *
 * The server stores every POST to /v1/chat/completions, so callers can assert
 * that at least one request contained image content (or any other field).
 */
export async function getMockLLMRequests(
  request: APIRequestContext,
): Promise<Record<string, unknown>[]> {
  const resp = await request.get(`${MOCK_LLM_BASE_URL}/admin/requests`);
  expect(resp.ok(), `GET /admin/requests: ${resp.status()}`).toBe(true);
  const body = await resp.json();
  return (body.requests as Record<string, unknown>[]) ?? [];
}

/**
 * Set contentEditable chat input text and dispatch an input event.
 *
 * contentEditable divs don't respond reliably to Playwright's .fill() or
 * .type(), so we set the text programmatically via page.evaluate().
 */
export async function setChatInput(
  page: Page,
  text: string,
  testId = "chat-input",
) {
  // page.evaluate has no auto-waiting: right after a goto with
  // `domcontentloaded`, the React app can take longer than
  // dismissAnalyticsModal's give-up window to paint the composer on a
  // loaded CI runner, and the querySelector below would throw. Wait for
  // the input the way a locator action would before setting text.
  await page.getByTestId(testId).waitFor({ state: "visible", timeout: 30_000 });
  await page.evaluate(
    ({ tid, inputText }) => {
      const el = document.querySelector(`[data-testid="${tid}"]`);
      if (!(el instanceof HTMLElement))
        throw new Error(`Chat input [data-testid="${tid}"] not found`);
      el.focus();
      el.textContent = inputText;
      el.dispatchEvent(
        new InputEvent("input", {
          bubbles: true,
          data: inputText,
          inputType: "insertText",
        }),
      );
    },
    { tid: testId, inputText: text },
  );
}

// ═══════════════════════════════════════════════════════════════════════
// Partial-stack mode ports (frontend-only / backend-only tests)
// ═══════════════════════════════════════════════════════════════════════

export const FRONTEND_ONLY_INGRESS_PORT =
  process.env.MOCK_LLM_FE_ONLY_PORT ?? "18310";
export const FRONTEND_ONLY_URL = `http://localhost:${FRONTEND_ONLY_INGRESS_PORT}`;

export const BACKEND_ONLY_INGRESS_PORT =
  process.env.MOCK_LLM_BE_ONLY_PORT ?? "18320";
export const BACKEND_ONLY_URL = `http://localhost:${BACKEND_ONLY_INGRESS_PORT}`;

// Mock automation helpers removed — the automation test now hits the real
// automation backend running inside the bin/agent-canvas.mjs stack.

// ═══════════════════════════════════════════════════════════════════════
// ACP agent configuration helpers
// ═══════════════════════════════════════════════════════════════════════

/** Reply token the mock ACP server includes in its responses. */
export const ACP_REPLY_TOKEN = "MOCK_ACP_E2E_REPLY_OK";

/**
 * Absolute path to the Python binary for the mock ACP server.
 *
 * In CI, ``MOCK_LLM_PYTHON`` is a relative venv path like
 * ``.mock-llm-venv/bin/python3``. The agent-server spawns the ACP
 * subprocess from its own CWD (which may differ from the repo root),
 * so we resolve relative paths to absolute here. Bare executable
 * names (no directory separator) are left for PATH lookup.
 */
export const MOCK_ACP_PYTHON = (() => {
  const raw = process.env.MOCK_LLM_PYTHON ?? "python3";
  // Resolve paths containing a directory separator (relative like
  // ".mock-llm-venv/bin/python3"); leave bare names like "python3"
  // for PATH lookup.
  return raw.includes("/") || raw.includes("\\") ? resolve(raw) : raw;
})();

/**
 * Absolute path to the mock ACP server script, resolved from the project root.
 * The agent-server spawns this as a subprocess via ``acp_command``.
 */
export const MOCK_ACP_SERVER_PATH = resolve(
  "tests/e2e/mock-llm/scripts/mock-acp-server.py",
);

/**
 * The Python + script path the test types into the ACP command textarea.
 *
 * When running the Docker E2E config, the agent-server lives inside a
 * container where host-filesystem paths don't exist. The Docker config
 * volume-mounts the mock ACP script and sets ``MOCK_ACP_CONTAINER_*``
 * env vars with the container-side paths. The npm config leaves those
 * vars unset, so we fall back to the host-local absolute paths.
 */
export const MOCK_ACP_COMMAND_PYTHON =
  process.env.MOCK_ACP_CONTAINER_PYTHON || MOCK_ACP_PYTHON;
export const MOCK_ACP_COMMAND_SCRIPT =
  process.env.MOCK_ACP_CONTAINER_SCRIPT || MOCK_ACP_SERVER_PATH;

/**
 * @deprecated Use `resetToOpenHandsAgentViaUI(page)` to exercise the UI path.
 * Kept only for callers that cannot open a page (should not exist in new tests).
 */
export async function resetToOpenHandsAgent(request: APIRequestContext) {
  const resp = await request.patch(`${BACKEND_URL}/api/settings`, {
    headers: {
      "X-Session-API-Key": SESSION_API_KEY,
      "Content-Type": "application/json",
    },
    data: {
      agent_settings_diff: {
        agent_kind: "openhands",
      },
    },
  });
  if (!resp.ok()) {
    console.warn(`[cleanup] Reset to OpenHands failed: ${resp.status()}`);
  }
}
