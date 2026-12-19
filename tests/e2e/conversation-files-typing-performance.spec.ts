import { expect, test, type Page } from "@playwright/test";

const FIXTURE_CONVERSATION_ID = "pagination-local";
const DEFAULT_BASE_URL = "http://localhost:3001/";
const LARGE_FILE_PATH = "package-lock.json";
const LARGE_FILE_PACKAGE_COUNT = 1_000;
const SEEDED_TURN_COUNT = 20;
const TYPING_BURSTS = ["first word", " second wd", " third wrd"];
const DRAFT_DEBOUNCE_WAIT_MS = 700;

interface PerfProbeSnapshot {
  domNodes: number;
  rightPanelDomNodes: number;
  fileViewerRenderer: "highlighted" | "plain" | "other";
  documentClickListenerCount: number;
  offscreenMeasureTooltipCount: number;
  rightPanelTransitionProperty: string;
  rightPanelHasTransitionAllClass: boolean;
  rightPanelInert: boolean;
  rightPanelContain: string;
  usedJSHeapSizeMB: number | null;
}

interface StorageWriteSummary {
  total: number;
  byKeyPrefix: Record<string, number>;
}

interface PerformanceProbesApi {
  getDocumentClickListenerCount: () => number;
  startStorageCapture: () => void;
  stopStorageCapture: () => StorageWriteSummary;
  resetFileViewerRenderTracker: () => boolean;
  sampleFileViewerRendered: () => boolean;
  getLongTasks: () => number[];
  getKeydownDurations: () => number[];
}

declare global {
  interface Window {
    __OH_PERF_PROBES__?: PerformanceProbesApi;
  }
}

/**
 * Generates a deterministic ~13k-line (~435 KB) package-lock.json well above
 * the large-file highlighting cutoff so Files-tab rendering exercises the same
 * syntax-highlighter and DOM-bloat path as issue #20324 while staying fast on
 * 2-vCPU CI runners.
 */
function generateLargePackageLockJson(packageCount: number): string {
  const packages: Record<string, Record<string, unknown>> = {
    "": {
      name: "@openhands/perf-fixture",
      version: "1.0.0",
      dependencies: {
        react: "19.3.1",
      },
    },
  };

  for (let index = 0; index < packageCount; index += 1) {
    const id = String(index).padStart(4, "0");
    packages[`node_modules/@fixture/pkg-${id}`] = {
      version: `1.${index % 20}.${index % 10}`,
      resolved: `https://registry.npmjs.org/@fixture/pkg-${id}/-/pkg-${id}-1.0.0.tgz`,
      integrity: `sha512-fixtureHash${id}AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==`,
      license: "MIT",
      dependencies: {
        [`@fixture/dep-${id}`]: "^1.0.0",
        "shared-helper": "^2.4.0",
      },
      engines: {
        node: ">=20",
      },
    };
  }

  return JSON.stringify(
    {
      name: "@openhands/perf-fixture",
      version: "1.0.0",
      lockfileVersion: 3,
      requires: true,
      packages,
    },
    null,
    2,
  );
}

const WORKSPACE_FILE_LIST_STDOUT = [
  "./README.md",
  `./${LARGE_FILE_PATH}`,
  "./src/app.tsx",
  "./src/utils.ts",
].join("\n");

const SMALL_FILES: Record<string, { contentType: string; body: string }> = {
  "README.md": {
    contentType: "text/markdown; charset=utf-8",
    body: "# Perf Fixture\n\nDeterministic workspace fixture for #20324.\n",
  },
  "src/app.tsx": {
    contentType: "text/plain; charset=utf-8",
    body: "export function App() {\n  return <main>Perf fixture</main>;\n}\n",
  },
  "src/utils.ts": {
    contentType: "text/plain; charset=utf-8",
    body: "export const add = (a: number, b: number) => a + b;\n",
  },
};

async function installPerfProbesInitScript(
  page: Page,
  workspaceFixture: {
    fileListStdout: string;
    largeFilePath: string;
    largeFileBody: string;
    smallFiles: Record<string, { contentType: string; body: string }>;
  },
): Promise<void> {
  await page.addInitScript(
    (fixture: {
      fileListStdout: string;
      largeFilePath: string;
      largeFileBody: string;
      smallFiles: Record<string, { contentType: string; body: string }>;
    }) => {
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

      // Intercept mock-mode SDK fetch endpoints before MSW's Service Worker:
      // 1) `/api/bash/execute_bash_command` — return our deterministic file list
      //    so Files tab lists `package-lock.json`.
      // 2) `/api/conversations/*/workspace/*` — return our deterministic ~20k-line
      //    `package-lock.json` bytes cleanly without hitting a real runtime.
      // 3) `/api/profiles` + `/api/settings` — mark a configured local LLM profile
      //    so the composer is interactive during typing bursts.
      // 4) `/api/settings/experimental` — enable `conversation_reactions` so
      //    `MessageReactions` mounts on agent messages (measuring #20329 click listeners).
      const originalFetch = window.fetch.bind(window);
      window.fetch = async function patchedFetch(
        input: RequestInfo | URL,
        init?: RequestInit,
      ): Promise<Response> {
        const urlString =
          typeof input === "string"
            ? input
            : input instanceof URL
              ? input.toString()
              : input.url;
        let pathname = "";
        try {
          pathname = new URL(urlString, window.location.origin).pathname;
        } catch {
          return originalFetch(input, init);
        }
        const method = (
          init?.method ??
          (typeof input === "object" && "method" in input
            ? input.method
            : "GET")
        ).toUpperCase();

        if (
          method === "POST" &&
          pathname.endsWith("/api/bash/execute_bash_command")
        ) {
          let command = "";
          try {
            const rawBody =
              typeof init?.body === "string"
                ? init.body
                : input instanceof Request
                  ? await input.clone().text()
                  : "";
            const parsed = rawBody
              ? (JSON.parse(rawBody) as { command?: string })
              : null;
            command = parsed?.command ?? "";
          } catch {
            command = "";
          }
          const isWorkspaceList =
            command.includes("find .") && !command.includes("git ");
          const stdout = isWorkspaceList ? fixture.fileListStdout : "";
          return new Response(
            JSON.stringify({ exit_code: 0, stdout, stderr: "" }),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          );
        }

        const workspaceMarker = "/workspace/";
        const workspaceIdx = pathname.indexOf(workspaceMarker);
        if (
          method === "GET" &&
          pathname.includes("/api/conversations/") &&
          workspaceIdx >= 0
        ) {
          const relativePath = decodeURIComponent(
            pathname.slice(workspaceIdx + workspaceMarker.length),
          );
          if (relativePath === fixture.largeFilePath) {
            return new Response(fixture.largeFileBody, {
              status: 200,
              headers: { "Content-Type": "application/json; charset=utf-8" },
            });
          }
          const smallFile = fixture.smallFiles[relativePath];
          if (smallFile) {
            return new Response(smallFile.body, {
              status: 200,
              headers: { "Content-Type": smallFile.contentType },
            });
          }
          return new Response("Not found", { status: 404 });
        }

        if (method === "GET" && pathname.endsWith("/api/profiles")) {
          return new Response(
            JSON.stringify({
              profiles: [
                {
                  name: "default",
                  model: "openhands/claude-opus-4-5-20251101",
                  api_key_set: true,
                },
              ],
              active_profile: "default",
            }),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          );
        }

        if (method === "GET" && pathname.endsWith("/api/settings")) {
          const response = await originalFetch(input, init);
          try {
            const data = (await response.clone().json()) as Record<
              string,
              unknown
            >;
            return new Response(
              JSON.stringify({ ...data, llm_api_key_is_set: true }),
              {
                status: response.status,
                headers: { "Content-Type": "application/json" },
              },
            );
          } catch {
            return response;
          }
        }

        if (
          method === "GET" &&
          pathname.endsWith("/api/settings/experimental")
        ) {
          const response = await originalFetch(input, init);
          try {
            const items = (await response.clone().json()) as Array<{
              key?: string;
              enabled?: boolean;
            }>;
            const hasReactions = items.some(
              (item) => item.key === "conversation_reactions",
            );
            const next = hasReactions
              ? items.map((item) =>
                  item.key === "conversation_reactions"
                    ? { ...item, enabled: true }
                    : item,
                )
              : [
                  ...items,
                  {
                    key: "conversation_reactions",
                    enabled: true,
                    title: "Conversation reactions",
                    description: "Allow emoji reactions on messages.",
                  },
                ];
            return new Response(JSON.stringify(next), {
              status: response.status,
              headers: { "Content-Type": "application/json" },
            });
          } catch {
            return response;
          }
        }

        return originalFetch(input, init);
      };

      // Track active `document` click listeners without altering dispatch behavior.
      const activeClickListeners = new Set<string>();
      const listenerIds = new WeakMap<
        EventListenerOrEventListenerObject,
        number
      >();
      let nextListenerId = 1;
      const getListenerKey = (
        listener: EventListenerOrEventListenerObject,
        options?: boolean | AddEventListenerOptions,
      ) => {
        let id = listenerIds.get(listener);
        if (id === undefined) {
          id = nextListenerId;
          nextListenerId += 1;
          listenerIds.set(listener, id);
        }
        const capture =
          typeof options === "boolean" ? options : Boolean(options?.capture);
        return `${id}:${capture ? "1" : "0"}`;
      };

      const originalAdd = Document.prototype.addEventListener;
      const originalRemove = Document.prototype.removeEventListener;
      Document.prototype.addEventListener = function patchedAddEventListener(
        type: string,
        listener: EventListenerOrEventListenerObject | null,
        options?: boolean | AddEventListenerOptions,
      ) {
        if (!listener) {
          return;
        }
        if (this === document && type === "click") {
          activeClickListeners.add(getListenerKey(listener, options));
        }
        return originalAdd.call(this, type, listener, options);
      };
      Document.prototype.removeEventListener =
        function patchedRemoveEventListener(
          type: string,
          listener: EventListenerOrEventListenerObject | null,
          options?: boolean | EventListenerOptions,
        ) {
          if (!listener) {
            return;
          }
          if (this === document && type === "click") {
            activeClickListeners.delete(getListenerKey(listener, options));
          }
          return originalRemove.call(this, type, listener, options);
        };

      // Track `localStorage.setItem` calls during marked typing windows.
      let capturingStorage = false;
      let storageWriteTotal = 0;
      let storageWritesByPrefix: Record<string, number> = {};
      const originalSetItem = Storage.prototype.setItem;
      Storage.prototype.setItem = function patchedSetItem(
        key: string,
        value: string,
      ) {
        if (capturingStorage && this === window.localStorage) {
          storageWriteTotal += 1;
          const prefix = key.replace(/-pagination-local$/, "");
          storageWritesByPrefix[prefix] =
            (storageWritesByPrefix[prefix] ?? 0) + 1;
        }
        return originalSetItem.call(this, key, value);
      };

      // Track React commits to the mounted file viewer across typing bursts by
      // comparing both halves of the host element's double-buffered React fiber
      // pair (`fiber.memoizedProps` and `fiber.alternate.memoizedProps`).
      // React creates fresh props on every render of the owning component even
      // when DOM reconciliation produces 0 mutations.
      let lastFileViewerPropsPair: [unknown, unknown] | null = null;
      const getFileViewerMemoizedPropsPair = (): [unknown, unknown] | null => {
        const viewer = document.querySelector(
          '[data-testid="file-content-viewer-highlighted"], [data-testid="file-content-viewer-plain"]',
        );
        if (!viewer) return null;
        const fiberKey = Object.keys(viewer).find((key) =>
          key.startsWith("__reactFiber$"),
        );
        if (!fiberKey) return null;
        const fiber = (
          viewer as unknown as Record<
            string,
            {
              memoizedProps?: unknown;
              alternate?: { memoizedProps?: unknown } | null;
            }
          >
        )[fiberKey];
        if (!fiber) return null;
        return [
          fiber.memoizedProps ?? null,
          fiber.alternate?.memoizedProps ?? null,
        ];
      };

      // Non-gating timing telemetry (reported in performance-results.json).
      const longTasks: number[] = [];
      const keydownDurations: number[] = [];
      if (typeof PerformanceObserver !== "undefined") {
        try {
          const longTaskObserver = new PerformanceObserver((list) => {
            for (const entry of list.getEntries()) {
              longTasks.push(Math.round(entry.duration * 10) / 10);
            }
          });
          longTaskObserver.observe({ type: "longtask", buffered: true });
        } catch {
          // Unsupported in this browser build.
        }

        try {
          const eventObserver = new PerformanceObserver((list) => {
            for (const entry of list.getEntries()) {
              if (entry.name === "keydown" || entry.name === "keypress") {
                keydownDurations.push(Math.round(entry.duration * 10) / 10);
              }
            }
          });
          eventObserver.observe({
            type: "event",
            buffered: true,
            durationThreshold: 16,
          } as PerformanceObserverInit);
        } catch {
          // Unsupported in this browser build.
        }
      }

      window.__OH_PERF_PROBES__ = {
        getDocumentClickListenerCount: () => activeClickListeners.size,
        startStorageCapture: () => {
          capturingStorage = true;
          storageWriteTotal = 0;
          storageWritesByPrefix = {};
        },
        stopStorageCapture: () => {
          capturingStorage = false;
          return {
            total: storageWriteTotal,
            byKeyPrefix: { ...storageWritesByPrefix },
          };
        },
        resetFileViewerRenderTracker: () => {
          lastFileViewerPropsPair = getFileViewerMemoizedPropsPair();
          return lastFileViewerPropsPair !== null;
        },
        sampleFileViewerRendered: () => {
          const currentPair = getFileViewerMemoizedPropsPair();
          const didRender =
            lastFileViewerPropsPair !== null &&
            currentPair !== null &&
            (currentPair[0] !== lastFileViewerPropsPair[0] ||
              currentPair[1] !== lastFileViewerPropsPair[1]);
          lastFileViewerPropsPair = currentPair;
          return didRender;
        },
        getLongTasks: () => [...longTasks],
        getKeydownDurations: () => [...keydownDurations],
      };
    },
    workspaceFixture,
  );
}

async function seedConversationEvents(
  page: Page,
  conversationId: string,
  turnCount: number,
): Promise<void> {
  await page.evaluate(
    ({ targetConversationId, turns }) => {
      type FixtureStore = {
        getState: () => {
          clearEventsForConversation: (id: string) => void;
          addEvents: (events: Array<Record<string, unknown>>) => void;
        };
      };

      const store = (window as unknown as { __OH_EVENT_STORE__?: FixtureStore })
        .__OH_EVENT_STORE__;
      if (!store) {
        throw new Error(
          "The performance scenario requires the dev:mock __OH_EVENT_STORE__ seam.",
        );
      }

      const base = Date.UTC(2026, 11, 1, 12, 0, 0);
      const events: Array<Record<string, unknown>> = [];
      for (let index = 0; index < turns; index += 1) {
        events.push({
          id: `perf-user-${index}`,
          timestamp: new Date(base + index * 3000).toISOString(),
          source: "user",
          llm_message: {
            role: "user",
            content: [
              { type: "text", text: `Inspect workspace file step ${index}` },
            ],
          },
          activated_skills: [],
          extended_content: [],
        });
        events.push({
          id: `perf-agent-${index}`,
          timestamp: new Date(base + index * 3000 + 1500).toISOString(),
          source: "agent",
          llm_message: {
            role: "assistant",
            content: [
              {
                type: "text",
                text: `Completed step ${index} cleanly.\n\n\`\`\`ts\nexport const step${index} = ${index};\n\`\`\``,
              },
            ],
          },
          activated_skills: [],
          extended_content: [],
        });
      }

      store.getState().clearEventsForConversation(targetConversationId);
      store.getState().addEvents(events);
    },
    { targetConversationId: conversationId, turns: turnCount },
  );
}

async function collectSnapshot(page: Page): Promise<PerfProbeSnapshot> {
  return page.evaluate(() => {
    const rightPanel = document.querySelector<HTMLElement>(
      '[data-testid="conversation-right-panel"]',
    );
    const highlighted = document.querySelector(
      '[data-testid="file-content-viewer-highlighted"]',
    );
    const plain = document.querySelector(
      '[data-testid="file-content-viewer-plain"]',
    );
    const fileViewerRenderer = highlighted
      ? "highlighted"
      : plain
        ? "plain"
        : "other";

    const measureButtons = document.querySelectorAll(
      '[data-tab-measure="true"]',
    );
    let offscreenMeasureTooltipCount = 0;
    measureButtons.forEach((button) => {
      if (button.closest("[data-aria-label]")) {
        offscreenMeasureTooltipCount += 1;
      }
    });

    const rightPanelStyle = rightPanel ? getComputedStyle(rightPanel) : null;
    const perfMemory = (
      performance as Performance & {
        memory?: { usedJSHeapSize?: number };
      }
    ).memory;

    return {
      domNodes: document.querySelectorAll("*").length,
      rightPanelDomNodes: rightPanel
        ? rightPanel.querySelectorAll("*").length
        : 0,
      fileViewerRenderer,
      documentClickListenerCount:
        window.__OH_PERF_PROBES__?.getDocumentClickListenerCount() ?? -1,
      offscreenMeasureTooltipCount,
      rightPanelTransitionProperty: rightPanelStyle?.transitionProperty ?? "",
      rightPanelHasTransitionAllClass:
        rightPanel?.classList.contains("transition-all") ?? false,
      rightPanelInert: rightPanel?.hasAttribute("inert") ?? false,
      rightPanelContain: rightPanelStyle?.contain ?? "",
      usedJSHeapSizeMB:
        typeof perfMemory?.usedJSHeapSize === "number"
          ? Math.round((perfMemory.usedJSHeapSize / 1e6) * 10) / 10
          : null,
    };
  });
}

test("measures Files-tab large-file DOM, typing mutations, click listeners, and draft writes (#20324)", async ({
  browser,
  browserName,
  baseURL,
}, testInfo) => {
  test.skip(
    browserName !== "chromium",
    "Conversation performance benchmark runs on Chromium.",
  );
  test.setTimeout(180_000);

  const largePackageLock = generateLargePackageLockJson(
    LARGE_FILE_PACKAGE_COUNT,
  );
  const largeFileLineCount = largePackageLock.split("\n").length;

  const context = await browser.newContext({
    baseURL: baseURL ?? DEFAULT_BASE_URL,
    viewport: { width: 1440, height: 900 },
  });
  const page = await context.newPage();

  // Hold the session WebSocket open in dev:mock so repeated reconnect loops
  // don't add background noise during measurements.
  await page.routeWebSocket(/\/sockets\/session\//, () => {});

  await installPerfProbesInitScript(page, {
    fileListStdout: WORKSPACE_FILE_LIST_STDOUT,
    largeFilePath: LARGE_FILE_PATH,
    largeFileBody: largePackageLock,
    smallFiles: SMALL_FILES,
  });

  await page.goto(`/conversations/${FIXTURE_CONVERSATION_ID}`, {
    waitUntil: "domcontentloaded",
  });
  const chatInput = page.getByTestId("chat-input");
  await expect(chatInput).toBeVisible({ timeout: 30_000 });

  // Dismiss telemetry consent modal if it appears despite seeded localStorage.
  try {
    const consentForm = page.getByTestId("telemetry-consent-form");
    await consentForm.waitFor({ state: "visible", timeout: 3_000 });
    await consentForm
      .getByRole("button", { name: "Confirm preferences" })
      .click();
    await consentForm.waitFor({ state: "hidden", timeout: 5_000 });
  } catch {
    // Modal absent when seeded preferences already synced.
  }

  // Seed realistic multi-turn conversation history so MessageReactions and
  // chat list components are mounted before measuring click listeners.
  await seedConversationEvents(
    page,
    FIXTURE_CONVERSATION_ID,
    SEEDED_TURN_COUNT,
  );
  await expect(
    page.getByText(`Completed step ${SEEDED_TURN_COUNT - 1} cleanly.`),
  ).toBeVisible({
    timeout: 15_000,
  });

  // Open the desktop right panel and select package-lock.json in Files tab.
  const rightPanelToggle = page.getByTestId("right-panel-toggle");
  await expect(rightPanelToggle).toBeVisible({ timeout: 15_000 });
  const filesTabContainer = page.getByTestId("files-tab");
  if (!(await filesTabContainer.isVisible().catch(() => false))) {
    await rightPanelToggle.click();
  }
  const filesTabButton = page.getByTestId("conversation-tab-files");
  if (await filesTabButton.isVisible().catch(() => false)) {
    const isSelected = await filesTabButton.getAttribute("aria-selected");
    if (isSelected !== "true") {
      await filesTabButton.click();
    }
  }
  await expect(filesTabContainer).toBeVisible({ timeout: 15_000 });

  const lockfileRow = page.getByTestId(`file-tree-file-${LARGE_FILE_PATH}`);
  await expect(lockfileRow).toBeVisible({ timeout: 15_000 });
  await lockfileRow.click();

  // Wait until either the syntax-highlighted view or the plain <pre> fallback mounts.
  await expect(
    page
      .locator(
        '[data-testid="file-content-viewer-highlighted"], [data-testid="file-content-viewer-plain"]',
      )
      .first(),
  ).toBeVisible({ timeout: 60_000 });

  const withFileOpen = await collectSnapshot(page);

  // Measure file-viewer React re-renders and localStorage.setItem writes while
  // typing three bursts separated by >500ms pauses (triggering draft saves).
  const renderTrackerAttached = await page.evaluate(() => {
    window.__OH_PERF_PROBES__?.startStorageCapture();
    return window.__OH_PERF_PROBES__?.resetFileViewerRenderTracker() ?? false;
  });

  await chatInput.click();
  let fileViewerBurstsWithRerender = 0;
  for (const burst of TYPING_BURSTS) {
    await page.keyboard.type(burst, { delay: 15 });
    await page.waitForTimeout(DRAFT_DEBOUNCE_WAIT_MS);
    const renderedDuringBurst = await page.evaluate(
      () => window.__OH_PERF_PROBES__?.sampleFileViewerRendered() ?? false,
    );
    if (renderedDuringBurst) {
      fileViewerBurstsWithRerender += 1;
    }
  }

  const typingMetrics = await page.evaluate(() => ({
    storageWritesDuringTyping:
      window.__OH_PERF_PROBES__?.stopStorageCapture() ?? {
        total: -1,
        byKeyPrefix: {},
      },
    composerText:
      document.querySelector('[data-testid="chat-input"]')?.textContent ?? "",
  }));

  // Measure neutral clicks (exercises document click listeners).
  const header = page.getByTestId("chat-pane-header");
  const clickDurationsMs: number[] = [];
  for (let i = 0; i < 3; i += 1) {
    const start = Date.now();
    await header.click();
    clickDurationsMs.push(Date.now() - start);
  }

  // Collapse and reopen the right panel.
  await rightPanelToggle.click();
  await page.waitForTimeout(450);
  const withPanelCollapsed = await collectSnapshot(page);

  await rightPanelToggle.click();
  await page.waitForTimeout(450);
  const withPanelReopened = await collectSnapshot(page);

  const telemetry = await page.evaluate(() => ({
    longTasksMs: window.__OH_PERF_PROBES__?.getLongTasks() ?? [],
    keydownDurationsMs: window.__OH_PERF_PROBES__?.getKeydownDurations() ?? [],
  }));

  const conversationStateWritesDuringTyping =
    typingMetrics.storageWritesDuringTyping.byKeyPrefix["conversation-state"] ??
    0;
  const draftRevisionWritesDuringTyping =
    typingMetrics.storageWritesDuringTyping.byKeyPrefix[
      "conversation-draft-revision"
    ] ?? 0;

  const report = {
    issue: "#20324",
    mode: "report-only-baseline",
    fixture: {
      conversationId: FIXTURE_CONVERSATION_ID,
      seededTurns: SEEDED_TURN_COUNT,
      largeFilePath: LARGE_FILE_PATH,
      largeFileChars: largePackageLock.length,
      largeFileLines: largeFileLineCount,
      typingBursts: TYPING_BURSTS.length,
      typedCharacters: TYPING_BURSTS.join("").length,
    },
    counts: {
      domNodesWithLargeFileOpen: withFileOpen.domNodes,
      rightPanelDomNodesOpen: withFileOpen.rightPanelDomNodes,
      fileViewerRenderer: withFileOpen.fileViewerRenderer,
      fileViewerRenderTrackerAttached: renderTrackerAttached,
      fileViewerBurstsWithRerender,
      conversationStateWritesDuringTyping,
      draftRevisionWritesDuringTyping,
      documentClickListenerCount: withFileOpen.documentClickListenerCount,
      localStorageSetItemCallsDuringTyping:
        typingMetrics.storageWritesDuringTyping.total,
      localStorageSetItemByKeyPrefix:
        typingMetrics.storageWritesDuringTyping.byKeyPrefix,
      offscreenMeasureTooltipCount: withFileOpen.offscreenMeasureTooltipCount,
      rightPanelTransitionProperty: withFileOpen.rightPanelTransitionProperty,
      rightPanelHasTransitionAllClass:
        withFileOpen.rightPanelHasTransitionAllClass,
      rightPanelCollapsedDomNodes: withPanelCollapsed.domNodes,
      rightPanelCollapsedInert: withPanelCollapsed.rightPanelInert,
      rightPanelCollapsedContain: withPanelCollapsed.rightPanelContain,
      rightPanelReopenedDomNodes: withPanelReopened.domNodes,
    },
    telemetry: {
      usedJSHeapSizeOpenMB: withFileOpen.usedJSHeapSizeMB,
      usedJSHeapSizeCollapsedMB: withPanelCollapsed.usedJSHeapSizeMB,
      clickWallClockMs: clickDurationsMs,
      longTaskCount: telemetry.longTasksMs.length,
      maxLongTaskMs:
        telemetry.longTasksMs.length > 0
          ? Math.max(...telemetry.longTasksMs)
          : 0,
      longTasksMs: telemetry.longTasksMs,
      maxKeydownDurationMs:
        telemetry.keydownDurationsMs.length > 0
          ? Math.max(...telemetry.keydownDurationsMs)
          : 0,
      keydownDurationsMs: telemetry.keydownDurationsMs,
    },
  };

  await testInfo.attach("performance-results.json", {
    body: Buffer.from(JSON.stringify(report, null, 2)),
    contentType: "application/json",
  });
  console.log("Issue #20324 performance results", JSON.stringify(report));

  // Report-only functional sanity checks on baseline `main`.
  // Each follow-up PR tightens its corresponding deterministic threshold here:
  // - #20326: expect(report.counts.fileViewerBurstsWithRerender).toBe(0);
  //           expect(report.counts.conversationStateWritesDuringTyping).toBe(0);
  // - #20328: expect(report.counts.domNodesWithLargeFileOpen).toBeLessThan(5_000);
  //           expect(report.counts.fileViewerRenderer).toBe("plain");
  // - #20329: expect(report.counts.documentClickListenerCount).toBeLessThanOrEqual(4);
  // - #20330: expect(report.counts.rightPanelHasTransitionAllClass).toBe(false);
  //           expect(report.counts.rightPanelCollapsedInert).toBe(true);
  //           expect(report.counts.offscreenMeasureTooltipCount).toBe(0);
  // - #20333: expect(report.counts.draftRevisionWritesDuringTyping).toBeLessThanOrEqual(3);
  //           expect(report.counts.localStorageSetItemCallsDuringTyping).toBeLessThanOrEqual(6);
  expect(report.counts.domNodesWithLargeFileOpen).toBeGreaterThan(500);
  expect(["highlighted", "plain"]).toContain(report.counts.fileViewerRenderer);
  expect(report.counts.fileViewerRenderTrackerAttached).toBe(true);
  expect(typingMetrics.composerText.trim()).toBe(TYPING_BURSTS.join("").trim());
  expect(report.counts.localStorageSetItemCallsDuringTyping).toBeGreaterThan(0);

  await context.close();
});
