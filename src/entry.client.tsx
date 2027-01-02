/**
 * By default, Remix will handle hydrating your app on the client for you.
 * You are free to delete this file if you'd like to, but if you ever want it revealed again, you can run `npx remix reveal` ✨
 * For more information, see https://remix.run/file-conventions/entry.client
 */

import { HydratedRouter } from "react-router/dom";
import { startTransition, StrictMode } from "react";
import { hydrateRoot } from "react-dom/client";
import {
  AgentServerUIProviders,
  DEFAULT_AGENT_SERVER_ANALYTICS,
} from "./components/providers";
import { installMarsWebBridge } from "./api/mars/mars-web-bridge";
import { redeemPairingLink } from "./api/mars/pairing";
import {
  buildAgentCanvasPath,
  getAgentCanvasRuntimeMount,
} from "./utils/base-path";
import { waitForI18n } from "./i18n";
import { shouldStartMockWorker } from "./mocks/should-start-mock-worker";
import { resolveRouterBase, withBasePathSlash } from "./utils/base-path-url";

// Sign-in lands on the bare base path; the router only matches it with a
// trailing slash, so add the slash before hydrating.
// One build can be served at several paths. The basename baked into the page
// is the build's own; under another mount the router must use that mount.
const runtimeMount = getAgentCanvasRuntimeMount();
const routerBase = resolveRouterBase(import.meta.env.BASE_URL, runtimeMount);
if (runtimeMount) {
  const routerContext = (
    window as unknown as { __reactRouterContext?: { basename?: string } }
  ).__reactRouterContext;
  if (routerContext) routerContext.basename = routerBase;
}

const slashedUrl = withBasePathSlash(window.location, routerBase);
if (slashedUrl) {
  window.history.replaceState(window.history.state, "", slashedUrl);
}

async function prepareApp() {
  // A pairing link (`<base path>/pair#…`) from a device that is already in:
  // redeem it, then start over so everything reads the saved key from the
  // beginning.
  if (await redeemPairingLink()) {
    window.location.replace(buildAgentCanvasPath("/"));
    await new Promise<never>(() => {});
  }

  // DigitalOcean Managed Agents in the browser: present only when the server
  // this page came from hosts the MARS bridge (scripts/mars-web-bridge.mjs).
  // Must settle before render — the UI reads `window.marsBridge` synchronously.
  await Promise.all([waitForI18n(), installMarsWebBridge()]);

  if (shouldStartMockWorker()) {
    const { worker } = await import("./mocks/browser");

    await worker.start({
      onUnhandledFrame: "bypass",
    });
  }

  if (import.meta.env.DEV) {
    const { installPendingChatPreview } =
      await import("./dev/seed-pending-chat-preview");
    installPendingChatPreview();
  }
}

prepareApp().then(() =>
  startTransition(() => {
    hydrateRoot(
      document,
      <StrictMode>
        <AgentServerUIProviders
          analytics={DEFAULT_AGENT_SERVER_ANALYTICS}
          withStyleRoot={false}
        >
          <HydratedRouter />
        </AgentServerUIProviders>
      </StrictMode>,
    );
  }),
);
