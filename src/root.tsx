import {
  Links,
  LinksFunction,
  Meta,
  MetaFunction,
  Outlet,
  Scripts,
  ScrollRestoration,
  useLocation,
  useNavigate,
  useNavigation as useRouterNavigation,
} from "react-router";
import "./tailwind.css";
import "./index.css";
import React from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Toaster } from "react-hot-toast";
import {
  clearCachedAgentServerInfo,
  isAgentServerUnavailableError,
  isAgentServerAuthError,
} from "#/api/agent-server-compatibility";
import {
  getLockedCloudAuthMode,
  getLockedCloudHost,
  isAuthRequiredAndMissing,
  isSameCloudHost,
} from "#/api/agent-server-config";
import {
  authenticateWithMainAppCookie,
  redirectToMainAppLogin,
  shouldUseMainAppCookieAuth,
} from "#/api/main-app-auth";
import {
  getEffectiveLocalBackend,
  isNoBackend,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { useActiveBackendContext } from "#/contexts/active-backend-context";
import {
  isCloudBackendApiKeyOrNetworkHealthError,
  isCloudBackendLoggedOutHealthError,
  useBackendsHealth,
} from "#/hooks/query/use-backends-health";
import { TOAST_OPTIONS } from "#/utils/custom-toast-handlers";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import { useTranslation } from "react-i18next";
import { cn } from "#/utils/utils";
import { useConfig } from "#/hooks/query/use-config";
import { useSettings } from "#/hooks/query/use-settings";
import { useRestoreMarsTunnels } from "#/hooks/use-mars-tunnel-backend";
import { QUERY_KEYS } from "#/hooks/query/query-keys";
import { AgentServerUIRoot } from "#/components/providers";
import { TelemetryConsentBanner } from "#/components/features/analytics/telemetry-consent-banner";
import { buildAgentCanvasPath } from "#/utils/base-path";
import { useOnboardingCompletion } from "#/components/features/onboarding/use-onboarding-completion";
import {
  NavigationProvider,
  useCurrentPathGetter,
} from "#/context/navigation-context";
import {
  applyColorTheme,
  COLOR_THEME_BOOTSTRAP_SCRIPT,
  readPersistedColorTheme,
} from "#/themes/color-themes";

/** Applies the persisted palette before paint; useEffect lands a frame late. */
function ColorThemeApplier() {
  React.useLayoutEffect(() => {
    applyColorTheme(readPersistedColorTheme());
  }, []);
  return null;
}

// Only rendered when the active backend is unreachable; keep the modal out of
// the default root graph.
const ManageBackendsModal = React.lazy(() =>
  import("#/components/features/backends/manage-backends-modal").then((m) => ({
    default: m.ManageBackendsModal,
  })),
);

// Rendered when the backend returns 401 (public mode — user must paste key).
const ApiKeyEntryScreen = React.lazy(
  () => import("#/components/features/backends/api-key-entry-screen"),
);

// Rendered only for first-run public/frontend-only bootstraps; keep the
// onboarding flow out of the root bundle until this rare gate is active.
const OnboardingModal = React.lazy(() =>
  import("#/components/features/onboarding/onboarding-modal").then((m) => ({
    default: m.OnboardingModal,
  })),
);

// Rendered for first-run in locked-to-Cloud mode; shows Cloud login directly
// without the onboarding progress bars.
const BackendFormModal = React.lazy(() =>
  import("#/components/features/backends/backend-form-modal").then((m) => ({
    default: m.BackendFormModal,
  })),
);

export function Layout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <meta charSet="utf-8" />
        <meta
          name="viewport"
          content="width=device-width, initial-scale=1, viewport-fit=cover"
        />
        <Meta />
        <Links />
        <script
          dangerouslySetInnerHTML={{ __html: COLOR_THEME_BOOTSTRAP_SCRIPT }}
        />
      </head>
      <body data-agent-server-ui="" className="m-0">
        <AgentServerUIRoot contentClassName="h-dvh min-h-0">
          <ColorThemeApplier />
          {children}
          <Toaster toastOptions={TOAST_OPTIONS} />
          <div id="modal-portal-exit" />
        </AgentServerUIRoot>
        <ScrollRestoration />
        <Scripts />
      </body>
    </html>
  );
}

function AgentServerBootstrapLoading() {
  return (
    <main className="min-h-screen bg-canvas-base px-6 py-10 text-contrast">
      <div className="mx-auto flex min-h-screen max-w-6xl items-center justify-center">
        <div className="rounded-3xl border border-contrast/10 bg-canvas-base/80 px-8 py-10 shadow-2xl">
          <LoadingSpinner size="large" />
        </div>
      </div>
    </main>
  );
}

/**
 * When the active backend is unreachable, the rest of the app cannot
 * render (most queries chain off of `/server_info`). Drop a minimal
 * placeholder behind the Manage Backends modal so the user can edit,
 * add, or pick another backend right away.
 */
function MissingAgentServerScreen() {
  const queryClient = useQueryClient();
  const { t } = useTranslation("openhands");

  const [dismissed, setDismissed] = React.useState(false);
  const reopenButtonRef = React.useRef<HTMLButtonElement>(null);

  // The modal is the no-backend gate. Selecting or adding a reachable
  // backend must re-run the /server_info probe; otherwise the app stays
  // behind the recovery screen because the failed bootstrap query will not
  // re-fire on its own. Re-fetch only when a backend now exists.
  const handleClose = React.useCallback(() => {
    setDismissed(true);
    if (getEffectiveLocalBackend()) {
      clearCachedAgentServerInfo();
      void queryClient.invalidateQueries({
        queryKey: QUERY_KEYS.WEB_CLIENT_CONFIG,
      });
    }
  }, [queryClient]);

  // With the gate gone, the reopen button is the only control left; starting
  // focus on it keeps the keyboard user from landing back on the document.
  React.useEffect(() => {
    if (dismissed) reopenButtonRef.current?.focus();
  }, [dismissed]);

  return (
    <main
      data-testid="agent-server-onboarding-screen"
      className={cn(
        "min-h-screen bg-canvas-base",
        dismissed && "flex items-center justify-center",
      )}
    >
      {dismissed ? (
        // Still no backend once the gate is gone, so the button brings it
        // back instead of leaving an empty page.
        <BrandButton
          ref={reopenButtonRef}
          type="button"
          variant="primary"
          onClick={() => setDismissed(false)}
        >
          {t(I18nKey.BACKEND$MANAGE)}
        </BrandButton>
      ) : (
        <React.Suspense fallback={null}>
          <ManageBackendsModal onClose={handleClose} recoveryMode />
        </React.Suspense>
      )}
    </main>
  );
}
function FirstRunOnboardingScreen({ onClose }: { onClose: () => void }) {
  const location = useLocation();
  const navigate = useNavigate();
  const routerNavigation = useRouterNavigation();
  const conversationId =
    location.pathname.match(/^\/conversations\/([^/]+)/)?.[1] ?? null;
  const getCurrentPath = useCurrentPathGetter(location.pathname);
  const navigationValue = React.useMemo(
    () => ({
      currentPath: location.pathname,
      conversationId,
      isNavigating: Boolean(routerNavigation.location),
      navigate: (to: string, options?: { replace?: boolean }) =>
        navigate(to, options),
      getCurrentPath,
    }),
    [
      conversationId,
      location.pathname,
      navigate,
      routerNavigation.location,
      getCurrentPath,
    ],
  );

  const lockedCloudHost = getLockedCloudHost();
  const isLockedToCloud = lockedCloudHost !== null;

  // In locked-to-Cloud mode, show the Add Backend modal directly with Cloud
  // login, instead of the full onboarding flow with progress bars. This
  // matches the UX expectation for canvas.openhands.dev where Cloud is the
  // only backend option.
  if (isLockedToCloud) {
    return (
      <main
        data-testid="first-run-onboarding-screen"
        className="min-h-screen bg-canvas-base"
      >
        <React.Suspense fallback={<AgentServerBootstrapLoading />}>
          <BackendFormModal
            mode="add"
            onClose={onClose}
            source="manage_backends_modal"
            hideCloseButton
          />
        </React.Suspense>
      </main>
    );
  }

  return (
    <main
      data-testid="first-run-onboarding-screen"
      className="min-h-screen bg-canvas-base"
    >
      <NavigationProvider value={navigationValue}>
        <React.Suspense fallback={<AgentServerBootstrapLoading />}>
          <OnboardingModal onClose={onClose} />
        </React.Suspense>
      </NavigationProvider>
    </main>
  );
}

function LocalFirstRunOnboardingSequence({
  backend,
  onClose,
}: {
  backend: Backend;
  onClose: () => void;
}) {
  const settings = useSettings();
  const backendHealth = useBackendsHealth([backend], {
    // A settings response proves the server answered, so a persisted
    // `disabled` verdict left behind by a long outage is stale: re-probe
    // once and let a success clear it, like the Manage Backends modal does.
    probeDisabledOnce: settings.isSuccess,
  })[backend.id];
  const [hasAnsweredTelemetry, setHasAnsweredTelemetry] = React.useState(false);

  React.useEffect(() => {
    setHasAnsweredTelemetry(false);
  }, [backend.id]);

  // An unreachable backend outranks every settings-derived signal. During an
  // outage SettingsService.getSettings() resolves DEFAULT_SETTINGS instead of
  // rejecting, so `settings.isSuccess` (and a null stored consent) does not
  // prove the server answered — gating on it alone parked this screen on the
  // consent branch's spinner forever while the backend step was the
  // actionable UI (issue #20032).
  const backendUnreachable = backendHealth?.isConnected === false;

  if (backendUnreachable) {
    return <FirstRunOnboardingScreen onClose={onClose} />;
  }

  const needsTelemetryChoice =
    settings.isSuccess &&
    settings.data?.user_consents_to_analytics === null &&
    !hasAnsweredTelemetry;

  if (needsTelemetryChoice) {
    return (
      <>
        <AgentServerBootstrapLoading />
        <TelemetryConsentBanner
          onChoice={() => setHasAnsweredTelemetry(true)}
        />
      </>
    );
  }

  // No verdict yet: the first probe and the settings query are still in
  // flight, so neither the backend step nor consent can be decided.
  if (settings.isLoading) {
    return <AgentServerBootstrapLoading />;
  }

  return <FirstRunOnboardingScreen onClose={onClose} />;
}

function FirstRunOnboardingSequence({
  backend,
  onClose,
}: {
  backend: Backend;
  onClose: () => void;
}) {
  if (
    getLockedCloudHost() !== null ||
    backend.kind !== "local" ||
    isNoBackend(backend)
  ) {
    return <FirstRunOnboardingScreen onClose={onClose} />;
  }

  return (
    <LocalFirstRunOnboardingSequence backend={backend} onClose={onClose} />
  );
}

export const links: LinksFunction = () => [
  {
    rel: "icon",
    type: "image/svg+xml",
    href: buildAgentCanvasPath("/favicon.svg"),
  },
  {
    rel: "manifest",
    href: buildAgentCanvasPath("/site.webmanifest"),
  },
];

export const meta: MetaFunction = () => [
  { title: "OpenHands" },
  { name: "description", content: "Let's Start Building!" },
];

export default function App() {
  // Flag-based gate: in public mode (VITE_AUTH_REQUIRED=true) with no
  // session key yet, show the auth screen immediately — no network
  // round-trip needed.
  //
  // `isAuthRequiredAndMissing()` only checks for a *baked-in* session
  // key (env var / window global). In public mode the baked key is
  // intentionally absent — the user enters it through the auth screen,
  // which persists it to the backend registry (localStorage). After a
  // reload the baked key is still null, but the registry has the key.
  // So: skip the instant gate when a registered backend already carries
  // an API key — let the normal /server_info probe validate it instead.
  const { active } = useActiveBackendContext();
  const bakedKeyMissing = isAuthRequiredAndMissing();
  const hasRegisteredKey = Boolean(getEffectiveLocalBackend()?.apiKey);
  // When the active backend is cloud, local session-key auth is irrelevant —
  // the cloud backend uses its own bearer token. Skip the API-key entry screen
  // in that case so Docker/public mode doesn't block cloud-only sessions.
  const isActiveCloudBackend = active.backend.kind === "cloud";
  // A DigitalOcean MARS session is registered as an ordinary `kind: "local"`
  // backend whose guest key is intentionally empty (the in-guest agent-server
  // key is set by the sandbox template, not us; the DigitalOcean token is the
  // authorization boundary). On a page with no baked session key it must not
  // be mistaken for an unkeyed local backend: the same-origin `/mars/sessions/*`
  // proxy is authenticated by the bridge cookie, not by a per-backend key.
  const isActiveMarsSession = Boolean(active.backend.marsSessionId);
  const authMissing =
    bakedKeyMissing &&
    !hasRegisteredKey &&
    !isActiveCloudBackend &&
    !isActiveMarsSession;
  const restoringMarsTunnel = useRestoreMarsTunnels();
  const queryClient = useQueryClient();
  // In locked-to-Cloud mode the only valid backend is a Cloud backend whose
  // host matches the configured locked Cloud host. A missing backend, a stale
  // Local backend (e.g. one persisted from a previous non-locked session), or
  // a Cloud backend pointing at a *different* host must all trigger first-run
  // onboarding instead of the Manage Backends recovery modal — the onboarding
  // flow owns the Cloud login that replaces the stale backend.
  const lockedCloudHost = getLockedCloudHost();
  const lockedCloudAuthMode = getLockedCloudAuthMode();
  const isLockedToCloud = lockedCloudHost !== null;
  // True only when the active backend IS the configured locked Cloud host
  // (normalized comparison so trailing slash / case / protocol differences
  // don't cause false negatives). This is the single signal the locked-mode
  // gates key off of: a reachable stale Local backend or a Cloud backend on
  // another host must never be treated as the locked backend.
  const isActiveLockedCloudBackend =
    isLockedToCloud &&
    active.backend.kind === "cloud" &&
    isSameCloudHost(active.backend.host, lockedCloudHost);
  const { isCompleted: onboardingCompleted, markCompleted } =
    useOnboardingCompletion();

  // In locked-to-Cloud mode the `openhands-onboarded` localStorage flag is
  // not trustworthy: it may have been set during a previous non-locked
  // session on the same origin, and origin-scoped localStorage cannot tell
  // the two deployments apart. So when the active backend is not the locked
  // Cloud host we ignore the completion flag and force first-run onboarding
  // (which owns the Cloud login). A stale completion flag must never strand
  // the user on the Manage Backends recovery modal ("Add Backend") in locked
  // mode.
  //
  // Once the active backend IS the locked Cloud host, a Cloud login that
  // just succeeded (markCompleted fired via the onboarding modal's onClose)
  // must hide first-run onboarding immediately. Treating
  // `onboardingCompleted` as authoritative once the locked Cloud backend is
  // active suppresses reopen flicker. (The flag is only honored when the
  // active backend really is the locked Cloud host, so the stale-flag bypass
  // concerns above don't apply here.)
  const shouldCheckMainAppAuth = shouldUseMainAppCookieAuth();
  const showFirstRunOnboarding = isLockedToCloud
    ? !shouldCheckMainAppAuth &&
      (!isActiveLockedCloudBackend ||
        (lockedCloudAuthMode !== "cookie" && !onboardingCompleted))
    : !onboardingCompleted;
  const mainAppAuth = useQuery({
    queryKey: QUERY_KEYS.MAIN_APP_COOKIE_AUTH,
    queryFn: authenticateWithMainAppCookie,
    enabled: shouldCheckMainAppAuth && !showFirstRunOnboarding,
    retry: false,
    staleTime: 1000 * 60 * 5,
    meta: { disableToast: true },
  });
  const waitingForMainAppAuth =
    shouldCheckMainAppAuth &&
    !showFirstRunOnboarding &&
    mainAppAuth.isPending &&
    !mainAppAuth.isError;
  const redirectingToMainAppLogin =
    shouldCheckMainAppAuth && mainAppAuth.data === false;
  const mainAppAuthAllowsBackendQueries =
    !shouldCheckMainAppAuth || mainAppAuth.data === true || mainAppAuth.isError;

  React.useEffect(() => {
    if (redirectingToMainAppLogin) redirectToMainAppLogin();
  }, [redirectingToMainAppLogin]);

  // Skip the /server_info probe entirely when we already know auth is
  // required and missing — it would just 401 and waste time. Also keep the
  // root bootstrap quiet while the first-run onboarding modal owns backend
  // collection; the onboarding steps issue their own backend-specific queries.
  const config = useConfig({
    enabled:
      !authMissing &&
      !showFirstRunOnboarding &&
      !restoringMarsTunnel &&
      mainAppAuthAllowsBackendQueries,
  });
  const activeCloudHealth = useBackendsHealth(
    active.backend.kind === "cloud" && mainAppAuthAllowsBackendQueries
      ? [active.backend]
      : [],
  )[active.backend.id];
  const activeCloudLoggedOut =
    active.backend.kind === "cloud" &&
    activeCloudHealth?.isConnected === false &&
    isCloudBackendLoggedOutHealthError(activeCloudHealth.lastError);
  // Cookie-auth (OHE-hosted) deployments: a logged-out Cloud backend means the
  // main-app session likely expired. Re-run the main-app auth probe and let its
  // verdict drive the /login redirect above; never redirect off the health
  // verdict itself — it can be a stale persisted entry that the recovery
  // modal's one-shot re-probe clears.
  const cookieSessionMaybeExpired =
    shouldCheckMainAppAuth && activeCloudLoggedOut;
  React.useEffect(() => {
    if (!cookieSessionMaybeExpired) return;
    void queryClient.invalidateQueries({
      queryKey: QUERY_KEYS.MAIN_APP_COOKIE_AUTH,
    });
  }, [cookieSessionMaybeExpired, queryClient]);
  // A cloud backend the health probe has given up on (disabled after repeated
  // CORS/network failures) is unreachable from this origin — most commonly a
  // self-hosted OHE that doesn't allow this frontend's origin. Route to the
  // same recovery screen as a logged-out backend so the user sees the real
  // connectivity error, not a misleading "LLM not configured" home page.
  const activeCloudUnreachable =
    active.backend.kind === "cloud" &&
    activeCloudHealth?.disabled === true &&
    isCloudBackendApiKeyOrNetworkHealthError(activeCloudHealth.lastError);

  if (showFirstRunOnboarding) {
    return (
      <FirstRunOnboardingSequence
        backend={active.backend}
        onClose={markCompleted}
      />
    );
  }

  if (
    waitingForMainAppAuth ||
    redirectingToMainAppLogin ||
    restoringMarsTunnel ||
    (cookieSessionMaybeExpired && mainAppAuth.isFetching)
  ) {
    return <AgentServerBootstrapLoading />;
  }

  // No key at all after onboarding was skipped/completed → auth screen.
  // Stale key → /server_info 401 → auth screen (public mode only).
  if (authMissing || isAgentServerAuthError(config.error)) {
    return (
      <React.Suspense fallback={<AgentServerBootstrapLoading />}>
        <ApiKeyEntryScreen />
      </React.Suspense>
    );
  }

  if (config.isPending || config.isLoading) {
    return <AgentServerBootstrapLoading />;
  }

  if (
    activeCloudLoggedOut ||
    activeCloudUnreachable ||
    isAgentServerUnavailableError(config.error)
  ) {
    return <MissingAgentServerScreen />;
  }

  return (
    <>
      <Outlet />
      <TelemetryConsentBanner />
    </>
  );
}
