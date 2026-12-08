import React from "react";
import { useNavigate } from "react-router";
import { useTranslation } from "react-i18next";
import CanvasExtensionsService from "#/api/canvas-extensions-service";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { mountCanvasExtensionAppView } from "#/extensions/canvas-extension-app-view";
import { createCanvasExtensionConversationHost } from "#/extensions/canvas-extension-conversation-host";
import { loadCanvasExtensionModule } from "#/extensions/canvas-extension-module-loader";
import { useCreateConversation } from "#/hooks/mutation/use-create-conversation";
import { useDeleteConversation } from "#/hooks/mutation/use-delete-conversation";
import { useCanvasExtensions } from "#/hooks/query/use-canvas-extensions";
import { I18nKey } from "#/i18n/declaration";
import type { AppConversationTab } from "#/stores/conversation-store";
import {
  CANVAS_EXTENSION_HOST_API_VERSION,
  type CanvasExtensionConversationPanelMount,
  type CanvasExtensionDispose,
  type CanvasExtensionHost,
  type CanvasExtensionModule,
  type CanvasExtensionPageContribution,
  type CanvasExtensionPageMount,
  type InstalledCanvasExtensionInfo,
} from "#/types/canvas-extension";

export interface RegisteredCanvasExtensionPage {
  extension: InstalledCanvasExtensionInfo;
  contribution: CanvasExtensionPageContribution;
  mount: CanvasExtensionPageMount;
  href: string;
}

export interface RegisteredCanvasExtensionConversationPanel {
  extension: InstalledCanvasExtensionInfo;
  tab: AppConversationTab;
  title: string;
  mount: CanvasExtensionConversationPanelMount;
}

interface CanvasExtensionsRuntimeValue {
  pages: RegisteredCanvasExtensionPage[];
  conversationPanels: RegisteredCanvasExtensionConversationPanel[];
  activating: boolean;
  errors: ReadonlyMap<string, string>;
}

const EMPTY_RUNTIME: CanvasExtensionsRuntimeValue = {
  pages: [],
  conversationPanels: [],
  activating: false,
  errors: new Map(),
};

const CanvasExtensionsRuntimeContext =
  React.createContext<CanvasExtensionsRuntimeValue>(EMPTY_RUNTIME);

export function useCanvasExtensionsRuntime(): CanvasExtensionsRuntimeValue {
  return React.useContext(CanvasExtensionsRuntimeContext);
}

export function selectCanvasExtensionPage(
  pages: RegisteredCanvasExtensionPage[],
  extensionName: string,
  routePath: string,
): RegisteredCanvasExtensionPage | undefined {
  return pages
    .filter((candidate) => candidate.extension.name === extensionName)
    .sort(
      (left, right) =>
        right.contribution.path.length - left.contribution.path.length,
    )
    .find(
      (candidate) =>
        routePath === candidate.contribution.path ||
        routePath.startsWith(`${candidate.contribution.path}/`),
    );
}

function isValidSegment(value: string): boolean {
  return /^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(value);
}

export function buildCanvasExtensionPageHref(
  extensionName: string,
  contributionPath: string,
): string {
  return `/extensions/${encodeURIComponent(extensionName)}/${contributionPath
    .split("/")
    .map(encodeURIComponent)
    .join("/")}`;
}

export function buildCanvasExtensionConversationTab(
  extensionName: string,
  panelId: string,
): AppConversationTab {
  return `app:${extensionName}:${panelId}`;
}

function getDeclaredPage(
  extension: InstalledCanvasExtensionInfo,
  contributionId: string,
): CanvasExtensionPageContribution {
  const contribution = extension.manifest?.contributes?.pages?.find(
    (page) => page.id === contributionId,
  );
  if (!contribution) {
    throw new Error(
      `Extension ${extension.name} registered undeclared page "${contributionId}".`,
    );
  }
  // The backend declares page paths as absolute routes (e.g. "/dashboard");
  // normalize to the relative form used for hrefs and route matching.
  const normalizedPath = contribution.path.replace(/^\/+/, "");
  if (
    !isValidSegment(extension.name) ||
    !isValidSegment(contribution.id) ||
    !normalizedPath.split("/").every(isValidSegment)
  ) {
    throw new Error(
      `Extension ${extension.name} has an invalid page name, id, or path.`,
    );
  }
  return { ...contribution, path: normalizedPath };
}

type CanvasExtensionModuleLoader = (
  source: string,
) => Promise<CanvasExtensionModule>;

interface CanvasExtensionsRuntimeProviderProps {
  children: React.ReactNode;
  /** Test seam for environments that cannot import browser Blob URLs. */
  moduleLoader?: CanvasExtensionModuleLoader;
}

export function CanvasExtensionsRuntimeProvider({
  children,
  moduleLoader = loadCanvasExtensionModule,
}: CanvasExtensionsRuntimeProviderProps) {
  const active = useActiveBackend();
  const navigate = useNavigate();
  const { t, i18n } = useTranslation("openhands");
  const query = useCanvasExtensions();
  const [pages, setPages] = React.useState<RegisteredCanvasExtensionPage[]>([]);
  const [conversationPanels, setConversationPanels] = React.useState<
    RegisteredCanvasExtensionConversationPanel[]
  >([]);
  const [errors, setErrors] = React.useState<ReadonlyMap<string, string>>(
    new Map(),
  );
  const [activating, setActivating] = React.useState(false);

  const enabledExtensions = React.useMemo(
    () => (query.data ?? []).filter((extension) => extension.enabled),
    [query.data],
  );

  // `useActiveBackend` can synthesize a fresh `backend` object on every render
  // (e.g. when mounted without an <ActiveBackendProvider>), and refetches
  // produce new extension arrays with identical content. The activation effect
  // therefore keys on this value signature — backend identity plus the enabled
  // inventory, whose `installedAt` catches a same-version refresh — and reads
  // the current objects from refs, so referential churn never tears down and
  // re-activates extensions.
  const activationSignature = React.useMemo(
    () =>
      JSON.stringify({
        backendId: active.backend.id,
        backendKind: active.backend.kind,
        connectionRevision: active.backend.connectionRevision ?? 0,
        orgId: active.orgId,
        extensions: enabledExtensions.map((extension) => ({
          name: extension.name,
          version: extension.version,
          resolvedRef: extension.resolved_ref ?? null,
          installedAt: extension.installed_at,
          pages: extension.manifest?.contributes?.pages ?? [],
        })),
      }),
    [
      active.backend.id,
      active.backend.kind,
      active.backend.connectionRevision,
      active.orgId,
      enabledExtensions,
    ],
  );
  const activeRef = React.useRef(active);
  activeRef.current = active;
  const enabledExtensionsRef = React.useRef(enabledExtensions);
  enabledExtensionsRef.current = enabledExtensions;
  const appViewLabels = React.useMemo(
    () => ({
      loading: t(I18nKey.SETTINGS$APPS_VIEW_LOADING),
      retry: t(I18nKey.SETTINGS$APPS_VIEW_RETRY),
      openInNewTab: t(I18nKey.SETTINGS$APPS_VIEW_OPEN_NEW_TAB),
      unavailable: t(I18nKey.SETTINGS$APPS_VIEW_UNAVAILABLE),
    }),
    [i18n.resolvedLanguage, t],
  );
  const appViewLabelsRef = React.useRef(appViewLabels);
  appViewLabelsRef.current = appViewLabels;
  // `host.conversation.start` creates conversations through New Chat's own
  // mutation; the App reports a failure itself, so no global toast.
  const { mutateAsync: createConversation } = useCreateConversation({
    disableToast: true,
  });
  const createConversationRef = React.useRef(createConversation);
  createConversationRef.current = createConversation;
  // `host.conversation.delete` deletes through the conversation list's own
  // mutation, so the list, session activity and local storage stay in step.
  const { mutateAsync: deleteConversation } = useDeleteConversation();
  const deleteConversationRef = React.useRef(deleteConversation);
  deleteConversationRef.current = deleteConversation;

  React.useEffect(() => {
    let cancelled = false;
    const disposers: CanvasExtensionDispose[] = [];
    // Cleanups of the mounted pages and panels. Deactivation runs them before
    // anything else, while the App's host still works, so a page can save on
    // the way out; React's unmount, which comes later, then finds them done.
    const mountedViewDisposers = new Set<CanvasExtensionDispose>();
    const trackMount =
      <Context,>(
        mount: (
          context: Context,
        ) =>
          | void
          | CanvasExtensionDispose
          | Promise<void | CanvasExtensionDispose>,
      ) =>
      async (context: Context) => {
        const dispose = await mount(context);
        if (typeof dispose !== "function") return undefined;
        const disposeOnce = () => {
          if (mountedViewDisposers.delete(disposeOnce)) dispose();
        };
        mountedViewDisposers.add(disposeOnce);
        return disposeOnce;
      };
    const { backend, orgId } = activeRef.current;
    const extensionsToActivate = enabledExtensionsRef.current;
    setPages([]);
    setConversationPanels([]);
    setErrors(new Map());
    setActivating(extensionsToActivate.length > 0);

    const activateExtension = async (
      extension: InstalledCanvasExtensionInfo,
    ) => {
      const registeredPages = new Map<string, RegisteredCanvasExtensionPage>();
      const registeredPanels = new Map<
        string,
        RegisteredCanvasExtensionConversationPanel
      >();
      const registrationDisposers: CanvasExtensionDispose[] = [];
      try {
        const source = await CanvasExtensionsService.fetchBundle(
          extension.name,
          backend,
        );
        if (cancelled) return;
        const extensionModule = await moduleLoader(source);
        if (cancelled) return;
        const appBackendViewClient =
          await CanvasExtensionsService.createAppBackendViewClient(
            extension.name,
            backend,
          ).catch(() => null);
        if (cancelled) {
          appBackendViewClient?.dispose();
          return;
        }
        const appStorage = CanvasExtensionsService.createAppStorage(
          extension.name,
          backend,
          orgId,
        );
        const mountedAppViews = new Set<CanvasExtensionDispose>();
        const disposeHostResources = () => {
          appStorage.dispose();
          for (const dispose of mountedAppViews) dispose();
          mountedAppViews.clear();
          appBackendViewClient?.dispose();
        };
        disposers.push(disposeHostResources);
        const conversationHost = createCanvasExtensionConversationHost({
          extensionName: extension.name,
          environment: { backend, orgId },
          createConversation: (variables) =>
            createConversationRef.current(variables),
          deleteConversation: async (conversationId) => {
            await deleteConversationRef.current({ conversationId });
          },
        });
        disposers.push(conversationHost.dispose);

        const host: CanvasExtensionHost = {
          apiVersion: CANVAS_EXTENSION_HOST_API_VERSION,
          extension: Object.freeze({
            name: extension.name,
            version: extension.version,
            resolvedRef: extension.resolved_ref ?? null,
          }),
          backend: Object.freeze({
            id: backend.id,
            kind: backend.kind,
            orgId,
          }),
          registerPage: (contributionId, mount) => {
            if (registeredPages.has(contributionId)) {
              throw new Error(
                `Extension ${extension.name} registered page "${contributionId}" more than once.`,
              );
            }
            const contribution = getDeclaredPage(extension, contributionId);
            const page: RegisteredCanvasExtensionPage = {
              extension,
              contribution,
              mount: trackMount(mount),
              href: buildCanvasExtensionPageHref(
                extension.name,
                contribution.path,
              ),
            };
            registeredPages.set(contributionId, page);
            const unregister = () => registeredPages.delete(contributionId);
            registrationDisposers.push(unregister);
            return unregister;
          },
          registerConversationPanel: ({ id, title, mount }) => {
            if (
              typeof id !== "string" ||
              !isValidSegment(id) ||
              typeof title !== "string" ||
              !title.trim() ||
              typeof mount !== "function"
            ) {
              throw new Error(
                `Extension ${extension.name} registered a conversation panel without a kebab-case id, a title and a mount function.`,
              );
            }
            if (!isValidSegment(extension.name)) {
              throw new Error(
                `Extension ${extension.name} has an invalid name for a conversation panel.`,
              );
            }
            if (registeredPanels.has(id)) {
              throw new Error(
                `Extension ${extension.name} registered conversation panel "${id}" more than once.`,
              );
            }
            registeredPanels.set(id, {
              extension,
              tab: buildCanvasExtensionConversationTab(extension.name, id),
              title: title.trim(),
              mount: trackMount(mount),
            });
            const unregister = () => registeredPanels.delete(id);
            registrationDisposers.push(unregister);
            return unregister;
          },
          conversation: conversationHost.conversation,
          workspace: conversationHost.workspace,
          navigate: (path) => navigate(path),
          storage: appStorage.storage,
          agentServer: {
            request: (request) =>
              CanvasExtensionsService.requestAgentServer(request, backend),
          },
          ...(appBackendViewClient
            ? {
                appBackendView: {
                  mount: ({ container }) => {
                    const mounted = mountCanvasExtensionAppView({
                      container,
                      labels: appViewLabelsRef.current,
                      createSession: ({ signal }) =>
                        appBackendViewClient.createSession(signal),
                      revokeSession: () => appBackendViewClient.revokeSession(),
                    });
                    let disposed = false;
                    const dispose = () => {
                      if (disposed) return;
                      disposed = true;
                      mountedAppViews.delete(dispose);
                      mounted.dispose();
                    };
                    mountedAppViews.add(dispose);
                    return dispose;
                  },
                },
              }
            : {}),
        };

        let disposeActivation: void | CanvasExtensionDispose;
        try {
          disposeActivation = await extensionModule.activate(host);
        } catch (error) {
          disposeHostResources();
          conversationHost.dispose();
          throw error;
        }
        if (cancelled) {
          if (typeof disposeActivation === "function") disposeActivation();
          disposeHostResources();
          conversationHost.dispose();
          return;
        }
        if (typeof disposeActivation === "function") {
          disposers.push(disposeActivation);
        }
        disposers.push(...registrationDisposers);
        setPages((current) => [
          ...current.filter((page) => page.extension.name !== extension.name),
          ...registeredPages.values(),
        ]);
        setConversationPanels((current) => [
          ...current.filter((panel) => panel.extension.name !== extension.name),
          ...registeredPanels.values(),
        ]);
      } catch (error) {
        registrationDisposers.forEach((dispose) => dispose());
        if (cancelled) return;
        const message =
          error instanceof Error
            ? error.message
            : "Extension activation failed.";
        setErrors((current) => {
          const next = new Map(current);
          next.set(extension.name, message);
          return next;
        });
      }
    };

    void Promise.all(extensionsToActivate.map(activateExtension)).finally(
      () => {
        if (!cancelled) setActivating(false);
      },
    );

    return () => {
      cancelled = true;
      setPages([]);
      setConversationPanels([]);
      for (const dispose of [...mountedViewDisposers, ...disposers.reverse()]) {
        try {
          dispose();
        } catch (error) {
          console.error("Canvas Extension cleanup failed", error);
        }
      }
    };
  }, [activationSignature, moduleLoader, navigate]);

  const value = React.useMemo(
    () => ({ pages, conversationPanels, activating, errors }),
    [pages, conversationPanels, activating, errors],
  );

  return (
    <CanvasExtensionsRuntimeContext.Provider value={value}>
      {children}
    </CanvasExtensionsRuntimeContext.Provider>
  );
}
