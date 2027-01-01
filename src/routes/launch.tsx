import React from "react";
import { useNavigate, useSearchParams } from "react-router";
import { useTranslation } from "react-i18next";
import { PluginLaunchModal } from "#/components/features/launch/plugin-launch-modal";
import { PluginSpec } from "#/api/conversation-service/agent-server-conversation-service.types";
import { useCreateConversation } from "#/hooks/mutation/use-create-conversation";
import { I18nKey } from "#/i18n/declaration";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import {
  MODAL_MAX_WIDTH_VIEWPORT,
  modalWidthClassName,
} from "#/components/shared/modals/modal-body";
import { ModalCloseButton } from "#/components/shared/modals/modal-close-button";
import { BrandButton } from "#/components/features/settings/brand-button";
import { Typography } from "#/ui/typography";
import { cn } from "#/utils/utils";
import AutomationService from "#/api/automation-service/automation-service.api";
import {
  automationDetailPath,
  hasAutomationInterface,
} from "#/manifests/automation-interface";
import {
  configSchemaToFormFields,
  pluginSpecTemplateId,
  pluginSpecTemplateVersion,
} from "#/utils/plugin-launch-preflight";
import { getApiErrorMessage } from "#/utils/api-error-message";
import { decodePluginsBase64 } from "#/utils/plugin-launch-url";

type ErrorType =
  "no_plugins" | "invalid_format" | "creation_failed" | "install_failed";

interface ParseResult {
  plugins: PluginSpec[];
  message?: string;
  error?: ErrorType;
}

function sanitizeMessage(message: string | null): string | undefined {
  if (!message) return undefined;
  // Strip ALL HTML tags for plain text display
  const stripped = message.replace(/<[^>]*>/g, "").slice(0, 500);
  return stripped || undefined;
}

function parsePluginsFromUrl(searchParams: URLSearchParams): ParseResult {
  // Try base64 encoded plugins parameter first (production format)
  const pluginsParam = searchParams.get("plugins");
  if (pluginsParam) {
    try {
      // UTF-8 decode shared with the builder; plain atob read the bytes as
      // Latin-1 and silently corrupted Unicode parameter values (#16735).
      const parsed = decodePluginsBase64(pluginsParam);

      if (!Array.isArray(parsed)) {
        return { plugins: [], error: "invalid_format" };
      }

      // Validate each plugin has at least a source
      const validPlugins: PluginSpec[] = [];
      for (const item of parsed) {
        if (
          typeof item !== "object" ||
          !item ||
          typeof item.source !== "string"
        ) {
          return { plugins: [], error: "invalid_format" };
        }
        validPlugins.push({
          source: item.source,
          ref: item.ref ?? null,
          repo_path: item.repo_path ?? null,
          parameters: item.parameters ?? null,
        });
      }

      if (validPlugins.length === 0) {
        return { plugins: [], error: "no_plugins" };
      }

      return {
        plugins: validPlugins,
        message: sanitizeMessage(searchParams.get("message")),
      };
    } catch {
      return { plugins: [], error: "invalid_format" };
    }
  }

  // Fallback: simple params format for dev/testing
  const pluginSource = searchParams.get("plugin_source");
  if (pluginSource) {
    const plugin: PluginSpec = {
      source: pluginSource,
      ref: searchParams.get("plugin_ref") ?? null,
      repo_path: searchParams.get("plugin_repo_path") ?? null,
      parameters: null,
    };
    return {
      plugins: [plugin],
      message: sanitizeMessage(searchParams.get("message")),
    };
  }

  // No plugins specified. A message on its own is still a valid launch
  // target: the user gets a confirmation modal and the conversation starts
  // with that message and no plugins loaded.
  const message = sanitizeMessage(searchParams.get("message"));
  if (message) {
    return { plugins: [], message };
  }

  return { plugins: [], error: "no_plugins" };
}

function ErrorDisplay({
  errorType,
  detail,
  onGoHome,
  onTryAgain,
}: {
  errorType: ErrorType;
  detail?: string | null;
  onGoHome: () => void;
  onTryAgain?: () => void;
}) {
  const { t } = useTranslation("openhands");

  const errorMessages: Record<ErrorType, string> = {
    no_plugins: t(I18nKey.LAUNCH$ERROR_NO_PLUGINS),
    invalid_format: t(I18nKey.LAUNCH$ERROR_INVALID_FORMAT),
    creation_failed: t(I18nKey.LAUNCH$ERROR_CREATION_FAILED),
    install_failed: t(I18nKey.LAUNCH$ERROR_INSTALL_UNKNOWN),
  };

  return (
    <div
      className="flex h-full items-center justify-center"
      data-testid="launch-error"
    >
      <div className="max-w-md rounded-lg bg-surface p-6 text-center">
        <h2 className="mb-4 text-xl font-medium text-feedback-error">
          {t(I18nKey.LAUNCH$ERROR_TITLE)}
        </h2>
        <p className="mb-6 text-text-tertiary">{errorMessages[errorType]}</p>
        {detail && (
          <p className="mb-6 break-words text-sm text-text-tertiary">
            {detail}
          </p>
        )}
        <div className="flex justify-center gap-3">
          <button
            type="button"
            onClick={onGoHome}
            className="rounded-md bg-tertiary px-4 py-2 text-sm text-foreground hover:bg-interactive-hover"
            data-testid="go-home-button"
          >
            {t(I18nKey.LAUNCH$GO_HOME)}
          </button>
          {onTryAgain && (
            <button
              type="button"
              onClick={onTryAgain}
              className="rounded-md bg-contrast px-4 py-2 text-sm text-contrast-foreground hover:bg-contrast/90"
              data-testid="try-again-button"
            >
              {t(I18nKey.LAUNCH$TRY_AGAIN)}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

// Confirmation modal for message-only launch links (no plugins). Mirrors the
// layout of PluginLaunchModal minus the plugin list and trust checkbox —
// there is nothing to trust when no extension is loaded.
function MessageLaunchModal({
  message,
  isLoading,
  onStartConversation,
  onClose,
}: {
  message: string;
  isLoading: boolean;
  onStartConversation: (initialMessage: string) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation("openhands");

  return (
    <ModalBackdrop onClose={onClose}>
      <div
        data-testid="message-launch-modal"
        className={cn(
          "relative bg-base-secondary p-6 rounded-xl flex flex-col gap-4 border border-border dialog-content-height",
          modalWidthClassName("md"),
          MODAL_MAX_WIDTH_VIEWPORT,
        )}
      >
        <ModalCloseButton onClose={onClose} testId="close-button" />
        <Typography.H2 className="pr-6">
          {t(I18nKey.LAUNCH$MESSAGE_TITLE)}
        </Typography.H2>
        <p className="text-sm text-contrast whitespace-pre-wrap break-words">
          {message}
        </p>
        <div className="pt-4 border-t border-border-subtle flex w-full justify-end mt-4">
          <BrandButton
            testId="start-conversation-button"
            type="button"
            variant="primary"
            onClick={() => onStartConversation(message)}
            isDisabled={isLoading}
            className="px-4"
          >
            {isLoading
              ? t(I18nKey.LAUNCH$STARTING)
              : t(I18nKey.LAUNCH$START_CONVERSATION)}
          </BrandButton>
        </div>
      </div>
    </ModalBackdrop>
  );
}

export default function LaunchRoute() {
  const { backend } = useActiveBackend();
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();
  const { t } = useTranslation("openhands");
  const createConversation = useCreateConversation();

  const [creationError, setCreationError] = React.useState<string | null>(null);
  const [creationErrorKind, setCreationErrorKind] = React.useState<
    "conversation" | "automation"
  >("conversation");
  const [isInstalling, setIsInstalling] = React.useState(false);
  // Set when the service returned an existing automation (HTTP 200) instead of
  // creating a new one (HTTP 201). The user's config/trigger edits were not
  // applied; we surface this instead of navigating as if the install were fresh.
  const [alreadyInstalledId, setAlreadyInstalledId] = React.useState<
    string | null
  >(null);

  const parseResult = React.useMemo(
    () => parsePluginsFromUrl(searchParams),
    [searchParams],
  );

  // `mode=automation` asks the route to install the plugin as an automation
  // (POST /plugin-spec) instead of starting a conversation. Requires an
  // admitted automation interface manifest, since submit navigates to the
  // automation detail page afterwards.
  const automationMode =
    searchParams.get("mode") === "automation" &&
    hasAutomationInterface() &&
    parseResult.plugins.length === 1;

  // Preflight (OpenHands/automation#630): fetch the manifest's config schema
  // and suggested trigger so the modal renders typed fields and an editable
  // trigger. Any failure means the backend predates the endpoint — the modal
  // silently falls back to the free-text-parameter flow, and the create
  // request still works (the service applies manifest defaults itself).
  const [preflight, setPreflight] = React.useState<
    | {
        name?: string | null;
        description?: string | null;
        resolvedRef?: string | null;
        fields: ReturnType<typeof configSchemaToFormFields>;
        suggestedTrigger?: {
          type: string;
          schedule?: string;
          timezone?: string;
        } | null;
      }
    | null
    | undefined
  >(automationMode ? undefined : null);

  React.useEffect(() => {
    if (!automationMode) return;
    const plugin = parseResult.plugins[0];
    let cancelled = false;
    AutomationService.pluginSpecPreflight({
      source: plugin.source,
      ref: plugin.ref,
      repo_path: plugin.repo_path,
    })
      .then((response) => {
        if (cancelled) return;
        setPreflight({
          name: response.manifest.name ?? null,
          description: response.manifest.description ?? null,
          resolvedRef: response.resolved_ref ?? null,
          fields: configSchemaToFormFields(response),
          suggestedTrigger: response.suggested_trigger ?? null,
        });
      })
      .catch(() => {
        // Endpoint absent or unreachable: fall back to the plain flow.
        if (!cancelled) setPreflight(null);
      });
    return () => {
      cancelled = true;
    };
  }, [automationMode]);

  const handleStartConversation = async (
    plugins: PluginSpec[],
    initialMessage?: string,
  ) => {
    setCreationError(null);
    try {
      const result = await createConversation.mutateAsync({
        plugins,
        query: initialMessage,
        entryPoint: "launch_deeplink",
      });
      navigate(`/conversations/${result.conversation_id}`);
    } catch {
      setCreationErrorKind("conversation");
      setCreationError(t(I18nKey.LAUNCH$ERROR_CREATION_UNKNOWN));
    }
  };

  /**
   * Automation name: prefer the manifest's `name` (e.g. "Daily dad jokes")
   * from the preflight response. Fall back to a repo-derived string
   * (`github:org/recipe` -> `recipe (org)`) when preflight is unavailable
   * (backend predates the endpoint) or the manifest carries no name.
   */
  const automationNameForPlugin = (plugin: PluginSpec): string => {
    if (preflight?.name) return preflight.name;
    const source = plugin.source
      .replace(/^github:/, "")
      .replace(/^https?:\/\/github\.com\//, "")
      .replace(/\.git$/, "");
    const parts = source.split("/");
    const repo = parts[parts.length - 1] || plugin.source;
    const owner = parts.length > 1 ? parts[0] : null;
    return owner ? `${repo} (${owner})` : repo;
  };

  const handleInstallAutomation = async (
    plugins: PluginSpec[],
    trigger?: { type: "cron"; schedule: string; timezone: string } | null,
  ) => {
    const plugin = plugins[0];
    setCreationError(null);
    setIsInstalling(true);
    try {
      const { automation, created } =
        await AutomationService.createPluginSpecAutomation({
          name: automationNameForPlugin(plugin),
          plugin: {
            source: plugin.source,
            ref: plugin.ref ?? undefined,
            repo_path: plugin.repo_path ?? undefined,
          },
          config: (plugin.parameters ?? undefined) as
            Record<string, unknown> | undefined,
          trigger,
          // Dedupe repeated badge clicks: the service returns the existing
          // automation (HTTP 200) when this template id is already installed.
          template: {
            id: pluginSpecTemplateId(plugin),
            version: pluginSpecTemplateVersion(preflight?.resolvedRef, plugin),
          },
          enabled: true,
        });
      if (!created) {
        // The automation already existed — the user's config/trigger edits were
        // not applied. Surface this instead of navigating as if fresh.
        setAlreadyInstalledId(automation.id);
        return;
      }
      navigate(automationDetailPath(automation.id));
    } catch (error) {
      setCreationErrorKind("automation");
      setCreationError(
        getApiErrorMessage(error, t(I18nKey.LAUNCH$ERROR_INSTALL_UNKNOWN)),
      );
    } finally {
      setIsInstalling(false);
    }
  };

  const handleGoHome = () => {
    navigate("/conversations");
  };

  const handleTryAgain = () => {
    setCreationError(null);
    window.location.reload();
  };

  // Show error if parsing failed
  if (parseResult.error) {
    return (
      <ErrorDisplay errorType={parseResult.error} onGoHome={handleGoHome} />
    );
  }

  // Show error if conversation creation or automation install failed
  if (creationError) {
    return (
      <ErrorDisplay
        errorType={
          creationErrorKind === "automation"
            ? "install_failed"
            : "creation_failed"
        }
        detail={creationError}
        onGoHome={handleGoHome}
        onTryAgain={handleTryAgain}
      />
    );
  }

  // The automation was already installed — the user's edits were not applied.
  if (alreadyInstalledId) {
    return (
      <div
        className="flex h-full items-center justify-center"
        data-testid="launch-already-installed"
      >
        <div className="max-w-md rounded-lg bg-surface p-6 text-center">
          <h2 className="mb-4 text-xl font-medium text-contrast">
            {t(I18nKey.LAUNCH$ALREADY_INSTALLED_TITLE)}
          </h2>
          <p className="mb-6 text-text-tertiary">
            {t(I18nKey.LAUNCH$ALREADY_INSTALLED_BODY)}
          </p>
          <div className="flex justify-center gap-3">
            <button
              type="button"
              onClick={() => navigate(automationDetailPath(alreadyInstalledId))}
              className="rounded-md bg-contrast px-4 py-2 text-sm text-contrast-foreground hover:bg-contrast/90"
              data-testid="open-to-edit-button"
            >
              {t(I18nKey.LAUNCH$OPEN_TO_EDIT)}
            </button>
            <button
              type="button"
              onClick={handleGoHome}
              className="rounded-md bg-tertiary px-4 py-2 text-sm text-foreground hover:bg-interactive-hover"
              data-testid="go-home-button"
            >
              {t(I18nKey.LAUNCH$GO_HOME)}
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="h-full" data-testid="launch-route">
      {parseResult.plugins.length > 0 ? (
        <PluginLaunchModal
          plugins={parseResult.plugins}
          parametersSupported={backend.kind !== "local"}
          message={parseResult.message}
          isLoading={createConversation.isPending || isInstalling}
          mode={automationMode ? "automation" : "conversation"}
          preflight={automationMode ? (preflight ?? null) : null}
          isPreflightLoading={automationMode && preflight === undefined}
          onStartConversation={handleStartConversation}
          onInstallAutomation={
            automationMode ? handleInstallAutomation : undefined
          }
          onClose={handleGoHome}
        />
      ) : (
        <MessageLaunchModal
          message={parseResult.message ?? ""}
          isLoading={createConversation.isPending}
          onStartConversation={(initialMessage) =>
            handleStartConversation([], initialMessage)
          }
          onClose={handleGoHome}
        />
      )}
    </div>
  );
}
