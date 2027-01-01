import { useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router";
import { useQueryClient } from "@tanstack/react-query";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
import { I18nKey } from "#/i18n/declaration";
import { getApiErrorBody, getApiErrorMessage } from "#/utils/api-error-message";
import { useTracking } from "#/hooks/use-tracking";
import { notifySuperAdminSetupStep } from "#/components/features/setup-guide/super-admin-setup-step-event";
import { useSetupCapabilities } from "#/hooks/query/use-manifest-capabilities";
import { useSetupPrerequisites } from "#/hooks/query/use-manifest-prerequisites";
import { useCustomWebhookSources } from "#/hooks/query/use-custom-webhook-sources";
import { useNativeGitIntegrations } from "#/hooks/query/use-native-git-integrations";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import { useSetupPreflight } from "#/hooks/use-manifest-preflight";
import { useSetupAction } from "#/manifests/manifest-actions";
import { findAutomationCommand } from "#/utils/automation-catalog";
import {
  supportedActionKinds,
  supportedTriggerKinds,
} from "#/manifests/manifest-capabilities";
import {
  buildCreatePayload,
  deriveErrorMap,
  missingCreateEndpoints,
  supportsAgentProfile,
} from "#/manifests/automation-setup";
import {
  actionKinds,
  collectFields,
  fieldText,
  getInitialFormValues,
  initialActionKind,
  initialTriggerKind,
  resolveFieldOverrides,
  triggerKinds,
  validateFormValues,
  type SetupFieldError,
  type SetupFieldErrors,
} from "#/manifests/manifest-local-validation";
import {
  mapServiceErrors,
  normalizeServiceErrors,
  type MappedManifestErrors,
} from "#/manifests/manifest-error-map";
import { automationDetailPath } from "#/manifests/automation-interface";
import { automationCloneProviders } from "#/utils/automation-repo-sources";
import AutomationService, {
  type CustomWebhookCreateResponse,
} from "#/api/automation-service/automation-service.api";
import {
  customWebhookDefaults,
  type CustomWebhookSettings,
} from "#/components/features/automations/setup/custom-webhook-fields";
import {
  AUTOMATION_WEBHOOK_QUERY_KEYS,
  SETUP_QUERY_KEYS,
} from "#/hooks/query/query-keys";
import { getErrorStatus } from "#/hooks/query/use-settings";
import type { GitRepository } from "#/types/git";
import type {
  SetupEntry,
  SetupFormFields,
  SetupFormValue,
  SetupFormValues,
  SetupMode,
  SetupRequestBody,
} from "#/manifests/types";

/** How long a field rests after a blur before the draft is sent for checking. */
const PREFLIGHT_DEBOUNCE_MS = 400;

const NO_SERVICE_ERRORS: MappedManifestErrors = {
  fieldErrors: {},
  formErrors: [],
};

function hasAnyError(errors: MappedManifestErrors): boolean {
  return (
    errors.formErrors.length > 0 || Object.keys(errors.fieldErrors).length > 0
  );
}

/** Where a completed setup lands: the new automation, or the conversation. */
function getDestination(response: Record<string, unknown>): string | null {
  if (typeof response.conversation_id === "string") {
    return `/conversations/${response.conversation_id}`;
  }
  if (typeof response.id === "string") return automationDetailPath(response.id);
  return null;
}

type Translate = (key: I18nKey, options?: Record<string, unknown>) => string;

function formatFieldError(error: SetupFieldError, t: Translate): string {
  switch (error.code) {
    case "required":
      return t(I18nKey.SETUP$VALIDATION_REQUIRED);
    case "minLength":
      return t(I18nKey.SETUP$VALIDATION_MIN_LENGTH, { length: error.length });
    case "maxLength":
      return t(I18nKey.SETUP$VALIDATION_MAX_LENGTH, { length: error.length });
    case "min":
      return `Must be at least ${error.value}.`;
    case "max":
      return `Must be at most ${error.value}.`;
    case "invalidOption":
      return t(I18nKey.SETUP$VALIDATION_INVALID_OPTION);
    case "unsafeExpressionLiteral":
      return t(I18nKey.SETUP$VALIDATION_UNSAFE_VALUE);
    default: {
      // A code added to `SetupFieldError` without a message here is a compile
      // error rather than a field that silently reads "this field is required".
      const exhaustive: never = error;
      return exhaustive;
    }
  }
}

export interface UseTemplateSetupOptions {
  /** Called when a finished setup has nowhere to navigate to. */
  onDone: () => void;
}

/**
 * Everything a template's setup does, apart from how it looks: capability
 * discovery, prerequisites, the trigger and action variants, the answers, the
 * local check, the debounced preflight, and creating what the entry's mode
 * selects. The template setup page renders it.
 *
 * The host runs the stages and owns everything the same for every entry; the
 * manifest supplies only what varies.
 */
export function useTemplateSetup(
  entry: SetupEntry,
  { onDone }: UseTemplateSetupOptions,
) {
  const { t } = useTranslation("openhands");
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { backend, orgId } = useActiveBackend();

  const capabilities = useSetupCapabilities(entry);
  const runPreflight = useSetupPreflight(entry);
  const { getNativeIntegration, deploymentMode } = useNativeGitIntegrations();
  const {
    trackAutomationSetupOpened,
    trackAutomationSetupBlocked,
    trackAutomationSetupValidated,
    trackAutomationSetupCreated,
    trackAutomationSetupFailed,
  } = useTracking();

  const allTriggerOptions = useMemo(() => triggerKinds(entry.setup), [entry]);
  const triggerOptions = useMemo(() => {
    if (allTriggerOptions.length === 0) return [];
    return capabilities.capabilities
      ? supportedTriggerKinds(entry, capabilities.capabilities)
      : allTriggerOptions;
  }, [allTriggerOptions, capabilities.capabilities, entry]);
  const allActionOptions = useMemo(() => actionKinds(entry.setup), [entry]);
  const [selectedTrigger, setSelectedTrigger] = useState<string | null>(() =>
    initialTriggerKind(entry.setup),
  );
  const [selectedAction, setSelectedAction] = useState<string | null>(() =>
    initialActionKind(entry.setup),
  );
  const [values, setValues] = useState<SetupFormValues>(() =>
    getInitialFormValues(
      entry.setup,
      initialTriggerKind(entry.setup),
      initialActionKind(entry.setup),
    ),
  );
  // The answers can name the secret a repository provider's token is read
  // from, so connection status follows them.
  const prerequisites = useSetupPrerequisites(entry, values);
  const [repositories, setRepositories] = useState<
    Record<string, GitRepository | null>
  >({});
  const [localErrors, setLocalErrors] = useState<SetupFieldErrors>({});
  const [serviceErrors, setServiceErrors] =
    useState<MappedManifestErrors>(NO_SERVICE_ERRORS);
  const [isSubmitting, setIsSubmitting] = useState(false);
  // A blocked explicit Create requests focus once; background blur validation
  // must not move focus away from the field the user is editing.
  const [fieldFocusRequest, setFieldFocusRequest] = useState<string[]>([]);

  // Blur-triggered preflight reads the values as they are when the field is
  // left, which can be the same tick as the change that caused it.
  const valuesRef = useRef(values);
  const blurTimerRef = useRef<number | null>(null);
  useEffect(
    () => () => {
      if (blurTimerRef.current) window.clearTimeout(blurTimerRef.current);
    },
    [],
  );

  const actionOptions = useMemo(() => {
    if (allActionOptions.length === 0) return [];
    const supported = capabilities.capabilities
      ? supportedActionKinds(entry, capabilities.capabilities)
      : allActionOptions;
    return supported.filter(
      (kind) => missingCreateEndpoints(entry, kind).length === 0,
    );
  }, [allActionOptions, capabilities.capabilities, entry]);

  const fields = useMemo(
    () => collectFields(entry.setup, selectedTrigger, selectedAction),
    [entry, selectedTrigger, selectedAction],
  );
  const agentProfilesAvailable = useAgentProfileAvailability();
  const canSelectAgentProfile =
    agentProfilesAvailable &&
    capabilities.capabilities?.features.includes("agentProfiles") === true &&
    supportsAgentProfile(entry, selectedAction);
  const effectiveValues = useMemo(
    () =>
      canSelectAgentProfile ? values : { ...values, agent_profile_id: "" },
    [canSelectAgentProfile, values],
  );
  const effectiveValuesRef = useRef(effectiveValues);
  effectiveValuesRef.current = effectiveValues;
  useEffect(() => {
    if (blurTimerRef.current) window.clearTimeout(blurTimerRef.current);
  }, [canSelectAgentProfile]);

  // A field naming the secret a script reads a provider's token from is read
  // only while that provider is not connected under Settings > Integrations;
  // once it is, the script uses that account's token. On an OpenHands
  // Enterprise instance (`self_hosted`) such a field therefore has nothing to
  // ask while the provider is connected and is not shown. It keeps its
  // default, so the config still names a secret. OpenHands Cloud and local
  // backends show it as declared. Which field reads which token comes from the
  // connection list, so no field name is assumed here.
  const connectedTokenSecretFields = new Set(
    deploymentMode === "self_hosted"
      ? prerequisites.integrations.flatMap(({ id, tokenSecretField }) =>
          tokenSecretField && getNativeIntegration(id)?.isConnected === true
            ? [tokenSecretField]
            : [],
        )
      : [],
  );
  const visibleFields: SetupFormFields = Object.fromEntries(
    Object.entries(fields).filter(([name, field]) => {
      if (effectiveValues.agent_profile_id && field.type === "llm-profile")
        return false;
      return !connectedTokenSecretFields.has(name);
    }),
  );
  const runAction = useSetupAction(visibleFields);
  const hasLlmProfileField = useMemo(
    () => Object.values(fields).some((field) => field.type === "llm-profile"),
    [fields],
  );
  const { data: profilesData, isLoading: isLoadingProfiles } = useLlmProfiles({
    enabled: hasLlmProfileField,
  });
  const llmProfileOptions = useMemo(
    () =>
      (profilesData?.profiles ?? []).map((profile) => ({
        value: profile.name,
        label: profile.name,
      })),
    [profilesData?.profiles],
  );
  // An event trigger reads one provider's payloads: the repositories' provider,
  // which is also the source a trigger without a source field is sent with.
  const eventProvider = Object.values(fields).find(
    (field) => field.type === "repo-picker",
  )?.provider;
  const hasEventSourceChoice =
    selectedTrigger === "event" &&
    Object.values(fields).some((field) => field.type === "event-source");
  const webhookSources = useCustomWebhookSources({
    enabled: hasEventSourceChoice && !!capabilities.capabilities,
  });
  // How a source this template's events need is registered, seeded with
  // what its runner reads, and the registration once it is made.
  const [webhookSettings, setWebhookSettings] = useState<CustomWebhookSettings>(
    () => customWebhookDefaults(eventProvider),
  );
  const [webhookRegistration, setWebhookRegistration] =
    useState<CustomWebhookCreateResponse | null>(null);
  const [webhookRegistrationError, setWebhookRegistrationError] = useState<
    string | null
  >(null);
  const [isRegisteringWebhook, setIsRegisteringWebhook] = useState(false);
  const setWebhookSetting = (
    field: keyof CustomWebhookSettings,
    value: string,
  ) => setWebhookSettings((current) => ({ ...current, [field]: value }));
  /** Registers the chosen source; `fallbackName` labels it when no name was given. */
  const registerEventSource = async (fallbackName?: string) => {
    const source = fieldText(valuesRef.current.source).trim();
    if (!source || isRegisteringWebhook) return;
    setIsRegisteringWebhook(true);
    setWebhookRegistrationError(null);
    try {
      const registration = await AutomationService.createCustomWebhook({
        name: webhookSettings.name.trim() || fallbackName || source,
        source,
        event_key_expr: webhookSettings.eventKeyExpr.trim(),
        signature_header: webhookSettings.signatureHeader.trim(),
        signature_scheme: webhookSettings.signatureScheme,
        ...(webhookSettings.webhookSecret.trim()
          ? { webhook_secret: webhookSettings.webhookSecret.trim() }
          : {}),
      });
      setWebhookRegistration(registration);
    } catch (error) {
      setWebhookRegistrationError(
        getErrorStatus(error) === 409
          ? t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_ALREADY_EXISTS, {
              source,
            })
          : getApiErrorMessage(
              error,
              t(I18nKey.AUTOMATIONS$EVENTS$CREATE_ERROR),
            ),
      );
    } finally {
      setIsRegisteringWebhook(false);
      // The source list and the deployment's reported sources both change.
      void queryClient.invalidateQueries({
        queryKey: AUTOMATION_WEBHOOK_QUERY_KEYS.forScope(
          backend.id,
          orgId,
          backend.connectionRevision ?? 0,
        ),
      });
      void queryClient.invalidateQueries({
        queryKey: SETUP_QUERY_KEYS.capabilities(),
      });
    }
  };
  const overrides = useMemo(() => {
    const base = resolveFieldOverrides(
      entry.setup,
      capabilities.capabilities,
      selectedTrigger,
      selectedAction,
    );
    return Object.entries(fields).reduce((next, [fieldName, field]) => {
      if (
        field.type === "llm-profile" &&
        hasLlmProfileField &&
        !isLoadingProfiles
      ) {
        return { ...next, [fieldName]: { options: llmProfileOptions } };
      }
      return next;
    }, base);
  }, [
    entry.setup,
    capabilities.capabilities,
    selectedTrigger,
    selectedAction,
    hasLlmProfileField,
    isLoadingProfiles,
    fields,
    llmProfileOptions,
  ]);
  // A repository only reaches `repos` when the deployment's runs can clone
  // from its provider; otherwise the entry's prompt clones it.
  const repoProviders = capabilities.capabilities?.repoProviders;
  const cloneProviders = useMemo(
    () => automationCloneProviders(repoProviders),
    [repoProviders],
  );
  const payload = useMemo(
    () =>
      buildCreatePayload(
        entry,
        effectiveValues,
        undefined,
        selectedTrigger,
        selectedAction,
        cloneProviders,
      ),
    [entry, effectiveValues, selectedTrigger, selectedAction, cloneProviders],
  );
  const errorMap = useMemo(
    () => deriveErrorMap(entry, selectedTrigger, selectedAction),
    [entry, selectedTrigger, selectedAction],
  );

  const emittedOpenRef = useRef(false);
  useEffect(() => {
    if (emittedOpenRef.current) return;
    emittedOpenRef.current = true;
    trackAutomationSetupOpened({
      automationId: entry.id,
      entryPoint: "setup_page",
    });
  }, [entry.id, trackAutomationSetupOpened]);

  const isLoading = capabilities.isLoading || prerequisites.isLoading;

  const emittedBlockedRef = useRef(false);
  useEffect(() => {
    if (isLoading || emittedBlockedRef.current) return;
    if (!prerequisites.isBlocked) return;
    emittedBlockedRef.current = true;
    trackAutomationSetupBlocked({
      automationId: entry.id,
      stage: "prerequisites",
      reason:
        prerequisites.blockingIntegrations.map(({ id }) => id).join(",") ||
        "integration_missing",
      errorCode: "prerequisites_blocked",
    });
  }, [
    entry.id,
    isLoading,
    prerequisites.isBlocked,
    prerequisites.blockingIntegrations,
    trackAutomationSetupBlocked,
  ]);

  // An entry the published interface cannot create is refused here rather than
  // at the moment of creating: a bundle needs two endpoints a manifest from
  // before bundles does not declare, and no answer the user gives supplies
  // them. Named alongside the deployment's own unmet requirements, because
  // "which one" is the only thing that makes either diagnosable.
  const missingEndpoints = useMemo(
    () => missingCreateEndpoints(entry, selectedAction),
    [entry, selectedAction],
  );
  const isUnsupported =
    capabilities.supported === false || missingEndpoints.length > 0;
  const unmet = [...capabilities.unmet, ...missingEndpoints];

  const emittedUnsupportedRef = useRef(false);
  useEffect(() => {
    if (isLoading || emittedUnsupportedRef.current) return;
    if (
      selectedAction &&
      !actionOptions.includes(
        selectedAction as (typeof actionOptions)[number],
      ) &&
      actionOptions.length > 0
    )
      return;
    if (!isUnsupported) return;
    emittedUnsupportedRef.current = true;
    trackAutomationSetupBlocked({
      automationId: entry.id,
      stage: "prerequisites",
      reason: unmet.join(",") || "unsupported",
      errorCode: "unsupported",
    });
  }, [
    entry.id,
    isLoading,
    selectedAction,
    actionOptions,
    isUnsupported,
    unmet,
    trackAutomationSetupBlocked,
  ]);

  const setTriggerValue = (kind: string) => {
    setSelectedTrigger(kind);
    const defaults = getInitialFormValues(entry.setup, kind, selectedAction);
    valuesRef.current = { ...defaults, ...valuesRef.current };
    setValues(valuesRef.current);
    setLocalErrors({});
    setServiceErrors(NO_SERVICE_ERRORS);
  };

  const setActionValue = (kind: string) => {
    setSelectedAction(kind);
    const defaults = getInitialFormValues(entry.setup, selectedTrigger, kind);
    valuesRef.current = {
      ...defaults,
      ...valuesRef.current,
      ...(supportsAgentProfile(entry, kind) ? {} : { agent_profile_id: "" }),
    };
    setValues(valuesRef.current);
    setLocalErrors({});
    setServiceErrors(NO_SERVICE_ERRORS);
  };

  useEffect(() => {
    if (allTriggerOptions.length === 0 || capabilities.isLoading) return;
    if (selectedTrigger && triggerOptions.includes(selectedTrigger)) return;
    if (triggerOptions.length > 0) setTriggerValue(triggerOptions[0]);
  }, [
    triggerOptions,
    allTriggerOptions.length,
    capabilities.isLoading,
    selectedTrigger,
  ]);

  useEffect(() => {
    if (allActionOptions.length === 0 || capabilities.isLoading) return;
    if (
      selectedAction &&
      actionOptions.includes(selectedAction as (typeof actionOptions)[number])
    ) {
      return;
    }
    if (actionOptions.length > 0) setActionValue(actionOptions[0]);
  }, [
    actionOptions,
    allActionOptions.length,
    capabilities.isLoading,
    selectedAction,
  ]);

  const setFieldValue = (name: string, value: SetupFormValue) => {
    valuesRef.current = { ...valuesRef.current, [name]: value };
    setValues(valuesRef.current);
    setLocalErrors(({ [name]: _removed, ...rest }) => rest);
    setServiceErrors((current) => {
      if (!(name in current.fieldErrors)) return current;
      const { [name]: _cleared, ...fieldErrors } = current.fieldErrors;
      return { ...current, fieldErrors };
    });
  };

  const setRepository = (name: string, repository: GitRepository | null) =>
    setRepositories((current) => ({ ...current, [name]: repository }));

  const handleFieldBlur = () => {
    if (blurTimerRef.current) window.clearTimeout(blurTimerRef.current);
    blurTimerRef.current = window.setTimeout(() => {
      void runPreflight(
        effectiveValuesRef.current,
        selectedTrigger,
        selectedAction,
        cloneProviders,
      ).then((result) => {
        if (result) setServiceErrors(result);
      });
    }, PREFLIGHT_DEBOUNCE_MS);
  };

  const submitAction = async (
    actionPayload: SetupRequestBody | null,
    setupMode: SetupMode,
    submittedValues: SetupFormValues,
  ) => {
    setIsSubmitting(true);
    try {
      const { response } = await runAction(
        entry,
        submittedValues,
        actionPayload,
        selectedTrigger,
        selectedAction,
      );
      trackAutomationSetupCreated({
        automationId: entry.id,
        setupMode,
      });
      // An assisted setup only starts the conversation that creates it.
      if (setupMode === "direct") notifySuperAdminSetupStep("first-automation");
      const destination = getDestination(response);
      if (destination) navigate(destination, { replace: true });
      else onDone();
    } catch (error) {
      trackAutomationSetupFailed({
        automationId: entry.id,
        setupMode,
      });
      const mapped = mapServiceErrors(
        normalizeServiceErrors(getApiErrorBody(error), actionPayload),
        errorMap,
      );
      Object.entries(mapped.fieldErrors).forEach(([field]) => {
        trackAutomationSetupBlocked({
          automationId: entry.id,
          stage: "submit",
          reason: "service_validation",
          field,
          errorCode: "service_error",
        });
      });
      if (mapped.formErrors.length > 0 || !hasAnyError(mapped)) {
        trackAutomationSetupBlocked({
          automationId: entry.id,
          stage: "submit",
          reason: "service_validation",
          errorCode: "service_error",
        });
      }
      setFieldFocusRequest(Object.keys(mapped.fieldErrors));
      setServiceErrors(
        hasAnyError(mapped)
          ? mapped
          : {
              fieldErrors: {},
              formErrors: [t(I18nKey.SETUP$SUBMIT_FAILED)],
            },
      );
    } finally {
      setIsSubmitting(false);
    }
  };

  /**
   * Check the answers locally, then with the service, then create. There is no
   * separate review screen: the page already shows every answer, and a
   * rejection lands on the field it is about.
   */
  const create = async () => {
    if (blurTimerRef.current) window.clearTimeout(blurTimerRef.current);
    const submittedValues = effectiveValues;
    const submittedPayload = payload;
    const failures = validateFormValues(
      entry.setup,
      submittedValues,
      overrides,
      selectedTrigger,
      selectedAction,
    );
    if (Object.keys(failures).length > 0) {
      setLocalErrors(failures);
      setFieldFocusRequest(Object.keys(failures));
      Object.entries(failures).forEach(([field, error]) => {
        trackAutomationSetupBlocked({
          automationId: entry.id,
          stage: "form",
          reason: "local_validation",
          field,
          errorCode: error.code,
        });
      });
      return;
    }
    setLocalErrors({});

    setIsSubmitting(true);
    const result = await runPreflight(
      submittedValues,
      selectedTrigger,
      selectedAction,
      cloneProviders,
    );
    // A policy response can change the execution inputs while preflight runs.
    if (effectiveValuesRef.current !== submittedValues) {
      setIsSubmitting(false);
      return;
    }
    if (result && hasAnyError(result)) {
      setIsSubmitting(false);
      setServiceErrors(result);
      setFieldFocusRequest(Object.keys(result.fieldErrors));
      Object.entries(result.fieldErrors).forEach(([field]) => {
        trackAutomationSetupBlocked({
          automationId: entry.id,
          stage: "preflight",
          reason: "service_validation",
          field,
          errorCode: "service_error",
        });
      });
      result.formErrors.forEach(() => {
        trackAutomationSetupBlocked({
          automationId: entry.id,
          stage: "preflight",
          reason: "service_validation",
          errorCode: "service_error",
        });
      });
      return;
    }

    setServiceErrors(NO_SERVICE_ERRORS);
    trackAutomationSetupValidated({ automationId: entry.id });
    await submitAction(submittedPayload, entry.setup.mode, submittedValues);
  };

  // A direct entry whose deployment cannot run the direct path degrades to the
  // assisted outcome: the skill command and the entry's fallback message seed
  // a conversation that finishes setup instead.
  const fallBackToConversation = () =>
    submitAction(null, "assisted", effectiveValues);
  const canFallBackToConversation =
    entry.setup.mode === "direct" &&
    (findAutomationCommand(entry) !== null ||
      entry.setup.message !== undefined);

  const resolveFieldError = (name: string): string | undefined => {
    const local = localErrors[name];
    return local ? formatFieldError(local, t) : serviceErrors.fieldErrors[name];
  };

  const isLoadingLlmProfileOptions = hasLlmProfileField && isLoadingProfiles;

  // Whether the answers would pass the local check, asked quietly so the page
  // can say what is left without marking fields before the user tries.
  // The source the trigger is created with, whether picked or derived. A
  // deployment that does not report it delivers none of its events, so the
  // trigger could never start a run.
  const eventTriggerSource =
    selectedTrigger === "event" &&
    payload?.trigger &&
    typeof payload.trigger === "object" &&
    !Array.isArray(payload.trigger) &&
    typeof payload.trigger.source === "string"
      ? payload.trigger.source
      : "";
  const unreceivedEventSource =
    eventTriggerSource &&
    capabilities.capabilities &&
    !capabilities.capabilities.eventSources.includes(eventTriggerSource)
      ? eventTriggerSource
      : null;
  const isFormComplete = useMemo(
    () =>
      Object.keys(
        validateFormValues(
          entry.setup,
          effectiveValues,
          overrides,
          selectedTrigger,
          selectedAction,
        ),
      ).length === 0,
    [entry, effectiveValues, overrides, selectedTrigger, selectedAction],
  );

  return {
    isLoading,
    isUnsupported,
    unmet,
    prerequisites,
    triggerOptions,
    selectedTrigger,
    setTrigger: setTriggerValue,
    allActionOptions,
    actionOptions,
    selectedAction,
    setAction: setActionValue,
    canSelectAgentProfile,
    values,
    effectiveValues,
    payload,
    eventProvider,
    reportedEventSources: capabilities.capabilities?.eventSources ?? null,
    // Undefined while unknown, null when the list was only partial.
    webhookSources: webhookSources.data ?? undefined,
    webhookSettings,
    setWebhookSetting,
    webhookRegistration,
    webhookRegistrationError,
    isRegisteringWebhook,
    registerEventSource,
    unreceivedEventSource,
    visibleFields,
    overrides,
    repositories,
    setRepository,
    setFieldValue,
    handleFieldBlur,
    resolveFieldError,
    fieldFocusRequest,
    formErrors: serviceErrors.formErrors,
    isSubmitting,
    isLoadingLlmProfileOptions,
    isFormComplete,
    create,
    canFallBackToConversation,
    fallBackToConversation,
  };
}

export type TemplateSetupState = ReturnType<typeof useTemplateSetup>;
