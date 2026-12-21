import React from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Eye, EyeOff, Puzzle } from "lucide-react";
import { useTranslation } from "react-i18next";
import {
  INTEGRATION_CATALOG,
  type IntegrationCatalogEntry as MarketplaceEntry,
} from "@openhands/extensions/integrations";
import type {
  MCPConfig,
  MCPServer,
  ModelRouterStatus,
} from "@openhands/typescript-client";
import {
  addConversationMcpServers,
  addConversationSecretRefs,
  selectConversationMcpServers,
  updateConversationSecrets,
} from "#/api/conversation-configuration-service";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsInput } from "#/components/features/settings/settings-input";
import { MCPServerForm } from "#/components/features/settings/mcp-settings/mcp-server-form";
import { MarketplaceSection } from "#/components/features/mcp-page/marketplace-section";
import { InstallServerModal } from "#/components/features/mcp-page/install-server-modal";
import { McpLogoBadge } from "#/components/features/mcp-logo-badge";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import {
  ModalBody,
  MODAL_MAX_WIDTH_VIEWPORT,
} from "#/components/shared/modals/modal-body";
import { ModalCloseButton } from "#/components/shared/modals/modal-close-button";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useSettings } from "#/hooks/query/use-settings";
import { useAgentSettingsSchema } from "#/hooks/query/use-agent-settings-schema";
import {
  useDefaultModel,
  useDefaultModelReady,
} from "#/hooks/query/use-free-models";
import McpService from "#/api/mcp-service/mcp-service.api";
import { I18nKey } from "#/i18n/declaration";
import type { MCPServerConfig } from "#/types/mcp-server";
import {
  toCanonicalMcpServer,
  allocateMcpSettingsKey,
} from "#/utils/mcp-config";
import { formControlSettingsFieldClassName } from "#/utils/form-control-classes";
import { getInstalledServerTitle } from "#/utils/mcp-installed-server-display";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import {
  findCatalogEntryForServer,
  getMcpMarketplaceCatalog,
} from "#/utils/mcp-marketplace-utils";
import { retrieveAxiosErrorMessage } from "#/utils/retrieve-axios-error-message";
import { cn } from "#/utils/utils";
import {
  deriveProfileNameFromModel,
  isProfileNameValid,
} from "#/utils/derive-profile-name";
import type { SaveProfileRequest } from "#/api/profiles-service/profiles-service.api";
import { LlmSettingsScreen } from "#/routes/llm-settings";
import { LLM_PROVIDER_CONNECTION_KEY } from "#/constants/llm-provider-connection";
import {
  LLM_AUTH_TYPE_API_KEY,
  LLM_AUTH_TYPE_KEY,
  LLM_SUBSCRIPTION_VENDOR_KEY,
  OPENAI_SUBSCRIPTION_VENDOR,
} from "#/constants/llm-subscription";
import { DEFAULT_SETTINGS } from "#/services/settings";
import type { SdkSectionSaveControl } from "#/components/features/settings/sdk-settings/sdk-section-page";
import { LlmSettingsInputsSkeleton } from "#/components/features/settings/llm-settings/llm-settings-inputs-skeleton";
import { buildProfileLlmConfig } from "#/components/features/settings/llm-profiles/llm-profile-form";
import { ProfileNameInput } from "#/components/features/settings/llm-profiles/profile-name-input";
import {
  buildSdkSettingsPayload,
  getAgentSettingValue,
  type SettingsFormValues,
} from "#/utils/sdk-settings-schema";
import { useSearchSecrets } from "#/hooks/query/use-get-secrets";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useAgentProfileLaunchOptions } from "#/hooks/query/use-agent-profile-launch-options";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import { useUserConversation } from "#/hooks/query/use-user-conversation";

import type { CustomSecretWithoutValue } from "#/api/secrets-service.types";
import type { ConversationRuntimeContext } from "#/api/conversation-file-upload.api";
import { CONVERSATION_CONFIGURATION_QUERY_KEYS } from "#/hooks/query/query-keys";
import { getStoredConversationMetadata } from "#/api/conversation-metadata-store";
import {
  isSecretNameValid,
  SECRET_NAME_PATTERN_SOURCE,
} from "#/utils/secret-name-validation";

export type ConversationConfigurationSection = "secrets" | "mcp" | "models";

interface ConversationConfigurationModalProps {
  conversationId: string;
  section: ConversationConfigurationSection;
  onClose: () => void;
}

type AppliedChange = {
  type: "success" | "error";
  name?: string;
  message?: string;
};

type ModelRouterRoute = NonNullable<ModelRouterStatus["routes"]>[number];

type ModelRouteState = {
  names: Set<string>;
  models: Set<string>;
};

type LlmProfileRouteCandidate = {
  name: string;
  model?: string | null;
};

type DisplayLlmProfile = LlmProfileRouteCandidate & {
  isConversationOnly: boolean;
};

function createEmptyModelRouteState(): ModelRouteState {
  return { names: new Set(), models: new Set() };
}

function normalizeRouteValue(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function modelIdentity(value: unknown): string | null {
  return normalizeRouteValue(value)?.toLowerCase() ?? null;
}

function copyModelRouteState(state: ModelRouteState): ModelRouteState {
  return { names: new Set(state.names), models: new Set(state.models) };
}

function addModelRouteStateEntry(
  state: ModelRouteState,
  route: { name?: unknown; model?: unknown },
) {
  const name = normalizeRouteValue(route.name);
  if (name) state.names.add(name);
  const model = modelIdentity(route.model);
  if (model) state.models.add(model);
}

function mergeModelRouteState(
  state: ModelRouteState,
  routes: ModelRouterRoute[] = [],
  extraRoutes: Array<{ name?: unknown; model?: unknown }> = [],
): ModelRouteState {
  const next = copyModelRouteState(state);
  for (const route of routes) addModelRouteStateEntry(next, route);
  for (const route of extraRoutes) addModelRouteStateEntry(next, route);
  return next;
}

function isProfileAlreadyAdded(
  modelRoutes: ModelRouteState,
  profile: DisplayLlmProfile | LlmProfileRouteCandidate,
) {
  if ("isConversationOnly" in profile && profile.isConversationOnly) {
    return true;
  }
  const model = modelIdentity(profile.model);
  return (
    modelRoutes.names.has(profile.name) ||
    Boolean(model && modelRoutes.models.has(model))
  );
}

function ScopePill({ organization }: { organization: boolean }) {
  const { t } = useTranslation("openhands");
  return (
    <span className="shrink-0 rounded-full border border-border px-2 py-0.5 text-xs text-tertiary-light">
      {t(
        organization
          ? I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE_ORGANIZATION
          : I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE_PERSONAL,
      )}
    </span>
  );
}

function SavedSecretsSection({
  onAttach,
  pending,
  attached,
  allSavedSecretsAttached,
}: {
  onAttach: (secrets: CustomSecretWithoutValue[]) => void;
  pending: boolean;
  attached: Set<string>;
  allSavedSecretsAttached: boolean;
}) {
  const { t } = useTranslation("openhands");
  const { data: secrets, isLoading, isError, refetch } = useSearchSecrets();
  const [selected, setSelected] = React.useState(() => new Set<string>());

  const displayedSecrets = React.useMemo(() => {
    const byName = new Map(
      (secrets ?? []).map((secret) => [secret.name, secret]),
    );
    for (const name of attached) {
      if (!byName.has(name)) byName.set(name, { name });
    }
    return [...byName.values()];
  }, [attached, secrets]);

  const isAttached = (name: string) =>
    allSavedSecretsAttached || attached.has(name);
  const pendingSecrets = displayedSecrets.filter(
    (secret) => selected.has(secret.name) && !isAttached(secret.name),
  );

  const toggle = (name: string, checked: boolean) => {
    setSelected((current) => {
      const next = new Set(current);
      if (checked) next.add(name);
      else next.delete(name);
      return next;
    });
  };

  return (
    <section
      data-testid="conversation-saved-secrets-section"
      className="w-full space-y-3"
    >
      <h3 className="text-sm font-semibold text-contrast">
        {t(I18nKey.SETTINGS$NAV_SECRETS)}
      </h3>
      {isLoading ? (
        <p className="text-sm text-muted">{t(I18nKey.HOME$LOADING)}</p>
      ) : isError ? (
        <BrandButton
          variant="secondary"
          type="button"
          onClick={() => void refetch()}
        >
          {t(I18nKey.MCP$HEALTH_RETRY)}
        </BrandButton>
      ) : displayedSecrets.length === 0 ? (
        <p className="text-sm text-muted">{t(I18nKey.SECRETS$EMPTY)}</p>
      ) : (
        <>
          <ul className="max-h-96 space-y-2 overflow-y-auto">
            {displayedSecrets.map((secret) => {
              const secretAttached = isAttached(secret.name);
              return (
                <li
                  key={secret.name}
                  data-testid={`conversation-secret-${secret.name}`}
                >
                  <label className="flex items-center gap-3 rounded-lg border border-border p-2">
                    <input
                      type="checkbox"
                      className="size-4 shrink-0 accent-primary"
                      checked={secretAttached || selected.has(secret.name)}
                      disabled={pending || secretAttached}
                      onChange={(event) =>
                        toggle(secret.name, event.target.checked)
                      }
                      aria-label={secret.name}
                    />
                    <span className="min-w-0 flex-1">
                      <span
                        className="block truncate text-sm"
                        title={secret.name}
                      >
                        {secret.name}
                      </span>
                      {secret.description ? (
                        <span
                          className="block truncate text-xs text-muted"
                          title={secret.description}
                        >
                          {secret.description}
                        </span>
                      ) : null}
                    </span>
                    {secret.scope ? (
                      <ScopePill
                        organization={secret.scope === "organization"}
                      />
                    ) : null}
                    {secretAttached ? (
                      <span className="shrink-0 rounded-full border border-border px-2 py-0.5 text-xs text-tertiary-light">
                        {t(
                          I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
                        )}
                      </span>
                    ) : null}
                  </label>
                </li>
              );
            })}
          </ul>
          <BrandButton
            testId="conversation-secret-add-selected"
            variant="secondary"
            type="button"
            isDisabled={pending || pendingSecrets.length === 0}
            onClick={() => onAttach(pendingSecrets)}
          >
            {t(I18nKey.BUTTON$ADD)} ({pendingSecrets.length})
          </BrandButton>
        </>
      )}
    </section>
  );
}

function SavedMcpSection({
  onAttach,
  pending,
  attached,
}: {
  onAttach: (refs: string[]) => void;
  pending: boolean;
  attached: Set<string>;
}) {
  const { t } = useTranslation("openhands");
  const { backend } = useActiveBackend();
  const { data: settings, isLoading, isError, refetch } = useSettings();
  const launchOptions = useAgentProfileLaunchOptions();
  const [selected, setSelected] = React.useState(() => new Set<string>());
  const catalog = React.useMemo(
    () => getMcpMarketplaceCatalog(INTEGRATION_CATALOG),
    [],
  );
  const mcpConfig = settings?.mcp_config ?? {};
  const servers = [
    ...flattenMcpConfig(mcpConfig)
      .filter((server) => server.enabled !== false && server.type !== "sse")
      .map((server) => {
        const entry = findCatalogEntryForServer(server, catalog);
        return {
          id: server.id,
          entry,
          title: getInstalledServerTitle(server, entry),
          organization: false,
        };
      }),
    // The organization's servers this member can launch with. A personal
    // server keeps its name over an organization one, as it does at launch.
    ...(launchOptions.data?.mcp_servers ?? [])
      .filter(
        (server) =>
          server.scope === "org" &&
          server.connected !== false &&
          server.type !== "sse" &&
          !Object.hasOwn(mcpConfig, server.name),
      )
      .map((server) => ({
        id: server.name,
        entry: undefined,
        title: server.name,
        organization: true,
      })),
  ];
  const pendingRefs = servers
    .filter((server) => selected.has(server.id) && !attached.has(server.id))
    .map((server) => server.id);

  const toggle = (ref: string, checked: boolean) => {
    setSelected((current) => {
      const next = new Set(current);
      if (checked) next.add(ref);
      else next.delete(ref);
      return next;
    });
  };

  return (
    <section
      data-testid="conversation-mcp-section"
      className="w-full space-y-3"
    >
      <h3 className="text-sm font-semibold text-contrast">
        {t(I18nKey.MCP$INSTALLED_TITLE)}
      </h3>
      {isLoading || launchOptions.isLoading ? (
        <p className="text-sm text-muted">{t(I18nKey.HOME$LOADING)}</p>
      ) : isError ? (
        <BrandButton
          variant="secondary"
          type="button"
          onClick={() => void refetch()}
        >
          {t(I18nKey.MCP$HEALTH_RETRY)}
        </BrandButton>
      ) : servers.length === 0 ? (
        <p className="text-sm text-muted">
          {t(I18nKey.MCP$INSTALLED_EMPTY_TITLE)}
        </p>
      ) : (
        <>
          <ul className="max-h-44 space-y-2 overflow-y-auto">
            {servers.map((server) => {
              const { entry, title } = server;
              const isAttached = attached.has(server.id);
              return (
                <li
                  key={server.id}
                  data-testid={`conversation-mcp-${server.id}`}
                >
                  <label className="flex items-center gap-3 rounded-lg border border-border p-2">
                    <input
                      type="checkbox"
                      className="size-4 shrink-0 accent-primary"
                      checked={isAttached || selected.has(server.id)}
                      disabled={pending || isAttached}
                      onChange={(event) =>
                        toggle(server.id, event.target.checked)
                      }
                      aria-label={t(I18nKey.MCP$ATTACH_TO_CONVERSATION, {
                        name: title,
                      })}
                    />
                    <McpLogoBadge
                      entry={entry}
                      size="base"
                      fallback={<Puzzle size={16} />}
                    />
                    <span
                      className="min-w-0 flex-1 truncate text-sm"
                      title={title}
                    >
                      {title}
                    </span>
                    {backend.kind === "cloud" ? (
                      <ScopePill organization={server.organization} />
                    ) : null}
                    {isAttached ? (
                      <span className="shrink-0 rounded-full border border-border px-2 py-0.5 text-xs text-tertiary-light">
                        {t(
                          I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
                        )}
                      </span>
                    ) : null}
                  </label>
                </li>
              );
            })}
          </ul>
          <BrandButton
            testId="conversation-mcp-add-selected"
            variant="secondary"
            type="button"
            isDisabled={pending || pendingRefs.length === 0}
            onClick={() => onAttach(pendingRefs)}
          >
            {t(I18nKey.BUTTON$ADD)} ({pendingRefs.length})
          </BrandButton>
        </>
      )}
    </section>
  );
}

export function ConversationConfigurationModal({
  conversationId,
  section,
  onClose,
}: ConversationConfigurationModalProps) {
  const { t } = useTranslation("openhands");
  const { backend, orgId } = useActiveBackend();
  const supportsConnections =
    backend.kind === "local" || (backend.kind === "cloud" && !!orgId);
  const { data: settings } = useSettings();
  const { data: agentSchema } = useAgentSettingsSchema(
    settings?.agent_settings_schema,
  );
  const activeConversation = useActiveConversation();
  const scopedConversation = useUserConversation(conversationId);
  const modalConversation =
    activeConversation.data?.id === conversationId
      ? activeConversation.data
      : scopedConversation.data;
  const storedConversationActiveProfile = React.useMemo(
    () => getStoredConversationMetadata(conversationId)?.active_profile ?? null,
    [conversationId],
  );
  const queryClient = useQueryClient();
  const createProfileDefaultModel =
    useDefaultModel() ?? DEFAULT_SETTINGS.llm_model;
  const isDefaultModelReady = useDefaultModelReady();
  const [profileName, setProfileName] = React.useState("");
  const [isProfileNameUserEdited, setIsProfileNameUserEdited] =
    React.useState(false);
  const [saveControl, setSaveControl] =
    React.useState<SdkSectionSaveControl | null>(null);
  const automaticCreateBooleanKeys = React.useRef<Set<string> | null>(null);
  const [modelRoutes, setModelRoutes] = React.useState(
    createEmptyModelRouteState,
  );
  const [installQueue, setInstallQueue] = React.useState<MarketplaceEntry[]>(
    [],
  );
  const [selectedMarketplace, setSelectedMarketplace] = React.useState(
    () => new Set<string>(),
  );
  const [editingCustom, setEditingCustom] = React.useState(false);
  const [editingNewProfile, setEditingNewProfile] = React.useState(false);
  const [editingNewSecret, setEditingNewSecret] = React.useState(false);

  const [marketplaceSearch, setMarketplaceSearch] = React.useState("");
  const [name, setName] = React.useState("");
  const [value, setValue] = React.useState("");
  const [showValue, setShowValue] = React.useState(false);
  const [pending, setPending] = React.useState(false);
  const [result, setResult] = React.useState<AppliedChange | null>(null);
  const [attached, setAttached] = React.useState(() => new Set<string>());
  const [attachedSecrets, setAttachedSecrets] = React.useState(
    () => new Set<string>(),
  );
  const [allSavedSecretsAttached, setAllSavedSecretsAttached] =
    React.useState(false);

  const catalog = React.useMemo(
    () => getMcpMarketplaceCatalog(INTEGRATION_CATALOG),
    [],
  );

  const activeConversationRuntime =
    React.useMemo<ConversationRuntimeContext | null>(() => {
      const conversation = modalConversation;
      if (conversation?.id !== conversationId) return null;
      return {
        conversationUrl: conversation.conversation_url,
        sessionApiKey: conversation.session_api_key,
      };
    }, [
      conversationId,
      modalConversation?.conversation_url,
      modalConversation?.id,
      modalConversation?.session_api_key,
    ]);

  const activeConversationModelRoute = React.useMemo(() => {
    const conversation = modalConversation;
    if (conversation?.id && conversation.id !== conversationId) return [];
    const activeProfile = normalizeRouteValue(
      conversation?.active_profile ?? storedConversationActiveProfile,
    );
    if (activeProfile) return [{ name: activeProfile }];
    const activeModel = normalizeRouteValue(conversation?.llm_model);
    return activeModel ? [{ model: activeModel }] : [];
  }, [
    conversationId,
    modalConversation?.active_profile,
    modalConversation?.id,
    modalConversation?.llm_model,
    storedConversationActiveProfile,
  ]);
  const effectiveModelRoutes = React.useMemo(
    () => mergeModelRouteState(modelRoutes, [], activeConversationModelRoute),
    [activeConversationModelRoute, modelRoutes],
  );

  const llmProfilesQueryKey = React.useMemo(
    () =>
      CONVERSATION_CONFIGURATION_QUERY_KEYS.llmProfiles(
        backend.id,
        backend.connectionRevision,
        conversationId,
        activeConversationRuntime?.conversationUrl ?? null,
      ),
    [
      activeConversationRuntime?.conversationUrl,
      backend.connectionRevision,
      backend.id,
      conversationId,
    ],
  );
  const { data: globalLlmProfiles } = useLlmProfiles({
    enabled: section === "models",
  });
  // The runtime URL changes with the session key; keep session API keys out of the cache key.
  // eslint-disable-next-line query/exhaustive-deps
  const { data: conversationLlmProfiles } = useQuery({
    queryKey: llmProfilesQueryKey,
    queryFn: () =>
      AgentServerConversationService.listConversationLlmProfiles(
        conversationId,
        activeConversationRuntime,
      ),
    enabled: section === "models",
    meta: { disableToast: true },
  });
  const displayedLlmProfiles = React.useMemo<DisplayLlmProfile[]>(() => {
    const byModelOrName = new Map<string, DisplayLlmProfile>();
    const keyForProfile = (profile: LlmProfileRouteCandidate) =>
      modelIdentity(profile.model) ?? `name:${profile.name}`;
    for (const profile of globalLlmProfiles?.profiles ?? []) {
      const key = keyForProfile(profile);
      if (!byModelOrName.has(key)) {
        byModelOrName.set(key, {
          ...profile,
          isConversationOnly: false,
        });
      }
    }
    for (const profile of conversationLlmProfiles?.profiles ?? []) {
      const key = keyForProfile(profile);
      if (!byModelOrName.has(key)) {
        byModelOrName.set(key, { ...profile, isConversationOnly: true });
      }
    }
    return [...byModelOrName.values()];
  }, [conversationLlmProfiles, globalLlmProfiles]);
  const existingProfileNames = React.useMemo(
    () =>
      new Set(
        [
          ...(globalLlmProfiles?.profiles ?? []),
          ...(conversationLlmProfiles?.profiles ?? []),
        ].map((profile) => profile.name),
      ),
    [conversationLlmProfiles, globalLlmProfiles],
  );
  const trimmedProfileName = profileName.trim();
  const isProfileNameFormatValid = isProfileNameValid(trimmedProfileName, {
    isRequired: true,
  });
  const isProfileNameAvailable =
    isProfileNameFormatValid && !existingProfileNames.has(trimmedProfileName);
  const createProfileInitialValues = React.useMemo<SettingsFormValues>(
    () => ({
      ...Object.fromEntries(
        (agentSchema?.sections ?? []).flatMap((schemaSection) =>
          schemaSection.fields
            .filter((field) => field.secret)
            .map((field) => [field.key, ""]),
        ),
      ),
      "llm.model": createProfileDefaultModel,
      "llm.api_key": "",
      "llm.base_url": "",
      [LLM_PROVIDER_CONNECTION_KEY]: "",
      [LLM_AUTH_TYPE_KEY]: LLM_AUTH_TYPE_API_KEY,
      [LLM_SUBSCRIPTION_VENDOR_KEY]: OPENAI_SUBSCRIPTION_VENDOR,
    }),
    [agentSchema, createProfileDefaultModel],
  );

  React.useEffect(() => {
    if (section !== "mcp") return;
    let cancelled = false;
    void AgentServerConversationService.getConversationMcpConfig(conversationId)
      .then((mcpConfig) => {
        if (!cancelled) setAttached(new Set(Object.keys(mcpConfig)));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [conversationId, section]);

  React.useEffect(() => {
    if (section !== "secrets") return;
    let cancelled = false;
    void AgentServerConversationService.getConversationSecretRefs(
      conversationId,
      activeConversationRuntime,
    )
      .then(({ names, includesAllSavedSecrets }) => {
        if (!cancelled) {
          setAttachedSecrets(new Set(names));
          setAllSavedSecretsAttached(includesAllSavedSecrets);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [activeConversationRuntime, conversationId, section]);

  React.useEffect(() => {
    if (section !== "models") return;
    let cancelled = false;
    void AgentServerConversationService.getModelRouter(
      conversationId,
      activeConversationRuntime,
    )
      .then((router) => {
        if (!cancelled && router?.routes) {
          setModelRoutes(
            mergeModelRouteState(createEmptyModelRouteState(), router.routes),
          );
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [activeConversationRuntime, conversationId, section]);

  const valueId = React.useId();
  const secretNameRuleId = React.useId();
  const secretNameRule = t(I18nKey.SETTINGS$SECRET_NAME_PATTERN_TITLE);
  const isNewSecretNameInvalid = name !== "" && !isSecretNameValid(name);

  const closeNewSecretForm = () => {
    setEditingNewSecret(false);
    setName("");
    setValue("");
    setShowValue(false);
  };

  const applySecret = async (secretName: string, secretValue: string) => {
    setPending(true);
    setResult(null);
    try {
      await updateConversationSecrets(conversationId, {
        secrets: {
          [secretName]: { kind: "StaticSecret", value: secretValue },
        },
      });
      setAttachedSecrets((current) => {
        const next = new Set(current);
        next.add(secretName);
        return next;
      });
      closeNewSecretForm();
      setResult({ type: "success", name: secretName });
      return true;
    } catch {
      setResult({ type: "error" });
      return false;
    } finally {
      setPending(false);
    }
  };

  const attachSavedSecrets = async (
    secretsToAdd: CustomSecretWithoutValue[],
  ) => {
    if (pending || secretsToAdd.length === 0) return;
    setPending(true);
    setResult(null);
    try {
      await addConversationSecretRefs(conversationId, secretsToAdd);
      setAttachedSecrets((current) => {
        const next = new Set(current);
        for (const secret of secretsToAdd) next.add(secret.name);
        return next;
      });
      setResult({
        type: "success",
        name: secretsToAdd.map((secret) => secret.name).join(", "),
      });
    } catch (error) {
      setResult({ type: "error", message: retrieveAxiosErrorMessage(error) });
    } finally {
      setPending(false);
    }
  };

  const applyMcpServers = async (
    mcpServers: MCPConfig,
    labels: string[],
    options: { throwOnError?: boolean; mcpServerNames?: string[] } = {},
  ) => {
    setPending(true);
    setResult(null);
    try {
      await addConversationMcpServers(conversationId, {
        ...(Object.keys(mcpServers).length > 0
          ? { mcp_servers: mcpServers }
          : {}),
        ...(options.mcpServerNames
          ? { mcp_server_names: options.mcpServerNames }
          : {}),
      });
      setAttached((current) => {
        const next = new Set(current);
        for (const label of labels) next.add(label);
        return next;
      });
      setResult({ type: "success", name: labels.join(", ") });
      return true;
    } catch (err: unknown) {
      const message = retrieveAxiosErrorMessage(err);
      setResult({ type: "error", ...(message ? { message } : {}) });
      if (options.throwOnError) throw err;
      return false;
    } finally {
      setPending(false);
    }
  };

  const attachSelected = async (refs: string[]) => {
    const mcpConfig = settings?.mcp_config as MCPConfig | undefined;
    for (const ref of refs) {
      if (backend.kind === "cloud") {
        if (!(await applyMcpServers({}, [ref], { mcpServerNames: [ref] }))) {
          break;
        }
        continue;
      }

      const mcpServers = selectConversationMcpServers(mcpConfig, [ref]);
      if (Object.keys(mcpServers).length === 0) {
        setResult({ type: "error" });
        break;
      }
      if (!(await applyMcpServers(mcpServers, [ref]))) break;
    }
  };

  const installMcp = async (server: MCPServerConfig) => {
    const preferred = allocateMcpSettingsKey(
      settings?.mcp_config ?? {},
      server.name,
      server.type,
    );
    let name = preferred;
    for (let suffix = 1; attached.has(name); suffix += 1) {
      name = `${preferred}_${suffix}`;
    }
    await applyMcpServers(
      { [name]: toCanonicalMcpServer(server) as MCPServer },
      [name],
      { throwOnError: true },
    );
  };

  const installCustomMcp = async (server: MCPServerConfig) => {
    try {
      let configured = server;
      if (server.auth?.strategy === "oauth2") {
        setPending(true);
        const result = await McpService.authorizeOAuth(server);
        if (!result.ok) {
          setResult({ type: "error" });
          return;
        }
        if (result.oauth_state) {
          configured = {
            ...server,
            auth: { ...server.auth, state: result.oauth_state },
          };
        }
      }
      await installMcp(configured);
      setEditingCustom(false);
    } catch {
      setResult({ type: "error" });
    } finally {
      setPending(false);
    }
  };

  const handleSecretSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const trimmedName = name.trim();
    if (!trimmedName || !isSecretNameValid(name) || !value.trim() || pending) {
      return;
    }
    void applySecret(trimmedName, value);
  };

  const handleSaveControlChange = React.useCallback(
    (control: SdkSectionSaveControl) => {
      setSaveControl(control);
      if (
        automaticCreateBooleanKeys.current === null &&
        settings &&
        agentSchema &&
        "llm.model" in control.values
      ) {
        automaticCreateBooleanKeys.current = new Set(
          agentSchema.sections.flatMap((schemaSection) =>
            schemaSection.fields
              .filter(
                (field) =>
                  field.value_type === "boolean" &&
                  field.default === null &&
                  getAgentSettingValue(settings, field.key) === null,
              )
              .map((field) => field.key),
          ),
        );
      }

      if (!isProfileNameUserEdited) {
        const modelValue = control.values["llm.model"];
        if (typeof modelValue === "string" && modelValue) {
          const derived = deriveProfileNameFromModel(modelValue);
          setProfileName(existingProfileNames.has(derived) ? "" : derived);
        }
      }
    },
    [agentSchema, existingProfileNames, isProfileNameUserEdited, settings],
  );

  const addProfileRoute = async (profile: LlmProfileRouteCandidate) => {
    if (pending || isProfileAlreadyAdded(effectiveModelRoutes, profile)) return;
    setPending(true);
    setResult(null);
    try {
      const router = await AgentServerConversationService.addModelRouterRoute(
        conversationId,
        profile.name,
        activeConversationRuntime,
      );
      setModelRoutes((current) =>
        mergeModelRouteState(current, router?.routes ?? [], [profile]),
      );
      await queryClient.invalidateQueries({
        queryKey: CONVERSATION_CONFIGURATION_QUERY_KEYS.modelRouterAll,
      });
      setResult({ type: "success", name: profile.name });
    } catch (error) {
      setResult({ type: "error", message: retrieveAxiosErrorMessage(error) });
    } finally {
      setPending(false);
    }
  };

  const closeNewProfileForm = () => {
    setEditingNewProfile(false);
    setProfileName("");
    setIsProfileNameUserEdited(false);
    setSaveControl(null);
    automaticCreateBooleanKeys.current = null;
  };

  const handleProfileSubmit = async () => {
    if (!saveControl || !isProfileNameAvailable || pending) return;

    let dirtyLlm: Record<string, unknown>;
    try {
      const initialPayload = agentSchema
        ? buildSdkSettingsPayload(
            agentSchema,
            saveControl.values,
            Object.fromEntries(
              agentSchema.sections.flatMap((schemaSection) =>
                schemaSection.fields
                  .filter((field) => field.key in saveControl.values)
                  .map((field) => [
                    field.key,
                    !field.secret &&
                      !automaticCreateBooleanKeys.current?.has(field.key),
                  ]),
              ),
            ),
          )
        : {};
      dirtyLlm = {
        ...((initialPayload.llm ?? {}) as Record<string, unknown>),
        ...((saveControl.getDirtyPayload().llm ?? {}) as Record<
          string,
          unknown
        >),
      };
    } catch (error) {
      setResult({
        type: "error",
        message:
          error instanceof Error ? error.message : t(I18nKey.ERROR$GENERIC),
      });
      return;
    }

    const { llmConfig } = buildProfileLlmConfig({
      baseConfig: {},
      dirtyLlm,
      values: saveControl.values,
      view: saveControl.view,
      supportsConnections,
      isCloud: backend.kind === "cloud",
    });
    const modelValue =
      typeof llmConfig.model === "string" ? llmConfig.model : "";
    if (!modelValue) {
      setResult({ type: "error", message: t(I18nKey.SETTINGS$MODEL_REQUIRED) });
      return;
    }

    setPending(true);
    setResult(null);
    try {
      await AgentServerConversationService.saveConversationLlmProfile(
        conversationId,
        trimmedProfileName,
        {
          llm: llmConfig as SaveProfileRequest["llm"],
          include_secrets: true,
        },
        activeConversationRuntime,
      );
      await queryClient.invalidateQueries({ queryKey: llmProfilesQueryKey });
      const newProfile = { name: trimmedProfileName, model: modelValue };
      if (isProfileAlreadyAdded(effectiveModelRoutes, newProfile)) {
        setModelRoutes((current) =>
          mergeModelRouteState(current, [], [newProfile]),
        );
        closeNewProfileForm();
        setResult({ type: "success", name: trimmedProfileName });
        return;
      }

      const router = await AgentServerConversationService.addModelRouterRoute(
        conversationId,
        trimmedProfileName,
        activeConversationRuntime,
      );
      setModelRoutes((current) =>
        mergeModelRouteState(current, router?.routes ?? [], [newProfile]),
      );
      await queryClient.invalidateQueries({
        queryKey: CONVERSATION_CONFIGURATION_QUERY_KEYS.modelRouterAll,
      });
      closeNewProfileForm();
      setResult({ type: "success", name: trimmedProfileName });
    } catch (error) {
      setResult({ type: "error", message: retrieveAxiosErrorMessage(error) });
    } finally {
      setPending(false);
    }
  };

  if (installQueue.length > 0) {
    const entry = installQueue[0];
    return (
      <InstallServerModal
        key={entry.id}
        entry={entry}
        existingServers={[]}
        onInstall={installMcp}
        onSuccess={() =>
          setSelectedMarketplace((current) => {
            const next = new Set(current);
            next.delete(entry.id);
            return next;
          })
        }
        onClose={() => setInstallQueue((current) => current.slice(1))}
      />
    );
  }

  return (
    <ModalBackdrop
      onClose={() => {
        if (!pending) onClose();
      }}
      aria-label={t(
        section === "secrets"
          ? I18nKey.SECRETS$ADD_SECRET
          : section === "mcp"
            ? I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_MCP
            : I18nKey.SETTINGS$ADD_LLM_PROFILE,
      )}
    >
      <ModalBody
        width="md"
        testID="conversation-configuration-modal"
        className={`relative dialog-content-height overflow-y-auto ${MODAL_MAX_WIDTH_VIEWPORT}`}
      >
        <ModalCloseButton onClose={onClose} disabled={pending} />
        <div className="w-full space-y-2 pr-8">
          <h2 className="text-lg font-semibold text-contrast">
            {t(
              section === "secrets"
                ? I18nKey.SECRETS$ADD_SECRET
                : section === "mcp"
                  ? I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_MCP
                  : I18nKey.SETTINGS$ADD_LLM_PROFILE,
            )}
          </h2>
          {section !== "models" && (
            <p className="text-sm text-muted">
              {t(I18nKey.CHAT$CONVERSATION_CONFIGURATION_SCOPE)}
            </p>
          )}
        </div>
        {section === "secrets" && (
          <section className="w-full space-y-4">
            {editingNewSecret ? (
              <form onSubmit={handleSecretSubmit} className="w-full space-y-3">
                <h3 className="text-sm font-semibold text-contrast">
                  {t(I18nKey.SECRETS$ADD_SECRET)}
                </h3>
                <SettingsInput
                  testId="conversation-secret-name"
                  name="secret-name"
                  type="text"
                  label={t(I18nKey.SETTINGS$NAME)}
                  value={name}
                  onChange={setName}
                  required
                  pattern={SECRET_NAME_PATTERN_SOURCE}
                  title={secretNameRule}
                  ariaDescribedBy={secretNameRuleId}
                  ariaInvalid={isNewSecretNameInvalid}
                  inputClassName={
                    isNewSecretNameInvalid ? "border-danger" : undefined
                  }
                />
                <p
                  id={secretNameRuleId}
                  data-testid="conversation-secret-name-rule"
                  className={cn(
                    "text-xs -mt-1",
                    isNewSecretNameInvalid ? "text-danger" : "text-muted",
                  )}
                >
                  {secretNameRule}
                </p>
                <div className="w-full space-y-2">
                  <label htmlFor={valueId} className="text-sm">
                    {t(I18nKey.FORM$VALUE)}
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      id={valueId}
                      name="secret-value"
                      data-testid="conversation-secret-value"
                      type={showValue ? "text" : "password"}
                      autoComplete="new-password"
                      required
                      value={value}
                      onChange={(event) => setValue(event.currentTarget.value)}
                      className={formControlSettingsFieldClassName}
                    />
                    <BrandButton
                      type="button"
                      variant="secondary"
                      ariaLabel={t(
                        showValue
                          ? I18nKey.SECRETS$HIDE_VALUE
                          : I18nKey.SECRETS$SHOW_VALUE,
                      )}
                      onClick={() => setShowValue((visible) => !visible)}
                    >
                      {showValue ? (
                        <EyeOff size={16} aria-hidden />
                      ) : (
                        <Eye size={16} aria-hidden />
                      )}
                    </BrandButton>
                  </div>
                </div>
                <div className="flex flex-wrap gap-2">
                  <BrandButton
                    type="submit"
                    variant="primary"
                    isDisabled={pending || isNewSecretNameInvalid}
                    aria-busy={pending}
                  >
                    {t(I18nKey.SECRETS$ADD_SECRET)}
                  </BrandButton>
                  <BrandButton
                    testId="conversation-secret-cancel-new"
                    type="button"
                    variant="secondary"
                    isDisabled={pending}
                    onClick={closeNewSecretForm}
                  >
                    {t(I18nKey.BUTTON$CANCEL)}
                  </BrandButton>
                </div>
              </form>
            ) : (
              <>
                <SavedSecretsSection
                  onAttach={(secretsToAdd) =>
                    void attachSavedSecrets(secretsToAdd)
                  }
                  pending={pending}
                  attached={attachedSecrets}
                  allSavedSecretsAttached={allSavedSecretsAttached}
                />
                <BrandButton
                  testId="conversation-secret-open-new"
                  type="button"
                  variant="secondary"
                  isDisabled={pending}
                  onClick={() => setEditingNewSecret(true)}
                >
                  {t(I18nKey.SECRETS$ADD_NEW_SECRET)}
                </BrandButton>
              </>
            )}
          </section>
        )}
        {section === "mcp" && (
          <SavedMcpSection
            onAttach={(refs) => void attachSelected(refs)}
            pending={pending}
            attached={attached}
          />
        )}
        {section === "mcp" && (
          <section className="w-full space-y-3">
            {editingCustom ? (
              <MCPServerForm
                mode="add"
                runtimeOnly
                onSubmit={(server) => void installCustomMcp(server)}
                onCancel={() => setEditingCustom(false)}
                isActionDisabled={pending}
              />
            ) : (
              <>
                <SettingsInput
                  testId="conversation-mcp-marketplace-search"
                  name="marketplace-search"
                  type="search"
                  label={t(I18nKey.MCP$SEARCH_PLACEHOLDER)}
                  value={marketplaceSearch}
                  onChange={setMarketplaceSearch}
                />
                <div className="max-h-64 overflow-y-auto">
                  <MarketplaceSection
                    query={marketplaceSearch}
                    onSelect={(entry) => setInstallQueue([entry])}
                    onAdd={(entry) => setInstallQueue([entry])}
                    selectedEntryIds={selectedMarketplace}
                    onToggleEntry={(entry, checked) =>
                      setSelectedMarketplace((current) => {
                        const next = new Set(current);
                        if (checked) next.add(entry.id);
                        else next.delete(entry.id);
                        return next;
                      })
                    }
                  />
                </div>
                <div className="flex flex-wrap gap-2">
                  <BrandButton
                    testId="conversation-mcp-install-selected"
                    type="button"
                    variant="primary"
                    isDisabled={pending || selectedMarketplace.size === 0}
                    onClick={() =>
                      setInstallQueue(
                        catalog.filter((entry) =>
                          selectedMarketplace.has(entry.id),
                        ),
                      )
                    }
                  >
                    {`${t(I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_MCP)} (${selectedMarketplace.size})`}
                  </BrandButton>
                  <BrandButton
                    type="button"
                    variant="secondary"
                    onClick={() => setEditingCustom(true)}
                    isDisabled={pending}
                  >
                    {t(I18nKey.MCP$ADD_CUSTOM)}
                  </BrandButton>
                </div>
              </>
            )}
          </section>
        )}
        {section === "models" && (
          <section className="w-full space-y-4">
            {!editingNewProfile && (
              <>
                <h3 className="text-sm font-semibold text-contrast">
                  {t(
                    I18nKey.CHAT$CONVERSATION_CONFIGURATION_ADD_AVAILABLE_LLM_PROFILE,
                  )}
                </h3>
                <ul className="max-h-44 space-y-2 overflow-y-auto">
                  {displayedLlmProfiles.map((profile) => {
                    const isAdded = isProfileAlreadyAdded(
                      effectiveModelRoutes,
                      profile,
                    );
                    return (
                      <li key={profile.name}>
                        <BrandButton
                          type="button"
                          variant="secondary"
                          isDisabled={pending || isAdded}
                          onClick={() => void addProfileRoute(profile)}
                        >
                          {profile.name} · {profile.model}
                          {isAdded
                            ? ` · ${t(
                                I18nKey.CHAT$CONVERSATION_CONFIGURATION_ALREADY_ADDED,
                              )}`
                            : ""}
                        </BrandButton>
                      </li>
                    );
                  })}
                </ul>
              </>
            )}
            {editingNewProfile ? (
              <div className="space-y-3">
                <h3 className="text-sm font-semibold text-contrast">
                  {t(I18nKey.SETTINGS$ADD_LLM_PROFILE)}
                </h3>
                <ProfileNameInput
                  testId="conversation-llm-name"
                  value={profileName}
                  onChange={(nextName) => {
                    setProfileName(nextName);
                    setIsProfileNameUserEdited(nextName !== "");
                  }}
                  isRequired
                  error={
                    isProfileNameFormatValid &&
                    existingProfileNames.has(trimmedProfileName)
                      ? t(I18nKey.SETTINGS$LLM_PROFILE_NAME_TAKEN)
                      : undefined
                  }
                />
                {!isDefaultModelReady ? (
                  <LlmSettingsInputsSkeleton />
                ) : (
                  <LlmSettingsScreen
                    key="conversation-new-profile"
                    embedded
                    hideSaveButton
                    markInitialOverridesDirty={false}
                    initialValueOverrides={createProfileInitialValues}
                    showProviderConnection={supportsConnections}
                    onSaveControlChange={handleSaveControlChange}
                  />
                )}
                <div className="flex flex-wrap gap-2">
                  <BrandButton
                    testId="conversation-llm-submit-new"
                    type="button"
                    variant="primary"
                    isDisabled={
                      pending || !isProfileNameAvailable || !saveControl
                    }
                    onClick={() => void handleProfileSubmit()}
                  >
                    {t(I18nKey.SETTINGS$ADD_LLM_PROFILE)}
                  </BrandButton>
                  <BrandButton
                    testId="conversation-llm-cancel-new"
                    type="button"
                    variant="secondary"
                    isDisabled={pending}
                    onClick={closeNewProfileForm}
                  >
                    {t(I18nKey.BUTTON$CANCEL)}
                  </BrandButton>
                </div>
              </div>
            ) : (
              <BrandButton
                testId="conversation-llm-open-new"
                type="button"
                variant="secondary"
                onClick={() => setEditingNewProfile(true)}
                isDisabled={pending}
              >
                {t(I18nKey.SETTINGS$ADD_LLM_PROFILE)}
              </BrandButton>
            )}
          </section>
        )}
        {result?.type === "success" && (
          <p role="status" className="w-full text-sm text-feedback-success">
            {t(I18nKey.CHAT$CONVERSATION_CONFIGURATION_SUCCESS, {
              name: result.name,
            })}
          </p>
        )}
        {result?.type === "error" && (
          <p role="alert" className="w-full text-sm text-feedback-error">
            {result.message ||
              t(I18nKey.CHAT$CONVERSATION_CONFIGURATION_FAILED)}
          </p>
        )}
      </ModalBody>
    </ModalBackdrop>
  );
}
