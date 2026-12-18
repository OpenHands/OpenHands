import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Bot,
  Cpu,
  KeyRound,
  Route,
  ScrollText,
  Server,
  SlidersHorizontal,
  Sparkles,
  Wrench,
  type LucideIcon,
} from "lucide-react";
import { Navigate } from "react-router";
import { useTranslation } from "react-i18next";
import { useSettings } from "#/hooks/query/use-settings";
import { useAgentSettingsSchema } from "#/hooks/query/use-agent-settings-schema";
import { SettingsDropdownInput } from "#/components/features/settings/settings-dropdown-input";
import { SettingsInput } from "#/components/features/settings/settings-input";
import { SchemaField } from "#/components/features/settings/sdk-settings/schema-field";
import {
  SdkSectionPage,
  type SdkSectionSaveControl,
} from "#/components/features/settings/sdk-settings/sdk-section-page";
import {
  fromBehaviorFormValues,
  GLOBAL_BEHAVIOR_FIELD_KEYS,
  toBehaviorFormValues,
  type ProfileBehaviorSection,
} from "#/components/features/settings/agent-profiles/profile-behavior-form";
import { AcpCredentialsSection } from "#/components/features/settings/acp-credentials-section";
import { useAcpCredentialForm } from "#/hooks/use-acp-credential-form";
import { BrandButton } from "#/components/features/settings/brand-button";
import {
  buildProfileToolsValue,
  readProfileTools,
  type ProfileToolSpec,
} from "#/constants/profile-tools";
import { AgentChoiceCards } from "#/components/features/settings/agent-profiles/agent-choice-cards";
import { AGENT_SECTION_TITLE_KEYS } from "#/components/features/settings/agent-profiles/agent-section-titles";
import {
  AGENT_SECTION_IDS,
  type AgentSectionId,
} from "#/components/features/settings/agent-profiles/agent-editor-url";
import {
  AgentEditorSection,
  SectionSummary,
} from "#/components/features/settings/agent-profiles/agent-editor-section";
import {
  AgentItemList,
  type AgentListItem,
} from "#/components/features/settings/agent-profiles/agent-item-list";
import { AgentMcpSection } from "#/components/features/settings/agent-profiles/agent-mcp-section";
import { AgentSecretsSection } from "#/components/features/settings/agent-profiles/agent-secrets-section";
import { resolveSchemaFieldLabel } from "#/utils/sdk-settings-field-metadata";
import { MetaLlmSettingsView } from "#/components/features/settings/meta-llm-profiles/meta-llm-settings-view";
import { ROUTER_FIRST_KEY } from "#/components/features/settings/meta-llm-profiles/router-profiles";
import { AddSkillModal } from "#/components/features/skills/add-skill-modal";
import { Typography } from "#/ui/typography";
import { I18nKey } from "#/i18n/declaration";
import { formControlMultilineFieldClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";
import {
  Settings,
  SettingsFieldSchema,
  SettingsSchema,
  SettingsValue,
} from "#/types/settings";
import {
  coerceFieldValue,
  inferInitialView,
  normalizeFieldValue,
  type SettingsView,
} from "#/utils/sdk-settings-schema";
import {
  ACP_CUSTOM_PRESET_KEY,
  getAcpPreferredDefaultModel,
  getAcpProvider,
  getAcpProvidersForBackend,
  getAcpProviderSecrets,
  acpEffortOf,
  labelForAcpEffort,
  labelForAcpModel,
  type ACPModelOption,
  type ACPProviderConfig,
} from "#/constants/acp-providers";
import { useAcpModelDiscovery } from "#/hooks/query/use-acp-model-discovery";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { parseCommand, formatCommand } from "#/utils/acp-command";
import { enabledMcpServerRefs } from "#/hooks/mutation/sync-agent-profiles";
import {
  readProfileScope,
  sameScopeSelection,
  type ProfileScopeMode,
} from "#/constants/profile-scope";
import { useToolCatalog } from "#/hooks/query/use-tool-catalog";
import { useSkillCatalog } from "#/hooks/query/use-skill-catalog";
import {
  buildSkillEnablementFilter,
  profileSkillEnablement,
  publicSkillTest,
  sameSkillSelection,
  toggleSkill,
  toProfileSkillFields,
  type SkillEnablement,
} from "#/utils/skill-enablement";
import { useMetaProfiles } from "#/hooks/query/use-meta-profiles";
import { flattenMcpConfig } from "#/utils/mcp-installed-servers";
import { getSettingsMcpConfig } from "#/utils/mcp-config";
import {
  agentProfileSupportsSecretRefs,
  agentProfileSupportsInstructions,
  agentProfileSupportsSkills,
  agentProfileSupportsTools,
  agentProfileSupportsRouter,
} from "#/api/agent-profiles-service/profile-field-support";
import { useSearchSecrets } from "#/hooks/query/use-get-secrets";

export const handle = { hideTitle: true };

const PROFILE_BEHAVIOR_BLOCKS: ReadonlyArray<{
  section: ProfileBehaviorSection;
  titleKey: I18nKey;
}> = [
  { section: "condenser", titleKey: I18nKey.SETTINGS$NAV_CONDENSER },
  { section: "verification", titleKey: I18nKey.SETTINGS$NAV_VERIFICATION },
];

type AgentType = "openhands" | "acp";

type AgentSettingsSnapshot = {
  agentType: AgentType;
  commandText: string;
  acpModel: string;
  isCustomAcpModel: boolean;
  acpEffort: string;
};

const TOOL_CONCURRENCY_FIELD_KEY = "tool_concurrency_limit";
const MCP_SERVER_REFS_KEY = "mcp_server_refs";
const SECRET_REFS_KEY = "secret_refs";
const CLOUD_SYSTEM_API_KEY_NAME = "OPENHANDS_API_KEY";
const TOOLS_KEY = "tools";
const PERSONA_KEY = "persona";
const SYSTEM_MESSAGE_SUFFIX_KEY = "system_message_suffix";
const SYSTEM_PROMPT_MAX_LENGTH = 65536;
const COMMAND_PLACEHOLDER_FALLBACK = "npx -y <package-name>";
const ACP_CUSTOM_MODEL_KEY = "__custom_model__";
const ACP_AGENT_DEFAULT_MODEL_KEY = "__agent_default_model__";
const ACP_AGENT_DEFAULT_EFFORT_KEY = "__agent_default_effort__";
const EMPTY_AGENT_SETTINGS_SNAPSHOT: AgentSettingsSnapshot = {
  agentType: "openhands",
  commandText: "",
  acpModel: "",
  isCustomAcpModel: false,
  acpEffort: "",
};

const NO_SECTIONS: readonly AgentSectionId[] = [];

const SECTION_ICONS: Record<AgentSectionId, LucideIcon> = {
  identity: Bot,
  model: Cpu,
  router: Route,
  instructions: ScrollText,
  tools: Wrench,
  skills: Sparkles,
  mcp: Server,
  secrets: KeyRound,
  advanced: SlidersHorizontal,
};

function toStringArray(value: unknown): string[] {
  return Array.isArray(value)
    ? value.filter((v): v is string => typeof v === "string")
    : [];
}

function detectPreset(
  commandText: string,
  providers: ACPProviderConfig[],
): string {
  const normalized = parseCommand(commandText).join(" ");
  for (const provider of providers) {
    if (normalized === provider.default_command.join(" ")) {
      return provider.key;
    }
  }
  return ACP_CUSTOM_PRESET_KEY;
}

export type SystemPromptMode = "standard" | "append" | "custom";

/** A stored persona wins over stored instructions; the editor models one choice. */
export function readSystemPromptSeed(
  override: Record<string, SettingsValue> | null | undefined,
): { mode: SystemPromptMode; text: string } {
  const persona = override?.[PERSONA_KEY];
  if (typeof persona === "string" && persona)
    return { mode: "custom", text: persona };
  const suffix = override?.[SYSTEM_MESSAGE_SUFFIX_KEY];
  if (typeof suffix === "string" && suffix)
    return { mode: "append", text: suffix };
  return { mode: "standard", text: "" };
}

/** The agent's models, keeping a saved model selectable when it isn't listed. */
function buildModelSuggestions(
  models: readonly ACPModelOption[],
  selectedModel: string,
): ACPModelOption[] {
  const model = selectedModel.trim();
  if (!model || models.some(({ id }) => id === model)) return [...models];
  return [...models, { id: model, label: model }];
}

/**
 * Variant-specific AgentProfile fields derived from the form state. The
 * OpenHands branch omits `llm_profile_ref` — the profile editor supplies it.
 */
export type AgentProfileFieldsDraft =
  | {
      agent_kind: "openhands";
      mcp_server_refs: string[] | null;
      tool_concurrency_limit?: number;
      secret_refs?: string[] | null;
      public_skills?: string[];
      disabled_skills?: string[];
      tools?: ProfileToolSpec[] | null;
      enable_classify_and_switch_llm_tool?: boolean;
      meta_profile_ref?: string | null;
      persona?: string | null;
      system_message_suffix?: string | null;
      condenser?: Record<string, SettingsValue>;
      verification?: Record<string, SettingsValue>;
    }
  | {
      agent_kind: "acp";
      mcp_server_refs: string[] | null;
      secret_refs?: string[] | null;
      acp_server: string;
      acp_model: string | null;
      acp_effort?: string | null;
      acp_command: string | null;
      acp_args: string[] | null;
    };

/** Live form state the pure {@link buildAgentProfileFields} builder reads. */
export interface AgentProfileFieldsInput {
  isAcp: boolean;
  /** Detected ACP preset: a provider key or the ``custom`` sentinel. */
  selectedPreset: string;
  /** True when the command exactly matches the selected provider's default. */
  isDefaultProviderCommand: boolean;
  commandTokens: string[];
  acpModel: string;
  /** Effort to save; empty is the agent's own. */
  acpEffort?: string;
  /** Effort the stored profile had, so clearing it can be sent explicitly. */
  loadedAcpEffort?: string;
  toolConcurrencyField?: SettingsFieldSchema;
  toolConcurrency: string | boolean;
  mcpMode: ProfileScopeMode;
  selectedMcpServers: string[];
  secretsMode: ProfileScopeMode;
  selectedSecrets: string[];
  /** Whether the backend's *profile* model accepts `secret_refs`. */
  secretRefsSupportedOnProfile: boolean;
  /** The skill selection to store; undefined keeps the stored one. */
  skillEnablement?: SkillEnablement;
  toolsMode?: ProfileScopeMode;
  selectedTools?: string[];
  /** Stored params per tool, kept so the editor cannot drop what it ignores. */
  toolParams?: Record<string, Record<string, SettingsValue>>;
  /** Whether the tool catalog loaded; `tools` is only written then. */
  toolCatalogLoaded?: boolean;
  /** The Model Router to store: a meta-profile name, null for none, undefined to keep it. */
  router?: string | null;
  systemPromptMode: SystemPromptMode;
  systemPromptText: string;
  /** False when the section is hidden, so neither prompt field is written. */
  systemPromptEditable: boolean;
  /** Profile sections to store; an absent one keeps the stored value. */
  condenser?: Record<string, SettingsValue>;
  verification?: Record<string, SettingsValue>;
}

/**
 * Translate the live Agent-settings form state into the variant-specific
 * AgentProfile fields. Pure (no React), so it can be unit-tested directly.
 *
 * ACP: a built-in provider on its default command stores **no** explicit
 * command (``acp_command: null`` — the profile resolver falls back to the
 * provider default); a customized or ``custom`` command is stored verbatim as a
 * shell string. OpenHands: reuses the schema-driven ``tool_concurrency_limit``
 * coercion, which **throws** on invalid input (callers catch at save time). A
 * blank concurrency field always emits an explicit value (the schema default
 * when the coercion is empty) rather than omitting the key — the profile
 * editor's save is a whole-profile overwrite (``mergeAgentProfileSaveInput``
 * spreads the stored profile under these fields), so omitting the key would
 * let a stale stored value silently survive an edit meant to clear it back to
 * the default (#1571 review). The backend field itself is a non-nullable
 * ``int`` with ``ge=1``, so the default — not ``null`` — is the value that
 * actually clears.
 */
export function buildAgentProfileFields(
  input: AgentProfileFieldsInput,
): AgentProfileFieldsDraft {
  const {
    isAcp,
    selectedPreset,
    isDefaultProviderCommand,
    commandTokens,
    acpModel,
    acpEffort = "",
    loadedAcpEffort = "",
    toolConcurrencyField,
    toolConcurrency,
    mcpMode,
    selectedMcpServers,
    secretsMode,
    selectedSecrets,
    secretRefsSupportedOnProfile,
    skillEnablement,
    toolsMode = "standard",
    selectedTools = [],
    toolParams = {},
    toolCatalogLoaded = false,
    router,
    systemPromptMode,
    systemPromptText,
    systemPromptEditable,
    condenser,
    verification,
  } = input;
  // Both are base-model fields, so they ride both variants. `mcp_server_refs`
  // needs no version gate — it has existed since agent profiles shipped, below
  // the supported floor — while `secret_refs` does.
  const mcpRefs = {
    mcp_server_refs: mcpMode === "custom" ? selectedMcpServers : null,
  };
  const secretRefs = secretRefsSupportedOnProfile
    ? { secret_refs: secretsMode === "custom" ? selectedSecrets : null }
    : {};
  if (isAcp) {
    const isBuiltinDefault =
      isDefaultProviderCommand && selectedPreset !== ACP_CUSTOM_PRESET_KEY;
    return {
      agent_kind: "acp",
      ...mcpRefs,
      ...secretRefs,
      acp_server: selectedPreset,
      acp_model: acpModel.trim() || null,
      // Only sent when set or being cleared: older agent-servers reject it.
      ...(acpEffort || loadedAcpEffort
        ? { acp_effort: acpEffort || null }
        : {}),
      acp_command: isBuiltinDefault
        ? null
        : formatCommand(commandTokens) || null,
      acp_args: null,
    };
  }
  const fields: Extract<AgentProfileFieldsDraft, { agent_kind: "openhands" }> =
    {
      agent_kind: "openhands",
      ...mcpRefs,
      ...secretRefs,
    };
  if (skillEnablement)
    Object.assign(fields, toProfileSkillFields(skillEnablement));
  if (systemPromptEditable) {
    const text = systemPromptText.trim() ? systemPromptText : null;
    fields.system_message_suffix = systemPromptMode === "append" ? text : null;
    fields.persona = systemPromptMode === "custom" ? text : null;
  }
  if (condenser) fields.condenser = condenser;
  if (verification) fields.verification = verification;
  if (toolCatalogLoaded) {
    fields.tools = buildProfileToolsValue({
      mode: toolsMode,
      selected: selectedTools,
      params: toolParams,
    });
  }
  if (router !== undefined) {
    fields.enable_classify_and_switch_llm_tool = router !== null;
    fields.meta_profile_ref = router;
  }
  if (toolConcurrencyField) {
    // Reuse the schema-driven coercion/validation; throws on bad input.
    const coerced = coerceFieldValue(toolConcurrencyField, toolConcurrency);
    // A blank field coerces to `null`. Always emit an explicit value — never
    // omit the key — so a deliberate clear on an edit-save actually resets the
    // stored profile to the schema default, instead of the whole-profile merge
    // silently carrying the old value forward.
    const fallback =
      typeof toolConcurrencyField.default === "number"
        ? toolConcurrencyField.default
        : 1;
    fields.tool_concurrency_limit =
      coerced != null ? Number(coerced) : fallback;
  }
  return fields;
}

/**
 * Handle the form exposes to the Agent-profile editor so it can read the
 * current state and persist it as an AgentProfile.
 */
export interface AgentSettingsSaveControl {
  agentType: AgentType;
  /** False when the current form can't be saved (e.g. an empty ACP command). */
  isValid: boolean;
  /** The section to fix before the form can be saved. */
  invalidSection: AgentSectionId | null;
  /** True when the form differs from the hydrated snapshot. */
  isDirty: boolean;
  /** The sections holding those differences. */
  dirtySections: AgentSectionId[];
  /**
   * Build the variant-specific AgentProfile fields from the live form state.
   * Throws a user-facing Error on invalid input (e.g. a bad concurrency value).
   */
  buildAgentProfileFields: () => AgentProfileFieldsDraft;
  /** Shared ACP credential form (writes to global secrets). */
  credentials: {
    isDirty: boolean;
    save: (opts?: { silent?: boolean }) => Promise<boolean>;
    reset: () => void;
  };
}

interface AgentSettingsScreenProps {
  /** `agent_settings`-shaped profile fields the form opens on. */
  agentSettingsOverride?: Record<string, SettingsValue> | null;
  /** Launch-visible MCP servers supplied by Cloud, including inherited org listings. */
  availableMcpServers?: AgentListItem[];
  cloudSecretOptions?: AgentListItem[];
  onCloudSecretAdded?: () => void;
  onSaveControlChange: (control: AgentSettingsSaveControl) => void;
  /** `default` shares its MCP servers and skills with the global pages and keeps every secret. */
  isDefaultProfile?: boolean;
  isCreatingProfile?: boolean;
  /** The agent's name, shown while the name section is closed. */
  profileName?: string;
  profileNameField?: React.ReactNode;
  /** The Model section of an OpenHands agent. */
  llmPicker?: React.ReactNode;
  llmSummary?: React.ReactNode;
  /** Sections the caller's own fields changed. */
  callerDirtySections?: readonly AgentSectionId[];
  /** Whether saving a new global secret also selects it for this profile. */
  selectAddedSecretOnSave?: boolean;
  openSections: readonly AgentSectionId[];
  onOpenSectionsChange: (sections: AgentSectionId[]) => void;
}

export function AgentSettingsScreen({
  agentSettingsOverride = null,
  availableMcpServers,
  cloudSecretOptions,
  onCloudSecretAdded,
  onSaveControlChange,
  isDefaultProfile = false,
  isCreatingProfile = false,
  profileName,
  profileNameField = null,
  llmPicker = null,
  llmSummary = null,
  callerDirtySections = NO_SECTIONS,
  selectAddedSecretOnSave = true,
  openSections,
  onOpenSectionsChange,
}: AgentSettingsScreenProps) {
  const { t } = useTranslation("openhands");
  const { data: settings, isLoading } = useSettings();
  const { data: schema } = useAgentSettingsSchema(
    settings?.agent_settings_schema,
  );
  const backendKind = useActiveBackend().backend.kind;
  const acpProviders = getAcpProvidersForBackend(backendKind);

  const fields = React.useMemo(
    () => schema?.sections.flatMap((section) => section.fields),
    [schema],
  );

  // --- Parallel tool calls (OpenHands path) ---
  // Surfaced only when the backend schema exposes the field, so older
  // agent-servers that predate ``tool_concurrency_limit`` hide it cleanly.
  const toolConcurrencyField = fields?.find(
    (field) => field.key === TOOL_CONCURRENCY_FIELD_KEY,
  );
  const initialToolConcurrency = React.useMemo(() => {
    if (!toolConcurrencyField) return "";
    const raw = agentSettingsOverride?.[TOOL_CONCURRENCY_FIELD_KEY];
    return normalizeFieldValue(toolConcurrencyField, raw);
  }, [toolConcurrencyField, agentSettingsOverride]);
  // Null until edited, so a late schema never reads as an unsaved change.
  const [editedToolConcurrency, setEditedToolConcurrency] = useState<
    string | boolean | null
  >(null);
  const toolConcurrency = editedToolConcurrency ?? initialToolConcurrency;

  // --- Tools (OpenHands only) ---
  const initialTools = React.useMemo(
    () => readProfileTools(agentSettingsOverride?.[TOOLS_KEY]),
    [agentSettingsOverride],
  );
  const [toolsMode, setToolsMode] = useState<ProfileScopeMode>(
    initialTools.mode,
  );
  const [selectedTools, setSelectedTools] = useState<string[] | null>(
    initialTools.mode === "custom" ? initialTools.selected : null,
  );
  const toolsSupported = agentProfileSupportsTools();
  const {
    data: toolCatalog,
    isError: toolCatalogFailed,
    refetch: refetchToolCatalog,
  } = useToolCatalog({ enabled: toolsSupported });
  // Only a loaded catalog may write `tools`.
  const toolCatalogLoaded = toolCatalog !== undefined;
  const standardToolNames = React.useMemo(
    () =>
      toolCatalog
        ?.filter(({ in_default_set: inDefault, usable }) => inDefault && usable)
        .map(({ name }) => name),
    [toolCatalog],
  );
  /** The server's blurb for a tool, by name. */
  const toolDescriptions = React.useMemo(
    () =>
      new Map(
        (toolCatalog ?? []).map(({ name, description }) => [name, description]),
      ),
    [toolCatalog],
  );
  /** Pickable tools this runtime can run, plus anything the profile stores. */
  const toolPickerCatalog = React.useMemo(() => {
    const items: { name: string; description?: string }[] = (toolCatalog ?? [])
      .filter(({ user_selectable: selectable, usable }) => selectable && usable)
      .map(({ name, description }) => ({ name, description }));
    // Stored names outside the catalog stay selectable so they are kept.
    initialTools.selected.forEach((name) => {
      if (!items.some((item) => item.name === name))
        items.push({ name, description: toolDescriptions.get(name) });
    });
    return items;
  }, [toolCatalog, toolDescriptions, initialTools]);
  const orderedSelectedTools = React.useMemo(
    () =>
      toolPickerCatalog
        .map(({ name }) => name)
        .filter((name) => selectedTools?.includes(name)),
    [toolPickerCatalog, selectedTools],
  );

  // --- System prompt (OpenHands path) ---
  const instructionsSupported = agentProfileSupportsInstructions();
  const initialSystemPrompt = React.useMemo(
    () => readSystemPromptSeed(agentSettingsOverride),
    [agentSettingsOverride],
  );
  const [systemPromptMode, setSystemPromptMode] = useState<SystemPromptMode>(
    initialSystemPrompt.mode,
  );
  const [systemPromptText, setSystemPromptText] = useState(
    initialSystemPrompt.text,
  );

  // --- MCP servers (both variants; a base-model field) ---
  const initialMcpRefs = React.useMemo(
    () => readProfileScope(agentSettingsOverride?.[MCP_SERVER_REFS_KEY]),
    [agentSettingsOverride],
  );
  const [mcpMode, setMcpMode] = useState<ProfileScopeMode>(initialMcpRefs.mode);
  const [selectedMcpServers, setSelectedMcpServers] = useState<string[]>(
    initialMcpRefs.selected,
  );
  const [showAddSkillHelp, setShowAddSkillHelp] = useState(false);
  const configuredMcpNames = React.useMemo(() => {
    if (availableMcpServers) return availableMcpServers;
    return (
      flattenMcpConfig(getSettingsMcpConfig(settings))
        // `name` is optional on the shared type; flattenMcpConfig always sets
        // it from the config key, so narrow rather than assert.
        .filter(
          (server): server is typeof server & { name: string } =>
            typeof server.name === "string",
        )
        .map((server) => ({ name: server.name, description: server.type }))
    );
  }, [availableMcpServers, settings]);
  const mcpCatalog = React.useMemo(() => {
    const configured = configuredMcpNames;
    // A stored ref whose server is gone rides along so the user can clear it:
    // a dangling ref fails the launch (422 locally; on cloud the never-brick
    // handler swallows it and silently falls back to unscoped settings).
    const known = new Set(configured.map(({ name }) => name));
    return [
      ...configured,
      ...initialMcpRefs.selected
        .filter((name) => !known.has(name))
        .map((name) => ({ name, description: null as string | null })),
    ];
  }, [configuredMcpNames, initialMcpRefs]);
  const orderedSelectedMcpServers = React.useMemo(
    () =>
      mcpCatalog
        .map(({ name }) => name)
        .filter((name) => selectedMcpServers.includes(name)),
    [mcpCatalog, selectedMcpServers],
  );
  // --- Skills (OpenHands; the selection a profile launch loads) ---
  const skillsSupported = agentProfileSupportsSkills();
  const {
    data: skillCatalog,
    isError: skillCatalogFailed,
    refetch: refetchSkillCatalog,
  } = useSkillCatalog({ enabled: skillsSupported });
  const isPublicSkill = React.useMemo(
    () => publicSkillTest(skillCatalog),
    [skillCatalog],
  );
  const storedPublicSkills = agentSettingsOverride?.public_skills;
  const hasStoredSkillList = Array.isArray(storedPublicSkills);
  const initialSkills = React.useMemo<SkillEnablement | undefined>(() => {
    const disabled = agentSettingsOverride?.disabled_skills;
    const stored = {
      public_skills: hasStoredSkillList
        ? (storedPublicSkills as string[])
        : null,
      disabled_skills: Array.isArray(disabled) ? (disabled as string[]) : [],
    };
    if (hasStoredSkillList) return profileSkillEnablement(stored);
    // No stored list means every catalog skill, which only the catalog can name.
    if (!skillCatalog) return undefined;
    return profileSkillEnablement(
      stored,
      skillCatalog
        .filter((skill) => skill.origin === "public")
        .map((skill) => skill.name),
    );
  }, [
    agentSettingsOverride,
    hasStoredSkillList,
    storedPublicSkills,
    skillCatalog,
  ]);
  const [editedSkills, setEditedSkills] = useState<SkillEnablement | null>(
    null,
  );
  const currentSkills = editedSkills ?? initialSkills;
  const enabledSkillNames = React.useMemo(() => {
    if (!skillCatalog || !currentSkills) return [];
    const isEnabled = buildSkillEnablementFilter(currentSkills, isPublicSkill);
    return skillCatalog
      .map((skill) => skill.name)
      .filter((name) => isEnabled(name));
  }, [skillCatalog, currentSkills, isPublicSkill]);
  const toggleProfileSkill = useCallback(
    (name: string, enabled: boolean) =>
      setEditedSkills((previous) => {
        const base = previous ?? initialSkills;
        return base
          ? toggleSkill(base, name, enabled, isPublicSkill)
          : previous;
      }),
    [initialSkills, isPublicSkill],
  );
  // A seeded or stored list is written back; an unset one only once edited.
  const skillsToSave = skillsSupported
    ? (editedSkills ?? (hasStoredSkillList ? initialSkills : undefined))
    : undefined;
  const skillsDirty =
    editedSkills !== null &&
    initialSkills !== undefined &&
    !sameSkillSelection(editedSkills, initialSkills);

  // --- Secret scope (both variants; a base-model field) ---
  const useLocalSecretCatalog =
    cloudSecretOptions === undefined && agentProfileSupportsSecretRefs();
  const secretRefsSupportedOnProfile =
    useLocalSecretCatalog || cloudSecretOptions !== undefined;
  const { data: savedSecrets } = useSearchSecrets({
    enabled: secretRefsSupportedOnProfile,
  });
  const availableSecrets = cloudSecretOptions ?? savedSecrets;
  const cloudSystemSecrets = React.useMemo(
    () =>
      cloudSecretOptions === undefined
        ? []
        : (savedSecrets ?? []).filter((secret) => secret.system_managed),
    [cloudSecretOptions, savedSecrets],
  );
  const canAddSecret = useLocalSecretCatalog || Boolean(onCloudSecretAdded);
  const initialSecretRefs = React.useMemo(
    () => readProfileScope(agentSettingsOverride?.[SECRET_REFS_KEY]),
    [agentSettingsOverride],
  );
  const [secretsMode, setSecretsMode] = useState<ProfileScopeMode>(
    initialSecretRefs.mode,
  );
  const [selectedSecrets, setSelectedSecrets] = useState<string[]>(
    initialSecretRefs.selected,
  );
  const [deletedSecrets, setDeletedSecrets] = useState<string[]>([]);
  // Scoping is strict server-side — nothing is added back — so an ACP profile
  // that omits its provider credential simply fails to authenticate. Keep the
  // names selected by default rather than re-adding them behind the user's
  // back: a visible checkbox they can still clear, not a hidden rule.
  const addProviderSecrets = useCallback(
    (providerKey: string) =>
      setSelectedSecrets((prev) => {
        const names = getAcpProviderSecrets(providerKey).map(
          ({ name }) => name,
        );
        const missing = names.filter((name) => !prev.includes(name));
        return missing.length ? [...prev, ...missing] : prev;
      }),
    [],
  );

  // A ref to a server that no longer exists 422s the launch, so surface it
  // while the user can still fix it.
  const danglingMcpRefs = React.useMemo(
    () =>
      mcpMode === "custom"
        ? orderedSelectedMcpServers.filter(
            (name) =>
              !configuredMcpNames.some((server) => server.name === name),
          )
        : [],
    [mcpMode, orderedSelectedMcpServers, configuredMcpNames],
  );

  // --- ACP path ---
  const [agentType, setAgentType] = useState<AgentType>("openhands");
  const [commandText, setCommandText] = useState("");
  const [acpModel, setAcpModel] = useState("");
  const [acpEffort, setAcpEffort] = useState("");
  const [isCustomAcpModel, setIsCustomAcpModel] = useState(false);

  // ACP credentials live alongside the agent spec, so the form owns the
  // credential form and hands it to the editor's Save. Called unconditionally
  // (no-ops to empty fields for a non-ACP / custom command) to keep hook order
  // stable across the ``isLoading`` early-return below; ``detectPreset`` is a
  // cheap pure lookup.
  const acpPresetForCreds =
    agentType === "acp" ? detectPreset(commandText, acpProviders) : null;
  const acpCredentialForm = useAcpCredentialForm(
    acpPresetForCreds && acpPresetForCreds !== ACP_CUSTOM_PRESET_KEY
      ? acpPresetForCreds
      : null,
  );

  // Available provider credentials must remain visible when deselected, even
  // before their values are saved. Stored references also survive deletion.
  const secretCatalog = React.useMemo(() => {
    const known = new Set(cloudSystemSecrets.map(({ name }) => name));
    const saved = (availableSecrets ?? [])
      .filter(({ name }) => {
        // Profile references are name-based, even when Cloud lists both scopes.
        if (known.has(name) || deletedSecrets.includes(name)) return false;
        known.add(name);
        return true;
      })
      .map(({ name, description }) => ({
        name,
        description: description ?? null,
      }));
    return [
      ...saved,
      ...[
        ...new Set([
          ...initialSecretRefs.selected,
          ...selectedSecrets,
          ...acpCredentialForm.fields.map(({ name }) => name),
        ]),
      ]
        .filter((name) => !known.has(name) && !deletedSecrets.includes(name))
        .map((name) => ({ name, description: null as string | null })),
    ];
  }, [
    availableSecrets,
    cloudSystemSecrets,
    initialSecretRefs,
    selectedSecrets,
    deletedSecrets,
    acpCredentialForm.fields,
  ]);
  const orderedSelectedSecrets = React.useMemo(
    () =>
      secretCatalog
        .map(({ name }) => name)
        .filter((name) => selectedSecrets.includes(name)),
    [secretCatalog, selectedSecrets],
  );

  const [loadedSnapshot, setLoadedSnapshot] = useState<AgentSettingsSnapshot>(
    EMPTY_AGENT_SETTINGS_SNAPSHOT,
  );

  useEffect(() => {
    const kind = agentSettingsOverride?.agent_kind;

    if (kind === "acp") {
      setAgentType("acp");

      const rawAcpServer = agentSettingsOverride?.acp_server;
      const acpServer =
        typeof rawAcpServer === "string" ? rawAcpServer : undefined;
      const provider = getAcpProvider(acpServer);
      const storedCommand = toStringArray(agentSettingsOverride?.acp_command);
      const effectiveBaseCommand =
        storedCommand.length > 0
          ? storedCommand
          : (provider?.default_command ?? []);
      const tokens = [
        ...effectiveBaseCommand,
        ...toStringArray(agentSettingsOverride?.acp_args),
      ];
      const renderedCommandText =
        tokens.length > 0 ? formatCommand(tokens) : "";
      setCommandText(renderedCommandText);

      const savedModel = agentSettingsOverride?.acp_model;
      const normalizedSavedModel =
        typeof savedModel === "string" ? savedModel.trim() : "";
      const nextAcpModel =
        normalizedSavedModel || getAcpPreferredDefaultModel(acpServer) || "";
      const nextIsCustomAcpModel = !!normalizedSavedModel && !provider;
      const nextAcpEffort = acpEffortOf(agentSettingsOverride) ?? "";
      setAcpModel(nextAcpModel);
      setIsCustomAcpModel(nextIsCustomAcpModel);
      setAcpEffort(nextAcpEffort);
      setLoadedSnapshot({
        agentType: "acp",
        commandText: renderedCommandText,
        acpModel: nextAcpModel,
        isCustomAcpModel: nextIsCustomAcpModel,
        acpEffort: nextAcpEffort,
      });
    } else {
      setAgentType("openhands");
      setCommandText("");
      setAcpModel("");
      setIsCustomAcpModel(false);
      setAcpEffort("");
      setLoadedSnapshot(EMPTY_AGENT_SETTINGS_SNAPSHOT);
    }
  }, [agentSettingsOverride]);

  useEffect(() => {
    setSystemPromptMode(initialSystemPrompt.mode);
    setSystemPromptText(initialSystemPrompt.text);
  }, [initialSystemPrompt]);

  // Sync the MCP scope when settings reload
  useEffect(() => {
    setMcpMode(initialMcpRefs.mode);
    setSelectedMcpServers(initialMcpRefs.selected);
  }, [initialMcpRefs]);

  // Seed a custom selection from the standard set once the catalog arrives,
  // without replacing edits made while it was pending.
  useEffect(() => {
    if (toolsMode !== "custom" || standardToolNames === undefined) return;
    setSelectedTools(
      (previous) =>
        previous ??
        standardToolNames.filter((name) =>
          toolPickerCatalog.some((entry) => entry.name === name),
        ),
    );
  }, [toolsMode, standardToolNames, toolPickerCatalog]);

  // Sync the tool selection when settings reload
  useEffect(() => {
    setToolsMode(initialTools.mode);
    setSelectedTools(
      initialTools.mode === "custom" ? initialTools.selected : null,
    );
  }, [initialTools]);

  // Sync the secret scope when settings reload
  useEffect(() => {
    setSecretsMode(initialSecretRefs.mode);
    setSelectedSecrets(initialSecretRefs.selected);
  }, [initialSecretRefs]);

  // --- Condenser and verification (OpenHands; stored on the profile) ---
  const [behaviorControls, setBehaviorControls] = useState<
    Partial<Record<ProfileBehaviorSection, SdkSectionSaveControl>>
  >({});
  const behaviorControlHandlers = React.useMemo(
    () =>
      Object.fromEntries(
        PROFILE_BEHAVIOR_BLOCKS.map(({ section }) => [
          section,
          (control: SdkSectionSaveControl) =>
            setBehaviorControls((previous) => ({
              ...previous,
              [section]: control,
            })),
        ]),
      ) as Record<
        ProfileBehaviorSection,
        (control: SdkSectionSaveControl) => void
      >,
    [],
  );
  // A new profile has no stored sections and starts from the global values.
  const storedBehavior = React.useMemo(() => {
    const asRecord = (value: unknown) =>
      value && typeof value === "object" && !Array.isArray(value)
        ? (value as Record<string, unknown>)
        : null;
    return {
      condenser: asRecord(agentSettingsOverride?.condenser),
      verification: asRecord(agentSettingsOverride?.verification),
    };
  }, [agentSettingsOverride]);
  const behaviorInitialValues = React.useMemo(
    () => ({
      condenser: storedBehavior.condenser
        ? toBehaviorFormValues(schema, "condenser", storedBehavior.condenser)
        : undefined,
      verification: storedBehavior.verification
        ? toBehaviorFormValues(
            schema,
            "verification",
            storedBehavior.verification,
          )
        : undefined,
    }),
    [schema, storedBehavior],
  );
  // Open each section on the view its stored values need, not the global one.
  const behaviorInitialView = React.useMemo(
    () =>
      Object.fromEntries(
        PROFILE_BEHAVIOR_BLOCKS.map(({ section }) => {
          const stored = storedBehavior[section];
          return [
            section,
            stored
              ? (current: Settings, filteredSchema: SettingsSchema) =>
                  inferInitialView(
                    {
                      ...current,
                      agent_settings: {
                        ...current.agent_settings,
                        [section]: stored as SettingsValue,
                      },
                    },
                    filteredSchema,
                  )
              : undefined,
          ];
        }),
      ) as Record<
        ProfileBehaviorSection,
        | ((current: Settings, filteredSchema: SettingsSchema) => SettingsView)
        | undefined
      >,
    [storedBehavior],
  );
  const behaviorDirty = Boolean(
    behaviorControls.condenser?.isDirty ||
    behaviorControls.verification?.isDirty,
  );
  const behaviorToSave = (section: ProfileBehaviorSection) => {
    const control = behaviorControls[section];
    if (!control) return undefined;
    if (!control.isDirty && storedBehavior[section]) return undefined;
    return fromBehaviorFormValues(schema, section, control.values);
  };
  // --- Model Router (OpenHands; stored on the profile) ---
  const routerSupported = agentProfileSupportsRouter();
  const { data: metaProfilesData } = useMetaProfiles({
    enabled: routerSupported,
  });
  // On without a name means the server picks the alphabetically first router.
  let initialRouter: string | null = null;
  if (agentSettingsOverride?.enable_classify_and_switch_llm_tool === true) {
    initialRouter =
      typeof agentSettingsOverride.meta_profile_ref === "string"
        ? agentSettingsOverride.meta_profile_ref
        : ROUTER_FIRST_KEY;
  }
  const [router, setRouter] = useState<string | null>(initialRouter);
  useEffect(() => {
    setRouter(initialRouter);
  }, [initialRouter]);
  const routerNames = (metaProfilesData?.meta_profiles ?? []).map(
    ({ name }) => name,
  );
  // A router that no longer exists fails the launch, so keep it visible.
  const routerDangling =
    router !== null &&
    router !== ROUTER_FIRST_KEY &&
    !!metaProfilesData &&
    !routerNames.includes(router);

  // --- Save control ---
  // Ref-backed so the exposed builder/credential fns read the freshest state at
  // call time without re-emitting the control on every keystroke (mirrors
  // ``sdk-section-page``). The body is (re)assigned during render below.
  const buildFieldsRef = useRef<() => AgentProfileFieldsDraft>(() => ({
    agent_kind: "openhands",
    mcp_server_refs: null,
  }));
  const stableBuildFields = useCallback(() => buildFieldsRef.current(), []);
  const credFormRef = useRef(acpCredentialForm);
  credFormRef.current = acpCredentialForm;
  const stableCredSave = useCallback(
    (opts?: { silent?: boolean }) => credFormRef.current.save(opts),
    [],
  );
  const stableCredReset = useCallback(() => credFormRef.current.reset(), []);

  // Validity/kind/dirty are computed here (before the loading early-return) so
  // the emit effect can depend on them; the full ACP derivation lives after it.
  const acpCommandEmpty =
    agentType === "acp" && parseCommand(commandText).length === 0;
  // `mcp_server_refs` lives on the profile base, so it is dirty-tracked for both
  // variants rather than inside the kind-specific branch below.
  const mcpScopeDirty =
    mcpMode !== initialMcpRefs.mode ||
    !sameScopeSelection(orderedSelectedMcpServers, initialMcpRefs.selected);
  // `secret_refs` is a base-model field too, so it is tracked for both variants.
  const secretScopeDirty =
    secretsMode !== initialSecretRefs.mode ||
    !sameScopeSelection(orderedSelectedSecrets, initialSecretRefs.selected);
  const routerDirty = routerSupported && router !== initialRouter;
  const toolSelectionDirty =
    toolsMode !== initialTools.mode ||
    (toolsMode === "custom" &&
      !sameScopeSelection(orderedSelectedTools, initialTools.selected));
  const systemPromptDirty =
    instructionsSupported &&
    (systemPromptMode !== initialSystemPrompt.mode ||
      (systemPromptMode !== "standard" &&
        systemPromptText !== initialSystemPrompt.text));
  const systemPromptMissing =
    agentType === "openhands" &&
    instructionsSupported &&
    systemPromptMode !== "standard" &&
    !systemPromptText.trim();
  const credentialsDirty = acpCredentialForm.isDirty;
  const acpModelDirty =
    commandText !== loadedSnapshot.commandText ||
    acpModel !== loadedSnapshot.acpModel ||
    isCustomAcpModel !== loadedSnapshot.isCustomAcpModel ||
    acpEffort !== loadedSnapshot.acpEffort;
  const isSectionDirty: Record<AgentSectionId, boolean> = {
    identity: agentType !== loadedSnapshot.agentType,
    model: credentialsDirty || (agentType === "acp" && acpModelDirty),
    mcp: mcpScopeDirty,
    secrets: secretScopeDirty,
    router: agentType === "openhands" && routerDirty,
    instructions: agentType === "openhands" && systemPromptDirty,
    tools: agentType === "openhands" && toolSelectionDirty,
    skills: agentType === "openhands" && skillsDirty,
    advanced:
      agentType === "openhands" &&
      (toolConcurrency !== initialToolConcurrency || behaviorDirty),
  };
  // A string, so the save control is only handed over when the set changes.
  const dirtySectionList = AGENT_SECTION_IDS.filter(
    (id) => isSectionDirty[id],
  ).join(",");
  const customToolsUninitialized =
    toolCatalogLoaded &&
    agentType === "openhands" &&
    toolsMode === "custom" &&
    selectedTools === null;
  const invalidSection: AgentSectionId | null = acpCommandEmpty
    ? "model"
    : systemPromptMissing
      ? "instructions"
      : customToolsUninitialized
        ? "tools"
        : null;
  useEffect(() => {
    onSaveControlChange({
      agentType,
      isValid: invalidSection === null,
      invalidSection,
      isDirty: dirtySectionList !== "",
      dirtySections: dirtySectionList
        ? (dirtySectionList.split(",") as AgentSectionId[])
        : [],
      buildAgentProfileFields: stableBuildFields,
      credentials: {
        isDirty: credentialsDirty,
        save: stableCredSave,
        reset: stableCredReset,
      },
    });
  }, [
    onSaveControlChange,
    agentType,
    invalidSection,
    dirtySectionList,
    credentialsDirty,
    stableBuildFields,
    stableCredSave,
    stableCredReset,
  ]);

  const isAcp = agentType === "acp";
  // An OpenHands `default` shares its MCP servers, secrets and skills with the global pages.
  const sharesGlobalPages = isDefaultProfile && !isAcp;
  // Switching `default`'s agent type moves its MCP servers onto or off the
  // MCP page's switches.
  const sharedRef = React.useRef(sharesGlobalPages);
  React.useEffect(() => {
    if (sharedRef.current === sharesGlobalPages) return;
    sharedRef.current = sharesGlobalPages;
    const scope = sharesGlobalPages
      ? readProfileScope(enabledMcpServerRefs(settings))
      : initialMcpRefs;
    setMcpMode(scope.mode);
    setSelectedMcpServers(scope.selected);
  }, [sharesGlobalPages, settings, initialMcpRefs]);
  const commandTokens = parseCommand(commandText);
  const selectedPreset = detectPreset(commandText, acpProviders);
  const selectedProvider = getAcpProvider(selectedPreset);
  const isDefaultProviderCommand =
    !!selectedProvider &&
    commandTokens.join(" ") === selectedProvider.default_command.join(" ");
  const [settledCommandText, setSettledCommandText] = useState(commandText);
  const needsCommandDebounce =
    isAcp &&
    !isDefaultProviderCommand &&
    commandText !== loadedSnapshot.commandText;
  useEffect(() => {
    if (!needsCommandDebounce) {
      setSettledCommandText(commandText);
      return undefined;
    }
    const timer = window.setTimeout(
      () => setSettledCommandText(commandText),
      400,
    );
    return () => window.clearTimeout(timer);
  }, [commandText, needsCommandDebounce]);
  const isCustomCommandSettled =
    !needsCommandDebounce || settledCommandText === commandText;
  const discoveryCommand =
    !isDefaultProviderCommand && isCustomCommandSettled && commandTokens.length
      ? commandTokens
      : undefined;
  const discoveryProviderKey = !isAcp
    ? null
    : isDefaultProviderCommand
      ? selectedPreset
      : discoveryCommand
        ? selectedPreset
        : null;
  const liveModels = useAcpModelDiscovery(discoveryProviderKey, {
    secretRefs:
      secretRefsSupportedOnProfile && secretsMode === "custom"
        ? selectedSecrets
        : null,
    ...(discoveryCommand ? { command: discoveryCommand } : {}),
  });

  if (isLoading) return null;

  const modelSuggestions = buildModelSuggestions(
    liveModels.models,
    isCustomAcpModel ? "" : acpModel,
  );
  const agentDefaultModelLabel = labelForAcpModel(
    liveModels.defaultModelId,
    liveModels.models,
  );
  // Without a preferred model the agent picks its own, so name that choice.
  const offersAgentDefault =
    (!!selectedProvider ||
      (!!discoveryCommand &&
        (liveModels.models.length > 0 || !!liveModels.defaultModelId))) &&
    !getAcpPreferredDefaultModel(selectedPreset);
  const showModelSelector = offersAgentDefault || modelSuggestions.length > 0;
  const modelListHint = (() => {
    if (!selectedProvider || liveModels.isDiscovering) return null;
    if (liveModels.discovery?.error?.code === "ACPAuthRequired") return null;
    if (liveModels.source === "remembered") {
      return {
        testId: "agent-model-list-remembered",
        key: I18nKey.SETTINGS$AGENT_MODEL_LIST_REMEMBERED,
      };
    }
    if (liveModels.source === "none") {
      return {
        testId: "agent-model-list-after-first-conversation",
        key: I18nKey.SETTINGS$AGENT_MODEL_LIST_AFTER_FIRST_CONVERSATION,
      };
    }
    return null;
  })();
  const selectedModelIsSuggestion = modelSuggestions.some(
    ({ id }) => id === acpModel.trim(),
  );
  let selectedModelKey = acpModel;
  if (offersAgentDefault && !isCustomAcpModel && !acpModel.trim()) {
    selectedModelKey = ACP_AGENT_DEFAULT_MODEL_KEY;
  } else if (isCustomAcpModel || !selectedModelIsSuggestion) {
    selectedModelKey = ACP_CUSTOM_MODEL_KEY;
  }
  const effortChoices =
    selectedModelKey === ACP_CUSTOM_MODEL_KEY
      ? []
      : liveModels.effortsFor(
          selectedModelKey === ACP_AGENT_DEFAULT_MODEL_KEY
            ? null
            : selectedModelKey,
        );
  // Before the agent reports its levels, keep the stored effort as is.
  const effortToSave =
    !Object.hasOwn(
      liveModels.discovery?.efforts_by_model ?? {},
      selectedModelKey === ACP_AGENT_DEFAULT_MODEL_KEY
        ? (liveModels.defaultModelId ?? "")
        : selectedModelKey,
    ) || effortChoices.some(({ value }) => value === acpEffort)
      ? acpEffort
      : "";
  const agentDefaultEffortLabel =
    selectedModelKey === ACP_AGENT_DEFAULT_MODEL_KEY ||
    selectedModelKey === liveModels.defaultModelId
      ? labelForAcpEffort(liveModels.defaultEffort, effortChoices)
      : null;
  const commandPlaceholder =
    formatCommand(acpProviders[0]?.default_command ?? []) ||
    COMMAND_PLACEHOLDER_FALLBACK;

  // Assign the control's field builder from the live render state.
  // The mapping itself lives in the pure `buildAgentProfileFields` (unit-
  // tested); this closure just snapshots the current state. Throws only when
  // called (at save time), never during render.
  buildFieldsRef.current = (): AgentProfileFieldsDraft =>
    buildAgentProfileFields({
      isAcp,
      selectedPreset,
      isDefaultProviderCommand,
      commandTokens,
      acpModel,
      acpEffort: effortToSave,
      loadedAcpEffort: loadedSnapshot.acpEffort,
      toolConcurrencyField,
      toolConcurrency,
      mcpMode,
      selectedMcpServers: orderedSelectedMcpServers,
      secretsMode,
      selectedSecrets: orderedSelectedSecrets,
      secretRefsSupportedOnProfile,
      skillEnablement: skillsToSave,
      toolsMode,
      selectedTools: orderedSelectedTools,
      toolParams: initialTools.params,
      toolCatalogLoaded,
      router: routerDirty ? router : undefined,
      systemPromptMode,
      systemPromptText,
      systemPromptEditable: instructionsSupported,
      condenser: behaviorToSave("condenser"),
      verification: behaviorToSave("verification"),
    });

  const isSaving = acpCredentialForm.isSaving;

  const handleAgentTypeChange = (newType: AgentType) => {
    if (newType === agentType) return;
    setAgentType(newType);
    if (newType === "acp" && !commandText) {
      const preferred = acpProviders[0];
      if (preferred) {
        setCommandText(formatCommand(preferred.default_command));
        setAcpModel(getAcpPreferredDefaultModel(preferred.key) ?? "");
        setIsCustomAcpModel(false);
        if (secretsMode === "custom") addProviderSecrets(preferred.key);
      }
    } else if (
      newType === "acp" &&
      agentType !== "acp" &&
      secretsMode === "custom"
    ) {
      addProviderSecrets(selectedPreset);
    } else if (newType === "openhands") {
      setIsCustomAcpModel(false);
    }
  };

  const configuredServers = flattenMcpConfig(getSettingsMcpConfig(settings));
  const allMcpNames = mcpCatalog.map(({ name }) => name);
  const allSecretNames = secretCatalog.map(({ name }) => name);
  const usedMcpNames =
    mcpMode === "custom" ? orderedSelectedMcpServers : allMcpNames;
  const usedSecretNames =
    secretsMode === "custom" && !sharesGlobalPages
      ? orderedSelectedSecrets
      : allSecretNames;
  const without = (names: string[], name: string) =>
    names.filter((entry) => entry !== name);
  // Switching one item while everything is on narrows from everything, so an
  // open list never shows switches that can't be used.
  const toggleMcpServer = (name: string, checked: boolean) => {
    setMcpMode("custom");
    setSelectedMcpServers(
      checked ? [...usedMcpNames, name] : without(usedMcpNames, name),
    );
  };
  const toggleSecret = (name: string, checked: boolean) => {
    setSecretsMode("custom");
    setSelectedSecrets(
      checked ? [...usedSecretNames, name] : without(usedSecretNames, name),
    );
  };
  const changeSecretsMode = (mode: ProfileScopeMode) => {
    setSecretsMode(mode);
    if (mode === "custom" && isAcp) addProviderSecrets(selectedPreset);
  };
  const changeMcpMode = (mode: ProfileScopeMode) => {
    setMcpMode(mode);
    // Seed a first switch to custom from the default — every configured
    // server — so turning the control on narrows from what the agent had
    // rather than cutting it off from all of them.
    if (mode === "custom" && selectedMcpServers.length === 0)
      setSelectedMcpServers(configuredMcpNames.map(({ name }) => name));
  };

  const pickableToolNames = new Set(toolPickerCatalog.map(({ name }) => name));
  const usedToolNames =
    toolsMode === "custom" ? orderedSelectedTools : (standardToolNames ?? []);
  const toolItems: AgentListItem[] =
    toolsMode === "custom"
      ? toolPickerCatalog
      : [
          ...(standardToolNames ?? [])
            .filter((name) => !pickableToolNames.has(name))
            .map((name) => ({
              name,
              description: toolDescriptions.get(name),
              isLocked: true,
              badge: t(I18nKey.SETTINGS$AGENT_EDITOR_ALWAYS_ON),
            })),
          ...toolPickerCatalog,
        ];
  const toggleTool = (name: string, checked: boolean) => {
    const from = usedToolNames.filter((entry) => pickableToolNames.has(entry));
    setToolsMode("custom");
    setSelectedTools(checked ? [...from, name] : without(from, name));
  };

  const agentTypeLabel = t(
    isAcp
      ? I18nKey.SETTINGS$AGENT_TYPE_ACP
      : I18nKey.SETTINGS$AGENT_TYPE_OPENHANDS,
  );
  const systemPromptLabels: Record<SystemPromptMode, string> = {
    standard: t(I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_STANDARD),
    append: t(I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_APPEND),
    custom: t(I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_CUSTOM),
  };
  const acpModelSummary =
    acpModel.trim() ||
    (agentDefaultModelLabel
      ? t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT_IS, {
          model: agentDefaultModelLabel,
        })
      : t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT));

  const sections = Object.fromEntries(
    AGENT_SECTION_IDS.map((id) => [
      id,
      {
        title: t(AGENT_SECTION_TITLE_KEYS[id]),
        icon: SECTION_ICONS[id],
        isOptional: isCreatingProfile && id !== "identity" && id !== "model",
        isOpen: openSections.includes(id),
        isDirty: isSectionDirty[id] || callerDirtySections.includes(id),
        onOpenChange: (open: boolean) =>
          onOpenSectionsChange(
            AGENT_SECTION_IDS.filter((entry) =>
              entry === id ? open : openSections.includes(entry),
            ),
          ),
      },
    ]),
  ) as Record<
    AgentSectionId,
    Pick<
      React.ComponentProps<typeof AgentEditorSection>,
      "title" | "icon" | "isOpen" | "isOptional" | "isDirty" | "onOpenChange"
    >
  >;

  const acpModelSection = (
    <div className="flex flex-col gap-5">
      <SettingsDropdownInput
        testId="agent-preset-selector"
        name="agent-preset"
        isClearable={false}
        label={t(I18nKey.SETTINGS$AGENT_PRESET)}
        items={[
          ...acpProviders.map((provider) => ({
            key: provider.key,
            label: provider.display_name,
          })),
          {
            key: ACP_CUSTOM_PRESET_KEY,
            label: t(I18nKey.SETTINGS$AGENT_PRESET_CUSTOM),
          },
        ]}
        selectedKey={selectedPreset}
        onSelectionChange={(key) => {
          if (!key) return;
          const preset = String(key);
          const provider = getAcpProvider(preset);
          if (provider) {
            setCommandText(formatCommand(provider.default_command));
            setAcpModel(getAcpPreferredDefaultModel(preset) ?? "");
            setIsCustomAcpModel(false);
            if (secretsMode === "custom" && preset !== selectedPreset) {
              addProviderSecrets(preset);
            }
          } else if (preset === ACP_CUSTOM_PRESET_KEY) {
            // Clear command + model: the previous provider's default
            // command would otherwise make detectPreset(commandText)
            // re-match it on the next render and snap the dropdown back
            // off "Custom". Clearing model also prevents leaking e.g.
            // ``claude-opus-4-7`` into ``acp_model`` for an unrelated
            // wrapper.
            setCommandText("");
            setAcpModel("");
            setIsCustomAcpModel(true);
          }
        }}
      />

      <div className="flex flex-col gap-2.5">
        <Typography.Text size="sm">
          {t(I18nKey.SETTINGS$AGENT_COMMAND)}
        </Typography.Text>
        <textarea
          data-testid="agent-command-input"
          className="bg-tertiary border border-border-input dark:border-acp-settings-muted rounded-sm p-2 text-sm font-mono text-contrast placeholder:text-text-dim dark:placeholder:text-acp-settings-muted min-h-15 resize-y focus:outline-none focus:border-contrast dark:focus:border-contrast"
          value={commandText}
          placeholder={commandPlaceholder}
          onChange={(e) => {
            const nextCommandText = e.target.value;
            // Keep the model selector in sync with the command being
            // typed. Editing the command into a *different* provider — or
            // into a custom command — must drop the previous provider's
            // model, or Save would silently persist e.g.
            // ``claude-opus-4-7`` against a Codex / custom wrapper. The
            // preset dropdown already does this; the textarea is the other
            // way a user changes provider, so it needs the same
            // reconciliation. Gated on the *detected preset* actually
            // changing, so it never clobbers a model the user is editing
            // within the same provider.
            const prevPreset = detectPreset(commandText, acpProviders);
            const nextPreset = detectPreset(nextCommandText, acpProviders);
            if (nextPreset !== prevPreset) {
              setAcpModel(getAcpPreferredDefaultModel(nextPreset) ?? "");
              setIsCustomAcpModel(false);
              if (secretsMode === "custom") addProviderSecrets(nextPreset);
            }
            setCommandText(nextCommandText);
          }}
        />
        <Typography.Text
          size="xs"
          className="text-text-dim dark:text-acp-settings-muted"
        >
          {t(I18nKey.SETTINGS$AGENT_COMMAND_HINT)}
        </Typography.Text>
      </div>
      {selectedPreset !== ACP_CUSTOM_PRESET_KEY && (
        <>
          <hr className="border-divider dark:border-acp-settings-divider" />
          <AcpCredentialsSection
            form={acpCredentialForm}
            providerKey={selectedPreset}
            loginRejected={
              liveModels.discovery?.error?.code === "ACPAuthRequired"
            }
          />
          <hr className="border-divider dark:border-acp-settings-divider" />
        </>
      )}
      <div className="flex flex-col gap-1.5">
        {showModelSelector && (
          <SettingsDropdownInput
            testId="agent-model-selector"
            name="agent-model"
            isClearable={false}
            label={t(I18nKey.SETTINGS$AGENT_MODEL)}
            items={[
              ...(offersAgentDefault
                ? [
                    {
                      key: ACP_AGENT_DEFAULT_MODEL_KEY,
                      label: agentDefaultModelLabel
                        ? t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT_IS, {
                            model: agentDefaultModelLabel,
                          })
                        : t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT),
                    },
                  ]
                : []),
              ...modelSuggestions.map((model) => ({
                key: model.id,
                label:
                  !offersAgentDefault && model.id === liveModels.defaultModelId
                    ? t(I18nKey.SETTINGS$AGENT_MODEL_IS_AGENT_DEFAULT, {
                        model: model.label,
                      })
                    : model.label,
              })),
              {
                key: ACP_CUSTOM_MODEL_KEY,
                label: t(I18nKey.SETTINGS$AGENT_PRESET_CUSTOM),
              },
            ]}
            selectedKey={selectedModelKey}
            onSelectionChange={(key) => {
              if (!key) return;
              const modelKey = String(key);
              if (modelKey === ACP_CUSTOM_MODEL_KEY) {
                setIsCustomAcpModel(true);
                setAcpModel("");
              } else if (modelKey === ACP_AGENT_DEFAULT_MODEL_KEY) {
                setIsCustomAcpModel(false);
                setAcpModel("");
              } else {
                setIsCustomAcpModel(false);
                setAcpModel(modelKey);
              }
            }}
          />
        )}
        {effortChoices.length > 0 && (
          <SettingsDropdownInput
            testId="agent-effort-selector"
            name="agent-effort"
            isClearable={false}
            label={t(I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL)}
            items={[
              {
                key: ACP_AGENT_DEFAULT_EFFORT_KEY,
                label: agentDefaultEffortLabel
                  ? t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT_IS, {
                      model: agentDefaultEffortLabel,
                    })
                  : t(I18nKey.SETTINGS$AGENT_MODEL_AGENT_DEFAULT),
              },
              ...effortChoices.map(({ value, label }) => ({
                key: value,
                label,
              })),
            ]}
            selectedKey={effortToSave || ACP_AGENT_DEFAULT_EFFORT_KEY}
            onSelectionChange={(key) => {
              if (!key) return;
              const effortKey = String(key);
              setAcpEffort(
                effortKey === ACP_AGENT_DEFAULT_EFFORT_KEY ? "" : effortKey,
              );
            }}
          />
        )}
        {selectedModelKey === ACP_CUSTOM_MODEL_KEY && (
          <SettingsInput
            testId="agent-model-input"
            label={
              showModelSelector
                ? t(I18nKey.SETTINGS$AGENT_CUSTOM_MODEL)
                : t(I18nKey.SETTINGS$AGENT_MODEL)
            }
            type="text"
            className="w-full"
            value={acpModel}
            showOptionalTag
            onChange={(value) => {
              setAcpModel(value);
            }}
          />
        )}
        {liveModels.isDiscovering && selectedProvider && (
          <Typography.Text
            testId="agent-model-discovering"
            size="xs"
            className="text-text-dim dark:text-acp-settings-muted"
          >
            {t(I18nKey.SETTINGS$AGENT_MODEL_DISCOVERING, {
              agent: selectedProvider.display_name,
            })}
          </Typography.Text>
        )}
        {liveModels.discovery?.error?.code === "ACPAuthRequired" &&
          selectedProvider && (
            <Typography.Text
              testId="agent-model-discovery-needs-auth"
              size="xs"
              className="text-text-dim dark:text-acp-settings-muted"
            >
              {t(I18nKey.SETTINGS$AGENT_MODEL_DISCOVERY_NEEDS_AUTH, {
                agent: selectedProvider.display_name,
              })}
            </Typography.Text>
          )}
        {modelListHint && selectedProvider && (
          <Typography.Text
            testId={modelListHint.testId}
            size="xs"
            className="text-text-dim dark:text-acp-settings-muted"
          >
            {t(modelListHint.key, { agent: selectedProvider.display_name })}
          </Typography.Text>
        )}
        <Typography.Text
          size="xs"
          className="text-text-dim dark:text-acp-settings-muted"
        >
          {t(I18nKey.SETTINGS$AGENT_MODEL_HINT)}
        </Typography.Text>
      </div>
    </div>
  );

  return (
    <div
      data-testid="agent-settings-screen"
      className="@container flex min-w-0 flex-col gap-4"
    >
      <div className="divide-y divide-border overflow-hidden rounded-xl border border-border">
        <AgentEditorSection
          {...sections.identity}
          testId="agent-identity-section"
          summary={
            <SectionSummary
              text={profileName || agentTypeLabel}
              detail={profileName ? agentTypeLabel : null}
            />
          }
        >
          {profileNameField}
          <div className="flex flex-col gap-2.5">
            <span className="text-sm">{t(I18nKey.SETTINGS$NAV_AGENT)}</span>
            <AgentChoiceCards<AgentType>
              testId="agent-type-selector"
              optionTestId="agent-type-selector-option"
              label={t(I18nKey.SETTINGS$NAV_AGENT)}
              value={agentType}
              onChange={handleAgentTypeChange}
              choices={[
                {
                  value: "openhands",
                  label: t(I18nKey.SETTINGS$AGENT_TYPE_OPENHANDS),
                },
                { value: "acp", label: t(I18nKey.SETTINGS$AGENT_TYPE_ACP) },
              ]}
            />
          </div>
        </AgentEditorSection>

        <AgentEditorSection
          {...sections.model}
          testId="agent-model-section"
          summary={
            isAcp ? (
              <SectionSummary
                text={
                  selectedProvider?.display_name ??
                  t(I18nKey.SETTINGS$AGENT_PRESET_CUSTOM)
                }
                detail={acpModelSummary}
              />
            ) : (
              llmSummary
            )
          }
        >
          {isAcp ? acpModelSection : llmPicker}
        </AgentEditorSection>

        {!isAcp && routerSupported ? (
          <AgentEditorSection
            {...sections.router}
            testId="agent-model-router-section"
            summary={
              <SectionSummary
                text={
                  router === null
                    ? t(I18nKey.SETTINGS$AGENT_PROFILE_ROUTER_OFF)
                    : router === ROUTER_FIRST_KEY
                      ? t(I18nKey.SETTINGS$AGENT_PROFILE_ROUTER_FIRST)
                      : router
                }
              />
            }
          >
            <div
              className="flex flex-col gap-4"
              data-testid="agent-settings-router"
            >
              {routerDangling ? (
                <Typography.Text
                  testId="agent-settings-router-dangling"
                  size="sm"
                  className="text-feedback-error"
                >
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_ROUTER_DANGLING, {
                    name: router,
                  })}
                </Typography.Text>
              ) : null}
              <Typography.Text size="sm" className="text-tertiary-alt">
                {t(I18nKey.SETTINGS$AGENT_PROFILE_ROUTER_HINT)}
              </Typography.Text>
              <MetaLlmSettingsView
                embedded
                selectedRouter={router}
                showFirstRouter={initialRouter === ROUTER_FIRST_KEY}
                missingRouter={routerDangling ? router : null}
                onSelected={setRouter}
                onCreated={setRouter}
                onDeleted={(name) =>
                  setRouter((current) => (current === name ? null : current))
                }
              />
            </div>
          </AgentEditorSection>
        ) : null}

        {!isAcp && instructionsSupported ? (
          <AgentEditorSection
            {...sections.instructions}
            testId="agent-instructions-section"
            summary={
              <SectionSummary
                text={systemPromptLabels[systemPromptMode]}
                detail={
                  systemPromptMode === "standard" ? null : systemPromptText
                }
              />
            }
          >
            <AgentChoiceCards<SystemPromptMode>
              testId="agent-settings-system-prompt-mode"
              label={t(I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT)}
              value={systemPromptMode}
              isDisabled={isSaving}
              onChange={setSystemPromptMode}
              choices={[
                {
                  value: "standard",
                  label: systemPromptLabels.standard,
                  description: t(
                    I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_STANDARD_HINT,
                  ),
                },
                {
                  value: "append",
                  label: systemPromptLabels.append,
                  description: t(
                    I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_APPEND_HINT,
                  ),
                },
                {
                  value: "custom",
                  label: systemPromptLabels.custom,
                  description: t(
                    I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_CUSTOM_HINT,
                  ),
                },
              ]}
            />
            {systemPromptMode !== "standard" ? (
              <textarea
                data-testid="agent-settings-system-prompt"
                aria-label={t(I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT)}
                className={cn(
                  formControlMultilineFieldClassName,
                  "min-h-48 font-mono placeholder:italic",
                  "disabled:bg-surface-raised disabled:border-border-subtle",
                )}
                value={systemPromptText}
                maxLength={SYSTEM_PROMPT_MAX_LENGTH}
                placeholder={t(
                  systemPromptMode === "custom"
                    ? I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_PLACEHOLDER
                    : I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_APPEND_PLACEHOLDER,
                )}
                disabled={isSaving}
                onChange={(e) => setSystemPromptText(e.target.value)}
              />
            ) : null}
            {systemPromptMissing ? (
              <Typography.Text
                testId="agent-settings-system-prompt-required"
                size="sm"
                className="text-feedback-error"
              >
                {t(I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_REQUIRED)}
              </Typography.Text>
            ) : null}
          </AgentEditorSection>
        ) : null}

        {!isAcp && toolsSupported ? (
          <AgentEditorSection
            {...sections.tools}
            testId="agent-tools-section"
            summary={
              <SectionSummary
                text={
                  toolsMode === "standard"
                    ? t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_STANDARD)
                    : undefined
                }
                names={usedToolNames}
              />
            }
          >
            <AgentChoiceCards<ProfileScopeMode>
              testId="agent-settings-tools-mode"
              label={t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS)}
              value={toolsMode}
              isDisabled={isSaving || standardToolNames === undefined}
              onChange={setToolsMode}
              choices={[
                {
                  value: "standard",
                  label: t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_STANDARD),
                  description: t(
                    I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_STANDARD_HINT,
                  ),
                },
                {
                  value: "custom",
                  label: t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_CHOOSE),
                  description: t(
                    I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_CHOOSE_HINT,
                  ),
                },
              ]}
            />
            {toolCatalogFailed && standardToolNames === undefined ? (
              <div
                className="flex flex-wrap items-center gap-2"
                data-testid="agent-settings-tools-load-failed"
              >
                <Typography.Text size="sm" className="text-feedback-error">
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_LOAD_FAILED)}{" "}
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_KEPT_ON_SAVE)}
                </Typography.Text>
                <BrandButton
                  testId="agent-settings-tools-retry"
                  type="button"
                  variant="secondary"
                  onClick={() => refetchToolCatalog()}
                >
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_RETRY)}
                </BrandButton>
              </div>
            ) : (
              <AgentItemList
                testId="agent-settings-tool"
                searchLabel={t(I18nKey.SETTINGS$AGENT_EDITOR_SEARCH_TOOLS)}
                items={toolItems}
                selected={usedToolNames}
                isDisabled={isSaving || !toolCatalogLoaded}
                onToggle={toggleTool}
              />
            )}
          </AgentEditorSection>
        ) : null}

        {!isAcp && skillsSupported ? (
          <AgentEditorSection
            {...sections.skills}
            testId="agent-settings-skills-section"
            summary={<SectionSummary names={enabledSkillNames} />}
          >
            <Typography.Text
              testId={
                sharesGlobalPages
                  ? "agent-settings-skills-default-note"
                  : undefined
              }
              size="sm"
              className="text-tertiary-alt"
            >
              {t(
                sharesGlobalPages
                  ? I18nKey.SETTINGS$AGENT_PROFILE_DEFAULT_SKILLS_NOTE
                  : I18nKey.SETTINGS$AGENT_PROFILE_SKILLS_HINT,
              )}
            </Typography.Text>
            {skillCatalog && currentSkills && skillCatalog.length > 0 ? (
              <AgentItemList
                testId="agent-settings-skills"
                searchLabel={t(I18nKey.SETTINGS$SKILLS_SEARCH_PLACEHOLDER)}
                items={skillCatalog.map((skill) => ({
                  name: skill.name,
                  description: skill.description,
                  badge: t(
                    skill.origin === "public"
                      ? I18nKey.SETTINGS$SKILL_ORIGIN_PUBLIC
                      : I18nKey.SETTINGS$SKILL_ORIGIN_USER,
                  ),
                  searchText: skill.triggers?.join(" "),
                }))}
                selected={enabledSkillNames}
                isDisabled={isSaving}
                onToggle={toggleProfileSkill}
              />
            ) : null}
            {skillCatalogFailed ? (
              <div
                className="flex flex-wrap items-center gap-2"
                data-testid="agent-settings-skills-load-failed"
              >
                <Typography.Text size="sm" className="text-feedback-error">
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_SKILLS_LOAD_FAILED)}
                </Typography.Text>
                <BrandButton
                  testId="agent-settings-skills-retry"
                  type="button"
                  variant="secondary"
                  onClick={() => refetchSkillCatalog()}
                >
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_TOOLS_RETRY)}
                </BrandButton>
              </div>
            ) : null}
            <BrandButton
              type="button"
              variant="secondary"
              className="self-start"
              testId="agent-add-skill-help"
              onClick={() => setShowAddSkillHelp(true)}
            >
              {t(I18nKey.SETTINGS$SKILLS_ADD_MODAL_TITLE)}
            </BrandButton>
            {showAddSkillHelp && (
              <AddSkillModal onClose={() => setShowAddSkillHelp(false)} />
            )}
          </AgentEditorSection>
        ) : null}

        <AgentEditorSection
          {...sections.mcp}
          testId="agent-mcp-section"
          summary={
            <SectionSummary
              text={
                mcpMode === "standard" && allMcpNames.length > 0
                  ? t(I18nKey.SETTINGS$AGENT_PROFILE_MCP_ALL)
                  : undefined
              }
              names={usedMcpNames}
            />
          }
        >
          <AgentMcpSection
            items={mcpCatalog.map((item) => ({
              ...item,
              badge: configuredServers.some(
                ({ id, enabled }) => id === item.name && enabled === false,
              )
                ? t(I18nKey.SETTINGS$AGENT_EDITOR_MCP_OFF_IN_SETTINGS)
                : undefined,
            }))}
            servers={configuredServers}
            mode={mcpMode}
            selected={usedMcpNames}
            danglingRefs={danglingMcpRefs}
            isSharedDefault={sharesGlobalPages}
            isDisabled={isSaving}
            onModeChange={changeMcpMode}
            onToggle={toggleMcpServer}
            onServerEnabled={(name) =>
              setSelectedMcpServers((names) =>
                names.includes(name) ? names : [...names, name],
              )
            }
            onServerDeleted={(name) =>
              setSelectedMcpServers((names) => without(names, name))
            }
            onServerRenamed={(from, to) =>
              setSelectedMcpServers((names) =>
                names.map((name) => (name === from ? to : name)),
              )
            }
          />
        </AgentEditorSection>

        {secretRefsSupportedOnProfile ? (
          <AgentEditorSection
            {...sections.secrets}
            testId="agent-secrets-section"
            summary={
              <SectionSummary
                text={
                  secretsMode === "standard" || sharesGlobalPages
                    ? t(I18nKey.SETTINGS$AGENT_PROFILE_SECRETS_ALL)
                    : undefined
                }
                names={usedSecretNames}
              />
            }
          >
            <AgentSecretsSection
              items={secretCatalog}
              systemItems={cloudSystemSecrets}
              managedNames={
                useLocalSecretCatalog
                  ? (savedSecrets ?? []).map(({ name }) => name)
                  : []
              }
              mode={secretsMode}
              selected={usedSecretNames}
              isSharedDefault={sharesGlobalPages}
              isDisabled={isSaving}
              canAdd={canAddSecret}
              reservedNames={
                cloudSecretOptions === undefined
                  ? undefined
                  : [
                      CLOUD_SYSTEM_API_KEY_NAME,
                      ...cloudSecretOptions.map(({ name }) => name),
                    ]
              }
              onModeChange={changeSecretsMode}
              onToggle={toggleSecret}
              onAdded={(name) => {
                onCloudSecretAdded?.();
                setDeletedSecrets((deleted) => without(deleted, name));
                if (selectAddedSecretOnSave && secretsMode === "custom")
                  setSelectedSecrets((names) => [...new Set([...names, name])]);
              }}
              onRenamed={(from, to) => {
                setDeletedSecrets((deleted) => [...without(deleted, to), from]);
                setSelectedSecrets((names) =>
                  names.map((name) => (name === from ? to : name)),
                );
              }}
              onDeleted={(name) => {
                setSelectedSecrets((names) => without(names, name));
                setDeletedSecrets((deleted) => [...deleted, name]);
              }}
            />
          </AgentEditorSection>
        ) : null}

        {!isAcp ? (
          <AgentEditorSection
            {...sections.advanced}
            testId="agent-advanced-section"
            keepMounted
            summary={
              <SectionSummary
                names={[
                  ...(toolConcurrencyField
                    ? [
                        `${resolveSchemaFieldLabel(t, toolConcurrencyField.key, toolConcurrencyField.label)}: ${toolConcurrency}`,
                      ]
                    : []),
                  ...PROFILE_BEHAVIOR_BLOCKS.map(({ titleKey }) => t(titleKey)),
                ]}
              />
            }
          >
            {toolConcurrencyField ? (
              <SchemaField
                field={toolConcurrencyField}
                value={toolConcurrency}
                isDisabled={isSaving}
                onChange={setEditedToolConcurrency}
              />
            ) : null}
            {PROFILE_BEHAVIOR_BLOCKS.map(({ section, titleKey }) => (
              <div
                key={section}
                className="flex flex-col gap-2.5"
                data-testid={`agent-settings-${section}`}
              >
                <h4 className="text-sm font-medium text-contrast">
                  {t(titleKey)}
                </h4>
                <SdkSectionPage
                  settingsSources={[
                    {
                      settingsSource: "agent_settings",
                      sectionKeys: [section],
                      excludeKeys: GLOBAL_BEHAVIOR_FIELD_KEYS,
                    },
                  ]}
                  embedded
                  hideSaveButton
                  markInitialOverridesDirty={false}
                  initialValueOverrides={behaviorInitialValues[section]}
                  getInitialView={behaviorInitialView[section]}
                  onSaveControlChange={behaviorControlHandlers[section]}
                  testId={`agent-settings-${section}-fields`}
                />
              </div>
            ))}
          </AgentEditorSection>
        ) : null}
      </div>
      {isAcp ? (
        <Typography.Text
          testId="agent-acp-note"
          size="sm"
          className="text-tertiary-alt"
        >
          {t(I18nKey.SETTINGS$AGENT_EDITOR_ACP_NOTE)}
        </Typography.Text>
      ) : null}
    </div>
  );
}

/**
 * Legacy `/settings/agent` route. Settings → Agent is now the Agent Profile
 * library (`/agents`), whose editor reuses the named
 * `AgentSettingsScreen` export below; this global-agent-form route is retired
 * and redirects there so old links/bookmarks keep working.
 *
 * Note: This is a route file; only the router should import the default export.
 * React Router's Vite plugin wraps a route's default export with
 * `withComponentProps`, which invokes it with route props and drops any props
 * passed by a parent — so the Agent-profile editor MUST import the named
 * `AgentSettingsScreen` export instead, or `agentSettingsOverride` /
 * `onSaveControlChange` never arrive. Mirrors `LlmSettingsRoute`.
 */
export default function AgentSettingsRoute() {
  return <Navigate to="/agents" replace />;
}
