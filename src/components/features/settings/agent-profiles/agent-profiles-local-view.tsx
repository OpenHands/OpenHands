import { useCallback, useMemo, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { Info, Pencil, Trash2 } from "lucide-react";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { ensureDefaultAgentProfileMigrated } from "#/hooks/use-migrate-default-agent-profile";
import { useTranslation } from "react-i18next";
import { AgentProfilesManager } from "./agent-profiles-manager";
import { ProfileChoiceList } from "./profile-choice-list";
import { ProviderConnectionsSection } from "./provider-connections-section";
import { mergeAgentProfileSaveInput } from "./merge-agent-profile-save-input";
import { newProfileSeed } from "./new-profile-seed";
import { ProfileNameInput } from "#/components/features/settings/llm-profiles/profile-name-input";
import { LlmSettingsLocalView } from "#/components/features/settings/llm-profiles/llm-settings-local-view";
import { DeleteProfileModal } from "#/components/features/settings/llm-profiles/delete-profile-modal";
import { ApiKeyModalBase } from "#/components/features/settings/api-key-modal-base";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsSwitch } from "#/components/features/settings/settings-switch";
import { useCanManageOrgProfiles } from "#/hooks/use-can-manage-org-profiles";
import { useUnifiedAgentProfilesAvailability } from "#/hooks/use-agent-profile-availability";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import {
  AgentSettingsScreen,
  type AgentSettingsSaveControl,
} from "#/routes/agent-settings";
import AgentProfilesService, {
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME,
  type AgentProfile,
  type AgentProfileSummary,
  type AgentProfileSaveInput,
} from "#/api/agent-profiles-service/agent-profiles-service.api";
import { useSaveAgentProfile } from "#/hooks/mutation/use-save-agent-profile";
import { useRenameAgentProfile } from "#/hooks/mutation/use-rename-agent-profile";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useAgentProfileLaunchOptions } from "#/hooks/query/use-agent-profile-launch-options";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import { useSettings } from "#/hooks/query/use-settings";
import {
  displayErrorToast,
  displaySuccessToast,
} from "#/utils/custom-toast-handlers";
import { I18nKey } from "#/i18n/declaration";
import { isProfileNameValid } from "#/utils/derive-profile-name";
import { retrieveAxiosErrorMessage } from "#/utils/retrieve-axios-error-message";
import { SettingsValue } from "#/types/settings";
import { BackNavButton } from "#/components/shared/buttons/back-nav-button";
import { settingsListIconActionButtonClassName } from "#/utils/settings-list-classes";
import { Typography } from "#/ui/typography";
import { parseCommand } from "#/utils/acp-command";
import { agentProfileSupportsSkills } from "#/api/agent-profiles-service/profile-field-support";
import {
  defaultSkillEnablement,
  toProfileSkillFields,
} from "#/utils/skill-enablement";
import {
  applyDefaultAgentProfileToGlobal,
  enabledMcpServerRefs,
  sharedDefaultProfileFields,
} from "#/hooks/mutation/sync-agent-profiles";
import type { Settings } from "#/types/settings";

type ViewMode = "list" | "create" | "edit";

type AvailableLlmProfileRefs = string[] | "all";

function orderedLlmProfileRefs(
  refs: Iterable<string>,
  llmProfiles: ProfileInfo[],
): string[] {
  const selected = new Set(Array.from(refs).filter(Boolean));
  return [
    ...llmProfiles
      .map((profile) => profile.name)
      .filter((name) => selected.delete(name)),
    ...selected,
  ];
}

function profileAvailableLlmRefs(
  profile: AgentProfile | null,
  defaultLlmProfileRef: string,
  llmProfiles: ProfileInfo[],
  isLlmProfilesLoading: boolean,
): AvailableLlmProfileRefs {
  if (profile?.agent_kind === "openhands") {
    if (profile.available_llm_profile_refs === "all") return "all";
    const refs = new Set([
      ...(Array.isArray(profile.available_llm_profile_refs)
        ? profile.available_llm_profile_refs
        : []),
      defaultLlmProfileRef,
    ]);
    if (!isLlmProfilesLoading) {
      const live = new Set(llmProfiles.map((llmProfile) => llmProfile.name));
      Array.from(refs).forEach((ref) => {
        if (!live.has(ref)) refs.delete(ref);
      });
      if (defaultLlmProfileRef) refs.add(defaultLlmProfileRef);
    }
    return orderedLlmProfileRefs(refs, llmProfiles);
  }
  return defaultLlmProfileRef ? [defaultLlmProfileRef] : [];
}

function availableLlmRefsForSave(
  refs: AvailableLlmProfileRefs,
  defaultLlmProfileRef: string,
  llmProfiles: ProfileInfo[],
): AvailableLlmProfileRefs {
  if (refs === "all") return "all";
  return orderedLlmProfileRefs(
    new Set([...refs, defaultLlmProfileRef]),
    llmProfiles,
  );
}

function defaultLlmRefForAvailable(
  refs: AvailableLlmProfileRefs,
  fallback: string,
  llmProfiles: ProfileInfo[],
): string {
  if (refs === "all") {
    return llmProfiles.some((profile) => profile.name === fallback)
      ? fallback
      : (llmProfiles[0]?.name ?? fallback);
  }
  const orderedRefs = orderedLlmProfileRefs(refs, llmProfiles);
  return orderedRefs.includes(fallback)
    ? fallback
    : (orderedRefs[0] ?? fallback);
}

function sameAvailableLlmRefs(
  left: AvailableLlmProfileRefs,
  right: AvailableLlmProfileRefs,
): boolean {
  if (left === "all" || right === "all") return left === right;
  return (
    left.length === right.length && left.every((ref, i) => ref === right[i])
  );
}

/**
 * Build the `agent_settings`-shaped seed the embedded {@link AgentSettingsScreen}
 * consumes for an existing profile. The stored ACP command is a shell string;
 * the form's init logic expects a token array, so split it here.
 */
function toAgentSettingsOverride(
  profile: AgentProfile,
): Record<string, SettingsValue> {
  const secretRefs = profile.secret_refs ?? null;
  if (profile.agent_kind === "acp") {
    return {
      agent_kind: "acp",
      mcp_server_refs: profile.mcp_server_refs ?? null,
      secret_refs: secretRefs,
      acp_server: profile.acp_server,
      acp_command: profile.acp_command ? parseCommand(profile.acp_command) : [],
      acp_args: profile.acp_args ?? [],
      acp_model: profile.acp_model ?? "",
      acp_effort: profile.acp_effort ?? "",
    };
  }
  const stored = profile as typeof profile & {
    enable_classify_and_switch_llm_tool?: boolean;
    meta_profile_ref?: string | null;
  };
  return {
    agent_kind: "openhands",
    mcp_server_refs: profile.mcp_server_refs ?? null,
    enable_classify_and_switch_llm_tool:
      stored.enable_classify_and_switch_llm_tool ?? false,
    meta_profile_ref: stored.meta_profile_ref ?? null,
    tools: (profile.tools as SettingsValue) ?? null,
    tool_concurrency_limit: profile.tool_concurrency_limit,
    secret_refs: secretRefs,
    public_skills:
      (profile as { public_skills?: string[] | null }).public_skills ?? null,
    disabled_skills:
      (profile as { disabled_skills?: string[] }).disabled_skills ?? [],
    persona: profile.persona ?? null,
    system_message_suffix: profile.system_message_suffix ?? null,
    condenser: (profile.condenser as SettingsValue) ?? null,
    verification: (profile.verification as unknown as SettingsValue) ?? null,
  };
}

/** An OpenHands `default` opens on the MCP servers switched on and every secret. */
function defaultProfileOverride(
  profile: AgentProfile,
  settings: Settings | undefined,
): Record<string, SettingsValue> {
  return {
    ...toAgentSettingsOverride(profile),
    mcp_server_refs: enabledMcpServerRefs(settings),
    secret_refs: null,
  };
}

/**
 * AgentProfilesLocalView mirrors {@link LlmSettingsLocalView}: a list of the
 * user's Agent profiles, with a create/edit view that reuses the existing Agent
 * settings form (embedded) plus a profile name and — for OpenHands profiles —
 * an LLM-profile picker.
 */
export function AgentProfilesLocalView() {
  const { t } = useTranslation("openhands");
  const saveProfile = useSaveAgentProfile();
  const renameProfile = useRenameAgentProfile();
  const { data: profilesData } = useAgentProfiles();
  const { backend } = useActiveBackend();
  const isCloud = backend.kind === "cloud";
  const localLlmProfiles = useLlmProfiles({ enabled: !isCloud });
  const launchOptions = useAgentProfileLaunchOptions();
  const { data: settings } = useSettings();
  const queryClient = useQueryClient();
  const canManageLlmProfiles = useCanManageOrgProfiles();
  const showToggleLlmSelector = useUnifiedAgentProfilesAvailability();
  // Edits must build on, and land after, the one-time `default` migration.
  const waitForMigration = useCallback(
    () =>
      backend.kind === "local"
        ? ensureDefaultAgentProfileMigrated(queryClient, backend.id)
        : Promise.resolve(true as const),
    [backend.kind, backend.id, queryClient],
  );
  // On cloud, `default` is an ordinary profile name.
  const isSharedDefault = useCallback(
    (name: string | undefined) =>
      backend.kind === "local" &&
      name === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME,
    [backend.kind],
  );

  const [viewMode, setViewMode] = useState<ViewMode>("list");
  const [profileName, setProfileName] = useState("");
  const [nameTouched, setNameTouched] = useState(false);
  const [editingProfile, setEditingProfile] = useState<
    | Awaited<ReturnType<typeof AgentProfilesService.getProfile>>["profile"]
    | null
  >(null);
  const [seedProfile, setSeedProfile] = useState<AgentProfile | null>(null);
  const [override, setOverride] = useState<Record<
    string,
    SettingsValue
  > | null>(null);
  const [llmProfileRef, setLlmProfileRef] = useState("");
  const [availableLlmProfileRefs, setAvailableLlmProfileRefs] =
    useState<AvailableLlmProfileRefs>([]);
  const [llmEditorTarget, setLlmEditorTarget] = useState<
    ProfileInfo | "create" | null
  >(null);
  const [llmProfileToDelete, setLlmProfileToDelete] =
    useState<ProfileInfo | null>(null);
  const [editingRouter, setEditingRouter] = useState(false);
  const [saveControl, setSaveControl] =
    useState<AgentSettingsSaveControl | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  const cloudLlmProfiles =
    launchOptions.data?.llm_profiles.map((profile) => ({
      name: profile.name,
      model: profile.model ?? null,
      base_url: profile.base_url ?? null,
      api_key_set: profile.api_key_set ?? false,
      provider_connection_id: profile.provider_connection_id ?? null,
      provider_connection_broken: profile.provider_connection_broken ?? false,
    })) ?? [];
  const llmProfiles = isCloud
    ? cloudLlmProfiles
    : (localLlmProfiles.data?.profiles ?? []);
  const hasCloudLaunchOptions = launchOptions.data !== undefined;
  const isLlmProfilesLoading = isCloud
    ? !hasCloudLaunchOptions
    : localLlmProfiles.isLoading;
  const firstLlmProfileRef = llmProfiles[0]?.name ?? "";
  const defaultLlmProfileRef = isCloud
    ? firstLlmProfileRef
    : (localLlmProfiles.data?.active_profile ?? firstLlmProfileRef);

  const existingNames = useMemo(
    () => new Set(profilesData?.profiles?.map((p) => p.name) ?? []),
    [profilesData],
  );

  // The shared validator rejects whitespace, so the duplicate check compares raw.
  const isNameFormatValid = isProfileNameValid(profileName, {
    isRequired: true,
  });
  const isDuplicateName =
    isNameFormatValid &&
    existingNames.has(profileName) &&
    (viewMode === "create" ||
      (viewMode === "edit" && profileName !== editingProfile?.name));
  const isNameValid = isNameFormatValid && !isDuplicateName;

  const handleAddProfile = useCallback(async () => {
    let seed: AgentProfile | null = null;
    if (backend.kind === "local") {
      try {
        await waitForMigration();
        const { profile } = await AgentProfilesService.getProfile(
          WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME,
        );
        seed = newProfileSeed(profile);
      } catch {
        // Without a readable `default`, the editor starts from its own values.
      }
    }
    setProfileName("");
    setNameTouched(false);
    setEditingProfile(null);
    setSeedProfile(seed);
    // A new profile copies an OpenHands `default`, skills included.
    setOverride({
      ...(seed
        ? toAgentSettingsOverride(seed)
        : agentProfileSupportsSkills()
          ? toProfileSkillFields(defaultSkillEnablement(settings ?? {}))
          : {}),
      agent_kind: "openhands",
    });
    setLlmProfileRef(firstLlmProfileRef);
    setAvailableLlmProfileRefs(
      profileAvailableLlmRefs(
        seed,
        firstLlmProfileRef,
        llmProfiles,
        isLlmProfilesLoading,
      ),
    );
    setLlmEditorTarget(null);
    setEditingRouter(false);
    setSaveControl(null);
    setViewMode("create");
  }, [
    backend.kind,
    waitForMigration,
    firstLlmProfileRef,
    settings,
    llmProfiles,
    isLlmProfilesLoading,
  ]);

  const handleEditProfile = useCallback(
    async (summary: AgentProfileSummary) => {
      try {
        await waitForMigration();
        // Fetch with encrypted secret exposure so any `skills[].mcp_tools`
        // values arrive as Fernet tokens rather than masks — the save below
        // round-trips the stored profile, and posting back a mask would
        // persist it literally (the local save only decrypts tokens).
        const detail = await AgentProfilesService.getProfile(
          summary.name,
          "encrypted",
        );
        const profile = detail.profile;
        const isDefault = isSharedDefault(profile.name);
        setEditingProfile(profile);
        setOverride(
          isDefault && profile.agent_kind === "openhands"
            ? defaultProfileOverride(profile, settings)
            : toAgentSettingsOverride(profile),
        );
        let nextLlmProfileRef = "";
        if (isDefault) {
          nextLlmProfileRef =
            defaultLlmProfileRef ||
            (profile.agent_kind === "openhands" ? profile.llm_profile_ref : "");
        } else if (profile.agent_kind === "openhands") {
          // A profile can reference an LLM profile that's since been deleted
          // (or renamed): the dropdown would render nothing selected while
          // `llmProfileRef` still holds the stale name and saves it straight
          // back. Validate against the live list and fall back to the default
          // so a dangling ref self-heals on load (#1571 review). Skip the
          // check while the list is still loading rather than treating an
          // unloaded cache as "not found".
          const refIsLive =
            isLlmProfilesLoading ||
            llmProfiles.some((p) => p.name === profile.llm_profile_ref);
          nextLlmProfileRef = refIsLive
            ? profile.llm_profile_ref
            : defaultLlmProfileRef;
        }
        setLlmProfileRef(nextLlmProfileRef);
        setAvailableLlmProfileRefs(
          profileAvailableLlmRefs(
            profile,
            nextLlmProfileRef,
            llmProfiles,
            isLlmProfilesLoading,
          ),
        );
        setProfileName(profile.name);
        setLlmEditorTarget(null);
        setEditingRouter(false);
        setSaveControl(null);
        setViewMode("edit");
      } catch (error) {
        console.error("Failed to fetch agent profile:", error);
        displayErrorToast(t(I18nKey.ERROR$GENERIC));
      }
    },
    [
      t,
      llmProfiles,
      isLlmProfilesLoading,
      defaultLlmProfileRef,
      waitForMigration,
      isSharedDefault,
      settings,
    ],
  );

  const handleBackToList = useCallback(() => {
    setViewMode("list");
    setEditingProfile(null);
    setSeedProfile(null);
    setProfileName("");
    setNameTouched(false);
    setOverride(null);
    setLlmEditorTarget(null);
    setEditingRouter(false);
    setSaveControl(null);
  }, []);

  const handleSave = useCallback(async () => {
    if (!saveControl || !isNameValid || editingRouter || llmEditorTarget)
      return;

    // Build the variant-specific fields from the embedded form (may throw on
    // invalid input, e.g. a bad concurrency value).
    let input: AgentProfileSaveInput;
    try {
      const fields = saveControl.buildAgentProfileFields();
      // Saving while launch options are unavailable must not widen an allowlist.
      if (
        backend.kind === "cloud" &&
        fields.secret_refs === undefined &&
        editingProfile?.secret_refs != null
      ) {
        fields.secret_refs = editingProfile.secret_refs;
      }
      if (
        isCloud &&
        !hasCloudLaunchOptions &&
        fields.agent_kind === "openhands" &&
        editingProfile?.agent_kind === "openhands"
      ) {
        // Without launch options we can't validate a new LLM selection. Keep
        // the stored LLM fields through the overwrite instead.
        input = {
          ...fields,
          llm_profile_ref: editingProfile.llm_profile_ref,
        } as AgentProfileSaveInput;
      } else if (fields.agent_kind === "openhands") {
        const defaultForSave = showToggleLlmSelector
          ? defaultLlmRefForAvailable(
              availableLlmProfileRefs,
              llmProfileRef || defaultLlmProfileRef,
              llmProfiles,
            )
          : llmProfileRef || defaultLlmProfileRef;
        if (
          !defaultForSave ||
          (isCloud &&
            !llmProfiles.some((profile) => profile.name === defaultForSave))
        ) {
          displayErrorToast(t(I18nKey.SETTINGS$AGENT_PROFILE_LLM_REQUIRED));
          return;
        }
        input = {
          ...fields,
          llm_profile_ref: defaultForSave,
          available_llm_profile_refs: availableLlmRefsForSave(
            availableLlmProfileRefs,
            defaultForSave,
            llmProfiles,
          ),
        } as AgentProfileSaveInput;
      } else {
        input = fields as AgentProfileSaveInput;
      }
    } catch (error) {
      displayErrorToast(
        error instanceof Error ? error.message : t(I18nKey.ERROR$GENERIC),
      );
      return;
    }

    const trimmedName = profileName.trim();
    const originalName = editingProfile?.name;
    const isRename =
      viewMode === "edit" && originalName && originalName !== trimmedName;
    const savesDefault =
      viewMode === "edit" &&
      isSharedDefault(originalName) &&
      trimmedName === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME &&
      input.agent_kind === "openhands";

    setIsSaving(true);
    try {
      await waitForMigration();
      // Persist ACP credentials (global secrets) before the profile spec.
      if (saveControl.credentials.isDirty) {
        const ok = await saveControl.credentials.save({ silent: true });
        if (!ok) return;
        saveControl.credentials.reset();
      }

      // Rename first (preserves the profile's stable id / active pointer);
      // saving to a new name would otherwise mint a fresh profile.
      if (isRename) {
        await renameProfile.mutateAsync({
          name: originalName,
          newName: trimmedName,
        });
        setEditingProfile(
          (profile) => profile && { ...profile, name: trimmedName },
        );
      }

      // Save is a whole-profile overwrite: spread the stored profile under
      // the edited fields so the fields this editor doesn't model survive an
      // edit (kind-aware — a kind switch stays a clean variant replacement).
      const profile = mergeAgentProfileSaveInput(
        viewMode === "edit" ? editingProfile : seedProfile,
        savesDefault ? sharedDefaultProfileFields(input) : input,
      );
      await saveProfile.mutateAsync({ name: trimmedName, profile });
      if (savesDefault)
        await applyDefaultAgentProfileToGlobal(queryClient, input);

      displaySuccessToast(
        viewMode === "create"
          ? t(I18nKey.SETTINGS$PROFILE_CREATED, { name: trimmedName })
          : t(I18nKey.SETTINGS$PROFILE_UPDATED, { name: trimmedName }),
      );
      handleBackToList();
    } catch (error) {
      const message = retrieveAxiosErrorMessage(error as never);
      displayErrorToast(message || t(I18nKey.ERROR$GENERIC));
    } finally {
      setIsSaving(false);
    }
  }, [
    saveControl,
    isNameValid,
    editingRouter,
    llmEditorTarget,
    llmProfileRef,
    defaultLlmProfileRef,
    availableLlmProfileRefs,
    llmProfiles,
    showToggleLlmSelector,
    backend.kind,
    isCloud,
    hasCloudLaunchOptions,
    profileName,
    viewMode,
    editingProfile,
    seedProfile,
    saveProfile,
    renameProfile,
    t,
    handleBackToList,
    waitForMigration,
    isSharedDefault,
    queryClient,
  ]);

  if (viewMode === "list") {
    return (
      <div className="flex flex-col gap-6">
        <header className="space-y-1">
          <Typography.H2>{t(I18nKey.SETTINGS$NAV_AGENT)}</Typography.H2>
          <p className="text-sm leading-5 text-tertiary-light">
            {t(I18nKey.SETTINGS$PAGE_AGENT_PROFILES_SUBLINE)}
          </p>
        </header>
        <div
          role="note"
          aria-label={t(I18nKey.SETTINGS$AGENT_SETUP_MOVED_TITLE)}
          className="flex items-start gap-3 rounded-xl border border-border bg-surface-raised px-4 py-3"
        >
          <Info className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
          <div className="flex flex-col gap-1">
            <p className="text-sm font-medium text-foreground">
              {t(I18nKey.SETTINGS$AGENT_SETUP_MOVED_TITLE)}
            </p>
            <p className="text-sm leading-5 text-text-secondary">
              {t(I18nKey.SETTINGS$AGENT_SETUP_MOVED_MESSAGE)}
            </p>
          </div>
        </div>
        <AgentProfilesManager
          onAddProfile={handleAddProfile}
          onEditProfile={handleEditProfile}
        />
        <ProviderConnectionsSection />
      </div>
    );
  }

  const editorTitle =
    viewMode === "edit"
      ? t(I18nKey.SETTINGS$EDIT_AGENT_PROFILE)
      : t(I18nKey.SETTINGS$ADD_AGENT_PROFILE);
  const editorDescription =
    viewMode === "edit" && editingProfile
      ? t(I18nKey.SETTINGS$PROFILE_LOADED, { name: editingProfile.name })
      : t(I18nKey.SETTINGS$AGENT_PROFILE_SAVE_HINT);
  const isOpenHands = saveControl?.agentType !== "acp";
  const isDefaultLocked =
    viewMode === "edit" && isSharedDefault(editingProfile?.name);
  const isEditingDefault =
    isDefaultLocked &&
    profileName.trim() === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME;
  const nameDirty = viewMode === "edit" && profileName !== editingProfile?.name;
  const loadedLlmRef =
    editingProfile?.agent_kind === "openhands"
      ? editingProfile.llm_profile_ref
      : "";
  const loadedAvailableLlmRefs =
    editingProfile?.agent_kind === "openhands"
      ? profileAvailableLlmRefs(
          editingProfile,
          loadedLlmRef,
          llmProfiles,
          isLlmProfilesLoading,
        )
      : [];
  const effectiveDefaultLlmProfileRef = defaultLlmRefForAvailable(
    availableLlmProfileRefs,
    llmProfileRef || defaultLlmProfileRef,
    llmProfiles,
  );
  const loadedDefaultLlmProfileRef =
    editingProfile?.agent_kind === "openhands"
      ? defaultLlmRefForAvailable(
          loadedAvailableLlmRefs,
          loadedLlmRef || defaultLlmProfileRef,
          llmProfiles,
        )
      : "";
  const availableLlmRefsDirty =
    viewMode === "edit" &&
    isOpenHands &&
    !sameAvailableLlmRefs(availableLlmProfileRefs, loadedAvailableLlmRefs);
  const llmProfileRefDirty =
    viewMode === "edit" &&
    isOpenHands &&
    effectiveDefaultLlmProfileRef !== loadedDefaultLlmProfileRef;
  const hasUnsavedChanges =
    viewMode === "create" ||
    Boolean(saveControl?.isDirty) ||
    nameDirty ||
    availableLlmRefsDirty ||
    llmProfileRefDirty;
  const saveDisabled =
    !isNameValid ||
    isSaving ||
    llmEditorTarget !== null ||
    editingRouter ||
    !saveControl?.isValid ||
    !hasUnsavedChanges;
  const saveStatusKey = hasUnsavedChanges
    ? I18nKey.SETTINGS$AGENT_PROFILE_UNSAVED_CHANGES
    : I18nKey.SETTINGS$AGENT_PROFILE_NO_CHANGES;

  const selectLlmProfileRef = (name: string) => {
    setLlmProfileRef(name);
    setAvailableLlmProfileRefs((current) =>
      current === "all"
        ? current
        : orderedLlmProfileRefs(new Set([...current, name]), llmProfiles),
    );
  };

  const selectedAvailableLlmRefs =
    availableLlmProfileRefs === "all"
      ? llmProfiles.map((profile) => profile.name)
      : availableLlmProfileRefs;
  const hasMultipleAvailableLlmProfiles = selectedAvailableLlmRefs.length > 1;

  const setAllLlmProfilesAvailable = (checked: boolean) => {
    setAvailableLlmProfileRefs(
      checked ? "all" : firstLlmProfileRef ? [firstLlmProfileRef] : [],
    );
    if (!checked && firstLlmProfileRef) setLlmProfileRef(firstLlmProfileRef);
  };

  const toggleAvailableLlmProfile = (name: string, checked: boolean) => {
    setAvailableLlmProfileRefs((current) => {
      if (current === "all") return current;
      const next = new Set(current);
      if (checked) next.add(name);
      else next.delete(name);
      const ordered = orderedLlmProfileRefs(next, llmProfiles);
      if (!checked && effectiveDefaultLlmProfileRef === name) {
        setLlmProfileRef(ordered[0] ?? "");
      }
      return ordered;
    });
  };

  // @spec FF-001 — Profile validation feedback follows the host error role
  const llmPicker = (
    <div className="flex flex-col gap-2">
      {llmProfiles.length > 0 ? (
        showToggleLlmSelector ? (
          <fieldset data-testid="agent-profile-llm-choices" className="min-w-0">
            <legend className="mb-2 text-sm">
              {t(I18nKey.SETTINGS$AGENT_PROFILE_LLM_LABEL)}
            </legend>
            <div className="overflow-hidden rounded-lg border border-border">
              <div className="flex min-w-0 items-start justify-between gap-3 border-b border-border px-3 py-3">
                <div className="min-w-0 flex-1">
                  <SettingsSwitch
                    testId="agent-profile-available-llm-all"
                    name="agent-profile-available-llm-all"
                    isToggled={availableLlmProfileRefs === "all"}
                    onToggle={setAllLlmProfilesAvailable}
                  >
                    {t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_ALL)}
                  </SettingsSwitch>
                  <Typography.Text
                    size="xs"
                    className="block pl-11 pt-1 text-tertiary-alt"
                  >
                    {t(
                      I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_ALL_DESCRIPTION,
                    )}
                  </Typography.Text>
                </div>
              </div>
              <div className="max-h-56 overflow-y-auto">
                {llmProfiles.map((profile) => {
                  const isAvailable = selectedAvailableLlmRefs.includes(
                    profile.name,
                  );
                  return (
                    <div
                      key={profile.name}
                      className="flex min-w-0 items-center gap-3 border-b border-border px-3 py-2 last:border-b-0"
                    >
                      <div className="min-w-0 flex-1">
                        <SettingsSwitch
                          testId={`agent-profile-available-llm-${profile.name}`}
                          name={`agent-profile-available-llm-${profile.name}`}
                          isToggled={isAvailable}
                          isDisabled={availableLlmProfileRefs === "all"}
                          onToggle={(checked) =>
                            toggleAvailableLlmProfile(profile.name, checked)
                          }
                        >
                          <span className="flex min-w-0 flex-col">
                            <span
                              className="truncate text-sm text-foreground"
                              title={profile.name}
                            >
                              {profile.name}
                            </span>
                            {profile.model ? (
                              <span
                                className="truncate text-xs text-muted"
                                title={profile.model}
                              >
                                {profile.model}
                              </span>
                            ) : null}
                          </span>
                        </SettingsSwitch>
                      </div>
                      {hasMultipleAvailableLlmProfiles ? (
                        <label
                          className="flex shrink-0 cursor-pointer items-center gap-2 text-xs text-tertiary-alt has-disabled:cursor-not-allowed has-disabled:opacity-50"
                          title={`${t(I18nKey.SETTINGS$PROFILE_SET_DEFAULT)} ${profile.name}`}
                        >
                          <input
                            type="radio"
                            name="agent-profile-default-llm"
                            className="size-4"
                            checked={
                              profile.name === effectiveDefaultLlmProfileRef
                            }
                            disabled={!isAvailable}
                            onChange={() => selectLlmProfileRef(profile.name)}
                            data-testid={`agent-profile-default-llm-${profile.name}`}
                            aria-label={`${t(I18nKey.SETTINGS$PROFILE_SET_DEFAULT)} ${profile.name}`}
                          />
                          {/* Phones keep the radio; the word would squeeze the name column. */}
                          <span className="max-sm:sr-only">
                            {t(I18nKey.SETTINGS$PROFILE_DEFAULT)}
                          </span>
                        </label>
                      ) : null}
                      {canManageLlmProfiles ? (
                        <button
                          type="button"
                          onClick={() => setLlmEditorTarget(profile)}
                          className={settingsListIconActionButtonClassName}
                          data-testid={`agent-profile-llm-choices-edit-${profile.name}`}
                          aria-label={`${t(I18nKey.BUTTON$EDIT)} ${profile.name}`}
                        >
                          <Pencil
                            aria-hidden
                            className="size-4"
                            strokeWidth={2}
                          />
                        </button>
                      ) : null}
                      {canManageLlmProfiles ? (
                        <button
                          type="button"
                          onClick={() => setLlmProfileToDelete(profile)}
                          className={settingsListIconActionButtonClassName}
                          data-testid={`agent-profile-llm-choices-delete-${profile.name}`}
                          aria-label={`${t(I18nKey.BUTTON$DELETE)} ${profile.name}`}
                        >
                          <Trash2
                            aria-hidden
                            className="size-4"
                            strokeWidth={2}
                          />
                        </button>
                      ) : null}
                    </div>
                  );
                })}
              </div>
            </div>
            <Typography.Text size="xs" className="mt-2 block text-tertiary-alt">
              {t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_DESCRIPTION)}
            </Typography.Text>
          </fieldset>
        ) : (
          <div className="flex flex-col gap-3">
            <ProfileChoiceList
              testId="agent-profile-llm-choices"
              name="agent-profile-llm"
              label={t(I18nKey.SETTINGS$AGENT_PROFILE_LLM_LABEL)}
              choices={llmProfiles.map((profile) => ({
                name: profile.name,
                description: profile.model,
              }))}
              selected={llmProfileRef}
              onSelect={selectLlmProfileRef}
              onEdit={
                canManageLlmProfiles
                  ? (name) =>
                      setLlmEditorTarget(
                        llmProfiles.find((profile) => profile.name === name) ??
                          null,
                      )
                  : undefined
              }
              onDelete={
                canManageLlmProfiles
                  ? (name) =>
                      setLlmProfileToDelete(
                        llmProfiles.find((profile) => profile.name === name) ??
                          null,
                      )
                  : undefined
              }
            />
            <div
              data-testid="agent-profile-available-llms"
              className="flex flex-col gap-3 rounded-lg border border-border px-3 py-3"
            >
              <div className="flex flex-col gap-1">
                <p className="text-sm font-medium text-foreground">
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_LABEL)}
                </p>
                <Typography.Text size="xs" className="text-tertiary-alt">
                  {t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_DESCRIPTION)}
                </Typography.Text>
              </div>
              <SettingsSwitch
                testId="agent-profile-available-llm-all"
                name="agent-profile-available-llm-all"
                isToggled={availableLlmProfileRefs === "all"}
                onToggle={(checked) =>
                  setAvailableLlmProfileRefs(
                    checked ? "all" : llmProfileRef ? [llmProfileRef] : [],
                  )
                }
              >
                {t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_ALL)}
              </SettingsSwitch>
              {availableLlmProfileRefs === "all" ? null : (
                <div className="flex flex-col gap-2.5">
                  {llmProfiles.map((profile) => (
                    <div key={profile.name} className="flex flex-col gap-0.5">
                      <SettingsSwitch
                        testId={`agent-profile-available-llm-${profile.name}`}
                        name={`agent-profile-available-llm-${profile.name}`}
                        isToggled={selectedAvailableLlmRefs.includes(
                          profile.name,
                        )}
                        isDisabled={profile.name === llmProfileRef}
                        onToggle={(checked) =>
                          toggleAvailableLlmProfile(profile.name, checked)
                        }
                      >
                        <span className="font-mono">{profile.name}</span>
                      </SettingsSwitch>
                      {profile.model ? (
                        <Typography.Text
                          size="xs"
                          className="pl-11 text-tertiary-alt"
                        >
                          {profile.model}
                        </Typography.Text>
                      ) : null}
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )
      ) : (
        <div className="flex flex-col gap-2">
          <p className="text-sm">
            {t(I18nKey.SETTINGS$AGENT_PROFILE_LLM_LABEL)}
          </p>
          <p
            data-testid="agent-profile-no-llm"
            className="text-sm text-feedback-error"
          >
            {t(I18nKey.SETTINGS$AGENT_PROFILE_NO_LLM)}
          </p>
        </div>
      )}

      {isEditingDefault ? (
        <p
          data-testid="agent-profile-llm-default-note"
          className="text-xs text-tertiary-alt"
        >
          {t(I18nKey.SETTINGS$AGENT_PROFILE_DEFAULT_LLM_NOTE)}
        </p>
      ) : null}
      {canManageLlmProfiles ? (
        <BrandButton
          testId="agent-profile-add-llm"
          type="button"
          variant="secondary"
          className="self-start"
          onClick={() => setLlmEditorTarget("create")}
        >
          {t(I18nKey.SETTINGS$ADD_LLM_PROFILE)}
        </BrandButton>
      ) : null}
    </div>
  );

  return (
    <div className="flex flex-col gap-6">
      <header
        data-testid="agent-profile-editor-actions"
        className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 bg-background py-2"
      >
        <BackNavButton
          testId="back-to-agent-profiles"
          onClick={handleBackToList}
        >
          {t(I18nKey.BUTTON$BACK)}
        </BackNavButton>
        <div className="flex items-center gap-3">
          <p
            data-testid="agent-profile-save-status"
            role="status"
            className="text-xs text-tertiary-alt"
          >
            {t(saveStatusKey)}
          </p>
          <BrandButton
            testId="save-agent-profile-btn"
            type="button"
            variant="primary"
            onClick={handleSave}
            isDisabled={saveDisabled}
            aria-busy={isSaving}
          >
            {isSaving ? t(I18nKey.SETTINGS$SAVING) : t(I18nKey.BUTTON$SAVE)}
          </BrandButton>
        </div>
      </header>

      <AgentSettingsScreen
        key={viewMode === "edit" ? `edit-${editingProfile?.id}` : "new-profile"}
        agentSettingsOverride={override}
        availableMcpServers={
          backend.kind === "cloud"
            ? launchOptions.data?.mcp_servers.map((server) => ({
                name: server.name,
                description:
                  server.scope === "org"
                    ? `${server.type ?? "MCP"} · ${t(I18nKey.AUTOMATION_SETUP$VISIBILITY_ORGANIZATION)}`
                    : (server.type ?? "MCP"),
              }))
            : undefined
        }
        cloudSecretOptions={isCloud ? launchOptions.data?.secrets : undefined}
        cloudSkillCatalog={
          isCloud
            ? {
                canSelect:
                  launchOptions.data?.capabilities?.can_select_skills === true,
                options: launchOptions.data?.skills,
                isLoading: launchOptions.isFetching,
                isError: launchOptions.isError,
                onRetry: () => {
                  void launchOptions.refetch();
                },
              }
            : undefined
        }
        initialCloudSkillRefs={
          isCloud && editingProfile?.agent_kind === "openhands"
            ? editingProfile.skill_refs
            : undefined
        }
        isProfileSaving={isSaving}
        onCloudSecretAdded={
          backend.kind === "cloud" &&
          launchOptions.data?.capabilities?.can_create_personal_secrets
            ? () => {
                void launchOptions.refetch();
              }
            : undefined
        }
        onSaveControlChange={setSaveControl}
        onRouterEditingChange={setEditingRouter}
        selectAddedSecretOnSave={false}
        isDefaultProfile={isEditingDefault}
        profileNameField={
          <div className="flex flex-col gap-5">
            <div className="flex flex-col gap-1">
              <Typography.H2 testId="agent-profile-editor-title">
                {editorTitle}
              </Typography.H2>
              <p
                data-testid="agent-profile-editor-description"
                className="text-sm leading-5 text-tertiary-light"
              >
                {editorDescription}
              </p>
            </div>
            <ProfileNameInput
              testId="agent-profile-name-input"
              value={profileName}
              onChange={(name) => {
                setNameTouched(true);
                setProfileName(name);
              }}
              isRequired={viewMode === "edit" || nameTouched}
              isDisabled={isDefaultLocked}
              error={
                isDuplicateName
                  ? t(I18nKey.SETTINGS$AGENT_PROFILE_NAME_TAKEN)
                  : undefined
              }
            />
            {isDefaultLocked && (
              <p
                data-testid="agent-profile-default-locked-note"
                className="text-xs text-tertiary-alt"
              >
                {t(I18nKey.SETTINGS$AGENT_PROFILE_DEFAULT_LOCKED)}
              </p>
            )}
          </div>
        }
        llmPicker={llmPicker}
      />

      {llmEditorTarget ? (
        <ApiKeyModalBase
          isOpen
          width="xl"
          title={t(
            llmEditorTarget === "create"
              ? I18nKey.SETTINGS$ADD_LLM_PROFILE
              : I18nKey.SETTINGS$EDIT_LLM_PROFILE,
          )}
          footer={null}
          onClose={() => setLlmEditorTarget(null)}
        >
          <div
            data-testid="agent-inline-llm-editor"
            className="agent-inline-llm-editor-height overflow-y-auto"
          >
            <LlmSettingsLocalView
              createInAgent
              initialProfile={
                llmEditorTarget === "create" ? undefined : llmEditorTarget
              }
              onSavedProfile={(name) => {
                setLlmProfileRef((current) => {
                  const shouldSelect =
                    llmEditorTarget === "create" ||
                    current === llmEditorTarget.name;
                  if (shouldSelect) {
                    setAvailableLlmProfileRefs((available) =>
                      available === "all"
                        ? available
                        : orderedLlmProfileRefs(
                            new Set([...available, name]),
                            llmProfiles,
                          ),
                    );
                  }
                  return shouldSelect ? name : current;
                });
                setLlmEditorTarget(null);
              }}
              onCancel={() => setLlmEditorTarget(null)}
            />
          </div>
        </ApiKeyModalBase>
      ) : null}
      <DeleteProfileModal
        profile={llmProfileToDelete}
        onClose={() => setLlmProfileToDelete(null)}
        onDeleted={(name) => {
          const nextDefault =
            llmProfiles.find((profile) => profile.name !== name)?.name ?? "";
          setLlmProfileRef((current) =>
            current === name ? nextDefault : current,
          );
          setAvailableLlmProfileRefs((current) => {
            if (current === "all") return current;
            const next = current.filter((ref) => ref !== name);
            const required =
              llmProfileRef === name ? nextDefault : llmProfileRef;
            if (required) next.push(required);
            return orderedLlmProfileRefs(new Set(next), llmProfiles);
          });
        }}
      />
    </div>
  );
}
