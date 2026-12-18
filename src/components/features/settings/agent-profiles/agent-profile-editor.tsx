import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import {
  WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME,
  type AgentProfileSaveInput,
} from "#/api/agent-profiles-service/agent-profiles-service.api";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import { ProfileNameInput } from "#/components/features/settings/llm-profiles/profile-name-input";
import { AgentProfileMark } from "#/components/shared/agent-profile-mark";
import { BackNavButton } from "#/components/shared/buttons/back-nav-button";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { PhoneFullDialogContext } from "#/components/shared/modals/phone-full-dialog-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import {
  applyDefaultAgentProfileToGlobal,
  sharedDefaultProfileFields,
} from "#/hooks/mutation/sync-agent-profiles";
import { useRenameAgentProfile } from "#/hooks/mutation/use-rename-agent-profile";
import { useSaveAgentProfile } from "#/hooks/mutation/use-save-agent-profile";
import { useAgentProfileLaunchOptions } from "#/hooks/query/use-agent-profile-launch-options";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import { useSettings } from "#/hooks/query/use-settings";
import { ensureDefaultAgentProfileMigrated } from "#/hooks/use-migrate-default-agent-profile";
import { I18nKey } from "#/i18n/declaration";
import {
  AgentSettingsScreen,
  type AgentSettingsSaveControl,
} from "#/routes/agent-settings";
import { Typography } from "#/ui/typography";
import {
  displayErrorToast,
  displaySuccessToast,
} from "#/utils/custom-toast-handlers";
import { isProfileNameValid } from "#/utils/derive-profile-name";
import { retrieveAxiosErrorMessage } from "#/utils/retrieve-axios-error-message";
import { SectionSummary } from "./agent-editor-section";
import {
  AGENT_SECTION_IDS,
  type AgentEditorTarget,
  type AgentSectionId,
} from "./agent-editor-url";
import { sameLlmSelection, withDefaultRef } from "./agent-llm-refs";
import { AgentLlmSection } from "./agent-llm-section";
import { loadAgent, type LoadedAgent } from "./agent-profile-load";
import { AgentSaveBar } from "./agent-save-bar";
import { AGENT_SECTION_TITLE_KEYS } from "./agent-section-titles";
import { mergeAgentProfileSaveInput } from "./merge-agent-profile-save-input";

interface AgentProfileEditorProps {
  target: AgentEditorTarget;
  openSections: readonly AgentSectionId[];
  onOpenSectionsChange: (sections: AgentSectionId[]) => void;
  /** Leave for the list. */
  onClose: () => void;
  /**
   * The agent's stored name changed, or a new agent was saved, while the
   * editor stays open.
   */
  onRenamed: (name: string) => void;
  onUnsavedChange?: (hasUnsavedChanges: boolean) => void;
}

interface AgentProfileFormProps extends Omit<
  AgentProfileEditorProps,
  "target"
> {
  agent: LoadedAgent;
  llmProfiles: ProfileInfo[];
  /** Read the agent from the server again, as stored. */
  onReload: () => void;
}

function useMigrationGate() {
  const queryClient = useQueryClient();
  const { backend } = useActiveBackend();
  return useCallback(
    () =>
      backend.kind === "local"
        ? ensureDefaultAgentProfileMigrated(queryClient, backend.id)
        : Promise.resolve(true as const),
    [backend.kind, backend.id, queryClient],
  );
}

function AgentProfileForm({
  agent,
  llmProfiles,
  openSections,
  onOpenSectionsChange,
  onClose,
  onRenamed,
  onReload,
  onUnsavedChange,
}: AgentProfileFormProps) {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();
  const { backend } = useActiveBackend();
  const isCloud = backend.kind === "cloud";
  const launchOptions = useAgentProfileLaunchOptions();
  const { data: profilesData } = useAgentProfiles();
  const saveProfile = useSaveAgentProfile();
  const renameProfile = useRenameAgentProfile();
  const waitForMigration = useMigrationGate();

  const isCreating = agent.profile === null;
  // A failed save can follow a rename that went through.
  const [storedName, setStoredName] = useState(agent.profile?.name ?? "");
  const [name, setName] = useState(storedName);
  const [isNameTouched, setIsNameTouched] = useState(false);
  const [llm, setLlm] = useState(agent.llm);
  const [saveControl, setSaveControl] =
    useState<AgentSettingsSaveControl | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  // On cloud, `default` is an ordinary profile name.
  const isSharedDefault =
    !isCloud && storedName === WELL_KNOWN_DEFAULT_AGENT_PROFILE_NAME;
  const isOpenHands = saveControl
    ? saveControl.agentType !== "acp"
    : agent.override.agent_kind !== "acp";

  // The shared validator rejects whitespace, so the duplicate check compares raw.
  const isNameFormatValid = isProfileNameValid(name, { isRequired: true });
  const isNameTaken =
    isNameFormatValid &&
    name !== storedName &&
    (profilesData?.profiles ?? []).some((profile) => profile.name === name);
  const isLlmMissing =
    isOpenHands &&
    (!llm.defaultRef ||
      (isCloud &&
        !llmProfiles.some((profile) => profile.name === llm.defaultRef)));

  const isNameDirty = name !== storedName;
  const isLlmDirty =
    isOpenHands &&
    (!sameLlmSelection(llm, agent.llm) ||
      // Saving swaps the deleted LLM profile for the one now selected.
      (agent.missingLlmRef !== null && agent.missingLlmRef !== llm.defaultRef));
  const callerDirtySections = useMemo<AgentSectionId[]>(
    () => [
      ...(isNameDirty ? (["identity"] as const) : []),
      ...(isLlmDirty ? (["model"] as const) : []),
    ],
    [isNameDirty, isLlmDirty],
  );
  const dirtySections = AGENT_SECTION_IDS.filter(
    (id) =>
      callerDirtySections.includes(id) ||
      saveControl?.dirtySections.includes(id),
  );
  const hasUnsavedChanges = dirtySections.length > 0;

  useEffect(() => {
    onUnsavedChange?.(hasUnsavedChanges);
    if (!hasUnsavedChanges) return undefined;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => {
      window.removeEventListener("beforeunload", warn);
      onUnsavedChange?.(false);
    };
  }, [hasUnsavedChanges, onUnsavedChange]);

  const getProblem = (): string | null => {
    if (!name) return t(I18nKey.SETTINGS$AGENT_EDITOR_NAME_NEEDED);
    if (!isNameFormatValid) return t(I18nKey.SETTINGS$PROFILE_NAME_RULE);
    if (isNameTaken) return t(I18nKey.SETTINGS$AGENT_PROFILE_NAME_TAKEN);
    if (isLlmMissing) return t(I18nKey.SETTINGS$AGENT_PROFILE_LLM_REQUIRED);
    if (saveControl?.invalidSection === "model")
      return t(I18nKey.SETTINGS$AGENT_EDITOR_COMMAND_NEEDED);
    if (saveControl?.invalidSection === "instructions")
      return `${t(AGENT_SECTION_TITLE_KEYS.instructions)}: ${t(I18nKey.SETTINGS$AGENT_PROFILE_SYSTEM_PROMPT_REQUIRED)}`;
    return null;
  };
  const problem = getProblem();

  const buildInput = (
    control: AgentSettingsSaveControl,
  ): AgentProfileSaveInput => {
    const fields = control.buildAgentProfileFields();
    // Saving while launch options are unavailable must not widen an allowlist.
    if (
      isCloud &&
      fields.secret_refs === undefined &&
      agent.profile?.secret_refs != null
    ) {
      fields.secret_refs = agent.profile.secret_refs;
    }
    return (
      fields.agent_kind === "openhands"
        ? {
            ...fields,
            llm_profile_ref: llm.defaultRef,
            available_llm_profile_refs: withDefaultRef(llm, llmProfiles),
          }
        : fields
    ) as AgentProfileSaveInput;
  };

  const handleSave = async () => {
    if (!saveControl?.isValid || problem) return;

    // May throw on invalid input, e.g. a bad concurrency value.
    let input: AgentProfileSaveInput;
    try {
      input = buildInput(saveControl);
    } catch (error) {
      displayErrorToast(
        error instanceof Error ? error.message : t(I18nKey.ERROR$GENERIC),
      );
      return;
    }
    const savesDefault = isSharedDefault && input.agent_kind === "openhands";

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
      if (!isCreating && name !== storedName) {
        await renameProfile.mutateAsync({ name: storedName, newName: name });
        setStoredName(name);
        onRenamed(name);
      }

      // Save is a whole-profile overwrite: spread the stored profile under
      // the edited fields so the fields this editor doesn't model survive an
      // edit (kind-aware — a kind switch replaces the variant's own fields).
      await saveProfile.mutateAsync({
        name,
        profile: mergeAgentProfileSaveInput(
          agent.profile ?? agent.seed,
          savesDefault ? sharedDefaultProfileFields(input) : input,
        ),
      });
      if (savesDefault)
        await applyDefaultAgentProfileToGlobal(queryClient, input);

      displaySuccessToast(
        t(
          isCreating
            ? I18nKey.SETTINGS$PROFILE_CREATED
            : I18nKey.SETTINGS$PROFILE_UPDATED,
          { name },
        ),
      );
      // Stay on the agent: a new one moves to its own address, as a rename
      // does, and the form starts again from what the server stored.
      if (isCreating) onRenamed(name);
      onUnsavedChange?.(false);
      onReload();
    } catch (error) {
      const message = retrieveAxiosErrorMessage(error as never);
      displayErrorToast(message || t(I18nKey.ERROR$GENERIC));
    } finally {
      setIsSaving(false);
    }
  };

  const title = name || t(I18nKey.SETTINGS$ADD_AGENT_PROFILE);
  const defaultLlmModel = llmProfiles.find(
    (profile) => profile.name === llm.defaultRef,
  )?.model;

  return (
    <div className="flex flex-col gap-6">
      <header
        data-testid="agent-profile-editor-actions"
        className="flex flex-col items-start gap-4"
      >
        <BackNavButton testId="back-to-agent-profiles" onClick={onClose}>
          {t(I18nKey.BUTTON$BACK)}
        </BackNavButton>
        <div className="flex w-full min-w-0 items-center gap-3">
          <span className="flex size-11 shrink-0 items-center justify-center rounded-lg border border-border bg-surface-raised text-contrast">
            <AgentProfileMark
              name={name || storedName}
              agentKind={isOpenHands ? "openhands" : "acp"}
              acpServer={
                agent.profile?.agent_kind === "acp"
                  ? agent.profile.acp_server
                  : null
              }
              size={20}
              className="bg-transparent"
            />
          </span>
          <div className="flex min-w-0 flex-col gap-0.5">
            <Typography.H2
              testId="agent-profile-editor-title"
              className="truncate"
            >
              {title}
            </Typography.H2>
            <p
              data-testid="agent-profile-editor-description"
              className="text-sm leading-5 text-tertiary-light"
            >
              {isCreating
                ? t(I18nKey.SETTINGS$AGENT_PROFILE_SAVE_HINT)
                : t(
                    isOpenHands
                      ? I18nKey.SETTINGS$AGENT_TYPE_OPENHANDS
                      : I18nKey.SETTINGS$AGENT_TYPE_ACP,
                  )}
            </p>
          </div>
        </div>
      </header>

      <AgentSettingsScreen
        agentSettingsOverride={agent.override}
        availableMcpServers={
          isCloud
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
        onCloudSecretAdded={
          isCloud &&
          launchOptions.data?.capabilities?.can_create_personal_secrets
            ? () => void launchOptions.refetch()
            : undefined
        }
        onSaveControlChange={setSaveControl}
        selectAddedSecretOnSave={false}
        isCreatingProfile={isCreating}
        isDefaultProfile={isSharedDefault}
        openSections={openSections}
        onOpenSectionsChange={onOpenSectionsChange}
        callerDirtySections={callerDirtySections}
        profileName={name}
        profileNameField={
          <div className="flex flex-col gap-1">
            <ProfileNameInput
              testId="agent-profile-name-input"
              value={name}
              onChange={(next) => {
                setIsNameTouched(true);
                setName(next);
              }}
              isRequired={!isCreating || isNameTouched}
              isDisabled={isSharedDefault}
              error={
                isNameTaken
                  ? t(I18nKey.SETTINGS$AGENT_PROFILE_NAME_TAKEN)
                  : undefined
              }
            />
            {isSharedDefault ? (
              <p
                data-testid="agent-profile-default-locked-note"
                className="text-xs text-tertiary-alt"
              >
                {t(I18nKey.SETTINGS$AGENT_PROFILE_DEFAULT_LOCKED)}
              </p>
            ) : null}
          </div>
        }
        llmPicker={
          <AgentLlmSection
            llmProfiles={llmProfiles}
            selection={llm}
            onChange={setLlm}
            missingRef={agent.missingLlmRef}
            isSharedDefault={isSharedDefault}
          />
        }
        llmSummary={
          <SectionSummary
            text={
              defaultLlmModel
                ? `${llm.defaultRef} (${defaultLlmModel})`
                : llm.defaultRef || t(I18nKey.SETTINGS$AGENT_PROFILE_NO_LLM)
            }
            detail={
              llm.available === "all"
                ? t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_ALL)
                : null
            }
            names={
              llm.available === "all" || llm.available.length < 2
                ? []
                : llm.available
            }
          />
        }
      />

      {isCreating || hasUnsavedChanges ? (
        <AgentSaveBar
          status={
            hasUnsavedChanges
              ? t(I18nKey.SETTINGS$AGENT_EDITOR_UNSAVED_IN, {
                  sections: dirtySections
                    .map((id) => t(AGENT_SECTION_TITLE_KEYS[id]))
                    .join(", "),
                })
              : t(I18nKey.SETTINGS$AGENT_EDITOR_NOT_CREATED)
          }
          problem={problem}
          isProblemError={hasUnsavedChanges}
          canSave={!!saveControl?.isValid && !problem}
          isSaving={isSaving}
          discardLabel={t(
            isCreating
              ? I18nKey.BUTTON$CANCEL
              : I18nKey.AUTOMATIONS$DETAIL$KV_DISCARD,
          )}
          onDiscard={isCreating ? onClose : onReload}
          onSave={() => void handleSave()}
        />
      ) : null}
    </div>
  );
}

/**
 * Editor for one agent profile, new or saved. It reads the agent itself, so a
 * link or a reload opens it without going through the list.
 */
export function AgentProfileEditor({
  target,
  onClose,
  onRenamed,
  ...formProps
}: AgentProfileEditorProps) {
  const { t } = useTranslation("openhands");
  const { backend } = useActiveBackend();
  const isCloud = backend.kind === "cloud";
  const settingsQuery = useSettings();
  const localLlmProfiles = useLlmProfiles({ enabled: !isCloud });
  const launchOptions = useAgentProfileLaunchOptions();
  const waitForMigration = useMigrationGate();

  const llmProfiles = useMemo<ProfileInfo[] | undefined>(
    () =>
      isCloud
        ? launchOptions.data?.llm_profiles.map((profile) => ({
            name: profile.name,
            model: profile.model ?? null,
            base_url: profile.base_url ?? null,
            api_key_set: profile.api_key_set ?? false,
            provider_connection_id: profile.provider_connection_id ?? null,
            provider_connection_broken:
              profile.provider_connection_broken ?? false,
          }))
        : localLlmProfiles.data?.profiles,
    [isCloud, launchOptions.data, localLlmProfiles.data],
  );
  const isReady =
    !settingsQuery.isLoading &&
    !(isCloud ? launchOptions.isLoading : localLlmProfiles.isLoading);

  const targetKey = `${backend.id}:${target.mode === "edit" ? target.name : ""}`;
  const [loadVersion, setLoadVersion] = useState(0);
  const [loaded, setLoaded] = useState<{
    id: number;
    /** The addresses showing this agent: two once it has been renamed. */
    keys: string[];
    agent: LoadedAgent;
  } | null>(null);

  const request = {
    target,
    onClose,
    context: {
      isLocal: !isCloud,
      settings: settingsQuery.data,
      llmProfiles,
      activeLlmRef:
        (isCloud ? null : localLlmProfiles.data?.active_profile) ??
        llmProfiles?.[0]?.name ??
        "",
    },
  };
  const requestRef = useRef(request);
  useEffect(() => {
    requestRef.current = request;
  });
  const loadedKeysRef = useRef<string[]>([]);
  // Set from a rename until the address shows the new name, so a reload in
  // between does not ask for the old one.
  const pendingKeyRef = useRef<string | null>(null);

  // Loads once per agent. Later changes to the lists must not reset edits, so
  // they are read through the ref rather than listed as dependencies.
  useEffect(() => {
    if (pendingKeyRef.current !== null) {
      if (pendingKeyRef.current !== targetKey) return undefined;
      pendingKeyRef.current = null;
    }
    const key = `${targetKey}#${loadVersion}`;
    if (!isReady || loadedKeysRef.current.includes(key)) return undefined;
    let isCurrent = true;
    const load = async () => {
      try {
        // Edits must build on the one-time `default` migration.
        await waitForMigration().catch((error: unknown) => {
          // A new agent only copies `default`, so it can start without it.
          if (requestRef.current.target.mode === "edit") throw error;
        });
        if (!isCurrent) return;
        const agent = await loadAgent(
          requestRef.current.target,
          requestRef.current.context,
        );
        if (!isCurrent) return;
        loadedKeysRef.current = [key];
        setLoaded((previous) => ({
          id: (previous?.id ?? 0) + 1,
          keys: [targetKey],
          agent,
        }));
      } catch (error) {
        if (!isCurrent) return;
        console.error("Failed to fetch agent profile:", error);
        displayErrorToast(t(I18nKey.ERROR$GENERIC));
        requestRef.current.onClose();
      }
    };
    void load();
    return () => {
      isCurrent = false;
    };
  }, [targetKey, loadVersion, isReady, waitForMigration, t]);

  if (!loaded || !loaded.keys.includes(targetKey)) {
    return (
      <div
        data-testid="agent-profile-editor-loading"
        className="flex justify-center py-12"
      >
        <LoadingSpinner size="small" />
      </div>
    );
  }

  return (
    <PhoneFullDialogContext.Provider value>
      <AgentProfileForm
        {...formProps}
        key={loaded.id}
        agent={loaded.agent}
        llmProfiles={llmProfiles ?? []}
        onClose={onClose}
        onReload={() => setLoadVersion((version) => version + 1)}
        onRenamed={(name) => {
          // The address changes a moment later. Both must show this form, so
          // edits the save has not stored yet are kept.
          const key = `${backend.id}:${name}`;
          loadedKeysRef.current.push(`${key}#${loadVersion}`);
          pendingKeyRef.current = key;
          setLoaded(
            (previous) =>
              previous && { ...previous, keys: [...previous.keys, key] },
          );
          onRenamed(name);
        }}
      />
    </PhoneFullDialogContext.Provider>
  );
}
