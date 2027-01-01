import { useState } from "react";
import { useTranslation } from "react-i18next";
import type { ProfileInfo } from "#/api/profiles-service/profiles-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import { DeleteProfileModal } from "#/components/features/settings/llm-profiles/delete-profile-modal";
import { LlmSettingsLocalView } from "#/components/features/settings/llm-profiles/llm-settings-local-view";
import { SettingsDropdownInput } from "#/components/features/settings/settings-dropdown-input";
import { useCanManageOrgProfiles } from "#/hooks/use-can-manage-org-profiles";
import { I18nKey } from "#/i18n/declaration";
import { Typography } from "#/ui/typography";
import { AffectedAgentsNote } from "./affected-agents-note";
import { AgentChoiceCards } from "./agent-choice-cards";
import { AgentItemList } from "./agent-item-list";
import { AgentItemPopup } from "./agent-item-popup";
import {
  orderedLlmProfileRefs,
  withDefaultRef,
  type AgentLlmSelection,
} from "./agent-llm-refs";

interface AgentLlmSectionProps {
  llmProfiles: ProfileInfo[];
  selection: AgentLlmSelection;
  onChange: (update: (current: AgentLlmSelection) => AgentLlmSelection) => void;
  /** The stored default, when that LLM profile no longer exists. */
  missingRef: string | null;
  /** `default` follows the active LLM profile. */
  isSharedDefault: boolean;
}

/** Which LLM profile an OpenHands agent starts on, and may switch to. */
export function AgentLlmSection({
  llmProfiles,
  selection,
  onChange,
  missingRef,
  isSharedDefault,
}: AgentLlmSectionProps) {
  const { t } = useTranslation("openhands");
  const canManage = useCanManageOrgProfiles();
  const [editorTarget, setEditorTarget] = useState<
    ProfileInfo | "create" | null
  >(null);
  const [profileToDelete, setProfileToDelete] = useState<ProfileInfo | null>(
    null,
  );
  const { defaultRef, available } = selection;
  const isAll = available === "all";
  const names = llmProfiles.map(({ name }) => name);
  const availableNames = isAll ? names : available;
  const findProfile = (name: string) =>
    llmProfiles.find((profile) => profile.name === name);
  const isReplaced = missingRef !== null && missingRef !== defaultRef;

  const setDefault = (name: string) =>
    onChange((current) => ({
      defaultRef: name,
      available: withDefaultRef({ ...current, defaultRef: name }, llmProfiles),
    }));

  const handleSaved = (name: string) => {
    const editedName =
      editorTarget && editorTarget !== "create" ? editorTarget.name : null;
    onChange((current) => {
      const wasAvailable =
        current.available !== "all" &&
        editedName !== null &&
        current.available.includes(editedName);
      const becomesDefault =
        editedName === null || current.defaultRef === editedName;
      const nextDefault = becomesDefault ? name : current.defaultRef;
      if (current.available === "all")
        return { defaultRef: nextDefault, available: "all" };
      const rest = current.available.filter((ref) => ref !== editedName);
      return {
        defaultRef: nextDefault,
        available: orderedLlmProfileRefs(
          [...rest, ...(wasAvailable ? [name] : []), nextDefault],
          llmProfiles,
        ),
      };
    });
    setEditorTarget(null);
  };

  const handleDeleted = (deleted: string) =>
    onChange((current) => {
      const nextDefault =
        current.defaultRef === deleted
          ? (names.find((name) => name !== deleted) ?? "")
          : current.defaultRef;
      return {
        defaultRef: nextDefault,
        available:
          current.available === "all"
            ? "all"
            : orderedLlmProfileRefs(
                [
                  ...current.available.filter((ref) => ref !== deleted),
                  nextDefault,
                ],
                llmProfiles,
              ),
      };
    });

  return (
    <div className="flex flex-col gap-6">
      {missingRef && llmProfiles.length > 0 ? (
        <p
          data-testid="agent-profile-llm-missing"
          className="text-sm text-feedback-error"
        >
          {isReplaced
            ? t(I18nKey.SETTINGS$AGENT_EDITOR_LLM_REPLACED, {
                name: missingRef,
                replacement: defaultRef,
              })
            : t(I18nKey.SETTINGS$AGENT_EDITOR_LLM_MISSING, {
                name: missingRef,
              })}
        </p>
      ) : null}
      {llmProfiles.length > 0 ? (
        <>
          <div className="flex flex-col gap-2">
            <SettingsDropdownInput
              testId="agent-profile-default-llm"
              name="agent-profile-default-llm"
              label={t(I18nKey.SETTINGS$AGENT_EDITOR_DEFAULT_LLM)}
              items={llmProfiles.map(({ name, model }) => ({
                key: name,
                label: model ? `${name} (${model})` : name,
              }))}
              selectedKey={defaultRef}
              isClearable={false}
              onSelectionChange={(key) => {
                if (key) setDefault(String(key));
              }}
            />
            {isSharedDefault ? (
              <Typography.Text
                testId="agent-profile-llm-default-note"
                size="xs"
                className="text-tertiary-alt"
              >
                {t(I18nKey.SETTINGS$AGENT_PROFILE_DEFAULT_LLM_NOTE)}
              </Typography.Text>
            ) : null}
          </div>
          <div
            data-testid="agent-profile-llm-choices"
            className="flex flex-col gap-3"
          >
            <Typography.Text size="sm">
              {t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_LABEL)}
            </Typography.Text>
            <AgentChoiceCards
              testId="agent-profile-available-llm-mode"
              label={t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_LABEL)}
              value={isAll ? "all" : "custom"}
              onChange={(mode) =>
                onChange((current) => ({
                  ...current,
                  available:
                    mode === "all"
                      ? "all"
                      : orderedLlmProfileRefs(
                          [...names, current.defaultRef],
                          llmProfiles,
                        ),
                }))
              }
              choices={[
                {
                  value: "all",
                  label: t(I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_ALL),
                  description: t(
                    I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_ALL_DESCRIPTION,
                  ),
                },
                {
                  value: "custom",
                  label: t(I18nKey.SETTINGS$AGENT_EDITOR_CHOOSE_LLMS),
                  description: t(
                    I18nKey.SETTINGS$AGENT_PROFILE_AVAILABLE_LLM_DESCRIPTION,
                  ),
                },
              ]}
            />
            <AgentItemList
              testId="agent-profile-available-llm"
              editTestId="agent-profile-llm-choices-edit"
              deleteTestId="agent-profile-llm-choices-delete"
              searchLabel={t(I18nKey.SETTINGS$AGENT_EDITOR_SEARCH_LLMS)}
              items={llmProfiles.map(({ name, model }) => ({
                name,
                description: model,
                ...(name === defaultRef
                  ? {
                      isLocked: true,
                      badge: t(I18nKey.SETTINGS$PROFILE_DEFAULT),
                    }
                  : {}),
              }))}
              selected={[...availableNames, defaultRef]}
              onToggle={(name, checked) =>
                // Turning one off while all are on narrows from there.
                onChange((current) => {
                  const from =
                    current.available === "all" ? names : current.available;
                  return {
                    ...current,
                    available: orderedLlmProfileRefs(
                      checked
                        ? [...from, name]
                        : from.filter((ref) => ref !== name),
                      llmProfiles,
                    ),
                  };
                })
              }
              onEdit={
                canManage
                  ? (name) => () => setEditorTarget(findProfile(name) ?? null)
                  : undefined
              }
              onDelete={
                canManage
                  ? (name) => () =>
                      setProfileToDelete(findProfile(name) ?? null)
                  : undefined
              }
            />
          </div>
        </>
      ) : (
        <p
          data-testid="agent-profile-no-llm"
          className="text-sm text-feedback-error"
        >
          {t(I18nKey.SETTINGS$AGENT_PROFILE_NO_LLM)}
        </p>
      )}
      {canManage ? (
        <BrandButton
          testId="agent-profile-add-llm"
          type="button"
          variant="secondary"
          className="self-start"
          onClick={() => setEditorTarget("create")}
        >
          {t(I18nKey.SETTINGS$ADD_LLM_PROFILE)}
        </BrandButton>
      ) : null}

      {editorTarget ? (
        <AgentItemPopup
          testId="agent-inline-llm-editor"
          width="xl"
          title={t(
            editorTarget === "create"
              ? I18nKey.SETTINGS$ADD_LLM_PROFILE
              : I18nKey.SETTINGS$EDIT_LLM_PROFILE,
          )}
          onClose={() => setEditorTarget(null)}
        >
          <LlmSettingsLocalView
            createInAgent
            initialProfile={
              editorTarget === "create" ? undefined : editorTarget
            }
            onSavedProfile={handleSaved}
            onCancel={() => setEditorTarget(null)}
          />
        </AgentItemPopup>
      ) : null}
      <DeleteProfileModal
        profile={profileToDelete}
        onClose={() => setProfileToDelete(null)}
        onDeleted={handleDeleted}
      >
        {profileToDelete ? (
          <AffectedAgentsNote kind="llm" name={profileToDelete.name} />
        ) : null}
      </DeleteProfileModal>
    </div>
  );
}
