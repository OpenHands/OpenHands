import { useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SecretForm } from "#/components/features/settings/secrets-settings/secret-form";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import type { ProfileScopeMode } from "#/constants/profile-scope";
import { useDeleteSecret } from "#/hooks/mutation/use-delete-secret";
import { I18nKey } from "#/i18n/declaration";
import { Typography } from "#/ui/typography";
import { getApiErrorMessage } from "#/utils/api-error-message";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { AffectedAgentsNote } from "./affected-agents-note";
import { AgentChoiceCards } from "./agent-choice-cards";
import { AgentItemList, type AgentListItem } from "./agent-item-list";
import { AgentItemPopup } from "./agent-item-popup";

interface AgentSecretsSectionProps {
  items: AgentListItem[];
  /** Secrets Cloud gives every agent. */
  systemItems: AgentListItem[];
  /** Saved secrets this user can edit and delete here. */
  managedNames: string[];
  mode: ProfileScopeMode;
  selected: string[];
  /** `default` always has every secret. */
  isSharedDefault: boolean;
  isDisabled: boolean;
  canAdd: boolean;
  reservedNames?: string[];
  onModeChange: (mode: ProfileScopeMode) => void;
  onToggle: (name: string, checked: boolean) => void;
  onAdded: (name: string) => void;
  onRenamed: (from: string, to: string) => void;
  onDeleted: (name: string) => void;
}

/** The secrets one agent may use, and the popups that manage them. */
export function AgentSecretsSection({
  items,
  systemItems,
  managedNames,
  mode,
  selected,
  isSharedDefault,
  isDisabled,
  canAdd,
  reservedNames,
  onModeChange,
  onToggle,
  onAdded,
  onRenamed,
  onDeleted,
}: AgentSecretsSectionProps) {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();
  const deleteSecret = useDeleteSecret();
  const [isAdding, setIsAdding] = useState(false);
  const [secretToEdit, setSecretToEdit] = useState<string | null>(null);
  const [secretToDelete, setSecretToDelete] = useState<string | null>(null);
  const alwaysOn = {
    isLocked: true,
    badge: t(I18nKey.SETTINGS$AGENT_EDITOR_ALWAYS_ON),
  };
  const rows = [
    ...(isSharedDefault
      ? items.map((item) => ({ ...item, ...alwaysOn }))
      : items),
    ...systemItems.map((item) => ({ ...item, ...alwaysOn })),
  ];
  const ifManaged = (open: (name: string) => void) => (name: string) =>
    managedNames.includes(name) ? () => open(name) : undefined;
  const closeEditor = () => {
    setIsAdding(false);
    setSecretToEdit(null);
  };

  const handleConfirmDelete = async () => {
    if (!secretToDelete) return;
    try {
      await deleteSecret.mutateAsync(secretToDelete);
      onDeleted(secretToDelete);
      void queryClient.invalidateQueries({ queryKey: ["secrets"] });
      setSecretToDelete(null);
    } catch (error) {
      displayErrorToast(getApiErrorMessage(error, t(I18nKey.ERROR$GENERIC)));
    }
  };

  return (
    <div className="flex flex-col gap-4">
      {isSharedDefault ? (
        <Typography.Text
          testId="agent-settings-secrets-default-note"
          size="sm"
          className="text-tertiary-alt"
        >
          {t(I18nKey.SETTINGS$AGENT_PROFILE_DEFAULT_SECRETS_NOTE)}
        </Typography.Text>
      ) : (
        <AgentChoiceCards
          testId="agent-settings-secrets-mode"
          label={t(I18nKey.SETTINGS$AGENT_PROFILE_SECRETS)}
          value={mode}
          isDisabled={isDisabled}
          onChange={onModeChange}
          choices={[
            {
              value: "standard",
              label: t(I18nKey.SETTINGS$AGENT_PROFILE_SECRETS_ALL),
              description: t(I18nKey.SETTINGS$AGENT_PROFILE_SECRETS_ALL_HINT),
            },
            {
              value: "custom",
              label: t(I18nKey.SETTINGS$AGENT_PROFILE_SECRETS_CHOOSE),
              description: t(
                I18nKey.SETTINGS$AGENT_PROFILE_SECRETS_CHOOSE_HINT,
              ),
            },
          ]}
        />
      )}
      {rows.length > 0 ? (
        <AgentItemList
          testId="agent-settings-secret"
          searchLabel={t(I18nKey.SETTINGS$AGENT_EDITOR_SEARCH_SECRETS)}
          items={rows}
          selected={[...selected, ...systemItems.map(({ name }) => name)]}
          isDisabled={isDisabled || deleteSecret.isPending}
          onToggle={onToggle}
          onEdit={ifManaged(setSecretToEdit)}
          onDelete={ifManaged(setSecretToDelete)}
        />
      ) : (
        <Typography.Text size="sm" className="text-tertiary-alt">
          {t(I18nKey.SETTINGS$AGENT_PROFILE_SECRETS_NONE)}
        </Typography.Text>
      )}
      {canAdd ? (
        <BrandButton
          type="button"
          variant="secondary"
          className="self-start"
          testId="agent-add-secret"
          onClick={() => setIsAdding(true)}
        >
          {t(I18nKey.SECRETS$ADD_SECRET)}
        </BrandButton>
      ) : null}

      {isAdding || secretToEdit ? (
        <AgentItemPopup
          testId="agent-secret-editor"
          title={t(
            secretToEdit
              ? I18nKey.SECRETS$EDIT_SECRET
              : I18nKey.SECRETS$ADD_SECRET,
          )}
          onClose={closeEditor}
        >
          <SecretForm
            mode={secretToEdit ? "edit" : "add"}
            selectedSecret={secretToEdit}
            reservedNames={reservedNames}
            keepOpenOnError
            onCancel={closeEditor}
            onSaved={({ name }) => {
              if (!secretToEdit) onAdded(name);
              else if (name !== secretToEdit) onRenamed(secretToEdit, name);
            }}
          />
        </AgentItemPopup>
      ) : null}
      {secretToDelete ? (
        <ConfirmationModal
          text={`${t(I18nKey.SECRETS$CONFIRM_DELETE_KEY)} ${t(I18nKey.SETTINGS$SHARED_RESOURCE_DELETE_WARNING)}`}
          onCancel={() => setSecretToDelete(null)}
          onConfirm={() => void handleConfirmDelete()}
          confirmText={t(I18nKey.BUTTON$DELETE)}
          isDestructive
          isConfirming={deleteSecret.isPending}
        >
          <AffectedAgentsNote kind="secret" name={secretToDelete} />
        </ConfirmationModal>
      ) : null}
    </div>
  );
}
