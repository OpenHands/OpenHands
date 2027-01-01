import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import EditIcon from "#/icons/u-edit.svg?react";
import DeleteIcon from "#/icons/u-delete.svg?react";
import AddModelsIcon from "#/icons/u-plus.svg?react";
import {
  SettingsActionsMenu,
  type SettingsActionsMenuProps,
} from "#/components/features/settings/settings-actions-menu";

interface ProviderConnectionActionsMenuProps extends Pick<
  SettingsActionsMenuProps,
  "onClose" | "anchorRef"
> {
  onAddModels: () => void;
  onEdit: () => void;
  onDelete: () => void;
}

export function ProviderConnectionActionsMenu({
  onAddModels,
  onEdit,
  onDelete,
  onClose,
  anchorRef,
}: ProviderConnectionActionsMenuProps) {
  const { t } = useTranslation("openhands");

  return (
    <SettingsActionsMenu
      testId="provider-connection-actions-menu"
      onClose={onClose}
      anchorRef={anchorRef}
      items={[
        {
          icon: <AddModelsIcon width={16} height={16} />,
          label: t(I18nKey.SETTINGS$PROVIDER_CONNECTION_BULK_ADD),
          onClick: onAddModels,
          testId: "provider-connection-add-models",
        },
        {
          icon: <EditIcon width={16} height={16} />,
          label: t(I18nKey.BUTTON$EDIT),
          onClick: onEdit,
          testId: "provider-connection-edit",
        },
        {
          icon: <DeleteIcon width={16} height={16} />,
          label: t(I18nKey.BUTTON$DELETE),
          onClick: onDelete,
          testId: "provider-connection-delete",
        },
      ]}
    />
  );
}
