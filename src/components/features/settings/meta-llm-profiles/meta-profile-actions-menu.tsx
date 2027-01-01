import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import EditIcon from "#/icons/u-edit.svg?react";
import CheckCircleIcon from "#/icons/u-check-circle.svg?react";
import DeleteIcon from "#/icons/u-delete.svg?react";
import {
  SettingsActionsMenu,
  type SettingsActionsMenuProps,
} from "#/components/features/settings/settings-actions-menu";

interface MetaProfileActionsMenuProps extends Pick<
  SettingsActionsMenuProps,
  "onClose" | "anchorRef"
> {
  onEdit: () => void;
  onSetActive?: () => void;
  onDelete: () => void;
  isActive: boolean;
  isActivating: boolean;
}

export function MetaProfileActionsMenu({
  onEdit,
  onSetActive,
  onDelete,
  isActive,
  isActivating,
  onClose,
  anchorRef,
}: MetaProfileActionsMenuProps) {
  const { t } = useTranslation("openhands");

  return (
    <SettingsActionsMenu
      testId="meta-profile-actions-menu"
      widthClassName="meta-profile-menu-width"
      onClose={onClose}
      anchorRef={anchorRef}
      items={[
        {
          icon: <EditIcon width={16} height={16} />,
          label: t(I18nKey.BUTTON$EDIT),
          onClick: onEdit,
          testId: "meta-profile-edit",
        },
        ...(onSetActive
          ? [
              {
                icon: <CheckCircleIcon width={16} height={16} />,
                label: t(I18nKey.SETTINGS$META_PROFILE_ACTIVATE),
                onClick: onSetActive,
                disabled: isActive || isActivating,
                testId: "meta-profile-set-active",
              },
            ]
          : []),
        {
          icon: <DeleteIcon width={16} height={16} />,
          label: t(I18nKey.BUTTON$DELETE),
          onClick: onDelete,
          testId: "meta-profile-delete",
        },
      ]}
    />
  );
}
