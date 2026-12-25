import { useTranslation } from "react-i18next";
import { TextCursor, Copy } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import EditIcon from "#/icons/u-edit.svg?react";
import CheckCircleIcon from "#/icons/u-check-circle.svg?react";
import DeleteIcon from "#/icons/u-delete.svg?react";
import {
  SettingsActionsMenu,
  type SettingsActionsMenuProps,
} from "#/components/features/settings/settings-actions-menu";

interface ProfileActionsMenuProps extends Pick<
  SettingsActionsMenuProps,
  "onClose" | "anchorRef"
> {
  onEdit: () => void;
  onRename: () => void;
  onDuplicate: () => void;
  onSetActive: () => void;
  onDelete: () => void;
  isActive: boolean;
  isActivating: boolean;
}

export function ProfileActionsMenu({
  onEdit,
  onRename,
  onDuplicate,
  onSetActive,
  onDelete,
  isActive,
  isActivating,
  onClose,
  anchorRef,
}: ProfileActionsMenuProps) {
  const { t } = useTranslation("openhands");

  return (
    <SettingsActionsMenu
      testId="profile-actions-menu"
      onClose={onClose}
      anchorRef={anchorRef}
      items={[
        {
          icon: <EditIcon width={16} height={16} />,
          label: t(I18nKey.SETTINGS$PROFILE_EDIT),
          onClick: onEdit,
          testId: "profile-edit",
        },
        {
          icon: <TextCursor aria-hidden className="size-4" strokeWidth={2} />,
          label: t(I18nKey.BUTTON$RENAME),
          onClick: onRename,
          testId: "profile-rename",
        },
        {
          icon: <Copy aria-hidden className="size-4" strokeWidth={2} />,
          label: t(I18nKey.BUTTON$DUPLICATE),
          onClick: onDuplicate,
          testId: "profile-duplicate",
        },
        {
          icon: <CheckCircleIcon width={16} height={16} />,
          label: t(I18nKey.SETTINGS$PROFILE_SET_DEFAULT),
          onClick: onSetActive,
          disabled: isActive || isActivating,
          testId: "profile-set-active",
        },
        // The active profile can be deleted: useEnsureActiveProfile then promotes
        // another remaining profile so a profile is always active in local mode.
        {
          icon: <DeleteIcon width={16} height={16} />,
          label: t(I18nKey.BUTTON$DELETE),
          onClick: onDelete,
          testId: "profile-delete",
        },
      ]}
    />
  );
}
