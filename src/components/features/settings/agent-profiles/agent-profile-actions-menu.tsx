import { useTranslation } from "react-i18next";
import { Copy } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import CheckCircleIcon from "#/icons/u-check-circle.svg?react";
import DeleteIcon from "#/icons/u-delete.svg?react";
import {
  SettingsActionsMenu,
  type SettingsActionsMenuProps,
} from "#/components/features/settings/settings-actions-menu";

interface AgentProfileActionsMenuProps extends Pick<
  SettingsActionsMenuProps,
  "onClose" | "anchorRef"
> {
  onDuplicate: () => void;
  onSetActive: () => void;
  onDelete: () => void;
  /** Disables Delete and explains why. */
  deleteDisabledReason?: string;
  /** Disables Set active and explains why. */
  setActiveDisabledReason?: string;
  isActive: boolean;
  isActivating: boolean;
}

export function AgentProfileActionsMenu({
  onDuplicate,
  onSetActive,
  onDelete,
  deleteDisabledReason,
  setActiveDisabledReason,
  isActive,
  isActivating,
  onClose,
  anchorRef,
}: AgentProfileActionsMenuProps) {
  const { t } = useTranslation("openhands");

  return (
    <SettingsActionsMenu
      testId="agent-profile-actions-menu"
      widthClassName={setActiveDisabledReason ? "w-60" : "w-40"}
      onClose={onClose}
      anchorRef={anchorRef}
      items={[
        {
          icon: <Copy aria-hidden className="size-4" strokeWidth={2} />,
          label: t(I18nKey.BUTTON$DUPLICATE),
          onClick: onDuplicate,
          testId: "agent-profile-duplicate",
        },
        {
          icon: <CheckCircleIcon width={16} height={16} />,
          label: t(I18nKey.SETTINGS$PROFILE_SET_ACTIVE),
          onClick: onSetActive,
          disabled:
            isActive || isActivating || Boolean(setActiveDisabledReason),
          title: setActiveDisabledReason,
          testId: "agent-profile-set-active",
          // A disabled item takes no focus, so its tooltip is out of reach
          // from the keyboard; the reason is shown as text instead.
          note: setActiveDisabledReason && (
            <p
              className="px-3 pb-1.5 text-xs text-muted"
              data-testid="agent-profile-set-active-reason"
            >
              {setActiveDisabledReason}
            </p>
          ),
        },
        {
          icon: <DeleteIcon width={16} height={16} />,
          label: t(I18nKey.BUTTON$DELETE),
          onClick: onDelete,
          disabled: Boolean(deleteDisabledReason),
          title: deleteDisabledReason,
          testId: "agent-profile-delete",
        },
      ]}
    />
  );
}
