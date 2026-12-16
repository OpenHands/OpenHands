import { useTranslation } from "react-i18next";
import { ArrowDownToLine, MousePointer2 } from "lucide-react";
import { ContextMenu } from "#/ui/context-menu";
import { I18nKey } from "#/i18n/declaration";
import { ContextMenuListItem } from "../context-menu/context-menu-list-item";
import { ToolsContextMenuIconText } from "./tools-context-menu-icon-text";

const submenuListItemClassName = "!w-auto whitespace-nowrap";

interface BranchSubmenuProps {
  onBranchFromLatest: () => void;
  onPickMessage: () => void;
}

/** The plus menu's "Branch conversation" choices. */
export function BranchSubmenu({
  onBranchFromLatest,
  onPickMessage,
}: BranchSubmenuProps) {
  const { t } = useTranslation("openhands");

  return (
    <ContextMenu testId="branch-submenu" className="overflow-visible">
      <ContextMenuListItem
        testId="branch-from-latest-button"
        onClick={onBranchFromLatest}
        className={submenuListItemClassName}
      >
        <ToolsContextMenuIconText
          icon={<ArrowDownToLine className="size-4" aria-hidden />}
          text={t(I18nKey.CONVERSATION$BRANCH_FROM_LATEST)}
        />
      </ContextMenuListItem>
      <ContextMenuListItem
        testId="branch-from-message-button"
        onClick={onPickMessage}
        className={submenuListItemClassName}
      >
        <ToolsContextMenuIconText
          icon={<MousePointer2 className="size-4" aria-hidden />}
          text={t(I18nKey.CONVERSATION$BRANCH_FROM_A_MESSAGE)}
        />
      </ContextMenuListItem>
    </ContextMenu>
  );
}
