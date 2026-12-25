import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { GitCommitHorizontal } from "lucide-react";
import { useTranslation } from "react-i18next";
import ArrowDownIcon from "#/icons/u-arrow-down.svg?react";
import ArrowUpIcon from "#/icons/u-arrow-up.svg?react";
import CodeBranchIcon from "#/icons/u-code-branch.svg?react";
import PrIcon from "#/icons/u-pr.svg?react";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useConversationStore } from "#/stores/conversation-store";
import { ContextMenu } from "#/ui/context-menu";
import { ContextMenuListItem } from "#/components/features/context-menu/context-menu-list-item";
import { ToolsContextMenuIconText } from "#/components/features/controls/tools-context-menu-icon-text";
import { I18nKey } from "#/i18n/declaration";
import {
  getCreateNewBranchPrompt,
  getCreatePRPrompt,
  getGitCommitPrompt,
  getGitPullPrompt,
  getGitPushPrompt,
} from "#/utils/utils";
import { Provider } from "#/types/settings";
import { AppearancePortal } from "#/components/shared/appearance-portal";

const GIT_MENU_ITEM_CLASSNAME = "!w-auto whitespace-nowrap";

interface ConversationGitActionsMenuProps {
  anchorRef: React.RefObject<HTMLButtonElement | null>;
  onClose: () => void;
  gitProvider: Provider;
  /** Prefix for menu/item `data-testid` values (suffixes: -menu, -commit, …). */
  testIdPrefix?: string;
}

/**
 * Portaled dropdown of agent-prompt git actions (commit, pull, push, PR, branch).
 * Anchored under a trigger; shared by the overview diffs row and header toggle.
 */
export function ConversationGitActionsMenu({
  anchorRef,
  onClose,
  gitProvider,
  testIdPrefix = "conversation-git-actions",
}: ConversationGitActionsMenuProps) {
  const { t } = useTranslation("openhands");
  const menuRef = useClickOutsideElement<HTMLUListElement>(onClose);
  const setMessageToSend = useConversationStore(
    (state) => state.setMessageToSend,
  );

  const [portalStyle, setPortalStyle] = useState<{
    top: number;
    right: number;
  }>();

  // A natively disabled button ignores focus(), so keyboard navigation has to
  // skip it rather than stop on it.
  const getEnabledItems = (items: (HTMLButtonElement | null)[]) =>
    items.filter((item): item is HTMLButtonElement =>
      Boolean(item && !item.disabled),
    );
  const menuItemsRef = useRef<(HTMLButtonElement | null)[]>([]);

  // The portaled menu renders nothing until its position is measured, so wait
  // for the items to exist before focusing the first one (#20817).
  useEffect(() => {
    if (portalStyle) getEnabledItems(menuItemsRef.current)[0]?.focus();
  }, [portalStyle]);

  useEffect(() => {
    const handleEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        if (menuRef.current?.contains(document.activeElement)) {
          anchorRef.current?.focus();
        }
        onClose();
      }
    };
    document.addEventListener("keydown", handleEscape);
    return () => document.removeEventListener("keydown", handleEscape);
  }, [anchorRef, menuRef, onClose]);

  const handleMenuKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLUListElement>) => {
      if (e.key === "Tab") {
        // The menu is portaled to the end of <body>; move focus back to its
        // trigger so Tab continues from the button, not the page end.
        anchorRef.current?.focus();
        onClose();
        return;
      }
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      e.preventDefault();
      const items = getEnabledItems(menuItemsRef.current);
      if (items.length === 0) return;
      const position = items.indexOf(
        document.activeElement as HTMLButtonElement,
      );
      const step = e.key === "ArrowDown" ? 1 : -1;
      const target =
        position < 0
          ? step === 1
            ? 0
            : items.length - 1
          : (position + step + items.length) % items.length;
      items[target]?.focus();
    },
    [anchorRef, onClose],
  );

  useLayoutEffect(() => {
    const anchor = anchorRef.current;
    if (!anchor) {
      return undefined;
    }

    const updatePosition = () => {
      const rect = anchor.getBoundingClientRect();
      setPortalStyle({
        top: rect.bottom + 4,
        right: window.innerWidth - rect.right,
      });
    };

    updatePosition();
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    return () => {
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [anchorRef]);

  const handleCommit = () => {
    setMessageToSend(getGitCommitPrompt());
    onClose();
  };

  const handlePull = () => {
    setMessageToSend(getGitPullPrompt());
    onClose();
  };

  const handlePush = () => {
    setMessageToSend(getGitPushPrompt(gitProvider));
    onClose();
  };

  const handleCreatePr = () => {
    setMessageToSend(getCreatePRPrompt(gitProvider));
    onClose();
  };

  const handleCreateNewBranch = () => {
    setMessageToSend(getCreateNewBranchPrompt());
    onClose();
  };

  if (!portalStyle) {
    return null;
  }

  return (
    <AppearancePortal>
      <ContextMenu
        ref={menuRef}
        testId={`${testIdPrefix}-menu`}
        role="menu"
        onKeyDown={handleMenuKeyDown}
        theme="popover"
        style={
          {
            "--git-actions-top": `${portalStyle.top}px`,
            "--git-actions-right": `${portalStyle.right}px`,
          } as React.CSSProperties
        }
        className="fixed z-50 top-(--git-actions-top) right-(--git-actions-right) w-max conversation-git-actions-width"
      >
        <ContextMenuListItem
          testId={`${testIdPrefix}-commit`}
          role="menuitem"
          ref={(el) => {
            menuItemsRef.current[0] = el;
          }}
          onClick={handleCommit}
          className={GIT_MENU_ITEM_CLASSNAME}
        >
          <ToolsContextMenuIconText
            icon={<GitCommitHorizontal className="size-4" aria-hidden />}
            text={t(I18nKey.DIFF_VIEWER$COMMITS)}
          />
        </ContextMenuListItem>
        <ContextMenuListItem
          testId={`${testIdPrefix}-pull`}
          role="menuitem"
          ref={(el) => {
            menuItemsRef.current[1] = el;
          }}
          onClick={handlePull}
          className={GIT_MENU_ITEM_CLASSNAME}
        >
          <ToolsContextMenuIconText
            icon={<ArrowDownIcon width={16} height={16} aria-hidden />}
            text={t(I18nKey.COMMON$PULL)}
          />
        </ContextMenuListItem>
        <ContextMenuListItem
          testId={`${testIdPrefix}-push`}
          role="menuitem"
          ref={(el) => {
            menuItemsRef.current[2] = el;
          }}
          onClick={handlePush}
          className={GIT_MENU_ITEM_CLASSNAME}
        >
          <ToolsContextMenuIconText
            icon={<ArrowUpIcon width={16} height={16} aria-hidden />}
            text={t(I18nKey.COMMON$PUSH)}
          />
        </ContextMenuListItem>
        <ContextMenuListItem
          testId={`${testIdPrefix}-create-pr`}
          role="menuitem"
          ref={(el) => {
            menuItemsRef.current[3] = el;
          }}
          onClick={handleCreatePr}
          className={GIT_MENU_ITEM_CLASSNAME}
        >
          <ToolsContextMenuIconText
            icon={<PrIcon width={16} height={16} aria-hidden />}
            text={t(I18nKey.COMMON$CREATE_PR)}
          />
        </ContextMenuListItem>
        <ContextMenuListItem
          testId={`${testIdPrefix}-create-new-branch`}
          role="menuitem"
          ref={(el) => {
            menuItemsRef.current[4] = el;
          }}
          onClick={handleCreateNewBranch}
          className={GIT_MENU_ITEM_CLASSNAME}
        >
          <ToolsContextMenuIconText
            icon={<CodeBranchIcon width={16} height={16} aria-hidden />}
            text={t(I18nKey.COMMON$CREATE_NEW_BRANCH)}
          />
        </ContextMenuListItem>
      </ContextMenu>
    </AppearancePortal>
  );
}
