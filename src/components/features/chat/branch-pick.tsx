import React from "react";
import { useTranslation } from "react-i18next";
import { GitBranch, MousePointer2 } from "lucide-react";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { useBranchConversation } from "#/hooks/use-branch-conversation";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import {
  useBranchPickStore,
  useIsPickingBranch,
} from "#/stores/branch-pick-store";

interface BranchPickTargetProps {
  onPick: () => void;
  /** Align the "Branch here" marker under a right-aligned user bubble. */
  alignEnd: boolean;
  children: React.ReactNode;
}

/**
 * A message while "Branch from a message…" is picking: outlined, clickable,
 * and marked on hover or focus with the line the branch would end at.
 */
export function BranchPickTarget({
  onPick,
  alignEnd,
  children,
}: BranchPickTargetProps) {
  const { t } = useTranslation("openhands");
  const label = t(I18nKey.CONVERSATION$BRANCH_HERE);

  return (
    <div
      role="button"
      tabIndex={0}
      aria-label={label}
      data-testid="branch-pick-target"
      onClick={onPick}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onPick();
        }
      }}
      className={cn(
        // The message keeps its own spacing outside the outline: the wrapper
        // takes the message's top margin and zeroes the child's.
        "group/branch-pick relative mt-6 flex flex-col cursor-pointer rounded-xl *:mt-0",
        "outline-1 outline-dashed outline-offset-4 outline-border",
        "hover:outline-solid hover:outline-contrast focus-visible:outline-solid focus-visible:outline-contrast",
        alignEnd ? "w-fit max-w-full self-end" : "self-stretch",
      )}
    >
      {children}
      <div
        aria-hidden
        className="pointer-events-none hidden items-center pt-3 gap-2 self-stretch group-hover/branch-pick:flex group-focus-visible/branch-pick:flex"
      >
        <span className="h-px flex-1 bg-contrast" />
        <span className="inline-flex items-center gap-1.5 rounded-full bg-contrast px-2.5 py-0.5 text-xs text-contrast-foreground">
          <GitBranch className="size-3.5" aria-hidden />
          {label}
        </span>
      </div>
    </div>
  );
}

interface BranchPickBarProps {
  conversationId: string;
}

/**
 * Sits above the composer while a branch is being picked or made. Picking
 * ends on Cancel, Escape, a picked message, or leaving the conversation.
 */
export function BranchPickBar({ conversationId }: BranchPickBarProps) {
  const { t } = useTranslation("openhands");
  const isPicking = useIsPickingBranch(conversationId);
  const stopPicking = useBranchPickStore((state) => state.stopPicking);
  const { isBranching } = useBranchConversation(conversationId);

  useCloseOnEscape(isPicking, stopPicking);

  // A pick belongs to the conversation it started in: leaving it ends the pick.
  React.useEffect(
    () => () => {
      if (
        useBranchPickStore.getState().pickingConversationId === conversationId
      ) {
        stopPicking();
      }
    },
    [conversationId, stopPicking],
  );

  if (!isPicking && !isBranching) return null;

  return (
    <div
      data-testid="branch-pick-bar"
      role="status"
      className="mx-1 mb-2 flex items-center gap-2.5 rounded-xl bg-contrast px-4 py-2 text-sm text-contrast-foreground"
    >
      {isBranching ? (
        <>
          <LoadingSpinner size="small" />
          <span>{t(I18nKey.CONVERSATION$BRANCHING)}</span>
        </>
      ) : (
        <>
          <MousePointer2 className="size-4 shrink-0" aria-hidden />
          <span className="flex-1">
            {t(I18nKey.CONVERSATION$BRANCH_PICK_PROMPT)}
          </span>
          <button
            type="button"
            data-testid="branch-pick-cancel"
            onClick={stopPicking}
            className="cursor-pointer rounded-md px-2 py-0.5 hover:underline"
          >
            {t(I18nKey.BUTTON$CANCEL)}
          </button>
        </>
      )}
    </div>
  );
}
