import type { CSSProperties, RefObject } from "react";
import { ResizeHandle } from "#/components/ui/resize-handle";
import { useResizableDrawerWidth } from "#/hooks/use-resizable-drawer-width";
import { cn } from "#/utils/utils";
import { ConversationOverviewDrawerContent } from "./conversation-overview-drawer-content";
import { useConversationOverviewDrawerOptional } from "./conversation-overview-drawer-context";
import {
  CONVERSATION_OVERVIEW_DRAWER_DEFAULT_WIDTH_PX,
  CONVERSATION_OVERVIEW_DRAWER_MAX_WIDTH_PX,
  CONVERSATION_OVERVIEW_DRAWER_MIN_WIDTH_PX,
  CONVERSATION_OVERVIEW_DRAWER_RESIZE_HANDLE_TEST_ID,
  CONVERSATION_OVERVIEW_DRAWER_TEST_ID,
  CONVERSATION_OVERVIEW_DRAWER_WIDTH_STORAGE_KEY,
} from "./conversation-overview-drawer.constants";

function getOverviewDrawerClass(isOpen: boolean) {
  return isOpen ? "translate-x-0 opacity-100" : "translate-x-full opacity-0";
}

interface ConversationOverviewDrawerProps {
  isMobile: boolean;
  resizeContainerRef?: RefObject<HTMLElement | null>;
}

export function ConversationOverviewDrawer({
  isMobile,
  resizeContainerRef,
}: ConversationOverviewDrawerProps) {
  const overviewDrawer = useConversationOverviewDrawerOptional();
  const isOpen = Boolean(overviewDrawer?.section);

  const { drawerWidth, isDragging, handleMouseDown } = useResizableDrawerWidth({
    containerRef: resizeContainerRef ?? { current: null },
    defaultWidth: CONVERSATION_OVERVIEW_DRAWER_DEFAULT_WIDTH_PX,
    minWidth: CONVERSATION_OVERVIEW_DRAWER_MIN_WIDTH_PX,
    maxWidth: CONVERSATION_OVERVIEW_DRAWER_MAX_WIDTH_PX,
    storageKey: CONVERSATION_OVERVIEW_DRAWER_WIDTH_STORAGE_KEY,
    enabled: isOpen && !isMobile && resizeContainerRef != null,
  });

  if (!overviewDrawer) {
    return null;
  }

  if (isMobile) {
    if (!isOpen) {
      return null;
    }

    return (
      <ConversationOverviewDrawerContent className="overview-mobile-content-height w-full border-t border-border" />
    );
  }

  return (
    <>
      {isOpen && resizeContainerRef ? (
        <div
          data-testid={CONVERSATION_OVERVIEW_DRAWER_RESIZE_HANDLE_TEST_ID}
          // `ResizeHandle` sizes itself with `self-stretch`, which does nothing
          // inside an ordinary block box whose children are absolutely
          // positioned. This wrapper is a zero-width flex item in the drawer row,
          // so the grip gets the drawer column's full height.
          className="flex h-full"
        >
          <ResizeHandle onMouseDown={handleMouseDown} isDragging={isDragging} />
        </div>
      ) : null}
      <div
        data-testid={CONVERSATION_OVERVIEW_DRAWER_TEST_ID}
        aria-hidden={!isOpen}
        data-resizing={isDragging || undefined}
        className={cn(
          "conversation-overview-drawer shrink-0 overflow-hidden duration-300 ease-in-out",
          getOverviewDrawerClass(isOpen),
        )}
        style={
          {
            "--conversation-overview-drawer-width": `${drawerWidth}px`,
          } as CSSProperties
        }
      >
        <div className="w-(--conversation-overview-drawer-width) flex h-full flex-col overflow-hidden border-l border-border bg-base-secondary">
          {isOpen ? (
            <ConversationOverviewDrawerContent className="h-full" />
          ) : null}
        </div>
      </div>
    </>
  );
}
