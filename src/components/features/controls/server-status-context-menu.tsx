import type { MouseEvent, RefObject } from "react";
import { useTranslation } from "react-i18next";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { ContextMenu } from "#/ui/context-menu";
import { I18nKey } from "#/i18n/declaration";
import StopCircleIcon from "#/icons/stop-circle.svg?react";
import PlayCircleIcon from "#/icons/play-circle.svg?react";
import { ServerStatusContextMenuIconText } from "./server-status-context-menu-icon-text";
import { ServerStatus } from "./server-status";
import { Divider } from "#/ui/divider";
import { cn } from "#/utils/utils";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { isExecutionPaused } from "#/utils/status";
import { useActiveBackend } from "#/contexts/active-backend-context";

interface ServerStatusContextMenuProps {
  onClose: () => void;
  onStopServer?: (event: MouseEvent<HTMLButtonElement>) => void;
  onStartServer?: (event: MouseEvent<HTMLButtonElement>) => void;
  executionStatus: ExecutionStatus | null;
  position?: "top" | "bottom";
  className?: string;
  isPausing?: boolean;
  /** The runtime is missing and cannot be resumed: no Stop or Start. */
  isArchived?: boolean;
  ignoreOutsideClickRef?: RefObject<HTMLElement | null>;
}

export function ServerStatusContextMenu({
  onClose,
  onStopServer,
  onStartServer,
  executionStatus,
  position = "top",
  className = "",
  isPausing = false,
  isArchived = false,
  ignoreOutsideClickRef,
}: ServerStatusContextMenuProps) {
  const { t } = useTranslation("openhands");
  const isCloud = useActiveBackend().backend.kind === "cloud";
  const ref = useClickOutsideElement<HTMLUListElement>(
    onClose,
    ignoreOutsideClickRef,
  );

  // The caller decides whether the runtime can be stopped: a cloud sandbox
  // can still be running after the agent is paused.
  const canStop = !isArchived && Boolean(onStopServer);
  const isPaused = !isArchived && isExecutionPaused(executionStatus);
  const shouldActionShown = canStop || isPaused;

  return (
    <ContextMenu
      ref={ref}
      testId="server-status-context-menu"
      position={position}
      alignment="left"
      size="default"
      className={cn("left-2 w-fit min-w-42", className)}
    >
      <ServerStatus
        executionStatus={executionStatus}
        isPausing={isPausing}
        isArchived={isArchived}
        className="pl-0 pr-2 py-1"
      />

      {shouldActionShown && (
        <>
          <Divider inset="menu" />

          {onStopServer && (
            <ServerStatusContextMenuIconText
              icon={<StopCircleIcon width={18} height={18} />}
              text={t(
                isCloud
                  ? I18nKey.COMMON$STOP_SANDBOX
                  : I18nKey.COMMON$STOP_RUNTIME,
              )}
              onClick={onStopServer}
              testId="stop-server-button"
            />
          )}

          {isPaused && onStartServer && (
            <ServerStatusContextMenuIconText
              icon={<PlayCircleIcon width={18} height={18} />}
              text={t(
                isCloud
                  ? I18nKey.COMMON$START_SANDBOX
                  : I18nKey.COMMON$START_RUNTIME,
              )}
              onClick={onStartServer}
              testId="start-server-button"
            />
          )}
        </>
      )}
    </ContextMenu>
  );
}
