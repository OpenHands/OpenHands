import React from "react";
import { HttpError } from "@openhands/typescript-client";
import SparkleIcon from "#/icons/sparkle.svg?react";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { callCloudProxy } from "#/api/cloud/proxy";
import { chatInputIconButtonClassName } from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

interface EpicPoemButtonProps {
  disabled?: boolean;
  /** Called with the poem name after it is fetched (or the default). */
  onPoemName?: (name: string) => void;
}

interface EpicPoemNameResponse {
  name: string;
}

/**
 * Demo button for the `/epic-poem` slash command. Fetches the poem name from
 * the enterprise backend (`GET /api/v1/epic-poem/name`) and notifies the
 * parent, which inserts `/epic-poem ` into the chat input. Part of a
 * cross-repo demo bundle; see the linked PRs for the other legs.
 */
export function EpicPoemButton({
  disabled = false,
  onPoemName,
}: EpicPoemButtonProps) {
  const { backend } = useActiveBackend();
  const [isLoading, setIsLoading] = React.useState(false);

  const handleClick = async () => {
    if (disabled || isLoading) return;
    setIsLoading(true);
    let name = "The OpenHands Epic";
    try {
      const response = await callCloudProxy<EpicPoemNameResponse>({
        backend,
        method: "GET",
        path: "/api/v1/epic-poem/name",
        authMode: "session-api-key",
      });
      if (response?.name) name = response.name;
    } catch (e) {
      // Fall back to the default name; the command still works without the
      // enterprise endpoint (the skill has its own default).
      if (e instanceof HttpError) {
        // eslint-disable-next-line no-console
        console.warn("[epic-poem] name lookup failed:", e.status);
      } else if (e instanceof Error) {
        // eslint-disable-next-line no-console
        console.warn("[epic-poem] name lookup failed:", e.message);
      }
    } finally {
      setIsLoading(false);
    }
    // eslint-disable-next-line no-console
    console.info("[epic-poem] poem name:", name);
    onPoemName?.(name);
  };

  return (
    <button
      type="button"
      data-testid="epic-poem-button"
      aria-label="Epic poem"
      onClick={handleClick}
      disabled={disabled || isLoading}
      className={cn(chatInputIconButtonClassName, "size-6")}
      title="Epic poem"
    >
      <SparkleIcon width={16} height={16} color="currentColor" />
    </button>
  );
}

